from __future__ import annotations

import logging
import re

from app.intent_router import IntentRouter
from app.llm.base import ChatLLM, LLMError
from app.music.service import MusicService
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.playback_history_repository import PlaybackHistoryRepository
from app.repositories.preference_repository import PreferenceRepository
from app.schemas import (
    ChatResponse,
    Intent,
    IntentType,
    PlaybackStateDTO,
    TrackDTO,
)

logger = logging.getLogger(__name__)

_RECOMMENDATION_TITLE_RE = re.compile(r"《([^》]+)》")
_ARTIST_PREFIX_MARKERS = (
    "我推荐你听听",
    "我推荐",
    "推荐你听听",
    "推荐",
    "或者",
    "以及",
    "还有",
    "和",
    "及",
)


# Anchored at the start of the reply (optionally after a short ack
# "好，"/"好的，"/"没问题，"/"好："/"好的："/"没问题："). "正在播放" /
# "现在播放" require an immediate song token (《…》 or ":" / "：" +
# content); other phrases require any non-empty content. This keeps
# ordinary sentences like "现在播放功能还不可用" / "好的，我不能真的
# 为你播放歌曲" safe by construction.
_CHAT_ACTION_CLAIM_RE = re.compile(
    r"^\s*(?:(?:好|好的|没问题)[，,:：]\s*)?"
    r"(?:(?:正在播放|现在播放)\s*(?:《[^》]+》|\s*[：:]\s*\S)"
    r"|(?:已为你播放|已为您播放|为你播放|为您播放"
    r"|给你播放|给您播放|马上播放|开始播放)\s*\S)"
)

_CHAT_SAFE_REPLY = (
    "我可以为你推荐歌曲，但这次没有执行播放。"
    "如果要播放，请说『播放歌曲名』或『放首摇滚乐』。"
)


def _guard_non_action_chat_reply(reply: str) -> str:
    """Replace a CHAT reply that fabricates a playback action. Pure fn."""
    if reply and _CHAT_ACTION_CLAIM_RE.match(reply):
        return _CHAT_SAFE_REPLY
    return reply


class Orchestrator:
    """Single business entry point for Phase 1."""

    def __init__(
        self,
        *,
        router: IntentRouter,
        music_service: MusicService,
        conversation_repo: ConversationRepository,
        preference_repo: PreferenceRepository,
        llm: ChatLLM,
        max_context_messages: int,
        max_preferences: int = 20,
        playback_history_repo: PlaybackHistoryRepository | None = None,
    ) -> None:
        self._router = router
        self.music_service = music_service
        self._music = music_service
        self._conversations = conversation_repo
        self._preferences = preference_repo
        self.llm = llm
        self._llm = llm
        self._max_context_messages = max_context_messages
        self._max_preferences = max_preferences
        self._history = playback_history_repo
        self._pending_recommendations: dict[str, list[TrackDTO]] = {}

    async def handle(
        self,
        user_id: str,
        session_id: str,
        text: str,
    ) -> ChatResponse:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("text must not be empty")

        # 1) Read prior history BEFORE we save the current user message.
        history = self._conversations.recent_messages(
            session_id, limit=self._max_context_messages
        )

        # 2) Route the intent. A short confirmation is meaningful only when
        # this session has an explicit pending recommendation; it never asks
        # the LLM to infer or execute a music action.
        intent: Intent = self._router.route(clean_text)
        # These terse replies are confirmations only while this session has a
        # pending recommendation. In particular, ASR commonly produces
        # “需要” or bare “播放” for “需要播放”; outside this slot, bare
        # “播放” keeps its normal router behaviour.
        is_confirmation = (
            session_id in self._pending_recommendations
            and self._is_confirmation(clean_text)
        )
        is_change_track = (
            intent.type == IntentType.CHAT and self._is_change_track_request(clean_text)
        )
        selection_index = self._recommendation_selection_index(clean_text)
        has_pending_selection = (
            selection_index is not None
            and session_id in self._pending_recommendations
        )
        if not is_confirmation and not has_pending_selection:
            # A pending recommendation is one-turn context. Explicitly
            # changing topic must not leave an old song armed for a later
            # unrelated "好".
            self._pending_recommendations.pop(session_id, None)

        # 3) Persist the current user message.
        self._conversations.add_message(session_id, user_id, "user", clean_text)

        # 4) Dispatch.
        if is_change_track:
            intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
            reply, tracks, playback = await self._handle_change_track(
                user_id, session_id, clean_text, history
            )
        elif is_confirmation:
            pending = self._pending_recommendations.get(session_id)
            if pending and len(pending) == 1:
                self._pending_recommendations.pop(session_id, None)
                intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
                reply, tracks, playback = await self._handle_confirm_play(
                    user_id, session_id, pending[0]
                )
            elif pending:
                reply = self._choose_recommendation_prompt(len(pending))
                tracks = list(pending)
                playback = await self._music.snapshot_dto(session_id)
            else:
                reply, tracks, playback = await self._handle_chat(
                    user_id, session_id, clean_text, history
                )
        elif has_pending_selection:
            pending = self._pending_recommendations[session_id]
            assert selection_index is not None
            if selection_index >= len(pending):
                reply = (
                    f"我推荐了 {len(pending)} 首歌，请选择 1～{len(pending)} 首，"
                    "例如“播放第一首”。"
                )
                tracks = list(pending)
                playback = await self._music.snapshot_dto(session_id)
            else:
                self._pending_recommendations.pop(session_id, None)
                intent = Intent(
                    type=IntentType.PLAY,
                    index=selection_index,
                    raw_text=clean_text,
                )
                reply, tracks, playback = await self._handle_confirm_play(
                    user_id, session_id, pending[selection_index]
                )
        elif intent.type == IntentType.SEARCH_MUSIC:
            reply, tracks, playback = await self._handle_search(session_id, intent)
        elif intent.type == IntentType.PLAY:
            reply, tracks, playback = await self._handle_play(user_id, session_id, intent)
        elif intent.type == IntentType.PAUSE:
            reply, tracks, playback = await self._handle_pause(session_id)
        elif intent.type == IntentType.RESUME:
            reply, tracks, playback = await self._handle_resume(session_id)
        elif intent.type == IntentType.NEXT:
            reply, tracks, playback = await self._handle_next(user_id, session_id)
        elif intent.type == IntentType.PREVIOUS:
            reply, tracks, playback = await self._handle_previous(user_id, session_id)
        elif intent.type == IntentType.SET_VOLUME:
            reply, tracks, playback = await self._handle_volume(session_id, intent)
        elif intent.type == IntentType.NOW_PLAYING:
            reply, tracks, playback = await self._handle_now_playing(session_id)
        elif intent.type == IntentType.SHOW_QUEUE:
            reply, tracks, playback = await self._handle_queue(session_id)
        elif intent.type == IntentType.SHOW_HISTORY:
            reply, tracks, playback = await self._handle_history(user_id, session_id)
        elif intent.type == IntentType.REMEMBER_PREFERENCE:
            reply, tracks = self._handle_remember_preference(user_id, intent)
            playback = await self._music.snapshot_dto(session_id)
        elif intent.type == IntentType.FORGET_PREFERENCE:
            reply, tracks = self._handle_forget_preference(user_id, intent)
            playback = await self._music.snapshot_dto(session_id)
        elif intent.type == IntentType.CHAT:
            reply, tracks, playback = await self._handle_chat(
                user_id, session_id, clean_text, history
            )
            reply, tracks = await self._capture_recommendation(
                session_id,
                reply,
                max_tracks=1 if self._requests_single_recommendation(clean_text) else None,
            )
        else:
            reply = (
                "我还不太理解这句话。你可以让我「搜索周杰伦」、"
                "「播放晴天」、「暂停」、「下一首」、「音量50」、"
                "或「我喜欢周杰伦」。"
            )
            tracks = []
            playback = await self._music.snapshot_dto(session_id)

        # 5) Save the assistant reply.
        self._conversations.add_message(session_id, user_id, "assistant", reply)

        return ChatResponse(
            session_id=session_id,
            intent=intent,
            reply=reply,
            tracks=tracks,
            playback=playback,
        )

    async def playback(self, session_id: str) -> PlaybackStateDTO:
        return await self._music.snapshot_dto(session_id)

    @staticmethod
    def _is_confirmation(text: str) -> bool:
        """Recognise a terse affirmative response to a pending recommendation.

        This helper is deliberately context-free; callers must require an
        existing pending recommendation before treating one of these common
        ASR outputs as a music action.
        """
        return text.strip().strip("，。！？!? ") in {
            "好",
            "好的",
            "可以",
            "行",
            "播放吧",
            "好呀",
            "需要",
            "需要的",
            "需要啊",
            "需要播放",
            "要",
            "要的",
            "播放",
            "播吧",
        }

    @staticmethod
    def _requests_single_recommendation(text: str) -> bool:
        """Whether the user explicitly asks for exactly one recommendation."""
        normalized = re.sub(r"\s+", "", text)
        return bool(re.search(r"推荐.*?(?:一|1)首", normalized))

    @staticmethod
    def _is_change_track_request(text: str) -> bool:
        """Recognise an unqualified request to replace the current song."""
        normalized = text.strip().strip("，。！？!? ")
        return normalized in {"换一首", "换一首歌", "换首歌", "换个歌"}

    @staticmethod
    def _recommendation_selection_index(text: str) -> int | None:
        """Return a 0-based index for a standalone recommendation choice."""
        normalized = text.strip().strip("，。！？!? ")
        match = re.fullmatch(
            r"(?:(?:播放|放|来)\s*)?第\s*(\d+|[一二三四五六七八九十])\s*首(?:吧)?",
            normalized,
        )
        if match is None:
            return None
        raw = match.group(1)
        if raw.isdigit():
            value = int(raw)
        else:
            value = "一二三四五六七八九十".index(raw) + 1
        return value - 1 if value > 0 else None

    # ----------------------------------------------------------------- handlers

    async def _handle_search(
        self, session_id: str, intent: Intent
    ) -> tuple[str, list, PlaybackStateDTO]:
        query = (intent.query or "").strip()
        if not query:
            return "请告诉我你想搜索什么。", [], await self._music.snapshot_dto(session_id)
        result = await self._music.search(session_id, query, limit=10)
        return result.reply, result.tracks, result.playback

    async def _capture_recommendation(
        self,
        session_id: str,
        reply: str,
        *,
        max_tracks: int | None = None,
        exclude_track: TrackDTO | None = None,
    ) -> tuple[str, list[TrackDTO]]:
        """Resolve explicit LLM recommendations into real selectable tracks.

        This only stores a candidate. It does not play anything and it does
        not trust the model to report that an action happened. The candidate
        is resolved against the music provider before a later confirmation.
        """
        candidates = self._extract_recommendation_candidates(reply)
        if not candidates:
            return reply, []
        # Resolve every named candidate before applying a display limit. For
        # “换一首”, this lets us skip a repeated current song and use the
        # next valid recommendation rather than asking the user again.
        resolved_tracks = await self._music.resolve_recommendation_tracks(candidates)
        # ``resolve_recommendation_tracks`` returns only candidates whose
        # playable URL has been confirmed. Unlike an explicit play request,
        # a generic recommendation must never leave an unverified placeholder
        # armed for playback.
        tracks: list[TrackDTO] = []
        used_ids: set[str] = set()
        for title, artist in candidates:
            expected_title = title.casefold()
            expected_artist = artist.casefold() if artist else None
            track = next(
                (
                    candidate
                    for candidate in resolved_tracks
                    if candidate.id not in used_ids
                    and candidate.name.casefold() == expected_title
                    and (
                        expected_artist is None
                        or any(
                            name.strip().casefold() == expected_artist
                            for name in candidate.artists
                        )
                    )
                ),
                None,
            )
            if track is not None:
                tracks.append(track)
                used_ids.add(track.id)
        if exclude_track is not None:
            tracks = [
                track
                for track in tracks
                if not self._same_recommendation_track(track, exclude_track)
            ]
        if max_tracks is not None:
            tracks = tracks[:max_tracks]
        if not tracks:
            fallback = await self._music.find_playable_recommendation_alternative(
                candidates, exclude_track=exclude_track
            )
            if fallback is None:
                self._pending_recommendations.pop(session_id, None)
                return "暂时没有找到可播放的推荐歌曲，请稍后再试。", []
            tracks = [fallback]

        self._pending_recommendations[session_id] = tracks
        if len(tracks) == 1:
            track = tracks[0]
            artists = ", ".join(track.artists) or "未知歌手"
            return f"我推荐《{track.name}》- {artists}，需要直接播放吗？", tracks
        lines = [
            f"{index}. 《{track.name}》- {', '.join(track.artists) or '未知歌手'}"
            for index, track in enumerate(tracks, 1)
        ]
        return (
            "我为你推荐以下歌曲：\n"
            + "\n".join(lines)
            + "\n你想播放哪一首？例如说“播放第一首”。",
            tracks,
        )

    @staticmethod
    def _extract_recommendation_candidates(reply: str) -> list[tuple[str, str | None]]:
        """Extract up to five distinct ``(title, artist)`` pairs from an LLM reply.

        LLMs often repeat a recommended title while explaining why it is a
        good choice (for example, ``《不枉》…《不枉》的旋律很抓耳``). A
        repeated mention is not another recommendation, and its preceding
        prose must never become a fabricated artist name in the selectable
        list.
        """
        candidates: list[tuple[str, str | None]] = []
        seen_titles: set[str] = set()
        previous_end = 0
        for match in _RECOMMENDATION_TITLE_RE.finditer(reply or ""):
            title = match.group(1).strip()
            if not title:
                previous_end = match.end()
                continue

            # A title repeated in explanatory prose is not another song.
            title_key = re.sub(r"\s+", "", title).casefold()
            if title_key in seen_titles:
                previous_end = match.end()
                continue

            context = (reply or "")[previous_end : match.start()].strip(
                " ，,。；;：:、"
            )
            for marker in _ARTIST_PREFIX_MARKERS:
                if marker in context:
                    context = context.rsplit(marker, 1)[-1].strip()
            artist_match = re.search(
                r"(?P<artist>[^，,。；;：:\n、]+?)的", context
            )
            artist = artist_match.group("artist").strip() if artist_match else None
            if artist:
                artist = re.sub(r"(?:演唱|演唱的|唱的)$", "", artist).strip() or None
            candidates.append((title, artist))
            seen_titles.add(title_key)
            previous_end = match.end()
            if len(candidates) == 5:
                break
        return candidates

    @staticmethod
    def _same_recommendation_track(left: TrackDTO, right: TrackDTO) -> bool:
        """Compare recommendation candidates without accepting a same-song swap."""
        if left.id and right.id:
            return left.id == right.id
        return left.name.strip().casefold() == right.name.strip().casefold()

    @staticmethod
    def _choose_recommendation_prompt(count: int) -> str:
        return (
            f"我推荐了 {count} 首歌，请告诉我想播放哪一首，"
            "例如“播放第一首”。"
        )

    async def _handle_play(
        self, user_id: str, session_id: str, intent: Intent
    ) -> tuple[str, list, PlaybackStateDTO]:
        # Phase 2 batch 3: pass the strict artist / track name so the
        # music service can refuse to play a cover when the user
        # explicitly named both fields.
        result = await self._music.play(
            session_id,
            query=intent.query,
            index=intent.index,
            artist=intent.artist,
            track_name=intent.track_name,
        )
        self._record_playback(user_id=user_id, session_id=session_id, result=result)
        return result.reply, result.tracks, result.playback

    async def _handle_confirm_play(
        self, user_id: str, session_id: str, pending: TrackDTO
    ) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.play_recommendation(session_id, pending)
        self._record_playback(user_id=user_id, session_id=session_id, result=result)
        return result.reply, [], result.playback

    async def _handle_change_track(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
    ) -> tuple[str, list, PlaybackStateDTO]:
        """Find and start a different recommendation without a confirmation turn."""
        current = (await self._music.snapshot_dto(session_id)).current_track
        recommendation_reply, tracks, playback = await self._handle_chat(
            user_id, session_id, text, history
        )
        recommendation_reply, tracks = await self._capture_recommendation(
            session_id,
            recommendation_reply,
            max_tracks=1,
            exclude_track=current,
        )
        if not tracks:
            fallback = await self._music.find_playable_alternative(
                session_id, exclude_track=current
            )
            if fallback is None:
                self._pending_recommendations.pop(session_id, None)
                return (
                    "暂时没找到可播放的新歌曲，请稍后再试。",
                    [],
                    playback,
                )
            tracks = [fallback]
        self._pending_recommendations.pop(session_id, None)
        return await self._handle_confirm_play(user_id, session_id, tracks[0])

    async def _handle_history(
        self, user_id: str, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        if self._history is None:
            return "播放历史功能尚未启用。", [], await self._music.snapshot_dto(session_id)
        rows = self._history.recent_for_user(user_id, limit=5)
        if not rows:
            reply = "你还没有播放历史。"
        else:
            lines = [
                f"{i}. {row['track_name']} - {', '.join(row['artists']) or '未知歌手'}"
                for i, row in enumerate(rows, 1)
            ]
            reply = "最近播放：\n" + "\n".join(lines)
        return reply, [], await self._music.snapshot_dto(session_id)

    def _record_playback(
        self, *, user_id: str | None, session_id: str, result
    ) -> None:
        if self._history is not None and user_id and result.played_track is not None:
            self._history.add(user_id, session_id, result.played_track)

    async def _handle_pause(self, session_id: str) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.pause(session_id)
        return result.reply, [], result.playback

    async def _handle_resume(self, session_id: str) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.resume(session_id)
        return result.reply, [], result.playback

    async def _handle_next(
        self, user_id: str, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.next(session_id)
        self._record_playback(user_id=user_id, session_id=session_id, result=result)
        return result.reply, [], result.playback

    async def _handle_previous(
        self, user_id: str, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.previous(session_id)
        self._record_playback(user_id=user_id, session_id=session_id, result=result)
        return result.reply, [], result.playback

    async def _handle_volume(
        self, session_id: str, intent: Intent
    ) -> tuple[str, list, PlaybackStateDTO]:
        if intent.volume is None:
            return "请使用 0～100 之间的阿拉伯数字设置音量。", [], await self._music.snapshot_dto(session_id)
        result = await self._music.set_volume(session_id, intent.volume)
        return result.reply, [], result.playback

    async def _handle_now_playing(
        self, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.now_playing(session_id)
        return result.reply, [], result.playback

    async def _handle_queue(
        self, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.show_queue(session_id)
        return result.reply, [], result.playback

    def _handle_remember_preference(
        self, user_id: str, intent: Intent
    ) -> tuple[str, list]:
        if not intent.preference_value:
            return "我没听清你想记住什么偏好。", []
        self._preferences.upsert(
            user_id=user_id,
            kind=intent.preference_kind or "general",
            value=intent.preference_value,
            sentiment=intent.preference_sentiment or "like",
        )
        sentiment = "喜欢" if intent.preference_sentiment == "like" else "不喜欢"
        return (
            f"记住了，你{sentiment}{intent.preference_value}。",
            [],
        )

    def _handle_forget_preference(
        self, user_id: str, intent: Intent
    ) -> tuple[str, list]:
        if not intent.preference_value:
            return "请告诉我你想忘记哪项偏好。", []
        try:
            deleted = self._preferences.delete_by_value(
                user_id=user_id,
                value=intent.preference_value,
            )
        except ValueError:
            # Repository refused an empty value (defensive — should not
            # reach here because the router already strips empties).
            return "请告诉我你想忘记哪项偏好。", []
        value = intent.preference_value
        if deleted > 0:
            return f"好的，已经忘记你关于{value}的偏好。", []
        return f"我没有记住你关于{value}的偏好。", []

    async def _handle_chat(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
    ) -> tuple[str, list, PlaybackStateDTO]:
        preferences = self._preferences.list_for_user(user_id, limit=self._max_preferences)
        playback = await self._music.snapshot_dto(session_id)
        try:
            reply = await self._llm.chat(
                user_text=text,
                history=history,
                preferences=preferences,
            )
        except LLMError as exc:
            logger.warning("LLM call failed: %s", exc)
            reply = "聊天服务暂时不可用，但你仍可以让我搜索或播放音乐。"
        # Code-level guard: CHAT never invokes MusicService, so any reply
        # claiming playback was performed is a hallucination. We do NOT
        # attempt fragile substring surgery on the original text — a
        # fixed safety message is the only safe replacement.
        safe_reply = _guard_non_action_chat_reply(reply)
        if safe_reply != reply:
            logger.warning(
                "LLM reply claimed a playback action on the CHAT path; "
                "replaced with safety message."
            )
        return safe_reply, [], playback
