from __future__ import annotations

import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass

from app.intent_router import IntentRouter
from app.llm.base import ChatLLM, LLMError, MusicToolCall
from app.music.service import MusicService
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.playback_history_repository import PlaybackHistoryRepository
from app.repositories.preference_repository import PreferenceRepository
from app.repositories.session_summary_repository import SessionSummaryRepository
from app.schemas import (
    ChatResponse,
    Intent,
    IntentType,
    MusicRequestKind,
    PlaybackStateDTO,
    TrackDTO,
)

logger = logging.getLogger(__name__)

_TURN_LLM_CALLS: ContextVar[int] = ContextVar("turn_llm_calls", default=0)

_SESSION_SUMMARY_MAX_CHARS = 1200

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
_PLAYLIST_TAGS = (
    "华语",
    "欧美",
    "日语",
    "韩语",
    "粤语",
    "流行",
    "摇滚",
    "民谣",
    "电子",
    "舞曲",
    "说唱",
    "轻音乐",
    "爵士",
    "乡村",
    "R&B/Soul",
    "古典",
    "民族",
    "古风",
)

_GENERIC_PLAY_UNQUALIFIED_RE = re.compile(
    r"^(?:给我|帮我)?(?:播放|放|来)(?:一|1)?首?(?:歌|歌曲|音乐)$"
)
_GENERIC_PLAY_CONDITION_RE = re.compile(
    r"^(?:给我|帮我)?(?:播放|放|来)(?:一|1)?首?"
    r"(?P<condition>轻快(?:一点|点|一些|些)?|欢快(?:一点|点|一些|些)?|"
    r"舒缓(?:一点|点|一些|些)?|安静(?:一点|点|一些|些)?|"
    r"治愈(?:一点|点|一些|些)?|伤感(?:一点|点|一些|些)?)"
    r"(?:的)?(?:歌|歌曲|音乐)$"
)


def _record_llm_invocation(mode: str) -> None:
    """Record a model request in the current async conversation turn."""
    count = _TURN_LLM_CALLS.get() + 1
    _TURN_LLM_CALLS.set(count)
    logger.info("LLM invoked: mode=%s call=%d", mode, count)


def _record_llm_completion(mode: str, started_at: float) -> None:
    """Log the wall time of one model request without exposing its payload."""
    logger.info(
        "LLM completed: mode=%s elapsed=%.3fs",
        mode,
        time.perf_counter() - started_at,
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


@dataclass(frozen=True)
class ActiveMusicScope:
    """Last successfully executed content request for one session."""

    kind: str
    artist: str | None = None
    category: str | None = None

    def as_model_context(self) -> dict[str, str]:
        context = {"kind": self.kind}
        if self.artist:
            context["artist"] = self.artist
        if self.category:
            context["category"] = self.category
        return context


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
        session_summary_repo: SessionSummaryRepository | None = None,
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
        self._session_summaries = session_summary_repo
        # A pending list is confirmation-only and lasts one turn. Keep the
        # most recently presented list separately so phrases such as
        # “播放刚才第二首” still have an explicit, local referent after the
        # confirmation slot has expired.
        self._pending_recommendations: dict[str, list[TrackDTO]] = {}
        self._recent_recommendations: dict[str, list[TrackDTO]] = {}
        # Updated only after the local player successfully starts a track.
        # Keep a short per-session sequence rather than one ``last`` value:
        # after A → B, “播放刚才那首” means A, not a duplicate playback of
        # the currently playing B.
        self._played_tracks_by_session: dict[str, list[TrackDTO]] = {}
        # Keep the semantic source of a real successful play separately from
        # track metadata. A collaboration track must not make every listed
        # performer an implicit scope for a later "换首别的".
        self._active_music_scope_by_session: dict[str, ActiveMusicScope] = {}

    async def handle(
        self,
        user_id: str,
        session_id: str,
        text: str,
    ) -> ChatResponse:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("text must not be empty")
        _TURN_LLM_CALLS.set(0)

        # 1) Read prior history BEFORE we save the current user message.
        history = self._conversations.recent_messages(
            session_id, limit=self._max_context_messages, user_id=user_id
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
        is_random_play = self._is_random_play_request(clean_text)
        generic_play_condition = self._generic_play_condition(clean_text)
        is_change_track = self._is_change_track_request(clean_text)
        is_reference_play = self._is_reference_play_request(clean_text)
        is_exclude_current_artist = self._is_exclude_current_artist_request(clean_text)
        selection_index = self._recommendation_selection_index(clean_text)
        has_pending_selection = (
            selection_index is not None
            and session_id in self._pending_recommendations
        )
        # A numbered command keeps referring to the most recently shown
        # recommendation list after its first item was selected. This takes
        # precedence over the provider's transient search-result indices,
        # otherwise “播放第一首” could replay the current song or select an
        # unrelated previous search result.
        has_recent_selection = selection_index is not None and (
            session_id in self._recent_recommendations
            # Keep an explicit “刚才第 N 首” as a local reference even if
            # this session has no list, so it receives the precise missing-
            # context reply instead of being mistaken for a title search.
            or "刚才" in re.sub(r"\s+", "", clean_text)
        )
        is_last_played_reference = self._is_last_played_reference(clean_text)
        if (
            not is_confirmation
            and not has_pending_selection
            and not has_recent_selection
        ):
            # A pending recommendation is one-turn context. Explicitly
            # changing topic must not leave an old song armed for a later
            # unrelated "好".
            self._pending_recommendations.pop(session_id, None)

        # 3) Persist the current user message.
        self._conversations.add_message(session_id, user_id, "user", clean_text)

        # 4) Dispatch.
        if is_random_play or generic_play_condition == "":
            intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
            reply, tracks, playback = await self._handle_random_play(
                user_id, session_id, clean_text
            )
        elif is_exclude_current_artist:
            intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
            reply, tracks, playback = await self._handle_exclude_current_artist(
                user_id, session_id, clean_text, history
            )
        elif is_change_track:
            if self._is_scope_inheriting_change_request(clean_text):
                intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
                reply, tracks, playback = await self._handle_unqualified_change_track(
                    user_id, session_id
                )
            else:
                reply, tracks, playback, tool_intent = await self._handle_music_tool_request(
                    user_id, session_id, clean_text, history
                )
                if tool_intent is not None:
                    intent = Intent(type=tool_intent, raw_text=clean_text)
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
        elif has_recent_selection:
            assert selection_index is not None
            reply, tracks, playback, intent = await self._handle_recent_selection(
                user_id, session_id, clean_text, selection_index
            )
        elif is_last_played_reference:
            reply, tracks, playback, intent = await self._handle_last_played_reference(
                user_id, session_id, clean_text
            )
        elif intent.type == IntentType.SEARCH_MUSIC:
            reply, tracks, playback = await self._handle_search(session_id, intent)
        elif intent.type == IntentType.PLAY and self._requires_model_music_resolution(
            intent, clean_text, is_reference_play
        ):
            reply, tracks, playback, tool_intent = await self._handle_music_tool_request(
                user_id, session_id, clean_text, history
            )
            if tool_intent is not None:
                intent = Intent(type=tool_intent, raw_text=clean_text)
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
        elif intent.type == IntentType.SHOW_PLAYBACK_STATS:
            reply, tracks, playback = await self._handle_playback_stats(user_id, session_id)
        elif intent.type == IntentType.SHOW_PREFERENCES:
            reply, tracks, playback = await self._handle_show_preferences(user_id, session_id)
        elif intent.type == IntentType.REMEMBER_PREFERENCE:
            reply, tracks = self._handle_remember_preference(user_id, intent)
            playback = await self._music.snapshot_dto(session_id)
        elif intent.type == IntentType.FORGET_PREFERENCE:
            reply, tracks = self._handle_forget_preference(user_id, intent)
            playback = await self._music.snapshot_dto(session_id)
        elif intent.type == IntentType.CHAT:
            # Keep a durable self-description even when the user asks for a
            # recommendation in the same utterance. The router only attaches
            # these fields for "我平时/一直/通常喜欢…" forms; require the
            # music-recommendation gate as a second guard before persisting.
            if (
                intent.preference_value
                and intent.preference_sentiment
                and self._requests_music_recommendation(clean_text)
            ):
                self._preferences.upsert(
                    user_id=user_id,
                    kind=intent.preference_kind or "general",
                    value=intent.preference_value,
                    sentiment=intent.preference_sentiment,
                )
            if self._needs_model_music_tools(clean_text):
                reply, tracks, playback, tool_intent = await self._handle_music_tool_request(
                    user_id, session_id, clean_text, history
                )
                if tool_intent is not None:
                    intent = Intent(type=tool_intent, raw_text=clean_text)
            # A model can mention a song while answering an explanation or a
            # general-knowledge question.  Only an *explicit music
            # recommendation request* may turn that text into local,
            # selectable recommendation state.  Otherwise a preceding music
            # turn could make “介绍这位歌手” or “介绍个城市” unexpectedly
            # become a recommendation and arm a later “需要” for playback.
            elif self._requests_music_recommendation(clean_text):
                # A fresh generic recommendation should not keep presenting
                # the same song in one session merely because the model
                # repeats it. Keep explicit song requests outside this path
                # untouched.
                playback = await self._music.snapshot_dto(session_id)
                current = playback.current_track
                recent_tracks = list(self._recent_recommendations.get(session_id, []))
                recent_tracks.extend(
                    self._recent_playback_exclusions(user_id, session_id)
                )
                requested_count = self._requested_recommendation_count(clean_text)
                target_count = requested_count or 1
                category = self._recommendation_playlist_tag(
                    clean_text,
                    self._preferences.list_for_user(
                        user_id, limit=self._max_preferences
                    ),
                )
                tracks = await self._music.curated_recommendation_tracks(
                    category,
                    limit=target_count,
                    exclude_track=current,
                    exclude_tracks=recent_tracks,
                )
                playback = await self._music.snapshot_dto(session_id)
                if tracks:
                    if requested_count is None:
                        intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
                        reply, tracks, playback = await self._play_recommendation_immediately(
                            user_id, session_id, tracks[0]
                        )
                    else:
                        reply = self._store_recommendation(session_id, tracks)
                else:
                    reply, _, _ = await self._handle_chat(
                        user_id, session_id, clean_text, history
                    )
                    reply, tracks = await self._capture_recommendation(
                        session_id,
                        reply,
                        max_tracks=target_count,
                        min_tracks=requested_count,
                        exclude_track=current,
                        exclude_tracks=recent_tracks,
                        fallback_session_id=session_id,
                    )
                    if tracks and requested_count is None:
                        intent = Intent(type=IntentType.PLAY, raw_text=clean_text)
                        reply, tracks, playback = await self._play_recommendation_immediately(
                            user_id, session_id, tracks[0]
                        )
            else:
                reply, tracks, playback = await self._handle_chat(
                    user_id, session_id, clean_text, history
                )
        else:
            reply = (
                "我还不太理解这句话。你可以让我「搜索周杰伦」、"
                "「播放晴天」、「暂停」、「下一首」、「音量50」、"
                "或「我喜欢周杰伦」。"
            )
            tracks = []
            playback = await self._music.snapshot_dto(session_id)

        # 5) Save the assistant reply, then compact old turns for future
        # LLM calls. The summary is local text only; it does not modify
        # explicit preferences or claim that a music action occurred.
        self._conversations.add_message(session_id, user_id, "assistant", reply)
        self._refresh_session_summary(user_id, session_id)

        llm_calls = _TURN_LLM_CALLS.get()
        logger.info(
            "Turn completed: intent=%s llm_invoked=%s llm_calls=%d",
            intent.type,
            llm_calls > 0,
            llm_calls,
        )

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
    def _requests_music_recommendation(text: str) -> bool:
        """Whether this turn explicitly requests music recommendations.

        ``CHAT`` is intentionally broad: the assistant must still answer
        questions such as “介绍这位歌手” and “介绍个城市”.  Recommendation
        extraction is a stateful music-only operation, so it needs a much
        narrower gate than the generic chat route.  Requiring a music cue
        prevents unrelated requests from being converted into pending songs
        merely because an LLM reply happens to contain a title in 《》.
        """
        normalized = re.sub(r"\s+", "", text)
        if not re.search(r"推荐|安利|有什么好听", normalized):
            return False

        return bool(
            re.search(
                r"(?:歌(?:曲|单|手)?|音乐|首|曲|听|专辑|摇滚|民谣|爵士|嘻哈|"
                r"说唱|流行|R&B|rb)",
                normalized,
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _requested_recommendation_count(text: str) -> int | None:
        """Return the minimum list size explicitly requested by the user.

        ``推荐几首歌`` is a list request, not a request for the model's first
        favourite. We use three for the open-ended wording and honour a
        small explicit number when present. A concrete ``一首`` is handled
        separately and deliberately returns ``None`` here.
        """
        normalized = re.sub(r"\s+", "", text)
        if not re.search(r"推荐", normalized) or re.search(
            r"推荐.*?(?:一|1)首", normalized
        ):
            return None
        match = re.search(r"推荐.*?([2-5])首", normalized)
        if match is not None:
            return int(match.group(1))
        match = re.search(r"推荐.*?([二三四五])首", normalized)
        if match is not None:
            return "二三四五".index(match.group(1)) + 2
        if re.search(r"推荐.*?(?:几|多)首", normalized):
            return 3
        return None

    @staticmethod
    def _normalized_change_text(text: str) -> str:
        """Normalise command-tail punctuation and ASR-inserted emoji only."""
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        return re.sub(r"[^\w]+$", "", normalized)

    @classmethod
    def _is_change_track_request(cls, text: str) -> bool:
        """Recognise a contextual request to replace the current song.

        The request can carry a natural-language condition (for example,
        “换一首更轻快的”) or refer back to the current song (“来一首类似刚才
        那首的”). It is still dispatched locally: the LLM may suggest a
        candidate, but ``MusicService`` resolves and starts the actual track.
        """
        normalized = cls._normalized_change_text(text)
        if normalized.startswith(("换一首", "换首歌", "换首", "换个歌", "换歌")):
            return True
        return bool(
            re.fullmatch(
                r"(?:来一首类似刚才那首(?:的(?:歌)?)?|再来一首(?:别的|另一首)?|再换一首(?:别的|另一首)?|另一首)",
                normalized,
            )
        )

    @classmethod
    def _is_scope_inheriting_change_request(cls, text: str) -> bool:
        """Whether a change request adds no new song or scene constraint."""
        normalized = cls._normalized_change_text(text)
        if not cls._is_change_track_request(normalized):
            return False
        return bool(
            re.fullmatch(
                r"(?:换一首歌?|换首歌?|换个歌|换歌|再来一首|再换一首|另一首)(?:别的|另一首)?",
                normalized,
            )
        )

    @staticmethod
    def _needs_model_music_tools(text: str) -> bool:
        """Route open-ended music control language to constrained tools.

        The local router remains authoritative for unambiguous short commands.
        This deliberately catches semantic modifiers rather than maintaining a
        giant keyword list for phrases such as "类似刚才但更轻快".
        """
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        has_control = bool(
            re.search(
                r"推荐|安利|有什么好听|来点|放点|播点|播放|放|来|调|声音|音量|听",
                normalized,
            )
        )
        has_semantics = bool(
            re.search(
                r"类似|慢(?:节奏)?|快节奏|轻快|欢快|舒缓|安静|治愈|伤感|"
                r"刚好|听见|氛围|感觉|节奏|心情|适合",
                normalized,
            )
        )
        return has_control and has_semantics

    @classmethod
    def _requires_model_music_resolution(
        cls, intent: Intent, text: str, is_reference_play: bool
    ) -> bool:
        """Keep deterministic controls local; resolve music content via tools."""
        return bool(intent.query) or is_reference_play or cls._needs_model_music_tools(text)

    @staticmethod
    def _is_reference_play_request(text: str) -> bool:
        """Whether a play command contains an unresolved person reference."""
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        return bool(
            re.match(
                r"^(?:播放|给我放|帮我放|放(?:一|1)?首?)(?:他|她|它)(?:的)?[^的\s]+$",
                normalized,
            )
        )

    @staticmethod
    def _is_catalog_semantic_request(text: str) -> bool:
        """Does this request need catalog-grounded semantic recommendation?"""
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        return bool(
            re.search(
                r"类似|慢(?:节奏)?|快节奏|轻快|欢快|舒缓|安静|治愈|伤感|"
                r"适合|氛围|感觉|节奏|心情",
                normalized,
            )
            and re.search(r"推荐|安利|有什么好听|播放|放|来|听", normalized)
        )

    @staticmethod
    def _is_random_play_request(text: str) -> bool:
        """Recognise an explicit request to start an arbitrary song locally.

        This stays narrow so ordinary chat such as ``随便聊聊`` cannot start
        playback. Random play is not a title search: it must use the curated,
        URL-verified recommendation source.
        """
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        return bool(
            re.fullmatch(
                r"(?:给我|帮我)?(?:随便|随机|任意)(?:播放|放|来)?(?:一|1)?首?(?:歌|歌曲|音乐)?",
                normalized,
            )
        )

    @staticmethod
    def _generic_play_condition(text: str) -> str | None:
        """Return a generic-play condition, or ``""`` for an unqualified ask.

        Bare requests such as ``放首歌`` mean a locally curated song, not a
        title search for ``歌``. A small explicit adjective set keeps phrases
        such as ``周杰伦的歌`` on the normal specific-search path.
        """
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        if _GENERIC_PLAY_UNQUALIFIED_RE.fullmatch(normalized):
            return ""
        match = _GENERIC_PLAY_CONDITION_RE.fullmatch(normalized)
        return match.group("condition") if match is not None else None

    @staticmethod
    def _is_exclude_current_artist_request(text: str) -> bool:
        """Recognise an explicit request to stop hearing the current artist."""
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        return normalized in {
            "不要这个歌手",
            "别放这个歌手",
            "不想听这个歌手",
            "换个歌手",
            # The catalog records performers in ``artists``. In a music
            # conversation “这个作者” is commonly used to mean the current
            # performer, so handle it with the same local exclusion rule.
            "不要这个作者的",
            "别放这个作者的",
            "不想听这个作者的",
            "换个作者",
        }

    @staticmethod
    def _recommendation_selection_index(text: str) -> int | None:
        """Return a 0-based index for a local recommendation-list choice.

        Accept both ordinary follow-ups (``播放第二首``) and natural
        references to the displayed list (``播放刚才第三首`` / ``播放刚才第
        3 首``). A list selection is resolved locally only when this session
        actually has a pending or recent recommendation list; otherwise the
        normal intent router remains responsible for search-result ordinals.
        """
        normalized = text.strip().strip("，。！？!? ")
        match = re.fullmatch(
            r"(?:(?:播放|放|来)\s*)?(?:刚才(?:的)?\s*(?:第\s*)?"
            r"|第\s*)(\d+|[一二三四五六七八九十])\s*首(?:吧)?",
            normalized,
        )
        if match is None:
            return None
        raw = match.group(1)
        value = int(raw) if raw.isdigit() else "一二三四五六七八九十".index(raw) + 1
        return value - 1 if value > 0 else None

    @staticmethod
    def _is_last_played_reference(text: str) -> bool:
        """Recognise a replay request that has one local track referent."""
        normalized = re.sub(r"\s+", "", text).strip("，。！？!? ")
        return normalized in {
            "播放刚才那首",
            "播放刚才的那首",
            "放刚才那首",
            "放刚才的那首",
            "再放刚才那首",
            "再放刚才的那首",
        }

    # ----------------------------------------------------------------- handlers

    async def _handle_search(
        self, session_id: str, intent: Intent
    ) -> tuple[str, list, PlaybackStateDTO]:
        # A deliberate music search opens a new numbered-result context.
        # Subsequent “播放第一首” must address those search results, rather
        # than an older recommendation list from the same session.
        self._recent_recommendations.pop(session_id, None)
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
        min_tracks: int | None = None,
        exclude_track: TrackDTO | None = None,
        exclude_tracks: list[TrackDTO] | None = None,
        exclude_artists: set[str] | None = None,
        fallback_session_id: str | None = None,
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
        excluded_tracks = ([exclude_track] if exclude_track is not None else []) + (
            exclude_tracks or []
        )
        if excluded_tracks:
            tracks = [
                track
                for track in tracks
                if not any(
                    self._same_recommendation_track(track, excluded)
                    for excluded in excluded_tracks
                )
            ]
        if exclude_artists:
            normalized_excluded = {
                artist.strip().casefold()
                for artist in exclude_artists
                if artist.strip()
            }
            tracks = [
                track
                for track in tracks
                if not any(
                    artist.strip().casefold() in normalized_excluded
                    for artist in track.artists
                    if artist.strip()
                )
            ]
        if max_tracks is not None:
            tracks = tracks[:max_tracks]
        if min_tracks is not None and len(tracks) < min_tracks:
            # Models occasionally answer “推荐几首歌” with only one title.
            # Supplement it locally from the returned track's artist search
            # results, but only with distinct tracks whose URLs are already
            # verified. This preserves the requested list interaction and
            # never exposes a merely plausible, unplayable item.
            fallback_candidates = list(candidates)
            for track in tracks:
                fallback_candidates.extend(
                    (track.name, artist) for artist in track.artists if artist.strip()
                )
            additional = await self._music.find_playable_recommendation_alternatives(
                fallback_candidates,
                limit=min_tracks - len(tracks),
                exclude_track=exclude_track,
                exclude_tracks=(exclude_tracks or []) + tracks,
                exclude_artists=exclude_artists,
            )
            tracks.extend(additional)
        if not tracks:
            fallback = await self._music.find_playable_recommendation_alternative(
                candidates,
                exclude_track=exclude_track,
                exclude_tracks=exclude_tracks,
                exclude_artists=exclude_artists,
            )
            if fallback is None and fallback_session_id is not None:
                fallback = await self._music.find_playable_alternative(
                    fallback_session_id,
                    exclude_track=exclude_track,
                    exclude_tracks=exclude_tracks,
                    exclude_artists=exclude_artists,
                )
            if fallback is None:
                self._pending_recommendations.pop(session_id, None)
                return "暂时没有找到可播放的推荐歌曲，请稍后再试。", []
            tracks = [fallback]

        return self._store_recommendation(session_id, tracks), tracks

    def _store_recommendation(self, session_id: str, tracks: list[TrackDTO]) -> str:
        """Save verified recommendation state and build its local prompt."""
        self._pending_recommendations[session_id] = list(tracks)
        self._recent_recommendations[session_id] = list(tracks)
        if len(tracks) == 1:
            track = tracks[0]
            artists = ", ".join(track.artists) or "未知歌手"
            return f"我推荐《{track.name}》- {artists}，需要直接播放吗？"
        lines = [
            f"{index}. 《{track.name}》- {', '.join(track.artists) or '未知歌手'}"
            for index, track in enumerate(tracks, 1)
        ]
        return (
            "我为你推荐以下歌曲：\n"
            + "\n".join(lines)
            + "\n你想播放哪一首？例如说“播放第一首”。"
        )

    @staticmethod
    def _recommendation_playlist_tag(
        text: str, preferences: list[dict[str, str]]
    ) -> str | None:
        """Map explicit or saved listening style to a Netease playlist tag."""
        normalized = re.sub(r"\s+", "", text).casefold()
        if "中文" in normalized or "国语" in normalized:
            return "华语"
        for tag in _PLAYLIST_TAGS:
            if tag.casefold() in normalized:
                return tag
        # An unqualified request intentionally uses the hot-song chart. Only
        # consider durable likes when the user did not supply a fresh style.
        for preference in preferences:
            if preference.get("sentiment") != "like":
                continue
            value = str(preference.get("value") or "").casefold()
            if "中文" in value or "国语" in value:
                return "华语"
            for tag in _PLAYLIST_TAGS:
                if tag.casefold() in value:
                    return tag
        return None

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

    async def _handle_recent_selection(
        self,
        user_id: str,
        session_id: str,
        text: str,
        selection_index: int,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, Intent]:
        """Play a numbered item from the last recommendation list."""
        recent = self._recent_recommendations.get(session_id)
        if not recent:
            return (
                "我这里没有可供选择的刚才推荐，请先让我推荐几首歌。",
                [],
                await self._music.snapshot_dto(session_id),
                Intent(type=IntentType.CHAT, raw_text=text),
            )
        if selection_index >= len(recent):
            return (
                f"刚才推荐了 {len(recent)} 首歌，请选择 1～{len(recent)} 首。",
                list(recent),
                await self._music.snapshot_dto(session_id),
                Intent(type=IntentType.CHAT, raw_text=text),
            )
        self._pending_recommendations.pop(session_id, None)
        intent = Intent(type=IntentType.PLAY, index=selection_index, raw_text=text)
        reply, tracks, playback = await self._handle_confirm_play(
            user_id, session_id, recent[selection_index]
        )
        return reply, tracks, playback, intent

    async def _handle_last_played_reference(
        self,
        user_id: str,
        session_id: str,
        text: str,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, Intent]:
        """Play the previous *different* locally started track in this session."""
        played_tracks = self._played_tracks_by_session.get(session_id, [])
        current = (await self._music.snapshot_dto(session_id)).current_track
        track = next(
            (
                candidate
                for candidate in reversed(played_tracks)
                if current is None
                or not self._same_recommendation_track(candidate, current)
            ),
            None,
        )
        if track is None:
            return (
                "这次会话里还没有上一首不同的歌曲。",
                [],
                await self._music.snapshot_dto(session_id),
                Intent(type=IntentType.CHAT, raw_text=text),
            )
        intent = Intent(type=IntentType.PLAY, raw_text=text)
        reply, tracks, playback = await self._handle_confirm_play(user_id, session_id, track)
        return reply, tracks, playback, intent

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

    async def _handle_random_play(
        self, user_id: str, session_id: str, text: str
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO]:
        """Pick and immediately play one verified chart/playlist candidate."""
        playback = await self._music.snapshot_dto(session_id)
        recent_tracks = list(self._recent_recommendations.get(session_id, []))
        recent_tracks.extend(self._recent_playback_exclusions(user_id, session_id))
        preferences = self._preferences.list_for_user(
            user_id, limit=self._max_preferences
        )
        tracks = await self._music.curated_recommendation_tracks(
            self._recommendation_playlist_tag(text, preferences),
            limit=1,
            exclude_track=playback.current_track,
            exclude_tracks=recent_tracks,
        )
        if not tracks:
            self._pending_recommendations.pop(session_id, None)
            return (
                "暂时没有找到可播放的歌曲，请稍后再试。",
                [],
                await self._music.snapshot_dto(session_id),
            )
        return await self._play_recommendation_immediately(user_id, session_id, tracks[0])

    async def _handle_confirm_play(
        self, user_id: str, session_id: str, pending: TrackDTO
    ) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.play_recommendation(session_id, pending)
        self._record_playback(
            user_id=user_id,
            session_id=session_id,
            result=result,
            scope=ActiveMusicScope(kind="generic"),
        )
        return result.reply, [], result.playback

    async def _play_recommendation_immediately(
        self,
        user_id: str,
        session_id: str,
        track: TrackDTO,
        *,
        scope: ActiveMusicScope | None = None,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO]:
        """Start a single verified recommendation without a confirmation turn.

        A one-song recommendation is an explicit request to hear something,
        so it should complete the same local playback action as ``换一首``.
        Keep the track as a recent local referent, but never leave it armed in
        the confirmation slot. The compact reply also shortens TTS latency.
        """
        self._pending_recommendations.pop(session_id, None)
        self._recent_recommendations[session_id] = [track]
        result = await self._music.play_recommendation(session_id, track)
        self._record_playback(
            user_id=user_id,
            session_id=session_id,
            result=result,
            scope=scope or ActiveMusicScope(kind="generic"),
        )

        current = result.playback.current_track
        if result.playback.status == "playing" and current is not None:
            return f"正在播放：{current.name}", [], result.playback
        return result.reply, result.tracks, result.playback

    async def _handle_exclude_current_artist(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO]:
        """Recommend a verified song by another artist, awaiting confirmation."""
        current = (await self._music.snapshot_dto(session_id)).current_track
        excluded_artists = {
            artist.strip() for artist in (current.artists if current else []) if artist.strip()
        }
        if current is None or not excluded_artists:
            return (
                "当前没有可供排除的歌手，请先播放一首歌。",
                [],
                await self._music.snapshot_dto(session_id),
            )

        recommendation_reply, tracks, playback = await self._handle_chat(
            user_id, session_id, text, history
        )
        recommendation_reply, tracks = await self._capture_recommendation(
            session_id,
            recommendation_reply,
            max_tracks=1,
            exclude_track=current,
            exclude_artists=excluded_artists,
        )
        if tracks:
            return recommendation_reply, tracks, playback

        fallback = await self._music.find_playable_alternative(
            session_id,
            exclude_track=current,
            exclude_artists=excluded_artists,
        )
        if fallback is None:
            self._pending_recommendations.pop(session_id, None)
            return (
                "暂时没找到其他歌手演唱的可播放歌曲，请稍后再试。",
                [],
                playback,
            )
        self._pending_recommendations[session_id] = [fallback]
        self._recent_recommendations[session_id] = [fallback]
        artists = ", ".join(fallback.artists) or "未知歌手"
        return f"我推荐《{fallback.name}》- {artists}，需要直接播放吗？", [fallback], playback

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

    async def _handle_playback_stats(
        self, user_id: str, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        """Report listening behaviour from locally recorded successful plays."""
        if self._history is None:
            return "播放统计功能尚未启用。", [], await self._music.snapshot_dto(session_id)
        stats = self._history.listening_stats_for_user(user_id)
        total_plays = stats["total_plays"]
        if total_plays == 0:
            reply = "你还没有可统计的播放记录。"
        else:
            artists = stats["artists"]
            tracks = stats["tracks"]
            artist_summary = "；".join(
                f"{artist['name']}（{artist['play_count']} 次）" for artist in artists
            ) or "暂无歌手数据"
            track_summary = "；".join(
                f"《{track['name']}》- {', '.join(track['artists']) or '未知歌手'}"
                f"（{track['play_count']} 次）"
                for track in tracks
            ) or "暂无歌曲数据"
            reply = (
                f"根据 {total_plays} 次实际播放记录：\n"
                f"最常听的歌手：{artist_summary}\n"
                f"最常播放的歌曲：{track_summary}"
            )
        return reply, [], await self._music.snapshot_dto(session_id)

    def _record_playback(
        self,
        *,
        user_id: str | None,
        session_id: str,
        result,
        scope: ActiveMusicScope | None = None,
    ) -> None:
        if result.played_track is None:
            return
        played_tracks = self._played_tracks_by_session.setdefault(session_id, [])
        played_tracks.append(result.played_track)
        # This is only local reference context. Bound it so a long-lived CLI
        # process cannot grow without limit while preserving enough turns for
        # natural “刚才那首” references.
        del played_tracks[:-20]
        if scope is not None:
            self._active_music_scope_by_session[session_id] = scope
        if self._history is not None and user_id:
            self._history.add(user_id, session_id, result.played_track)

    def _recent_playback_exclusions(
        self, user_id: str, session_id: str
    ) -> list[TrackDTO]:
        """Combine current-process context with persisted Session playback."""
        tracks = list(self._played_tracks_by_session.get(session_id, []))
        if self._history is not None:
            tracks.extend(
                self._history.recent_tracks_for_user(
                    user_id,
                    session_id=session_id,
                    limit=20,
                )
            )
        return tracks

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
        volume = intent.volume
        if volume is None and intent.volume_delta is not None:
            playback = await self._music.snapshot_dto(session_id)
            volume = max(0, min(100, playback.volume + intent.volume_delta))
        if volume is None:
            return "请使用 0～100 之间的阿拉伯数字设置音量。", [], await self._music.snapshot_dto(session_id)
        result = await self._music.set_volume(session_id, volume)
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

    async def _handle_show_preferences(
        self, user_id: str, session_id: str
    ) -> tuple[str, list, PlaybackStateDTO]:
        """Return only the user's explicitly saved long-term preferences."""
        preferences = self._preferences.list_for_user(user_id, limit=self._max_preferences)
        if not preferences:
            reply = (
                "我还没有记住你的音乐偏好。"
                "你可以说“我喜欢周杰伦”或“我不喜欢摇滚”。"
            )
        else:
            likes = [item["value"] for item in preferences if item["sentiment"] == "like"]
            dislikes = [
                item["value"] for item in preferences if item["sentiment"] == "dislike"
            ]
            lines = ["我记住的音乐偏好："]
            if likes:
                lines.append(f"喜欢：{'、'.join(likes)}")
            if dislikes:
                lines.append(f"不喜欢：{'、'.join(dislikes)}")
            reply = "\n".join(lines)
        return reply, [], await self._music.snapshot_dto(session_id)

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
            deleted = self._preferences.delete_exact_or_legacy_compound_value(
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

    def _refresh_session_summary(self, user_id: str, session_id: str) -> None:
        """Fold older persisted turns into a bounded, auditable local recap."""
        if self._session_summaries is None:
            return
        boundary_id = self._conversations.summary_boundary_id(
            user_id, session_id, self._max_context_messages
        )
        if boundary_id is None:
            return
        existing = self._session_summaries.get(user_id, session_id)
        summarized_through = int(existing["up_to_message_id"]) if existing else 0
        if boundary_id <= summarized_through:
            return
        messages = self._conversations.messages_between(
            user_id, session_id, after_id=summarized_through, through_id=boundary_id
        )
        if not messages:
            return
        prior = str(existing["summary"]).strip() if existing else ""
        entries = []
        for message in messages:
            role = "用户" if message["role"] == "user" else "助手"
            content = re.sub(r"\s+", " ", str(message["content"])).strip()
            entries.append(f"{role}：{content[:160]}")
        summary = "\n".join(part for part in (prior, *entries) if part)
        if len(summary) > _SESSION_SUMMARY_MAX_CHARS:
            summary = "（更早对话已压缩省略）\n" + summary[-_SESSION_SUMMARY_MAX_CHARS:]
        self._session_summaries.upsert(user_id, session_id, summary, boundary_id)

    def _history_with_session_summary(
        self, user_id: str, session_id: str, history: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Prepend a local recap without replacing the most recent raw turns."""
        if self._session_summaries is None:
            return history
        stored = self._session_summaries.get(user_id, session_id)
        if stored is None:
            return history
        summary = str(stored["summary"]).strip()
        if not summary:
            return history
        return [{"role": "user", "content": f"[本地会话摘要]\n{summary}"}, *history]

    def _tool_playback_context(
        self, session_id: str, playback: PlaybackStateDTO
    ) -> dict[str, object]:
        """Return the minimum read-only player context needed by the model."""
        current = playback.current_track
        active_scope = self._active_music_scope_by_session.get(session_id)
        return {
            "status": playback.status,
            "volume": playback.volume,
            "current_track": (
                {"name": current.name, "artists": list(current.artists)}
                if current is not None
                else None
            ),
            "active_request_scope": (
                active_scope.as_model_context() if active_scope is not None else None
            ),
        }

    async def _handle_music_tool_request(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        """Interpret an open-ended music request without giving the model I/O."""
        playback = await self._music.snapshot_dto(session_id)
        preferences = self._preferences.list_for_user(user_id, limit=self._max_preferences)
        llm_history = self._history_with_session_summary(user_id, session_id, history)
        try:
            _record_llm_invocation("music_tool")
            llm_started = time.perf_counter()
            response = await self._llm.music_tool_call(
                user_text=text,
                history=llm_history,
                preferences=preferences,
                playback=self._tool_playback_context(session_id, playback),
            )
            _record_llm_completion("music_tool", llm_started)
        except LLMError as exc:
            logger.warning("LLM music tool call failed: %s", exc)
            return (
                "音乐理解服务暂时不可用，请换一种说法或使用“暂停”“下一首”等命令。",
                [],
                playback,
                None,
            )

        if response.tool_call is None:
            reply = response.text or "我没有理解成音乐控制请求。"
            return _guard_non_action_chat_reply(reply), [], playback, None
        return await self._execute_music_tool_call(
            user_id,
            session_id,
            text,
            llm_history,
            preferences,
            response.tool_call,
        )

    async def _handle_unqualified_change_track(
        self, user_id: str, session_id: str
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO]:
        """Replace a song locally when the user supplied no new constraint."""
        scope = self._active_music_scope_by_session.get(session_id)
        if scope is not None and scope.kind in {"artist", "artist_title"}:
            artist = (scope.artist or "").strip()
            if artist:
                result = await self._music.play(
                    session_id,
                    query=artist,
                    request_kind=MusicRequestKind.ARTIST_PLAY,
                    exclude_current=True,
                    excluded_track_ids={
                        track.id
                        for track in self._played_tracks_by_session.get(session_id, [])
                        if track.id
                    },
                )
                self._record_playback(
                    user_id=user_id,
                    session_id=session_id,
                    result=result,
                    scope=ActiveMusicScope(kind="artist", artist=artist),
                )
                return result.reply, result.tracks, result.playback

        is_scene_scope = scope is not None and scope.kind == "scene"
        category = scope.category if is_scene_scope else "流行"
        playback = await self._music.snapshot_dto(session_id)
        tracks = await self._music.curated_recommendation_tracks(
            category,
            limit=1,
            exclude_track=playback.current_track,
            exclude_tracks=self._recent_playback_exclusions(user_id, session_id),
        )
        if tracks:
            return await self._play_recommendation_immediately(
                user_id,
                session_id,
                tracks[0],
                scope=(
                    ActiveMusicScope(kind="scene", category=category)
                    if is_scene_scope
                    else ActiveMusicScope(kind="generic")
                ),
            )
        if not is_scene_scope:
            fallback = await self._music.find_playable_alternative(
                session_id,
                exclude_track=playback.current_track,
                exclude_tracks=self._recent_playback_exclusions(user_id, session_id),
            )
            if fallback is not None:
                return await self._play_recommendation_immediately(
                    user_id,
                    session_id,
                    fallback,
                    scope=ActiveMusicScope(kind="generic"),
                )
        return (
            "暂时没有找到不同的可播放歌曲，请稍后再试。",
            [],
            await self._music.snapshot_dto(session_id),
        )

    async def _execute_music_tool_call(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        call: MusicToolCall,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        """Validate the small tool allowlist and delegate real work locally."""
        name = call.name.strip()
        arguments = call.arguments
        is_semantic = self._is_catalog_semantic_request(text)
        is_reference = self._is_reference_play_request(text)
        active_scope = self._active_music_scope_by_session.get(session_id)
        inherits_scope = self._is_scope_inheriting_change_request(text)
        if (
            inherits_scope
            and active_scope is not None
            and active_scope.kind in {"artist", "artist_title"}
        ):
            requested_artist = arguments.get("artist")
            if (
                name != "play_artist"
                or not isinstance(requested_artist, str)
                or requested_artist.strip().casefold()
                != (active_scope.artist or "").strip().casefold()
                or arguments.get("exclude_current") is not True
            ):
                logger.warning("Rejected music tool call outside active artist scope")
                return await self._invalid_music_tool(session_id)
            logger.info(
                "Music scope inherited: kind=%s artist=%s exclude_current=true",
                active_scope.kind,
                active_scope.artist,
            )
        if name == "search_catalog" and is_reference:
            return await self._execute_catalog_retrieval_tool_call(
                user_id, session_id, text, history, preferences, call, source="search"
            )
        if name == "browse_catalog" and (
            is_semantic or self._is_change_track_request(text)
        ):
            return await self._execute_catalog_retrieval_tool_call(
                user_id, session_id, text, history, preferences, call, source="browse"
            )

        if name == "play_artist":
            artist = arguments.get("artist")
            exclude_current = arguments.get("exclude_current", False)
            if (
                not isinstance(artist, str)
                or not artist.strip()
                or not isinstance(exclude_current, bool)
            ):
                return await self._invalid_music_tool(session_id)
            result = await self._music.play(
                session_id,
                query=artist.strip(),
                request_kind=MusicRequestKind.ARTIST_PLAY,
                exclude_current=exclude_current,
                excluded_track_ids=(
                    {
                        track.id
                        for track in self._played_tracks_by_session.get(session_id, [])
                        if track.id
                    }
                    if exclude_current
                    else None
                ),
            )
            self._record_playback(
                user_id=user_id,
                session_id=session_id,
                result=result,
                scope=ActiveMusicScope(kind="artist", artist=artist.strip()),
            )
            return result.reply, result.tracks, result.playback, IntentType.PLAY

        if name in {"play_song", "recommend_and_play"} and (
            self._is_reference_play_request(text)
            or self._is_catalog_semantic_request(text)
        ):
            # Complex recommendations and person references must be grounded
            # in the current local catalog result set. Do not let the model
            # skip that boundary by inventing a title or a query.
            return await self._invalid_music_tool(session_id)

        if name == "control_playback":
            action = arguments.get("action")
            actions = {
                "pause": (self._music.pause, IntentType.PAUSE),
                "resume": (self._music.resume, IntentType.RESUME),
                "next": (self._music.next, IntentType.NEXT),
                "previous": (self._music.previous, IntentType.PREVIOUS),
                "now_playing": (self._music.now_playing, IntentType.NOW_PLAYING),
                "show_queue": (self._music.show_queue, IntentType.SHOW_QUEUE),
            }
            entry = actions.get(action)
            if entry is None:
                return await self._invalid_music_tool(session_id)
            handler, intent = entry
            result = await handler(session_id)
            if result.played_track is not None:
                self._record_playback(user_id=user_id, session_id=session_id, result=result)
            return result.reply, result.tracks, result.playback, intent

        if name == "adjust_volume":
            direction = arguments.get("direction")
            if direction not in {"down", "up"}:
                return await self._invalid_music_tool(session_id)
            playback = await self._music.snapshot_dto(session_id)
            delta = -15 if direction == "down" else 15
            result = await self._music.set_volume(session_id, playback.volume + delta)
            return result.reply, result.tracks, result.playback, IntentType.SET_VOLUME

        if name == "play_song":
            query = arguments.get("query")
            artist = arguments.get("artist")
            track_name = arguments.get("track_name")
            if not isinstance(query, str) or not query.strip():
                return await self._invalid_music_tool(session_id)
            if not all(
                value is None or isinstance(value, str) for value in (artist, track_name)
            ):
                return await self._invalid_music_tool(session_id)
            if not isinstance(track_name, str) or not track_name.strip():
                return await self._invalid_music_tool(session_id)
            request_kind = (
                MusicRequestKind.ARTIST_TITLE_PLAY
                if isinstance(artist, str) and artist.strip()
                else MusicRequestKind.TITLE_PLAY
            )
            result = await self._music.play(
                session_id,
                query=query.strip(),
                artist=artist.strip() if isinstance(artist, str) else None,
                track_name=track_name.strip(),
                request_kind=request_kind,
            )
            self._record_playback(
                user_id=user_id,
                session_id=session_id,
                result=result,
                scope=(
                    ActiveMusicScope(kind="artist_title", artist=artist.strip())
                    if isinstance(artist, str) and artist.strip()
                    else ActiveMusicScope(kind="generic")
                ),
            )
            return result.reply, result.tracks, result.playback, IntentType.PLAY

        if name == "recommend_and_play":
            return await self._execute_recommendation_tool_call(
                user_id, session_id, text, history, preferences, call
            )

        return await self._invalid_music_tool(session_id)

    async def _execute_catalog_retrieval_tool_call(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        call: MusicToolCall,
        *,
        source: str,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        """Run at most two local catalog lookups before a grounded selection."""
        value = self._tool_catalog_value(call.arguments, source)
        if value is None:
            return await self._invalid_music_tool(session_id)

        catalog: dict[str, TrackDTO] = {}
        await self._append_catalog_retrieval(catalog, source, value)
        scope = (
            ActiveMusicScope(kind="scene", category=value)
            if source == "browse"
            else ActiveMusicScope(kind="generic")
        )
        return await self._continue_catalog_tool_loop(
            user_id,
            session_id,
            text,
            history,
            preferences,
            catalog,
            retrieval_count=1,
            source=source,
            scope=scope,
        )

    async def _continue_catalog_tool_loop(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        catalog: dict[str, TrackDTO],
        *,
        retrieval_count: int,
        source: str,
        scope: ActiveMusicScope,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        """Give the model catalog metadata, then accept only catalog refs."""
        while True:
            playback = await self._music.snapshot_dto(session_id)
            catalog_context = self._catalog_context(catalog)
            continuation = (
                f"{text}\n\n本地曲库候选（仅可使用其中 ref，不含播放 URL）：\n"
                f"{catalog_context}\n"
                "语义推荐请选择 3～5 个 ref 调用 select_catalog_tracks；"
                "换歌或场景请求也请选择 3～5 个 ref；“他的/她的某首歌”必须调用 "
                "play_catalog_track，并填入精确歌手和歌名。"
            )
            try:
                _record_llm_invocation("catalog_selection")
                llm_started = time.perf_counter()
                response = await self._llm.music_tool_call(
                    user_text=continuation,
                    history=history,
                    preferences=preferences,
                    playback=self._tool_playback_context(session_id, playback),
                )
                _record_llm_completion("catalog_selection", llm_started)
            except LLMError as exc:
                logger.warning("LLM catalog selection failed: %s", exc)
                return (
                    "音乐理解服务暂时不可用，请换一种说法。",
                    [],
                    playback,
                    None,
                )

            next_call = response.tool_call
            if next_call is None:
                return (
                    "我没有从本地曲库中确认到可播放的歌曲。",
                    [],
                    playback,
                    None,
                )
            if next_call.name == f"{source}_catalog" and retrieval_count < 2:
                value = self._tool_catalog_value(next_call.arguments, source)
                if value is None:
                    return await self._invalid_music_tool(session_id)
                await self._append_catalog_retrieval(catalog, source, value)
                if source == "browse":
                    scope = ActiveMusicScope(kind="scene", category=value)
                retrieval_count += 1
                if not catalog:
                    return await self._catalog_lookup_failed(session_id, text)
                if self._is_scope_inheriting_change_request(text):
                    # A bare “换一首” is already sufficiently explicit. Do
                    # not ask a third model turn after the second local
                    # retrieval: select a different verified candidate here.
                    return await self._play_catalog_change_fallback(
                        user_id,
                        session_id,
                        catalog,
                        scope,
                    )
                continue
            if next_call.name == "select_catalog_tracks":
                if self._is_reference_play_request(text):
                    return (
                        "我没能确认“他”指的是哪位歌手，请说完整歌手名。",
                        [],
                        playback,
                        None,
                    )
                selected = self._select_catalog_tracks(catalog, next_call.arguments)
                if selected is None:
                    return await self._invalid_music_tool(session_id)
                logger.info("Catalog selection accepted: kind=semantic candidates=%d", len(selected))
                reply, tracks, selected_playback = await self._play_recommendation_immediately(
                    user_id, session_id, selected[0], scope=scope
                )
                return reply, tracks, selected_playback, IntentType.PLAY
            if next_call.name == "play_catalog_track":
                if self._is_catalog_semantic_request(text):
                    return await self._invalid_music_tool(session_id)
                selected = self._select_referenced_catalog_track(catalog, next_call.arguments)
                if selected is None:
                    return (
                        "我没能确认“他”指的是哪位歌手，请说完整歌手名。",
                        [],
                        playback,
                        None,
                    )
                logger.info("Catalog selection accepted: kind=reference")
                reply, tracks, selected_playback = await self._play_recommendation_immediately(
                    user_id, session_id, selected, scope=scope
                )
                return reply, tracks, selected_playback, IntentType.PLAY
            if self._is_scope_inheriting_change_request(text):
                return await self._play_catalog_change_fallback(
                    user_id,
                    session_id,
                    catalog,
                    scope,
                )
            return await self._invalid_music_tool(session_id)

    async def _play_catalog_change_fallback(
        self,
        user_id: str,
        session_id: str,
        catalog: dict[str, TrackDTO],
        scope: ActiveMusicScope,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        """Finish an unqualified change locally after a valid catalog lookup."""
        playback = await self._music.snapshot_dto(session_id)
        excluded = self._recent_playback_exclusions(user_id, session_id)
        if playback.current_track is not None:
            excluded.append(playback.current_track)
        candidate = next(
            (
                track
                for track in catalog.values()
                if not any(
                    self._same_recommendation_track(track, previous)
                    for previous in excluded
                )
            ),
            None,
        )
        if candidate is None:
            return (
                "暂时没有找到不同的可播放歌曲，请稍后再试。",
                [],
                playback,
                IntentType.PLAY,
            )
        reply, tracks, selected_playback = await self._play_recommendation_immediately(
            user_id,
            session_id,
            candidate,
            scope=scope,
        )
        return reply, tracks, selected_playback, IntentType.PLAY

    async def _append_catalog_retrieval(
        self, catalog: dict[str, TrackDTO], source: str, value: str
    ) -> None:
        if source == "search":
            tracks = await self._music.search_catalog_playable(value, limit=10)
        else:
            tracks = await self._music.browse_catalog_playable(value, limit=10)
        existing_ids = {track.id for track in catalog.values()}
        for track in tracks:
            if track.id in existing_ids:
                continue
            ref = f"catalog-{len(catalog) + 1}"
            catalog[ref] = track
            existing_ids.add(track.id)
        logger.info("Catalog retrieval ready: source=%s candidates=%d", source, len(catalog))

    @staticmethod
    def _tool_catalog_value(arguments: dict[str, object], source: str) -> str | None:
        key = "query" if source == "search" else "category"
        value = arguments.get(key)
        if not isinstance(value, str):
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if source == "browse":
            return cleaned if cleaned in _PLAYLIST_TAGS else None
        return cleaned[:120]

    async def _catalog_lookup_failed(
        self, session_id: str, text: str
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        playback = await self._music.snapshot_dto(session_id)
        if self._is_catalog_semantic_request(text):
            reply = "暂时没有找到可播放的安静慢节奏歌曲。"
        else:
            reply = "暂时没有找到可播放的这首歌。"
        return reply, [], playback, None

    @staticmethod
    def _catalog_context(catalog: dict[str, TrackDTO]) -> str:
        if not catalog:
            return "（没有找到可播放候选；可再搜索一次或向用户说明无法匹配。）"
        lines = []
        for ref, track in catalog.items():
            artists = ", ".join(track.artists) or "未知歌手"
            album = f"，专辑：{track.album}" if track.album else ""
            lines.append(f"- {ref}: 《{track.name}》- {artists}{album}")
        return "\n".join(lines)

    @staticmethod
    def _select_catalog_tracks(
        catalog: dict[str, TrackDTO], arguments: dict[str, object]
    ) -> list[TrackDTO] | None:
        refs = arguments.get("refs")
        if not isinstance(refs, list) or not 3 <= len(refs) <= 5:
            return None
        if not all(isinstance(ref, str) for ref in refs):
            return None
        if len(set(refs)) != len(refs) or any(ref not in catalog for ref in refs):
            return None
        return [catalog[ref] for ref in refs]

    @staticmethod
    def _select_referenced_catalog_track(
        catalog: dict[str, TrackDTO], arguments: dict[str, object]
    ) -> TrackDTO | None:
        ref = arguments.get("ref")
        artist = arguments.get("artist")
        track_name = arguments.get("track_name")
        if not all(isinstance(value, str) and value.strip() for value in (ref, artist, track_name)):
            return None
        track = catalog.get(ref)
        if track is None or track.name.strip().casefold() != track_name.strip().casefold():
            return None
        if not any(name.strip().casefold() == artist.strip().casefold() for name in track.artists):
            return None
        return track

    async def _execute_recommendation_tool_call(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        call: MusicToolCall,
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        """Try one model batch, then exactly one non-repeating replacement batch."""
        failed: list[str] = []
        attempted_candidate_keys: set[tuple[str, str]] = set()
        current_call = call
        for attempt in range(2):
            candidates = self._tool_recommendation_candidates(current_call.arguments)
            candidate_keys = {self._tool_candidate_key(title, artist) for title, artist in candidates}
            if candidates and not candidate_keys.intersection(attempted_candidate_keys):
                attempted_candidate_keys.update(candidate_keys)
                tracks = await self._resolve_tool_recommendations(session_id, candidates)
                if tracks:
                    reply, shown_tracks, playback = await self._play_recommendation_immediately(
                        user_id, session_id, tracks[0]
                    )
                    return reply, shown_tracks, playback, IntentType.PLAY
                failed.extend(f"{artist} - {title}" for title, artist in candidates)
            else:
                failed.append("候选格式不符合要求或与上一轮重复")

            if attempt == 1:
                break
            playback = await self._music.snapshot_dto(session_id)
            retry_text = (
                f"{text}\n本地无法播放这些候选：{'；'.join(failed)}。"
                "请调用 recommend_and_play，改给 3 到 5 首不重复的新候选。"
            )
            try:
                _record_llm_invocation("music_tool_retry")
                llm_started = time.perf_counter()
                retry = await self._llm.music_tool_call(
                    user_text=retry_text,
                    history=history,
                    preferences=preferences,
                    playback=self._tool_playback_context(session_id, playback),
                )
                _record_llm_completion("music_tool_retry", llm_started)
            except LLMError as exc:
                logger.warning("LLM recommendation retry failed: %s", exc)
                break
            if retry.tool_call is None or retry.tool_call.name != "recommend_and_play":
                break
            current_call = retry.tool_call

        self._pending_recommendations.pop(session_id, None)
        return (
            "暂时没有找到可播放的相近歌曲。",
            [],
            await self._music.snapshot_dto(session_id),
            IntentType.PLAY,
        )

    @staticmethod
    def _tool_recommendation_candidates(
        arguments: dict[str, object],
    ) -> list[tuple[str, str]]:
        raw_candidates = arguments.get("candidates")
        if not isinstance(raw_candidates, list) or not 3 <= len(raw_candidates) <= 5:
            return []
        candidates: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for item in raw_candidates:
            if not isinstance(item, dict):
                return []
            title = item.get("title")
            artist = item.get("artist")
            if not isinstance(title, str) or not isinstance(artist, str):
                return []
            title = title.strip()
            artist = artist.strip()
            if not title or not artist:
                return []
            key = (re.sub(r"\s+", "", title).casefold(), artist.casefold())
            if key in seen:
                return []
            seen.add(key)
            candidates.append((title, artist))
        return candidates

    @staticmethod
    def _tool_candidate_key(title: str, artist: str) -> tuple[str, str]:
        return re.sub(r"\s+", "", title).casefold(), artist.casefold()

    async def _resolve_tool_recommendations(
        self, session_id: str, candidates: list[tuple[str, str]]
    ) -> list[TrackDTO]:
        """Resolve structured model candidates without a fallback search guess."""
        playback = await self._music.snapshot_dto(session_id)
        excluded = list(self._recent_recommendations.get(session_id, []))
        excluded.extend(self._played_tracks_by_session.get(session_id, []))
        if playback.current_track is not None:
            excluded.append(playback.current_track)
        resolved = await self._music.resolve_recommendation_tracks(candidates, limit=5)
        tracks: list[TrackDTO] = []
        used_ids: set[str] = set()
        for title, artist in candidates:
            track = next(
                (
                    candidate
                    for candidate in resolved
                    if candidate.id not in used_ids
                    and candidate.name.strip().casefold() == title.casefold()
                    and any(name.strip().casefold() == artist.casefold() for name in candidate.artists)
                    and not any(
                        self._same_recommendation_track(candidate, previous)
                        for previous in excluded
                    )
                ),
                None,
            )
            if track is not None:
                tracks.append(track)
                used_ids.add(track.id)
        return tracks

    async def _invalid_music_tool(
        self, session_id: str
    ) -> tuple[str, list[TrackDTO], PlaybackStateDTO, IntentType | None]:
        logger.warning("Rejected invalid music tool request")
        return (
            "我没有理解这个音乐控制请求，请换一种说法。",
            [],
            await self._music.snapshot_dto(session_id),
            None,
        )

    async def _handle_chat(
        self,
        user_id: str,
        session_id: str,
        text: str,
        history: list[dict[str, str]],
    ) -> tuple[str, list, PlaybackStateDTO]:
        preferences = self._preferences.list_for_user(user_id, limit=self._max_preferences)
        playback = await self._music.snapshot_dto(session_id)
        llm_history = self._history_with_session_summary(user_id, session_id, history)
        try:
            _record_llm_invocation("chat")
            llm_started = time.perf_counter()
            reply = await self._llm.chat(
                user_text=text,
                history=llm_history,
                preferences=preferences,
            )
            _record_llm_completion("chat", llm_started)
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
