from __future__ import annotations

import logging
import re

from app.intent_router import IntentRouter
from app.llm.base import ChatLLM, LLMError
from app.music.service import MusicService
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.preference_repository import PreferenceRepository
from app.schemas import (
    ChatResponse,
    Intent,
    IntentType,
    PlaybackStateDTO,
)

logger = logging.getLogger(__name__)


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

        # 2) Route the intent.
        intent: Intent = self._router.route(clean_text)

        # 3) Persist the current user message.
        self._conversations.add_message(session_id, user_id, "user", clean_text)

        # 4) Dispatch.
        if intent.type == IntentType.SEARCH_MUSIC:
            reply, tracks, playback = await self._handle_search(session_id, intent)
        elif intent.type == IntentType.PLAY:
            reply, tracks, playback = await self._handle_play(session_id, intent)
        elif intent.type == IntentType.PAUSE:
            reply, tracks, playback = await self._handle_pause(session_id)
        elif intent.type == IntentType.RESUME:
            reply, tracks, playback = await self._handle_resume(session_id)
        elif intent.type == IntentType.NEXT:
            reply, tracks, playback = await self._handle_next(session_id)
        elif intent.type == IntentType.PREVIOUS:
            reply, tracks, playback = await self._handle_previous(session_id)
        elif intent.type == IntentType.SET_VOLUME:
            reply, tracks, playback = await self._handle_volume(session_id, intent)
        elif intent.type == IntentType.NOW_PLAYING:
            reply, tracks, playback = await self._handle_now_playing(session_id)
        elif intent.type == IntentType.SHOW_QUEUE:
            reply, tracks, playback = await self._handle_queue(session_id)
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

    # ----------------------------------------------------------------- handlers

    async def _handle_search(
        self, session_id: str, intent: Intent
    ) -> tuple[str, list, PlaybackStateDTO]:
        query = (intent.query or "").strip()
        if not query:
            return "请告诉我你想搜索什么。", [], await self._music.snapshot_dto(session_id)
        result = await self._music.search(session_id, query, limit=10)
        return result.reply, result.tracks, result.playback

    async def _handle_play(
        self, session_id: str, intent: Intent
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
        return result.reply, result.tracks, result.playback

    async def _handle_pause(self, session_id: str) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.pause(session_id)
        return result.reply, [], result.playback

    async def _handle_resume(self, session_id: str) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.resume(session_id)
        return result.reply, [], result.playback

    async def _handle_next(self, session_id: str) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.next(session_id)
        return result.reply, [], result.playback

    async def _handle_previous(self, session_id: str) -> tuple[str, list, PlaybackStateDTO]:
        result = await self._music.previous(session_id)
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
