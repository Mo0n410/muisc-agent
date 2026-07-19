"""Public application runtime shared by the text CLI, the FastAPI app,
and (in a future batch) the voice CLI.

This module pulls together every long-lived component the application
needs at startup. It is deliberately free of any voice / heavy
optional dependencies: ``app.runtime`` must remain importable in a
phase-1 environment that has only the base ``pip install -e .`` set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.builders import build_llm, build_music_provider, build_player
from app.config import Settings, get_settings
from app.db import Database
from app.intent_router import IntentRouter
from app.llm.base import ChatLLM
from app.music.player import AudioPlayer
from app.music.provider import MusicProvider
from app.music.service import MusicService
from app.orchestrator import Orchestrator
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.playback_history_repository import PlaybackHistoryRepository
from app.repositories.preference_repository import PreferenceRepository
from app.repositories.session_summary_repository import SessionSummaryRepository

logger = logging.getLogger(__name__)


@dataclass
class ApplicationRuntime:
    """All long-lived application components owned by a single process.

    Callers reach the orchestrator via :attr:`orchestrator`; the
    lower-level pieces are exposed for testability and state
    inspection but normally should not be touched directly.
    """

    settings: Settings
    db: Database
    llm: ChatLLM
    provider: MusicProvider
    player: AudioPlayer
    music_service: MusicService
    orchestrator: Orchestrator
    audio_coordinator: Any | None = None

    # Tracks whether :meth:`close` has already run so repeated calls
    # are safe (idempotent). Marked ``init=False, repr=False`` so the
    # flag stays an internal lifecycle marker — it is not part of the
    # public construction signature and does not pollute ``repr()``.
    _closed: bool = field(default=False, init=False, repr=False)

    async def close(self) -> None:
        """Tear down owned resources.

        - ``player.close()`` is called first, then
          ``provider.aclose()``.
        - If ``player.close()`` raises, we still run
          ``provider.aclose()`` so the audio backend and the music
          backend are both given a chance to release.
        - Each individual failure is logged at WARNING with the
          exception text only (no ``exc_info=True``) so the user-facing
          CLI never shows a Python traceback.
        - ``close`` is idempotent: a second call is a no-op.
        """
        if self._closed:
            return
        self._closed = True
        try:
            await self.player.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("player close failed: %s", exc)
        if self.audio_coordinator is not None:
            try:
                self.audio_coordinator.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("audio coordinator close failed: %s", exc)
        try:
            await self.provider.aclose()
        except Exception as exc:  # noqa: BLE001
            logger.warning("provider close failed: %s", exc)


async def build_application_runtime(
    settings: Settings | None = None,
    *,
    player_override: AudioPlayer | None = None,
    audio_coordinator: Any | None = None,
) -> ApplicationRuntime:
    """Build the full application runtime.

    The build order is fixed and matches spec section II. If any step
    after a previous one succeeds, the helper tries to clean up the
    already-created resources before re-raising the original
    exception so partial constructions do not leak.
    """
    resolved: Settings = settings if settings is not None else get_settings()

    db = Database(resolved.database_absolute_path())
    db.initialize()

    provider: MusicProvider | None = None
    player: AudioPlayer | None = None
    llm: ChatLLM | None = None
    try:
        llm = build_llm(resolved)
        provider = build_music_provider(resolved)
        player = player_override if player_override is not None else build_player(resolved)

        service = MusicService(
            provider=provider,
            player=player,
            default_volume=resolved.default_volume,
        )
        orchestrator = Orchestrator(
            router=IntentRouter(),
            music_service=service,
            conversation_repo=ConversationRepository(db),
            preference_repo=PreferenceRepository(db),
            playback_history_repo=PlaybackHistoryRepository(db),
            session_summary_repo=SessionSummaryRepository(db),
            llm=llm,
            max_context_messages=resolved.max_context_messages,
            max_preferences=20,
        )
    except Exception:
        # Partial construction. Try to release anything we did build.
        if player is not None:
            try:
                await player.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("player close failed during cleanup: %s", exc)
        if provider is not None:
            try:
                await provider.aclose()
            except Exception as exc:  # noqa: BLE001
                logger.warning("provider close failed during cleanup: %s", exc)
        raise

    return ApplicationRuntime(
        settings=resolved,
        db=db,
        llm=llm,  # type: ignore[arg-type]
        provider=provider,  # type: ignore[arg-type]
        player=player,  # type: ignore[arg-type]
        music_service=service,
        orchestrator=orchestrator,
        audio_coordinator=audio_coordinator,
    )
