from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.db import Database
from app.intent_router import IntentRouter
from app.llm.base import ChatLLM
from app.llm.fake import FakeChatLLM
from app.llm.gemini import GeminiChatLLM
from app.music.music_provider_factory import build_music_provider
from app.music.player import AudioPlayer, MpvPlayer, PlayerError
from app.music.service import MusicService
from app.orchestrator import Orchestrator
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.preference_repository import PreferenceRepository
from app.schemas import ChatRequest, ChatResponse, HealthResponse, PlaybackStateDTO

logger = logging.getLogger(__name__)


def build_llm(settings: Settings) -> ChatLLM:
    provider = (settings.llm_provider or "fake").lower()
    if provider == "gemini":
        return GeminiChatLLM(api_key=settings.gemini_api_key, model=settings.gemini_model)
    return FakeChatLLM()


def build_player(settings: Settings) -> AudioPlayer:
    backend = (settings.player_backend or "mpv").lower()
    if backend != "mpv":
        raise RuntimeError(f"unsupported player backend: {backend}")
    return MpvPlayer(mpv_binary=settings.mpv_binary)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    db = Database(settings.database_absolute_path())
    db.initialize()

    llm = build_llm(settings)
    provider = build_music_provider(settings)
    player = build_player(settings)
    service = MusicService(
        provider=provider,
        player=player,
        default_volume=settings.default_volume,
    )
    orchestrator = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=llm,
        max_context_messages=settings.max_context_messages,
        max_preferences=20,
    )

    app.state.settings = settings
    app.state.db = db
    app.state.llm = llm
    app.state.provider = provider
    app.state.player = player
    app.state.music_service = service
    app.state.orchestrator = orchestrator

    try:
        yield
    finally:
        try:
            await player.close()
        except Exception:  # noqa: BLE001
            logger.warning("player close failed", exc_info=True)
        try:
            await provider.aclose()
        except Exception:  # noqa: BLE001
            logger.warning("provider close failed", exc_info=True)


def create_app(
    *,
    settings: Settings | None = None,
    orchestrator: Orchestrator | None = None,
) -> FastAPI:
    app = FastAPI(title="Music Assistant", lifespan=_lifespan if orchestrator is None else _noop_lifespan)

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:  # noqa: ARG001
        logger.exception("unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "internal server error"},
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        if orchestrator is not None:
            return HealthResponse(
                status="ok",
                music_provider=orchestrator.music_service.provider_name,
                llm_provider="fake" if isinstance(orchestrator.llm, FakeChatLLM) else "gemini",
            )
        settings_local = get_settings()
        return HealthResponse(
            status="ok",
            music_provider=settings_local.music_provider,
            llm_provider=settings_local.llm_provider,
        )

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest) -> ChatResponse:
        orch = _get_orchestrator(app, orchestrator)
        try:
            return await orch.handle(req.user_id, req.session_id, req.text)
        except PlayerError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=503,
                content={"detail": str(exc)},
            )

    @app.get("/v1/sessions/{session_id}/playback", response_model=PlaybackStateDTO)
    async def playback(session_id: str) -> PlaybackStateDTO:
        orch = _get_orchestrator(app, orchestrator)
        return await orch.playback(session_id)

    return app


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:  # noqa: ARG001
    yield


def _get_orchestrator(app: FastAPI, override: Orchestrator | None) -> Orchestrator:
    if override is not None:
        return override
    return app.state.orchestrator


app = create_app()
