from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.llm.fake import FakeChatLLM
from app.music.player import PlayerError
from app.orchestrator import Orchestrator
from app.runtime import build_application_runtime
from app.schemas import ChatRequest, ChatResponse, HealthResponse, PlaybackStateDTO

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    runtime = await build_application_runtime()
    # Preserve every attribute the public surface used to expose so
    # the existing route handlers and the existing test suite keep
    # working. ``app.state.runtime`` is the new authoritative handle.
    app.state.runtime = runtime
    app.state.settings = runtime.settings
    app.state.db = runtime.db
    app.state.llm = runtime.llm
    app.state.provider = runtime.provider
    app.state.player = runtime.player
    app.state.music_service = runtime.music_service
    app.state.orchestrator = runtime.orchestrator

    try:
        yield
    finally:
        await runtime.close()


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
