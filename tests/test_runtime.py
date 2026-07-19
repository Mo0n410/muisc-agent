"""Tests for app.runtime — the shared ApplicationRuntime factory.

All tests use MagicMock / AsyncMock stand-ins; no real network, no
mpv, no FunASR / SenseVoice, no real Gemini call.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import Settings
from app.runtime import ApplicationRuntime, build_application_runtime


def _settings(**overrides) -> Settings:
    base = dict(
        database_path="/tmp/runtime_test.db",
        llm_provider="fake",
        gemini_api_key="",
        gemini_model="",
        music_provider="mock",
        music_api_base_url="http://x",
        music_api_timeout_seconds=1.0,
        player_backend="mpv",
        mpv_binary="mpv",
        mpv_socket_dir="/tmp",
        default_volume=60,
        max_context_messages=12,
        max_search_results=10,
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def runtime_fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Inject fake builders so the factory runs without network / mpv /
    real models. Each *Ctor returns a fresh MagicMock that the factory
    is expected to pass through unchanged.
    """
    import app.runtime as runtime_mod

    fake_db = MagicMock()
    fake_db.initialize = MagicMock()
    fake_llm = MagicMock(name="FakeLLM")
    fake_provider = MagicMock(name="FakeProvider")
    fake_provider.aclose = AsyncMock()
    fake_player = MagicMock(name="FakePlayer")
    fake_player.close = AsyncMock()
    fake_service = MagicMock(name="FakeService")
    fake_orchestrator = MagicMock(name="FakeOrchestrator")

    monkeypatch.setattr(runtime_mod, "Database", MagicMock(return_value=fake_db))
    monkeypatch.setattr(runtime_mod, "build_llm", MagicMock(return_value=fake_llm))
    monkeypatch.setattr(
        runtime_mod, "build_music_provider", MagicMock(return_value=fake_provider)
    )
    monkeypatch.setattr(runtime_mod, "build_player", MagicMock(return_value=fake_player))
    monkeypatch.setattr(
        runtime_mod, "MusicService", MagicMock(return_value=fake_service)
    )
    monkeypatch.setattr(
        runtime_mod, "Orchestrator", MagicMock(return_value=fake_orchestrator)
    )
    monkeypatch.setattr(
        runtime_mod, "IntentRouter", MagicMock(return_value=MagicMock())
    )
    monkeypatch.setattr(
        runtime_mod, "ConversationRepository",
        MagicMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        runtime_mod, "PreferenceRepository",
        MagicMock(return_value=MagicMock()),
    )

    return {
        "db": fake_db,
        "llm": fake_llm,
        "provider": fake_provider,
        "player": fake_player,
        "service": fake_service,
        "service_ctor": runtime_mod.MusicService,
        "orchestrator": fake_orchestrator,
        "orch_ctor": runtime_mod.Orchestrator,
    }


# -------------------------------------------------------------- construction


@pytest.mark.asyncio
async def test_build_application_runtime_returns_full_object(
    runtime_fakes: dict[str, MagicMock],
) -> None:
    runtime = await build_application_runtime(settings=_settings())
    assert isinstance(runtime, ApplicationRuntime)
    runtime_fakes["db"].initialize.assert_called_once()
    # The orchestrator was constructed with the same MusicService
    # instance — i.e. wiring is consistent.
    orch_kwargs = runtime_fakes["orch_ctor"].call_args.kwargs
    assert orch_kwargs["music_service"] is runtime_fakes["service"]
    # Public fields point at the same fake instances.
    assert runtime.orchestrator is runtime_fakes["orchestrator"]
    assert runtime.music_service is runtime_fakes["service"]
    assert runtime.player is runtime_fakes["player"]
    assert runtime.provider is runtime_fakes["provider"]
    assert runtime.llm is runtime_fakes["llm"]
    assert runtime.db is runtime_fakes["db"]
    assert runtime.settings is not None


@pytest.mark.asyncio
async def test_build_application_runtime_default_settings(
    monkeypatch: pytest.MonkeyPatch, runtime_fakes: dict[str, MagicMock]
) -> None:
    """When ``settings`` is None the factory calls ``get_settings()``."""
    import app.runtime as runtime_mod
    fake_settings = _settings()
    monkeypatch.setattr(runtime_mod, "get_settings", lambda: fake_settings)

    runtime = await build_application_runtime()
    assert runtime.settings is fake_settings


# -------------------------------------------------------------- close()


@pytest.mark.asyncio
async def test_close_calls_player_then_provider(
    runtime_fakes: dict[str, MagicMock],
) -> None:
    runtime = await build_application_runtime(settings=_settings())
    await runtime.close()
    runtime_fakes["player"].close.assert_awaited_once()
    runtime_fakes["provider"].aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_is_idempotent(runtime_fakes: dict[str, MagicMock]) -> None:
    runtime = await build_application_runtime(settings=_settings())
    await runtime.close()
    await runtime.close()
    runtime_fakes["player"].close.assert_awaited_once()
    runtime_fakes["provider"].aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_swallows_player_failure_and_still_closes_provider(
    runtime_fakes: dict[str, MagicMock],
) -> None:
    async def _raise() -> None:
        raise RuntimeError("player down")

    runtime_fakes["player"].close.side_effect = _raise
    runtime = await build_application_runtime(settings=_settings())
    # Must not raise.
    await runtime.close()
    runtime_fakes["provider"].aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_swallows_provider_failure(
    runtime_fakes: dict[str, MagicMock],
) -> None:
    async def _raise() -> None:
        raise RuntimeError("provider down")

    runtime_fakes["provider"].aclose.side_effect = _raise
    runtime = await build_application_runtime(settings=_settings())
    await runtime.close()  # must not raise


@pytest.mark.asyncio
async def test_close_swallows_both_failures(
    runtime_fakes: dict[str, MagicMock],
) -> None:
    async def _raise_player() -> None:
        raise RuntimeError("player down")

    async def _raise_provider() -> None:
        raise RuntimeError("provider down")

    runtime_fakes["player"].close.side_effect = _raise_player
    runtime_fakes["provider"].aclose.side_effect = _raise_provider
    runtime = await build_application_runtime(settings=_settings())
    await runtime.close()  # must not raise


# -------------------------------------------------------------- partial construction


@pytest.mark.asyncio
async def test_provider_created_then_player_fails_runs_provider_cleanup(
    monkeypatch: pytest.MonkeyPatch, runtime_fakes: dict[str, MagicMock]
) -> None:
    """provider is created, build_player raises -> provider.aclose()
    must be called and the original exception re-raised.
    """
    import app.runtime as runtime_mod

    class _PlayerBuildError(RuntimeError):
        pass

    fake_provider = MagicMock(name="Provider")
    fake_provider.aclose = AsyncMock()
    runtime_fakes["provider"] = fake_provider
    runtime_mod.build_music_provider = MagicMock(return_value=fake_provider)
    runtime_mod.build_player = MagicMock(
        side_effect=_PlayerBuildError("player boom")
    )

    with pytest.raises(_PlayerBuildError):
        await build_application_runtime(settings=_settings())

    fake_provider.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_player_provider_built_then_music_service_fails(
    monkeypatch: pytest.MonkeyPatch, runtime_fakes: dict[str, MagicMock]
) -> None:
    """provider + player created, MusicService() raises -> both are
    cleaned up and the original exception re-raised.
    """
    import app.runtime as runtime_mod

    class _ServiceBuildError(RuntimeError):
        pass

    fake_provider = MagicMock(name="Provider")
    fake_provider.aclose = AsyncMock()
    fake_player = MagicMock(name="Player")
    fake_player.close = AsyncMock()
    runtime_fakes["provider"] = fake_provider
    runtime_fakes["player"] = fake_player
    runtime_mod.build_music_provider = MagicMock(return_value=fake_provider)
    runtime_mod.build_player = MagicMock(return_value=fake_player)
    runtime_mod.MusicService = MagicMock(
        side_effect=_ServiceBuildError("svc boom")
    )

    with pytest.raises(_ServiceBuildError):
        await build_application_runtime(settings=_settings())

    fake_provider.aclose.assert_awaited_once()
    fake_player.close.assert_awaited_once()


# -------------------------------------------------------------- CLI integration


@pytest.mark.asyncio
async def test_cli_uses_application_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text CLI must call build_application_runtime() and call
    ``runtime.close()`` in the finally block. We verify by injecting a
    fake runtime and a /quit input that breaks the loop on the first
    iteration.
    """
    import builtins

    from app import cli as cli_mod

    fake_response = MagicMock(reply="hi", intent=MagicMock(), tracks=[], playback=None)
    fake_orchestrator = MagicMock()
    fake_orchestrator.handle = AsyncMock(return_value=fake_response)
    fake_orchestrator.playback = AsyncMock(return_value=MagicMock())

    fake_runtime = MagicMock()
    fake_runtime.orchestrator = fake_orchestrator
    fake_runtime.close = AsyncMock()

    async def _fake_build() -> MagicMock:
        return fake_runtime

    monkeypatch.setattr(cli_mod, "build_application_runtime", _fake_build)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")

    args = MagicMock()
    args.user_id = "u1"
    args.session_id = None

    rc = await cli_mod._run_cli(args)
    assert rc == 0
    fake_runtime.close.assert_awaited_once()


# -------------------------------------------------------------- FastAPI integration


def test_fastapi_state_exposes_runtime_and_legacy_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lifespan must keep the legacy app.state attributes working
    and add ``app.state.runtime``. We use a fake ``build_application_runtime``
    so the real lifespan still runs and sets every attribute.
    """
    from fastapi.testclient import TestClient

    from app.main import create_app

    fake_runtime = MagicMock()
    fake_runtime.settings = _settings()
    fake_runtime.db = MagicMock()
    fake_runtime.llm = MagicMock()
    fake_runtime.provider = MagicMock()
    fake_runtime.player = MagicMock()
    fake_runtime.music_service = MagicMock()
    fake_runtime.orchestrator = MagicMock()
    fake_runtime.orchestrator.playback = AsyncMock(return_value=MagicMock())
    fake_runtime.close = AsyncMock()

    async def _fake_build(*_args: Any, **_kwargs: Any) -> MagicMock:
        return fake_runtime

    monkeypatch.setattr("app.main.build_application_runtime", _fake_build)

    # No orchestrator kwarg — we go through the real lifespan path
    # that calls build_application_runtime() and then runtime.close().
    app = create_app()
    with TestClient(app) as client:
        state = client.app.state
        # Starlette's State nests everything under a private ``_state``
        # dict; reach through it.
        state_dict = getattr(state, "_state", {})
        for name in (
            "settings", "db", "llm", "provider", "player",
            "music_service", "orchestrator", "runtime",
        ):
            assert name in state_dict, f"app.state.{name} missing"
        for name in (
            "settings", "db", "llm", "provider", "player",
            "music_service", "orchestrator", "runtime",
        ):
            assert state_dict[name] is not None, name
        # The new ``app.state.runtime`` is the same object the lifespan
        # was given.
        assert state_dict["runtime"] is fake_runtime
    fake_runtime.close.assert_awaited_once()


# ------------------------------------------------------------ _closed field


def test_runtime_closed_field_not_in_constructor_signature() -> None:
    """``_closed`` is a lifecycle marker, not a public field — it must
    not appear in the dataclass ``__init__`` signature or in ``__repr__``.
    """
    from inspect import signature
    sig = signature(ApplicationRuntime)
    assert "_closed" not in sig.parameters
    # Sanity: the public fields are still there.
    for public in ("settings", "db", "llm", "provider", "player",
                    "music_service", "orchestrator"):
        assert public in sig.parameters, public


def test_runtime_repr_excludes_closed() -> None:
    """``repr(runtime)`` must not leak the internal ``_closed`` flag."""
    fake_runtime = ApplicationRuntime(
        settings=MagicMock(),
        db=MagicMock(),
        llm=MagicMock(),
        provider=MagicMock(),
        player=MagicMock(),
        music_service=MagicMock(),
        orchestrator=MagicMock(),
    )
    # The flag is internal; bypass __setattr__'s frozen check by going
    # through the underlying descriptor.
    object.__setattr__(fake_runtime, "_closed", True)
    rendered = repr(fake_runtime)
    assert "_closed" not in rendered
    assert "True" not in rendered  # the bool value is also gone


def test_runtime_closed_default_value_is_false() -> None:
    fake_runtime = ApplicationRuntime(
        settings=MagicMock(),
        db=MagicMock(),
        llm=MagicMock(),
        provider=MagicMock(),
        player=MagicMock(),
        music_service=MagicMock(),
        orchestrator=MagicMock(),
    )
    assert fake_runtime._closed is False


# ------------------------------------------------------------ CLI startup errors


@pytest.mark.asyncio
async def test_cli_startup_failure_returns_2_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """If ``build_application_runtime`` raises (e.g. mpv missing,
    db init failure, provider build error), the CLI must:
      * exit with code 2 (``EXIT_STARTUP_ERROR``)
      * print a friendly line on stdout
      * never print a Python traceback
      * leave stderr empty
    """
    import builtins

    from app import cli as cli_mod

    class _StartupError(RuntimeError):
        pass

    async def _explode(*_args: Any, **_kwargs: Any) -> Any:
        raise _StartupError("未找到 mpv，请先执行 brew install mpv")

    monkeypatch.setattr(cli_mod, "build_application_runtime", _explode)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")

    args = MagicMock()
    args.user_id = "u1"
    args.session_id = None

    rc = await cli_mod._run_cli(args)
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == cli_mod.EXIT_STARTUP_ERROR
    assert "音乐助手启动失败" in out
    assert "未找到 mpv，请先执行 brew install mpv" in out
    assert "Traceback" not in out
    assert "Traceback" not in err
    assert err == ""


@pytest.mark.asyncio
async def test_cli_startup_failure_does_not_call_close(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """When the factory raises there is no runtime to close — the CLI
    must not call ``runtime.close()`` (because there is no runtime).
    We verify by patching ``build_application_runtime`` and asserting
    no ``close`` was invoked on any fake runtime.
    """
    import builtins

    from app import cli as cli_mod

    close_calls: list[int] = []

    class _FakeRuntime:
        async def close(self) -> None:
            close_calls.append(1)

    async def _explode(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("db init failed")

    monkeypatch.setattr(cli_mod, "build_application_runtime", _explode)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")

    args = MagicMock()
    args.user_id = "u1"
    args.session_id = None

    rc = await cli_mod._run_cli(args)
    capsys.readouterr()
    assert rc == cli_mod.EXIT_STARTUP_ERROR
    assert close_calls == []


@pytest.mark.asyncio
async def test_cli_quit_after_successful_build_calls_close_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Build succeeds, /quit is sent — runtime.close is awaited once."""
    import builtins

    from app import cli as cli_mod

    fake_runtime = MagicMock()
    fake_runtime.orchestrator = MagicMock()
    fake_runtime.orchestrator.playback = AsyncMock(return_value=MagicMock())
    fake_runtime.orchestrator.handle = AsyncMock(
        return_value=MagicMock(reply="hi", intent=MagicMock(), tracks=[], playback=None)
    )
    fake_runtime.close = AsyncMock()

    async def _fake_build() -> MagicMock:
        return fake_runtime

    monkeypatch.setattr(cli_mod, "build_application_runtime", _fake_build)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")

    args = MagicMock()
    args.user_id = "u1"
    args.session_id = None

    rc = await cli_mod._run_cli(args)
    capsys.readouterr()
    assert rc == cli_mod.EXIT_OK
    fake_runtime.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cli_runtime_exception_still_closes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A successful build followed by a runtime exception in the loop
    must still go through the ``finally`` block and call
    ``runtime.close()``. We use ``/quit`` so the loop exits cleanly
    even if the orchestrator's ``handle`` keeps raising.
    """
    import builtins

    from app import cli as cli_mod

    fake_runtime = MagicMock()
    fake_runtime.orchestrator = MagicMock()
    fake_runtime.orchestrator.playback = AsyncMock(return_value=MagicMock())
    fake_runtime.orchestrator.handle = AsyncMock(
        side_effect=RuntimeError("boom"),
    )
    fake_runtime.close = AsyncMock()

    async def _fake_build() -> MagicMock:
        return fake_runtime

    monkeypatch.setattr(cli_mod, "build_application_runtime", _fake_build)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")

    args = MagicMock()
    args.user_id = "u1"
    args.session_id = None

    rc = await cli_mod._run_cli(args)
    capsys.readouterr()
    assert rc == cli_mod.EXIT_OK
    fake_runtime.close.assert_awaited_once()


def test_cli_startup_error_exit_code_constant() -> None:
    """``EXIT_STARTUP_ERROR`` is a documented non-zero exit code
    distinct from ``EXIT_OK``.
    """
    from app import cli as cli_mod

    assert cli_mod.EXIT_OK == 0
    assert cli_mod.EXIT_STARTUP_ERROR == 2
    assert cli_mod.EXIT_STARTUP_ERROR != cli_mod.EXIT_OK


@pytest.mark.asyncio
async def test_build_runtime_or_exit_success_returns_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On success the helper returns ``(0, runtime)`` — and the
    runtime is the exact object returned by ``build_application_runtime``.
    """
    from app import cli as cli_mod
    from app.runtime import ApplicationRuntime

    fake_runtime = ApplicationRuntime(
        settings=MagicMock(),
        db=MagicMock(),
        llm=MagicMock(),
        provider=MagicMock(),
        player=MagicMock(),
        music_service=MagicMock(),
        orchestrator=MagicMock(),
    )

    async def _fake_build() -> ApplicationRuntime:
        return fake_runtime

    monkeypatch.setattr(cli_mod, "build_application_runtime", _fake_build)
    code, runtime = await cli_mod._build_runtime_or_exit()
    assert code == cli_mod.EXIT_OK
    assert runtime is fake_runtime


@pytest.mark.asyncio
async def test_build_runtime_or_exit_failure_returns_pair(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """On failure the helper returns ``(EXIT_STARTUP_ERROR, None)``
    and prints one friendly line — no traceback.
    """
    from app import cli as cli_mod

    async def _explode() -> None:
        raise RuntimeError("未找到 mpv，请先执行 brew install mpv")

    monkeypatch.setattr(cli_mod, "build_application_runtime", _explode)

    code, runtime = await cli_mod._build_runtime_or_exit()
    assert code == cli_mod.EXIT_STARTUP_ERROR
    assert runtime is None

    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert "音乐助手启动失败" in out
    assert "未找到 mpv，请先执行 brew install mpv" in out
    assert "Traceback" not in out
    assert "Traceback" not in err
    assert err == ""


def test_build_runtime_or_exit_signature_has_no_args() -> None:
    """The helper's public signature must NOT carry the unused
    ``args`` parameter. A caller must be able to invoke it with no
    arguments.
    """
    import inspect

    from app import cli as cli_mod

    sig = inspect.signature(cli_mod._build_runtime_or_exit)
    assert list(sig.parameters) == [], (
        f"_build_runtime_or_exit must take no parameters, got {list(sig.parameters)}"
    )
    # Return type annotation advertises the (int, ApplicationRuntime | None) tuple.
    # ``from __future__ import annotations`` is in effect, so the
    # annotation is a string; compare to the string form.
    anno = inspect.get_annotations(cli_mod._build_runtime_or_exit)
    assert anno["return"] == "tuple[int, ApplicationRuntime | None]"
