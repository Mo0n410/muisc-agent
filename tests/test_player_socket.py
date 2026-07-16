from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from app.music.player import MAX_SOCKET_PATH_BYTES, MpvPlayer, PlayerError


class _RecordingProcess:
    """Stand-in for an mpv process used by the command-construction tests."""

    returncode: int | None = 0

    async def wait(self) -> int:  # pragma: no cover - never awaited in these tests
        return 0

    @property
    def stderr(self):  # pragma: no cover - never started
        return None


@pytest.fixture
def short_tmp_dir() -> Path:
    """Use a directory under /tmp so paths stay short enough for AF_UNIX.

    macOS gives pytest a tmp_path under /var/folders/.../T/pytest-... which is
    already >90 bytes; the MpvPlayer is required to refuse such long paths, so
    tests need a short alternative.
    """
    base = Path("/tmp/music-assistant-test")
    base.mkdir(parents=True, exist_ok=True)
    yield base
    # Don't delete on teardown — other tests may share the directory.


@pytest.fixture(autouse=True)
def _restore_counter():
    saved = dict(MpvPlayer._per_process_counter)
    try:
        yield
    finally:
        MpvPlayer._per_process_counter = saved


def test_default_socket_lives_in_tmp() -> None:
    player = MpvPlayer()
    sample = player._make_socket_path()
    assert str(sample).startswith("/tmp/")
    assert "ma-mpv" in sample.name


def test_socket_path_under_90_bytes() -> None:
    player = MpvPlayer()
    encoded = str(player._make_socket_path()).encode("utf-8")
    assert len(encoded) < MAX_SOCKET_PATH_BYTES


def test_custom_socket_dir_is_honoured(short_tmp_dir: Path) -> None:
    player = MpvPlayer(socket_dir=short_tmp_dir)
    sample = player._make_socket_path()
    assert sample.parent == short_tmp_dir


def test_overly_long_socket_dir_rejected() -> None:
    long_dir = Path("/" + "a" * 200)
    with pytest.raises(PlayerError) as exc_info:
        MpvPlayer(socket_dir=long_dir)
    assert "socket path too long" in str(exc_info.value)


def test_close_removes_socket_files(short_tmp_dir: Path) -> None:
    # Use a fresh subdir so we don't collide with leftover sockets.
    isolated = short_tmp_dir / "close-cleanup"
    if isolated.exists():
        shutil.rmtree(isolated)
    isolated.mkdir(parents=True, exist_ok=True)

    player = MpvPlayer(socket_dir=isolated)
    socket_path = player._make_socket_path()
    lock_path = socket_path.with_suffix(socket_path.suffix + ".lock")
    socket_path.write_text("")
    lock_path.write_text("")

    from app.music.player import _MpvProcess

    player._proc = _MpvProcess(
        process=_RecordingProcess(),  # type: ignore[arg-type]
        socket_path=socket_path,
        socket_path_lock_path=lock_path,
        reader_task=None,  # type: ignore[arg-type]
    )
    asyncio.run(player.close())
    assert not socket_path.exists()
    assert not lock_path.exists()


def test_command_args_use_input_ipc_server(
    short_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the IPC server flag is wired up without starting mpv."""
    captured: dict[str, object] = {}

    class _StubProcess:
        returncode = 0

        async def wait(self) -> int:
            return 0

        @property
        def stderr(self):
            # Match the real mpv contract: when stderr is None, _drain_stderr
            # returns immediately without reading anything.
            return None

    async def fake_exec(*cmd, **_kw):
        captured["cmd"] = list(cmd)
        return _StubProcess()

    # The stub mirrors the real MpvPlayer._drain_stderr signature exactly:
    # bound to the player (self), accepts a process, and returns None. Since
    # _StubProcess.stderr is None, the real body would early-return; the
    # stub does the same so no coroutine is left dangling.
    async def _drain_stderr_stub(self, process):  # noqa: ARG001
        return None

    player = MpvPlayer(socket_dir=short_tmp_dir)
    player._wait_for_socket = lambda _proc: asyncio.sleep(0)  # type: ignore[assignment]
    player._drain_stderr = _drain_stderr_stub.__get__(player)  # type: ignore[assignment]

    async def runner() -> None:
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        stale = player._make_socket_path()
        stale.write_text("stale")
        await player.play("http://example/audio.mp3", volume=40)

    asyncio.run(runner())

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    # URL is its own argv element — no shell string interpolation.
    assert cmd[-1] == "http://example/audio.mp3"
    ipc_flag = next(c for c in cmd if str(c).startswith("--input-ipc-server="))
    assert ipc_flag.endswith(".sock")


def test_command_args_route_music_pcm_to_an_injected_coordinator(
    short_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class _StubProcess:
        returncode = 0

        async def wait(self) -> int:
            return 0

        @property
        def stderr(self):
            return None

    async def fake_exec(*cmd, **_kw):
        captured["cmd"] = list(cmd)
        return _StubProcess()

    player = MpvPlayer(
        socket_dir=short_tmp_dir,
        pcm_output_path=short_tmp_dir / "music.pcm",
    )
    player._wait_for_socket = lambda _proc: asyncio.sleep(0)  # type: ignore[assignment]

    async def runner() -> None:
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        await player.play("http://example/audio.mp3", volume=40)

    asyncio.run(runner())

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert "--ao=pcm" in cmd
    assert f"--ao-pcm-file={short_tmp_dir / 'music.pcm'}" in cmd
    assert "--ao-pcm-waveheader=no" in cmd
    assert "--audio-samplerate=48000" in cmd
    assert "--audio-channels=stereo" in cmd
    assert "--audio-format=s16" in cmd


def test_no_shell_true_in_source() -> None:
    src = Path("app/music/player.py").read_text(encoding="utf-8")
    assert "shell=True" not in src
    assert "shell = True" not in src
    assert "os.system" not in src


def test_socket_dir_created_if_missing(short_tmp_dir: Path) -> None:
    target = short_tmp_dir / "nested" / "dir"
    if target.exists():
        shutil.rmtree(target)
    assert not target.exists()
    MpvPlayer(socket_dir=target)
    assert target.exists()
