from __future__ import annotations

import abc
import asyncio
import json
import logging
import os
import secrets
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# macOS / most Linuxes cap AF_UNIX sun_path at 104 bytes; the path itself must
# be safely below that. We refuse to even attempt starting mpv when the resolved
# socket path would be too long, so failures surface synchronously.
DEFAULT_SOCKET_DIR = Path("/tmp")
MAX_SOCKET_PATH_BYTES = 90
_COUNTER_LOCK: asyncio.Lock | None = None


def _get_counter_lock() -> asyncio.Lock:
    global _COUNTER_LOCK
    if _COUNTER_LOCK is None:
        _COUNTER_LOCK = asyncio.Lock()
    return _COUNTER_LOCK


class PlayerError(RuntimeError):
    """Raised when the local audio player cannot fulfil a request."""


class AudioPlayer(abc.ABC):
    @abc.abstractmethod
    async def play(self, url: str, volume: int) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def pause(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def resume(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def stop(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def set_volume(self, volume: int) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class FakePlayer(AudioPlayer):
    """In-memory recorder used by tests."""

    def __init__(self) -> None:
        self.actions: list[tuple[str, dict[str, Any]]] = []
        self._is_paused = False
        self._current_url: str | None = None

    async def play(self, url: str, volume: int) -> None:
        self.actions.append(("play", {"url": url, "volume": volume}))
        self._current_url = url
        self._is_paused = False

    async def pause(self) -> None:
        self.actions.append(("pause", {}))
        self._is_paused = True

    async def resume(self) -> None:
        self.actions.append(("resume", {}))
        self._is_paused = False

    async def stop(self) -> None:
        self.actions.append(("stop", {}))
        self._current_url = None
        self._is_paused = False

    async def set_volume(self, volume: int) -> None:
        self.actions.append(("set_volume", {"volume": volume}))

    async def close(self) -> None:
        self.actions.append(("close", {}))

    @property
    def current_url(self) -> str | None:
        return self._current_url

    @property
    def is_paused(self) -> bool:
        return self._is_paused


@dataclass
class _MpvProcess:
    process: asyncio.subprocess.Process
    socket_path: Path
    socket_path_lock_path: Path
    reader_task: asyncio.Task[None]
    is_paused: bool = False
    current_url: str | None = None
    current_volume: int = 60
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class MpvPlayer(AudioPlayer):
    """mpv-based audio player using JSON IPC over a Unix socket.

    Socket paths default to ``/tmp/ma-mpv-<pid>-<suffix>.sock`` so that the
    resolved AF_UNIX path stays well under the 104-byte macOS / Linux limit.
    The directory can be overridden via ``socket_dir`` (or the
    ``MPV_SOCKET_DIR`` env var consumed by the application factory). The
    resolved path is checked eagerly — too-long paths raise PlayerError
    immediately instead of failing on mpv IPC connect timeout.
    """

    _per_process_counter: dict[int, int] = {}

    def __init__(
        self,
        mpv_binary: str = "mpv",
        idle_timeout_seconds: float = 30.0,
        socket_dir: Path | None = None,
    ) -> None:
        self._mpv_binary = mpv_binary
        self._idle_timeout_seconds = idle_timeout_seconds
        self._socket_dir = Path(socket_dir) if socket_dir is not None else DEFAULT_SOCKET_DIR
        # Reserve a prefix once so the first play() call doesn't recompute it.
        self._socket_prefix = f"ma-mpv-{os.getpid()}-{secrets.token_hex(4)}"
        # Length-validate BEFORE mkdir so we don't try to create a directory
        # on a path that obviously can't be used.
        self._validate_socket_prefix()
        self._socket_dir.mkdir(parents=True, exist_ok=True)
        # Resolve mpv binary eagerly so misconfiguration surfaces immediately.
        self._mpv_path = self._resolve_mpv()
        self._proc: _MpvProcess | None = None
        self._start_lock = asyncio.Lock()

    def _validate_socket_prefix(self) -> None:
        sample = self._socket_dir / f"{self._socket_prefix}.sock"
        encoded = str(sample).encode("utf-8")
        if len(encoded) >= MAX_SOCKET_PATH_BYTES:
            raise PlayerError(
                f"mpv IPC socket path too long ({len(encoded)} bytes): {sample}. "
                f"Set MPV_SOCKET_DIR to a shorter directory."
            )

    async def play(self, url: str, volume: int) -> None:
        if not url:
            raise PlayerError("empty playable url")
        volume = max(0, min(100, int(volume)))
        await self._restart_with(url, volume)

    async def pause(self) -> None:
        proc = self._ensure_proc()
        await self._send_command(proc, ["set_property", "pause", True])
        proc.is_paused = True

    async def resume(self) -> None:
        proc = self._ensure_proc()
        await self._send_command(proc, ["set_property", "pause", False])
        proc.is_paused = False

    async def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            await self._send_command(proc, ["quit"])
        except (PlayerError, OSError):
            # The IPC socket may already be gone (mpv crashed, test cleanup),
            # or simply unreadable. We still want to tear down the process.
            pass
        finally:
            await self._cleanup_proc()

    async def set_volume(self, volume: int) -> None:
        volume = max(0, min(100, int(volume)))
        proc = self._proc
        if proc is None:
            return
        await self._send_command(proc, ["set_property", "volume", volume])
        proc.current_volume = volume

    async def close(self) -> None:
        await self.stop()

    # ------------------------------------------------------------------ internals

    def _resolve_mpv(self) -> str:
        path = shutil.which(self._mpv_binary) or shutil.which(self._mpv_binary + ".exe")
        if path is None:
            raise PlayerError(
                f"未找到 mpv ({self._mpv_binary})，请先执行 brew install mpv"
            )
        return path

    async def _restart_with(self, url: str, volume: int) -> None:
        await self.stop()
        socket_path = self._make_socket_path()
        socket_path_lock_path = socket_path.with_suffix(socket_path.suffix + ".lock")
        self._cleanup_stale_socket(socket_path, socket_path_lock_path)
        command = [
            self._mpv_path,
            "--no-video",
            "--no-terminal",
            "--idle=yes",
            "--force-window=no",
            f"--volume={volume}",
            f"--input-ipc-server={socket_path}",
            url,
        ]
        logger.info("starting mpv: %s", command[0])
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        proc = _MpvProcess(
            process=process,
            socket_path=socket_path,
            socket_path_lock_path=socket_path_lock_path,
            reader_task=None,  # type: ignore[assignment]
            current_url=url,
            current_volume=volume,
        )
        self._proc = proc
        # Wait for socket to appear, then start the drain task.
        await self._wait_for_socket(proc)
        proc.reader_task = asyncio.create_task(self._drain_stderr(process))

    def _make_socket_path(self) -> Path:
        # Append a monotonically increasing suffix so concurrent MpvPlayer
        # instances in the same process don't collide, while keeping the path
        # short. The prefix was length-checked in __init__.
        _get_counter_lock()  # ensure lock is initialised
        counter = self._per_process_counter.get(os.getpid(), 0) + 1
        self._per_process_counter[os.getpid()] = counter
        return self._socket_dir / f"{self._socket_prefix}-{counter}.sock"

    @staticmethod
    def _cleanup_stale_socket(socket_path: Path, lock_path: Path) -> None:
        for stale in (socket_path, lock_path):
            try:
                if stale.exists() or stale.is_symlink():
                    stale.unlink()
            except FileNotFoundError:
                pass

    async def _wait_for_socket(self, proc: _MpvProcess, timeout: float = 5.0) -> None:
        deadline = asyncio.get_event_loop().time() + timeout
        while True:
            if proc.process.returncode is not None:
                raise PlayerError("mpv exited before opening the IPC socket")
            if proc.socket_path.exists():
                return
            if asyncio.get_event_loop().time() > deadline:
                raise PlayerError("timed out waiting for mpv IPC socket")
            await asyncio.sleep(0.05)

    async def _drain_stderr(self, process: asyncio.subprocess.Process) -> None:
        if process.stderr is None:
            return
        try:
            while True:
                chunk = await process.stderr.read(1024)
                if not chunk:
                    return
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            return

    def _ensure_proc(self) -> _MpvProcess:
        proc = self._proc
        if proc is None or proc.process.returncode is not None:
            raise PlayerError("没有正在播放的歌曲")
        return proc

    async def _send_command(self, proc: _MpvProcess, command: list[Any]) -> dict[str, Any]:
        # Lazy connect to the Unix socket.
        reader, writer = await asyncio.open_unix_connection(str(proc.socket_path))
        try:
            async with proc.write_lock:
                payload = json.dumps({"command": command}).encode("utf-8") + b"\n"
                writer.write(payload)
                await writer.drain()
                line = await reader.readline()
                if not line:
                    raise PlayerError("mpv IPC closed unexpectedly")
                response = json.loads(line.decode("utf-8").strip() or "{}")
                if response.get("error") not in (None, "success"):
                    raise PlayerError(f"mpv returned error: {response['error']}")
                return response
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass

    async def _cleanup_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.reader_task is not None:
            proc.reader_task.cancel()
        if proc.process.returncode is None:
            try:
                proc.process.terminate()
                await asyncio.wait_for(proc.process.wait(), timeout=2.0)
            except (TimeoutError, ProcessLookupError):
                try:
                    proc.process.kill()
                except ProcessLookupError:
                    pass
        for path in (proc.socket_path, proc.socket_path_lock_path):
            try:
                if path.exists():
                    path.unlink()
            except FileNotFoundError:
                pass
