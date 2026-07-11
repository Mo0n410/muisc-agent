from __future__ import annotations

import argparse
import asyncio
import signal
import sys
import uuid

from app.music.player import PlayerError
from app.runtime import ApplicationRuntime, build_application_runtime

# Exit code for startup failures (mpv missing, db init, provider
# build, settings invalid, etc.). Distinct from EXIT_RUNTIME in
# FastAPI / voice_cli to keep the surface coherent.
EXIT_OK = 0
EXIT_STARTUP_ERROR = 2


HELP_TEXT = """可用命令：
  /help           显示此帮助
  /state          显示当前播放状态
  /new            创建新 session（保留 user_id 长期偏好）
  /quit           退出程序
直接输入文字即可与助手对话。"""


def _format_state(playback) -> str:
    if playback is None:
        return "当前播放状态未知。"
    track = playback.current_track
    if track is None:
        return f"当前没有正在播放的歌曲（音量 {playback.volume}）。"
    artists = ", ".join(track.artists) if track.artists else "未知歌手"
    return (
        f"状态：{playback.status}\n"
        f"当前：{track.name} - {artists}\n"
        f"队列：{len(playback.queue)} 首，当前序号 {playback.queue_index + 1 if playback.queue_index is not None else '-'}"
        f"\n音量：{playback.volume}"
    )


async def _build_runtime_or_exit() -> tuple[int, ApplicationRuntime | None]:
    """Build the application runtime.

    Returns ``(EXIT_OK, runtime)`` on success and
    ``(EXIT_STARTUP_ERROR, None)`` on any startup failure. The
    user-facing message is printed to stdout and **never** includes a
    Python traceback — the partial cleanup of provider/player is
    handled inside the factory itself.
    """
    try:
        runtime = await build_application_runtime()
    except Exception as exc:  # noqa: BLE001
        # No logger.exception / exc_info=True. The factory is
        # responsible for cleaning up any partially-constructed
        # resources; we only render the user-visible message.
        print(f"音乐助手启动失败：{exc}")
        return EXIT_STARTUP_ERROR, None
    return EXIT_OK, runtime


async def _run_cli(args: argparse.Namespace) -> int:
    code, runtime = await _build_runtime_or_exit()
    if code != EXIT_OK or runtime is None:
        return code

    orchestrator = runtime.orchestrator
    user_id = args.user_id
    session_id = args.session_id or f"s-{uuid.uuid4().hex[:8]}"

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _request_stop(*_: object) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            pass

    print("音乐助手已启动 (Ctrl+C 或 /quit 退出)")
    print(f"user_id = {user_id}")
    print(f"session_id = {session_id}")
    print("输入 /help 查看可用命令。\n")

    try:
        while not stop_event.is_set():
            try:
                line = await loop.run_in_executor(None, lambda: input("用户> "))
            except EOFError:
                break
            text = line.strip()
            if not text:
                continue
            if text == "/quit":
                break
            if text == "/help":
                print(HELP_TEXT)
                continue
            if text == "/new":
                session_id = f"s-{uuid.uuid4().hex[:8]}"
                print(f"已切换到新 session: {session_id}")
                continue
            if text == "/state":
                playback = await orchestrator.playback(session_id)
                print(_format_state(playback))
                continue

            try:
                response = await orchestrator.handle(user_id, session_id, text)
            except PlayerError as exc:
                print(f"播放器错误：{exc}")
                continue
            except Exception as exc:  # noqa: BLE001
                print(f"助手> 抱歉，处理请求时出错：{exc}")
                continue
            print(f"助手> {response.reply}")
    finally:
        await runtime.close()

    print("\n再见。")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Music assistant CLI")
    parser.add_argument("--user-id", default="default-user", help="user id")
    parser.add_argument("--session-id", default=None, help="session id (default: random)")
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
