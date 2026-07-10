from __future__ import annotations

import argparse
import asyncio
import signal
import sys
import uuid

from app.config import get_settings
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

HELP_TEXT = """可用命令：
  /help           显示此帮助
  /state          显示当前播放状态
  /new            创建新 session（保留 user_id 长期偏好）
  /quit           退出程序
直接输入文字即可与助手对话。"""


def _build_orchestrator() -> tuple[Orchestrator, AudioPlayer]:
    settings = get_settings()
    db = Database(settings.database_absolute_path())
    db.initialize()

    provider = build_music_provider(settings)
    backend = (settings.player_backend or "mpv").lower()
    if backend == "mpv":
        player: AudioPlayer = MpvPlayer(mpv_binary=settings.mpv_binary)
    else:
        raise RuntimeError(f"unsupported player backend: {backend}")

    if (settings.llm_provider or "gemini").lower() == "gemini":
        llm: ChatLLM = GeminiChatLLM(api_key=settings.gemini_api_key, model=settings.gemini_model)
    else:
        llm = FakeChatLLM()

    service = MusicService(provider=provider, player=player, default_volume=settings.default_volume)
    orchestrator = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=llm,
        max_context_messages=settings.max_context_messages,
        max_preferences=20,
    )
    return orchestrator, player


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


async def _run_cli(args: argparse.Namespace) -> int:
    orchestrator, player = _build_orchestrator()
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
        try:
            await player.close()
        except Exception:  # noqa: BLE001
            pass

    print("\n再见。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Music assistant CLI")
    parser.add_argument("--user-id", default="default-user", help="user id")
    parser.add_argument("--session-id", default=None, help="session id (default: random)")
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
