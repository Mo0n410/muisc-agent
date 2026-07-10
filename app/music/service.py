from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from app.music.player import AudioPlayer, PlayerError
from app.music.provider import MusicProvider
from app.schemas import PlaybackStateDTO, TrackDTO

logger = logging.getLogger(__name__)


STATUS_IDLE = "idle"
STATUS_PLAYING = "playing"
STATUS_PAUSED = "paused"


@dataclass
class SessionMusicState:
    search_results: list[TrackDTO] = field(default_factory=list)
    queue: list[TrackDTO] = field(default_factory=list)
    queue_index: int | None = None
    status: str = STATUS_IDLE
    volume: int = 60
    last_error: str | None = None


@dataclass
class PlayResult:
    reply: str
    playback: PlaybackStateDTO
    tracks: list[TrackDTO] = field(default_factory=list)


class MusicService:
    """In-memory per-session playback state + orchestration over provider/player."""

    def __init__(
        self,
        provider: MusicProvider,
        player: AudioPlayer,
        default_volume: int = 60,
    ) -> None:
        self._provider = provider
        self._player = player
        self._default_volume = max(0, min(100, default_volume))
        self._states: dict[str, SessionMusicState] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._states_lock = asyncio.Lock()

    @property
    def provider_name(self) -> str:
        return self._provider.name

    async def _state_for(self, session_id: str) -> tuple[SessionMusicState, asyncio.Lock]:
        async with self._states_lock:
            state = self._states.get(session_id)
            lock = self._locks.get(session_id)
            if state is None:
                state = SessionMusicState(volume=self._default_volume)
                self._states[session_id] = state
            if lock is None:
                lock = asyncio.Lock()
                self._locks[session_id] = lock
            return state, lock

    async def _refresh_runtime_status(self, state: SessionMusicState) -> None:
        """Synchronise ``state.status`` with the actual player runtime.

        We synchronously ask the player what it is doing right now. A
        successful answer overwrites ``state.status`` (so a track that
        finished naturally is reflected as "idle"). When the player cannot
        report its status (transient IPC failure, PlayerError), we keep
        the previous status and just log a warning — we never let a
        temporary probe error turn a real "playing" session into "idle".
        """
        try:
            runtime = await self._player.get_status()
        except PlayerError as exc:
            logger.warning(
                "player.get_status failed; keeping previous status: %s", exc
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "player.get_status raised unexpectedly; keeping previous status: %s",
                exc,
            )
            return
        if runtime in (STATUS_IDLE, STATUS_PAUSED, STATUS_PLAYING):
            state.status = runtime

    async def search(self, session_id: str, query: str, limit: int) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            try:
                tracks = await self._provider.search(query, limit=limit)
            except Exception as exc:  # noqa: BLE001
                logger.warning("provider.search failed: %s", exc)
                state.last_error = str(exc)
                return PlayResult(
                    reply="音乐服务暂时不可用，请稍后再试。",
                    playback=self.snapshot(state),
                    tracks=[],
                )
            state.search_results = tracks
            state.last_error = None
            if not tracks:
                return PlayResult(
                    reply=f"没有找到与「{query}」相关的歌曲。",
                    playback=self.snapshot(state),
                    tracks=[],
                )
            lines = [f"{i + 1}. {t.name} - {', '.join(t.artists) or '未知歌手'}" for i, t in enumerate(tracks)]
            return PlayResult(
                reply="找到以下歌曲：\n" + "\n".join(lines),
                playback=self.snapshot(state),
                tracks=tracks,
            )

    async def play(
        self,
        session_id: str,
        *,
        query: str | None = None,
        index: int | None = None,
    ) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            # 1) explicit index from search results
            if index is not None:
                if not state.search_results:
                    return PlayResult(
                        reply="还没有搜索结果，请先告诉我你想听什么。",
                        playback=self.snapshot(state),
                    )
                if index < 0 or index >= len(state.search_results):
                    return PlayResult(
                        reply=f"当前搜索结果只有 {len(state.search_results)} 首，请输入 1～{len(state.search_results)} 之间的序号。",
                        playback=self.snapshot(state),
                    )
                return await self._play_track(state, state.search_results[index], rebuild_queue=True)

            # 2) query-based: try to match against recent results first
            if query:
                match = self._match_in_results(state, query)
                if match is not None:
                    return await self._play_track(state, match, rebuild_queue=True)

                # then try a real search
                try:
                    tracks = await self._provider.search(query, limit=10)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("provider.search failed during play: %s", exc)
                    return PlayResult(
                        reply="音乐服务暂时不可用，请稍后再试。",
                        playback=self.snapshot(state),
                    )

                if not tracks:
                    return PlayResult(
                        reply=f"没有找到与「{query}」相关的歌曲。",
                        playback=self.snapshot(state),
                    )
                # exact name match first
                exact = next((t for t in tracks if t.name.strip() == query.strip()), None)
                chosen = exact or tracks[0]
                state.search_results = tracks
                return await self._play_track(state, chosen, rebuild_queue=True)

            # 3) no query, no index: resume paused or replay current queue item
            if state.status == STATUS_PAUSED and state.queue and state.queue_index is not None:
                try:
                    await self._player.resume()
                    state.status = STATUS_PLAYING
                except PlayerError as exc:
                    return PlayResult(reply=str(exc), playback=self.snapshot(state))
                return PlayResult(
                    reply=f"已继续播放：{self._track_label(state.queue[state.queue_index])}",
                    playback=self.snapshot(state),
                )

            if state.queue and state.queue_index is not None:
                return await self._play_track(state, state.queue[state.queue_index], rebuild_queue=False)

            return PlayResult(
                reply="请先告诉我你想听什么，比如「搜索周杰伦」或「播放晴天」。",
                playback=self.snapshot(state),
            )

    async def pause(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if state.status != STATUS_PLAYING or state.queue_index is None:
                return PlayResult(
                    reply="当前没有正在播放的歌曲。",
                    playback=self.snapshot(state),
                )
            try:
                await self._player.pause()
            except PlayerError as exc:
                return PlayResult(reply=str(exc), playback=self.snapshot(state))
            state.status = STATUS_PAUSED
            track = state.queue[state.queue_index]
            return PlayResult(
                reply=f"已暂停：{self._track_label(track)}",
                playback=self.snapshot(state),
            )

    async def resume(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if state.status == STATUS_PAUSED:
                try:
                    await self._player.resume()
                except PlayerError as exc:
                    return PlayResult(reply=str(exc), playback=self.snapshot(state))
                state.status = STATUS_PLAYING
                track = state.queue[state.queue_index] if state.queue_index is not None else None
                return PlayResult(
                    reply=f"已继续播放：{self._track_label(track)}" if track else "已继续播放。",
                    playback=self.snapshot(state),
                )
            # IDLE (track finished naturally) or no queue: do NOT auto-restart
            # playback. Phase 1 explicitly does not implement auto-next.
            return PlayResult(
                reply="当前没有可继续的歌曲。",
                playback=self.snapshot(state),
            )

    async def next(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            if not state.queue or state.queue_index is None:
                return PlayResult(
                    reply="当前没有播放队列。",
                    playback=self.snapshot(state),
                )
            if state.queue_index >= len(state.queue) - 1:
                return PlayResult(
                    reply="已经是最后一首了。",
                    playback=self.snapshot(state),
                )
            state.queue_index += 1
            return await self._play_track(state, state.queue[state.queue_index], rebuild_queue=False)

    async def previous(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            if not state.queue or state.queue_index is None:
                return PlayResult(
                    reply="当前没有播放队列。",
                    playback=self.snapshot(state),
                )
            if state.queue_index <= 0:
                return PlayResult(
                    reply="已经是第一首了。",
                    playback=self.snapshot(state),
                )
            state.queue_index -= 1
            return await self._play_track(state, state.queue[state.queue_index], rebuild_queue=False)

    async def set_volume(self, session_id: str, volume: int) -> PlayResult:
        volume = max(0, min(100, int(volume)))
        state, lock = await self._state_for(session_id)
        async with lock:
            try:
                await self._player.set_volume(volume)
            except PlayerError as exc:
                return PlayResult(reply=str(exc), playback=self.snapshot(state))
            state.volume = volume
            return PlayResult(
                reply=f"音量已设置为 {volume}。",
                playback=self.snapshot(state),
            )

    async def now_playing(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            # Only IDLE means "nothing to report". When the track is paused
            # we still want to tell the user which song it is, and queue
            # / queue_index are not touched.
            if state.status == STATUS_IDLE:
                return PlayResult(
                    reply="当前没有正在播放的歌曲。",
                    playback=self.snapshot(state),
                )
            if state.queue_index is None or not state.queue:
                return PlayResult(
                    reply="当前没有正在播放的歌曲。",
                    playback=self.snapshot(state),
                )
            track = state.queue[state.queue_index]
            return PlayResult(
                reply=f"正在播放：{self._track_label(track)}（{self._status_label(state.status)}）",
                playback=self.snapshot(state),
            )

    async def show_queue(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if not state.queue:
                return PlayResult(
                    reply="当前播放队列为空。",
                    playback=self.snapshot(state),
                )
            lines: list[str] = []
            for i, track in enumerate(state.queue):
                marker = "▶" if i == state.queue_index else " "
                lines.append(f"{marker} {i + 1}. {self._track_label(track)}")
            return PlayResult(
                reply="当前播放队列：\n" + "\n".join(lines),
                playback=self.snapshot(state),
            )

    async def snapshot_dto(self, session_id: str) -> PlaybackStateDTO:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            return self.snapshot(state)

    # ----------------------------------------------------------------- helpers

    def snapshot(self, state: SessionMusicState) -> PlaybackStateDTO:
        current = None
        if state.queue_index is not None and 0 <= state.queue_index < len(state.queue):
            current = state.queue[state.queue_index]
        return PlaybackStateDTO(
            status=state.status,
            current_track=current,
            queue=list(state.queue),
            queue_index=state.queue_index,
            volume=state.volume,
        )

    async def _play_track(
        self,
        state: SessionMusicState,
        track: TrackDTO,
        *,
        rebuild_queue: bool,
    ) -> PlayResult:
        url = track.playable_url
        if not url:
            try:
                url = await self._provider.get_playable_url(track.id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("provider.get_playable_url failed: %s", exc)
                return PlayResult(
                    reply="音乐服务暂时不可用，请稍后再试。",
                    playback=self.snapshot(state),
                )
            if url:
                track = track.model_copy(update={"playable_url": url})
        if not url:
            return PlayResult(
                reply=f"「{track.name}」当前不可播放。",
                playback=self.snapshot(state),
            )

        if rebuild_queue:
            queue = list(state.search_results) if state.search_results else [track]
            try:
                idx = next(i for i, t in enumerate(queue) if t.id == track.id)
            except StopIteration:
                idx = 0
            state.queue = queue
            state.queue_index = idx
        else:
            if state.queue_index is None or not state.queue:
                state.queue = [track]
                state.queue_index = 0
            elif state.queue_index >= len(state.queue):
                state.queue_index = len(state.queue) - 1

        try:
            await self._player.play(url, state.volume)
        except PlayerError as exc:
            return PlayResult(reply=str(exc), playback=self.snapshot(state))
        except Exception as exc:  # noqa: BLE001
            logger.warning("player.play raised: %s", exc)
            return PlayResult(
                reply="本地播放器启动失败，请确认已安装 mpv。",
                playback=self.snapshot(state),
            )
        state.status = STATUS_PLAYING
        return PlayResult(
            reply=f"正在播放：{self._track_label(track)}",
            playback=self.snapshot(state),
        )

    @staticmethod
    def _match_in_results(state: SessionMusicState, query: str) -> TrackDTO | None:
        q = query.strip().lower()
        if not q:
            return None
        for track in state.search_results:
            if q == track.name.lower() or q in track.name.lower():
                return track
            for artist in track.artists:
                if q in artist.lower():
                    return track
        return None

    @staticmethod
    def _track_label(track: TrackDTO | None) -> str:
        if track is None:
            return ""
        artists = ", ".join(track.artists) if track.artists else "未知歌手"
        return f"{track.name} - {artists}"

    @staticmethod
    def _status_label(status: str) -> str:
        return {
            STATUS_PLAYING: "播放中",
            STATUS_PAUSED: "已暂停",
            STATUS_IDLE: "空闲",
        }.get(status, status)
