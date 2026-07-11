"""Lightweight playback-state formatter shared by the text CLI and the
voice CLI.

The module is intentionally stdlib-only — it does not import
``app.voice`` / numpy / FunASR — so it stays importable in a phase-1
environment without the optional voice extras installed.
"""


def format_playback_state(playback) -> str:
    """Render a user-facing Chinese summary of the current playback.

    ``playback`` follows the shape produced by
    :meth:`app.music.service.MusicService.snapshot_dto`: it may be
    ``None`` (unknown state) or an object with the ``PlaybackStateDTO``
    fields ``status``, ``current_track``, ``queue``, ``queue_index``,
    and ``volume``.
    """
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
