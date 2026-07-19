from __future__ import annotations

import re
from typing import Any

from app.llm.base import ChatLLM, MusicToolCall, MusicToolResponse


class FakeChatLLM(ChatLLM):
    """Deterministic LLM used by tests and the default mock LLM provider.

    Echoes a structured answer that uses preferences if they are present.
    """

    def __init__(self, canned_reply: str | None = None) -> None:
        self._canned_reply = canned_reply
        self.calls: list[dict[str, object]] = []

    async def chat(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
    ) -> str:
        self.calls.append(
            {
                "user_text": user_text,
                "history": list(history),
                "preferences": list(preferences),
            }
        )
        if self._canned_reply is not None:
            return self._canned_reply
        likes = [p for p in preferences if p.get("sentiment") == "like"]
        if likes:
            joined = "、".join(p["value"] for p in likes[:3])
            return f"好的，了解到你喜欢{joined}。"
        return "我在这里陪着你，想听点什么？"

    async def music_tool_call(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        playback: dict[str, Any],
    ) -> MusicToolResponse:
        del playback
        normalized = re.sub(r"\s+", "", user_text).strip("，。！？!? ")
        if normalized.startswith(("换一首", "换首歌", "换首", "换个歌", "换歌")) or re.fullmatch(
            r"来一首类似刚才那首(?:的(?:歌)?)?", normalized
        ):
            reply = await self.chat(user_text, history, preferences)
            titles = re.findall(r"《([^》]+)》", reply)
            if titles:
                title = titles[-1]
                return MusicToolResponse(
                    tool_call=MusicToolCall(
                        name="play_song",
                        arguments={"query": title, "track_name": title},
                    )
                )
            return MusicToolResponse(text=reply)
        match = re.match(
            r"^(?:播放|给我放|帮我放|放(?:一|1)?首?|来(?:点|一|1)?首?)(?P<value>.+)$",
            normalized,
        )
        if match is not None:
            value = match.group("value")
            if normalized.startswith("来点"):
                return MusicToolResponse(
                    tool_call=MusicToolCall(
                        name="play_artist", arguments={"artist": value}
                    )
                )
            generic_artist = re.fullmatch(r"(?P<artist>.+)的(?:歌|歌曲|音乐|作品)", value)
            if generic_artist is not None:
                return MusicToolResponse(
                    tool_call=MusicToolCall(
                        name="play_artist",
                        arguments={"artist": generic_artist.group("artist")},
                    )
                )
            artist_title = re.fullmatch(r"(?P<artist>[^的]+)的(?P<title>[^的]+)", value)
            if artist_title is not None:
                return MusicToolResponse(
                    tool_call=MusicToolCall(
                        name="play_song",
                        arguments={
                            "query": value,
                            "artist": artist_title.group("artist"),
                            "track_name": artist_title.group("title"),
                        },
                    )
                )
            return MusicToolResponse(
                tool_call=MusicToolCall(
                    name="play_song", arguments={"query": value, "track_name": value}
                )
            )
        return MusicToolResponse(text=await self.chat(user_text, history, preferences))
