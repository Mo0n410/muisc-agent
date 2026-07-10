from __future__ import annotations

import re

from app.schemas import Intent, IntentType

_CN_ORDINALS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

# Words that should not collide with a bare "play this track" heuristic.
_PLAY_COMMAND_PREFIXES = ("播放",)
_RESUME_KEYWORDS = ("继续播放", "恢复播放", "继续")
_PAUSE_KEYWORDS = ("暂停", "停一下")
_NOW_PLAYING_KEYWORDS = ("现在播放什么", "正在播放什么", "当前歌曲")
_QUEUE_KEYWORDS = ("播放列表", "当前队列", "播放队列")
_NEXT_KEYWORDS = ("下一首", "切下一首")
_PREVIOUS_KEYWORDS = ("上一首", "切上一首")


def parse_ordinal(text: str) -> int | None:
    """Map a user-facing ordinal like 第二首 / 第2首 to a 0-based index.

    Returns None when no ordinal is present or the value is invalid.
    """
    match = re.search(r"第\s*(\d+)\s*首", text)
    if match:
        value = int(match.group(1))
        if value <= 0:
            return None
        return value - 1

    match = re.search(r"第\s*([一二三四五六七八九十])\s*首", text)
    if match:
        return _CN_ORDINALS[match.group(1)] - 1

    return None


def _extract_after(text: str, marker_regex: str) -> str | None:
    pattern = re.compile(marker_regex)
    match = pattern.search(text)
    if match is None:
        return None
    return text[match.end():].strip() or None


def _kind_from_text(value: str) -> str:
    """Heuristic: identify if the preference value is an artist, a genre, or general.

    This is intentionally conservative — when we cannot tell we return "general".
    """
    genre_keywords = (
        "摇滚",
        "爵士",
        "古典",
        "流行",
        "民谣",
        "电子",
        "嘻哈",
        "说唱",
        "蓝调",
        "乡村",
        "金属",
        "朋克",
        "R&B",
        "r&b",
        "jazz",
        "rock",
        "pop",
    )
    lowered = value.lower()
    if any(g.lower() in lowered for g in genre_keywords):
        return "genre"
    # heuristic: a real Chinese/English artist name is usually 2-4 chars; we don't
    # have a database here, so we let anything else default to "general".
    return "general"


class IntentRouter:
    """Rule-first intent router. Does not call the LLM."""

    def route(self, text: str) -> Intent:
        normalized = text.strip()

        # 1) Dislike preferences first so "我不喜欢 X" isn't misread as chat.
        if "我不喜欢" in normalized or "不爱听" in normalized:
            value = _extract_after(normalized, r"(我不喜欢|不爱听)")
            if value:
                return Intent(
                    type=IntentType.REMEMBER_PREFERENCE,
                    preference_kind=_kind_from_text(value),
                    preference_value=value,
                    preference_sentiment="dislike",
                    raw_text=text,
                )

        # 2) Like preferences, including the "记住" prefix variant.
        if "我喜欢" in normalized or "记住我喜欢" in normalized or re.search(
            r"记住.*?我喜欢", normalized
        ):
            value = _extract_after(normalized, r"(记住.*?)?我喜欢")
            if value:
                return Intent(
                    type=IntentType.REMEMBER_PREFERENCE,
                    preference_kind=_kind_from_text(value),
                    preference_value=value,
                    preference_sentiment="like",
                    raw_text=text,
                )

        # 3) Volume control.
        volume_match = re.search(r"音量.*?(\d{1,3})", normalized)
        if volume_match:
            raw_value = int(volume_match.group(1))
            if 0 <= raw_value <= 100:
                return Intent(
                    type=IntentType.SET_VOLUME,
                    volume=raw_value,
                    raw_text=text,
                )
            return Intent(
                type=IntentType.SET_VOLUME,
                volume=None,
                confidence=1.0,
                raw_text=text,
            )

        # 4) Resume must be checked before generic "play", and pause before resume.
        if any(word in normalized for word in _PAUSE_KEYWORDS):
            return Intent(type=IntentType.PAUSE, raw_text=text)

        if any(word in normalized for word in _RESUME_KEYWORDS):
            return Intent(type=IntentType.RESUME, raw_text=text)

        if any(word in normalized for word in _NEXT_KEYWORDS):
            return Intent(type=IntentType.NEXT, raw_text=text)

        if any(word in normalized for word in _PREVIOUS_KEYWORDS):
            return Intent(type=IntentType.PREVIOUS, raw_text=text)

        if any(word in normalized for word in _NOW_PLAYING_KEYWORDS):
            return Intent(type=IntentType.NOW_PLAYING, raw_text=text)

        if any(word in normalized for word in _QUEUE_KEYWORDS):
            return Intent(type=IntentType.SHOW_QUEUE, raw_text=text)

        # 5) Search prefixes (search/找一下/帮我找/搜一下).
        search_match = re.match(r"^(搜索|搜一下|找一下|帮我找)\s*(.+)$", normalized)
        if search_match:
            return Intent(
                type=IntentType.SEARCH_MUSIC,
                query=search_match.group(2).strip(),
                raw_text=text,
            )

        # 6) Generic "play" — last among playback-related rules so that
        # "继续播放" / "暂停" / "下一首" already matched above.
        if normalized.startswith(_PLAY_COMMAND_PREFIXES):
            remainder = normalized[len(_PLAY_COMMAND_PREFIXES[0]):].strip()
            ordinal = parse_ordinal(remainder)
            if remainder and ordinal is not None:
                # "播放第二首" -> PLAY with explicit index, no leftover query.
                return Intent(
                    type=IntentType.PLAY,
                    index=ordinal,
                    query=None,
                    raw_text=text,
                )
            return Intent(
                type=IntentType.PLAY,
                query=remainder or None,
                index=ordinal,
                raw_text=text,
            )

        # 7) Otherwise treat as chat.
        return Intent(
            type=IntentType.CHAT,
            confidence=0.8,
            raw_text=text,
        )
