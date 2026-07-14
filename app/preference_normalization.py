"""Conservative normalization for explicitly saved music preferences."""

from __future__ import annotations

import re

# These terms are deliberately shared by routing and persistence repair.  A
# spoken filler is stripped only when the remaining value still identifies a
# known genre, never from arbitrary artist / song names.
GENRE_KEYWORDS: tuple[str, ...] = (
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
    "r&b",
    "jazz",
    "rock",
    "pop",
)

# Examples: "听点摇滚", "爱听些民谣", "喜欢一点电子".  The router has
# already removed the "喜欢听" portion; this expression only handles the
# remaining conversational quantity/filler word.
_SPOKEN_GENRE_FILLER = re.compile(
    r"^(?:来)?(?:一点点|一点儿|一点|点儿|点点|一些|点|些)\s*"
)
_GENRE_RECOMMENDATION_TAIL = re.compile(
    r"^(?P<value>.+?)(?:[，,。；;：:\s]+(?:给我|帮我|请|麻烦)?\s*"
    r"(?:推荐|安利|有什么).*)$"
)


def is_genre_value(value: str) -> bool:
    """Return whether a value contains one of the supported genre terms."""
    lowered = value.casefold()
    return any(keyword in lowered for keyword in GENRE_KEYWORDS)


def normalize_preference_value(value: str) -> str:
    """Remove a leading spoken quantity word only from genre preferences.

    This converts ``点摇滚`` to ``摇滚`` while leaving arbitrary names such as
    ``一点周杰伦`` untouched.  The latter may be unusual wording, but changing
    a name without a reliable genre signal would be more harmful than keeping
    it verbatim.
    """
    cleaned = value.strip()
    candidate = _SPOKEN_GENRE_FILLER.sub("", cleaned).strip()
    if candidate and candidate != cleaned and is_genre_value(candidate):
        cleaned = candidate

    # Repair old rows that were captured before compound preference requests
    # were split, e.g. "民谣，给我推荐几首".  This is gated by genre
    # recognition, so a free-form artist/title preference is not truncated.
    tail_match = _GENRE_RECOMMENDATION_TAIL.match(cleaned)
    if tail_match:
        candidate = tail_match.group("value").strip()
        if is_genre_value(candidate):
            return candidate
    return cleaned
