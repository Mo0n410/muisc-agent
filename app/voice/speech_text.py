"""Prepare concise, pronunciation-friendly text for streaming TTS.

The terminal must retain the complete response, but reading a numbered list,
visual punctuation, or a long artist list verbatim adds latency and sounds
awkward.  This module creates a *speech-only* rendering: it never changes the
business response stored or printed by the application.
"""

from __future__ import annotations

import re

_LIST_ITEM_RE = re.compile(r"(?m)^\s*\d+[.、]\s+.+$")
_RECOMMENDATION_RE = re.compile(
    r"^我推荐\s*《(?P<title>[^》]+)》\s*(?:[-—–]\s*.+?)?，?\s*需要(?:直接)?播放吗[？?]?$"
)
_RECOMMENDATION_PLAIN_RE = re.compile(
    r"^我推荐\s*(?P<title>.+?)\s*(?:[-—–]\s*.+?)?，?\s*需要(?:直接)?播放吗[？?]?$"
)
_PLAYING_RE = re.compile(r"^正在播放[：:]\s*(.+?)(?:\s*[-—–]\s*.+)?(?:（.*?）)?[。！!?]?$", re.S)
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def prepare_speech_text(reply: str, *, max_chars: int = 200) -> str:
    """Return a short TTS rendering of an assistant reply.

    ``reply`` itself is deliberately untouched.  The transformation only
    applies to the audio path and prioritises actionable information:

    * numbered search/recommendation lists become a short selection prompt;
    * playing/recommendation notices retain the song title, not long artists;
    * visual markup and emoji are removed without changing song-language text;
    * overly long conversational replies end at a natural sentence boundary.
    """
    if max_chars < 1:
        return ""

    text = _compact_structured_reply((reply or "").strip())
    text = _normalise_for_speech(text)
    return _truncate_at_sentence_boundary(text, max_chars)


def _compact_structured_reply(text: str) -> str:
    items = _LIST_ITEM_RE.findall(text)
    if len(items) >= 2:
        if text.startswith("找到以下歌曲"):
            return f"找到 {len(items)} 首歌曲，请说播放第几首。"
        if text.startswith("我为你推荐以下歌曲"):
            return f"为你推荐 {len(items)} 首歌，请说播放第几首。"
        if text.startswith("当前播放队列"):
            return f"当前队列有 {len(items)} 首歌。"
        if text.startswith("最近播放"):
            return f"已显示最近播放的 {len(items)} 首歌。"

    recommendation = _RECOMMENDATION_RE.match(text) or _RECOMMENDATION_PLAIN_RE.match(text)
    if recommendation:
        return f"推荐《{recommendation.group('title').strip()}》，需要播放吗？"

    playing = _PLAYING_RE.match(text)
    if playing:
        return f"正在播放 {playing.group(1).strip()}。"

    return text


def _normalise_for_speech(text: str) -> str:
    """Remove visual noise while preserving multilingual song names."""
    # Parenthesised release metadata (for example ``(Live)``) has little
    # value in a spoken playback acknowledgement and commonly makes mixed
    # language titles sound choppy.
    text = re.sub(r"\s*[（(][^（）()]{0,40}[）)]", "", text)
    text = _EMOJI_RE.sub("", text)
    text = text.translate(
        str.maketrans(
            {
                "《": "",
                "》": "",
                "「": "",
                "」": "",
                "“": "",
                "”": "",
                "\"": "",
                "：": "，",
                ":": "，",
                "—": "，",
                "–": "，",
                "·": "，",
            }
        )
    )
    # Separate Chinese and English word boundaries, but retain original
    # casing. MiniMax is responsible for natural Chinese-English mixed speech.
    text = re.sub(r"(?<=[\u3400-\u9fff])(?=[A-Za-z])", " ", text)
    text = re.sub(r"(?<=[A-Za-z])(?=[\u3400-\u9fff])", " ", text)
    text = re.sub(r"(?<=[\u3400-\u9fff])(?=[\u3040-\u30ff\u31f0-\u31ff\uac00-\ud7af])", " ", text)
    text = re.sub(r"(?<=[\u3040-\u30ff\u31f0-\u31ff\uac00-\ud7af])(?=[\u3400-\u9fff])", " ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    text = re.sub(r"\s*([，。！？])\s*", r"\1", text)
    text = re.sub(r"，{2,}", "，", text)
    return text


def _truncate_at_sentence_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text

    prefix = text[:max_chars].rstrip("，、；： ")
    boundary = max(prefix.rfind(mark) for mark in "。！？；，")
    if boundary >= max(8, max_chars // 2):
        prefix = prefix[: boundary + 1]
    if not prefix.endswith(("。", "！", "？")):
        prefix += "。"
    return prefix
