from __future__ import annotations

import re

from app.preference_normalization import is_genre_value, normalize_preference_value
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

# Play commands. Strong prefixes ("播放" / "给我放" / "帮我放")
# always enter PLAY. The single-character prefixes "放" / "来" only
# enter PLAY when the remainder is an ordinal, a quantifier, or — for
# "放" only — a single bridge space plus a query. This keeps "放心" /
# "放假" / "来不及" / "来日方长" out of PLAY.
_PLAY_STRONG_PREFIXES = ("播放", "给我放", "帮我放")
_PLAY_ORDINAL_FULLMATCH = re.compile(
    r"^第\s*(\d+|[一二三四五六七八九十])\s*首$"
)
# Ordinal followed by an interrogative tail — "播放第二首是谁唱的" /
# "播放第三首叫什么" — must NOT enter PLAY. Whole-sentence match only,
# so real song names containing "谁" / "什么" stay safe.
_PLAY_ORDINAL_QUESTION_RE = re.compile(
    r"^第\s*(\d+|[一二三四五六七八九十])\s*首\s*"
    r"(?:是谁唱的|谁唱的|叫什么|是什么歌|怎么样|好听吗|好听么)"
    r"[？?。！!]*$"
)
# Quantifier at the start of the remainder. The 2-char variants
# carry a negative lookahead so real song names like "一点点" / "一点点"
# are not eaten.
_PLAY_QUANTIFIER_RE = re.compile(
    r"^\s*(?:"
    r"一首(?![\s\u3000]*[首点])"
    r"|"
    r"一点(?![\s\u3000]*[首点])"
    r"|"
    r"首"
    r"|"
    r"点"
    r")\s*"
)
_RESUME_KEYWORDS = ("继续播放", "恢复播放", "继续")
_PAUSE_KEYWORDS = ("暂停", "停一下")
_NOW_PLAYING_KEYWORDS = ("现在播放什么", "正在播放什么", "当前歌曲")
_QUEUE_KEYWORDS = ("播放列表", "当前队列", "播放队列")
_HISTORY_KEYWORDS = (
    "播放历史",
    "播放记录",
    "播放记录查询",
    "查询播放记录",
    "查看播放记录",
    "最近播放",
    "听过什么",
    "我听过的歌",
)
_PLAYBACK_STATS_KEYWORDS = (
    "播放统计",
    "听歌统计",
    "最常听的歌手",
    "最常听歌手",
    "我最常听谁",
    "我常听什么歌",
    "我最常听的歌",
)

# Exact, explicit queries for preferences the user previously chose to save.
# These must remain separate from open-ended recommendation requests so a
# temporary listening request is never mistaken for durable memory.
_PREFERENCE_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:你)?记得我喜欢什么(?:吗)?$"),
    re.compile(r"^我喜欢什么(?:吗)?$"),
    re.compile(r"^(?:你)?记得我的偏好(?:是什么)?(?:吗)?$"),
    re.compile(r"^我的偏好(?:是什么)?(?:吗)?$"),
    re.compile(r"^我(?:保存的|记住的)偏好(?:是什么)?(?:吗)?$"),
    re.compile(r"^(?:查询|查看)(?:我的)?(?:喜好|偏好)$"),
)
_NEXT_KEYWORDS = ("下一首", "切下一首")
_PREVIOUS_KEYWORDS = ("上一首", "切上一首")

# Question words that strongly suggest the sentence is a *question about* a
# preference, not an explicit statement of one. We deliberately do NOT use
# single-character pronouns ("哪", "几") as substring markers — that would
# reject legitimate names like "哪吒" / "几米" / "五月天". Instead we only
# treat values as "question values" when they are *purely* interrogative:
#
#   * the whole value is one of the standalone pronouns (谁 / 什么)
#   * the whole value matches a clearly interrogative structure
#     (哪个 / 哪一位 / 哪一首 / 哪些 + noun, 几 + measure word, 多少, …)
#
# This list must be a *whole-value* list, never a substring bag.
_QUESTION_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^谁[吗的]?$"),
    re.compile(r"^什么[啊呢吗]?$"),
    re.compile(r"^哪(?:个|一位|一首|一支|一部|一家|一些|些)$"),
    # "哪个歌手" / "哪首歌" / "哪支乐队" etc. — quantifier and noun glued together.
    re.compile(r"^哪个(?:歌手|明星|乐队|歌|歌曲|演员)$"),
    re.compile(r"^哪一首$"),
    re.compile(r"^哪一支$"),
    re.compile(r"^哪一部$"),
    re.compile(r"^哪些(?:歌手|明星|乐队|歌|歌曲|演员)?$"),
    re.compile(r"^几(?:首|个|位|支|部|家|种|次)?(?:歌|歌曲|歌手|明星|乐队|演员)?$"),
    re.compile(r"^多少(?:首|个|位|支|部|家|种|次)?(?:歌|歌曲|歌手|明星|乐队|演员)?$"),
    # "什么乐队" / "什么歌" — "什么" + any noun, treated as ambiguous.
    re.compile(r"^什么(?:乐队|歌手|歌|歌曲|明星|演员|专辑)$"),
)

# Explicit commands the user uses to ask us to remember a preference. Used
# as prefix anchors for the "记住我喜欢 X" / "请记住我不喜欢 X" family.
_REMEMBER_VERBS = ("记住", "请记住", "帮我记住", "麻烦记住", "记一下")

# Explicit commands to forget a single stored preference. Only the verbs
# listed here can be the prefix of a FORGET_PREFERENCE intent — substring
# matching is intentionally avoided so that a sentence like "你忘记我
# 喜欢谁了吗" never matches. We support the common short forms the user
# is most likely to type.
_FORGET_VERBS = ("忘记", "忘掉", "请忘记", "请忘掉", "别再记得", "别记了")

# Like / dislike statement patterns. We require "我喜欢" or "我不喜欢" to
# appear either at the start of the sentence or directly after one of the
# "记住"-style verbs; never anywhere in the middle of a question.
_DISLIKE_PATTERNS = (
    re.compile(r"^我不喜欢\s*(?P<value>.+)$"),
    re.compile(r"^我不爱听\s*(?P<value>.+)$"),
    re.compile(r"^不爱听\s*(?P<value>.+)$"),
    # These are durable self-descriptions, unlike a one-off play/search request.
    re.compile(r"^我(?:一直|平时|通常)(?:不喜欢|不爱听|不听)\s*(?P<value>.+)$"),
    re.compile(rf"^(?:{'|'.join(_REMEMBER_VERBS)})[\s,，]*(?:我)?不喜欢\s*(?P<value>.+)$"),
    re.compile(rf"^(?:{'|'.join(_REMEMBER_VERBS)})[\s,，]*(?:我)?不爱听\s*(?P<value>.+)$"),
)
_LIKE_PATTERNS = (
    re.compile(r"^我喜欢听\s*(?P<value>.+)$"),
    re.compile(r"^我喜欢\s*(?P<value>.+)$"),
    # These are durable self-descriptions, unlike a one-off play/search request.
    re.compile(r"^我(?:一直|平时|通常)(?:喜欢听|喜欢|爱听)\s*(?P<value>.+)$"),
    re.compile(
        rf"^(?:{'|'.join(_REMEMBER_VERBS)})[\s,，]*我(?:喜欢听|喜欢|爱听)\s*(?P<value>.+)$"
    ),
)

# An explicit preference declaration can naturally be followed by a request
# in the same utterance: "我喜欢听些民谣，给我推荐几首". It remains a CHAT
# intent so the recommendation is still answered in this turn, but it carries
# preference fields for the orchestrator to persist before calling the LLM.
_COMPOUND_PREFERENCE_CUES = ("有什么", "推荐", "安利")
_COMPOUND_LIKE_PREFIX_PATTERNS = (
    re.compile(r"^我(?:喜欢听|喜欢|爱听)\s*(?P<value>.+)$"),
    re.compile(r"^我(?:一直|平时|通常)(?:喜欢听|喜欢|爱听)\s*(?P<value>.+)$"),
)

# Forget patterns. The whole sentence must begin with a forget verb. The
# captured value is then stripped of the "我喜欢" / "我不喜欢" / "我爱听" /
# "我不爱听" middle clauses, so that "忘记我喜欢周杰伦" / "忘掉我不喜欢
# 摇滚" both end up with value="周杰伦" / "摇滚". The trailing punctuation
# cleanup is handled by _strip_tail_punct.
_FORGET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^(?:{'|'.join(_FORGET_VERBS)})[\s,，]*"
        r"(?:(?:我)?(?:喜欢|不喜欢|爱听|不爱听))?\s*"
        r"(?P<value>.+)$"
    ),
)

# Bulk / dangerous "forget" phrases that Phase 1 explicitly does NOT
# support. Any sentence whose normalised form is one of these (or
# contains one as a literal sub-phrase surrounded by punctuation /
# whitespace) must fall through to CHAT. We do not want a sentence like
# "忘记我的所有偏好" to be turned into a delete of a value called
# "我的所有偏好".
_BULK_FORGET_PHRASES: tuple[str, ...] = (
    "我的所有偏好",
    "所有偏好",
    "全部偏好",
    "我的记忆",
    "所有记忆",
    "全部记忆",
    "什么都别记了",
)

# Punctuation-only / whitespace that we should treat as "no value".
_PUNCT_ONLY = re.compile(r"^[\s\W_]+$", re.UNICODE)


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


def _match_play_command(normalized: str) -> Intent | None:
    """Recognise an imperative "play …" sentence.

    Strong prefixes always enter PLAY; single-character prefixes only
    do when the remainder is an ordinal, a quantifier, or — for "放"
    only — a single bridge space plus a query. The ordinal regex is
    matched against the *remainder*, so "第二首是谁唱的" stays CHAT.
    """
    for prefix in sorted(_PLAY_STRONG_PREFIXES, key=len, reverse=True):
        if normalized.startswith(prefix):
            return _play_for(normalized, prefix, require_qualifier=False)
    if normalized.startswith("放"):
        return _play_for(normalized, "放", require_qualifier=False)
    if normalized.startswith("来"):
        return _play_for(normalized, "来", require_qualifier=True)
    return None


def _play_for(
    normalized: str, prefix: str, *, require_qualifier: bool
) -> Intent | None:
    remainder = normalized[len(prefix):]
    # 0) "第N首 + 询问后缀" must NOT enter PLAY (e.g. "播放第二首是谁唱的").
    if _PLAY_ORDINAL_QUESTION_RE.match(remainder) is not None:
        return None
    # 1) Ordinal as a whole remainder.
    om = _PLAY_ORDINAL_FULLMATCH.match(remainder)
    if om is not None:
        raw = om.group(1)
        idx = int(raw) - 1 if raw.isdigit() else _CN_ORDINALS[raw] - 1
        return Intent(type=IntentType.PLAY, query=None, index=idx) if idx >= 0 else None
    # 2) Quantifier + query (bare quantifier -> query=None).
    qm = _PLAY_QUANTIFIER_RE.match(remainder)
    if qm is not None:
        return Intent(type=IntentType.PLAY, query=remainder[qm.end():] or None, index=None)
    # 3) Strong prefix: verbatim query. Weak "放": single bridge space
    #    plus query. Weak "来": no qualifier -> reject.
    if require_qualifier:
        return None
    if not remainder:
        return Intent(type=IntentType.PLAY, query=None, index=None)
    if remainder.startswith(" "):
        query = remainder[1:].strip()
    elif prefix in _PLAY_STRONG_PREFIXES:
        query = remainder
    else:
        # Weak "放" without quantifier or bridge space would leak
        # into 放心 / 放假 / 放弃 / 放大 / 放学.
        return None
    intent = Intent(type=IntentType.PLAY, query=query or None, index=None)
    # If the (already-trimmed) query is shaped "X 的 Y", split it into
    # (artist, track_name) so the music service can enforce a strict
    # artist match instead of falling back to the first hit.
    if intent.query:
        artist, track = _split_artist_track(intent.query)
        if artist and track:
            intent = intent.model_copy(
                update={"artist": artist, "track_name": track}
            )
    return intent


# Conservative "X 的 Y" split for strict-mode PLAY.
#
# Phase 2 batch 3 follows a single rule: enable strict matching only
# when the user clearly named both an artist and a track title in a
# single sentence. False positives silently switch the music service
# into a mode that refuses covers — which is the whole point of the
# fix in batch 3 — so we err strongly on the side of NOT splitting.
_PLAY_ARTIST_BAN = frozenset(
    {
        "我", "我的",
        "你", "你的",
        "他", "他的",
        "她", "她的",
        "我们", "我们的",
        "你们", "你们的",
        "他们", "他们的",
        "她们", "她们的",
        "它", "它的",
    }
)
# ``<artist> 的 <track_name>``： 整句匹配 (match, 不 search) 防止
# ``的`` 出现在中段。 ``+?`` 限制 artist 非贪婪 — 但因为
# ``[^的]+?`` 在 ``[^的]+`` 处贪婪到终点且再退一格， 实际等于
# ``最小匹配``。 我们用 ``+?`` 以便 artist 不会过度扩张。
_PLAY_ARTIST_TRACK = re.compile(r"^(?P<artist>[^的]+?)的(?P<track>[^的]+)$")
# Generic track-name stop-words: phrases like "的歌" / " 的音乐"
# must not be treated as a "real" track name. Any match against this
# set forces ``strict_mode`` off so the user can still play a song
# they meant.
_PLAY_GENERIC_TRACK_TOKENS = frozenset(
    {
        "歌", "歌曲", "音乐", "曲子", "乐曲", "作品",
        "一首歌", "一首歌曲",
    }
)
def _split_artist_track(query: str) -> tuple[str | None, str | None]:
    """Produce a *candidate* ``(artist, track)`` pair for queries shaped
    like ``<artist> 的 <track>``.

    This helper only extracts the textual form. It does NOT decide
    whether the strict-mode PLAY should actually fire — the music
    service re-confirms the artist against the upstream catalogue
    (see ``MusicService.play``). As a result we can afford to be
    conservative on basic hygiene and let the catalogue decide on the
    rest.

    Conservative exclusions (any one disqualifies the split):
      1. The full query must contain exactly one ``的`` (multiple
         occurrences are ambiguous).
      2. The artist must not be a pronoun / possessor in
         ``_PLAY_ARTIST_BAN`` (e.g. "我的", "你的").
      3. After punctuation cleanup, the artist must be at least
         two characters long.
      4. After punctuation cleanup, the track name must be at least
         two characters long.
      5. The track name must not be a generic noun (e.g. "歌",
         "音乐", "曲子") — these describe a *category* of music, not
         a specific track the strict match can verify.

    False positives such as "夏天的风" / "适合睡觉的白噪音" are
    NOT excluded here. Hard-coded scene or descriptor blacklists are
    not maintainable; instead the music service is responsible for
    deciding whether the candidate artist is a real artist by
    checking the upstream search results.
    """
    if not query:
        return None, None
    raw = query.strip()
    if raw.count("的") != 1:
        return None, None
    m = _PLAY_ARTIST_TRACK.match(raw)
    if m is None:
        return None, None
    artist = _strip_trailing_punct(m.group("artist")).strip()
    track = _strip_trailing_punct(m.group("track")).strip()
    if len(artist) < 2 or len(track) < 2:
        return None, None
    if artist in _PLAY_ARTIST_BAN:
        return None, None
    if track in _PLAY_GENERIC_TRACK_TOKENS:
        return None, None
    return artist, track


_TRAILING_PUNCT = "。.，,！!？?；;：: \t\u3000"


def _strip_trailing_punct(text: str) -> str:
    return text.rstrip(_TRAILING_PUNCT)


def _is_question(text: str) -> bool:
    """Heuristic: does this sentence look like a question?

    We consider a sentence a question only when:
      * it ends with "吗" / "?" / "？" (after stripping trailing punctuation
        like "。" / "！" / "，" / "；" / "：" / whitespace); OR
      * its *whole* content is a question form (a bare pronoun, or a
        structure like "哪个歌手" / "几首歌" / "多少首歌").

    We do NOT treat single-character pronouns like "哪" or "几" as
    substring markers, because that would reject legitimate names such as
    "哪吒", "几米" or "五月天".
    """
    stripped = _strip_trailing_punct(text)
    if not stripped:
        return False
    if stripped.endswith("吗") or stripped.endswith("?") or stripped.endswith("？"):
        return True
    return _is_question_value(stripped)


def _is_question_value(value: str) -> bool:
    """Is ``value`` itself a pure interrogative form (whole-value match)?"""
    normalized = value.strip().rstrip("。.,，、!?！？；;：:")
    if not normalized:
        return False
    return any(p.match(normalized) for p in _QUESTION_VALUE_PATTERNS)


def _strip_tail_punct(value: str) -> str:
    return value.rstrip("。.,，、!?！？；;：:\u3000 \t")


def _extract_preference_value(
    text: str, patterns: tuple[re.Pattern[str], ...]
) -> str | None:
    """Return the captured value if any pattern matches the whole sentence.

    The captured value is rejected (returns None) if it is:
      * empty or punctuation-only, OR
      * a pure interrogative form ("谁", "什么", "哪个", "几首", "多少首歌", …).

    This lets names like "哪吒" / "几米" / "五月天" through while still
    keeping "我喜欢谁" / "我喜欢几首歌" as a CHAT intent.
    """
    for pattern in patterns:
        match = pattern.match(text)
        if match is None:
            continue
        value = match.group("value")
        cleaned = normalize_preference_value(_strip_tail_punct(value))
        if not cleaned or _PUNCT_ONLY.match(cleaned):
            return None
        if _is_question_value(cleaned):
            return None
        return cleaned
    return None


def _extract_compound_durable_like(text: str) -> str | None:
    """Extract an explicit like clause before a same-turn recommendation."""
    cue_positions = [
        text.find(cue) for cue in _COMPOUND_PREFERENCE_CUES if text.find(cue) > 0
    ]
    if not cue_positions:
        return None
    prefix = text[: min(cue_positions)].rstrip("，,。；;：: \t\u3000")
    # With "我平时喜欢民谣，给我推荐首歌", cutting at "推荐" leaves
    # "我平时喜欢民谣，给我".  That final request bridge is not part of
    # the durable preference and must not be persisted.
    prefix = re.sub(r"(?:[，,。；;：:\s]*(?:给我|帮我|请|麻烦))\s*$", "", prefix)
    return _extract_preference_value(prefix, _COMPOUND_LIKE_PREFIX_PATTERNS)


def _extract_forget_value(text: str) -> str | None:
    """Extract the value of an explicit ``forget X`` command.

    Rejects:
      * empty or punctuation-only captures;
      * pure question forms (so "忘记我喜欢谁" never becomes a delete);
      * bulk / dangerous instructions ("忘记我的所有偏好" etc.) which
        Phase 1 does not support.

    Substring containment of "忘记" is deliberately NOT used: only
    sentences that start with one of ``_FORGET_VERBS`` qualify.
    """
    for pattern in _FORGET_PATTERNS:
        match = pattern.match(text)
        if match is None:
            continue
        value = match.group("value")
        cleaned = _strip_tail_punct(value).strip()
        if not cleaned or _PUNCT_ONLY.match(cleaned):
            return None
        if _is_question_value(cleaned):
            return None
        if any(phrase in cleaned for phrase in _BULK_FORGET_PHRASES):
            return None
        return cleaned
    return None


def _kind_from_text(value: str) -> str:
    """Heuristic: identify if the preference value is an artist, a genre, or general.

    This is intentionally conservative — when we cannot tell we return "general".
    """
    if is_genre_value(value):
        return "genre"
    # heuristic: a real Chinese/English artist name is usually 2-4 chars; we don't
    # have a database here, so we let anything else default to "general".
    return "general"


class IntentRouter:
    """Rule-first intent router. Does not call the LLM."""

    def route(self, text: str) -> Intent:
        normalized = text.strip()

        if any(pattern.fullmatch(normalized) for pattern in _PREFERENCE_QUERY_PATTERNS):
            return Intent(type=IntentType.SHOW_PREFERENCES, raw_text=text)

        # ---- Forget rule (must come before remember) ----------------
        # A "forget" command is an explicit, imperative sentence starting
        # with one of the registered forget verbs. Question sentences
        # ("你忘记我喜欢谁了吗", "我还喜欢周杰伦吗") and dangerous bulk
        # instructions ("忘记我的所有偏好", "清空我的记忆") must NOT match
        # — the regex is anchored to the start of the sentence, the
        # captured value is rejected if it's empty / pure-punctuation /
        # a question form, and the bulk instructions simply do not fit
        # the pattern so they fall through to CHAT.
        if not _is_question(normalized):
            forget_value = _extract_forget_value(normalized)
            if forget_value is not None:
                return Intent(
                    type=IntentType.FORGET_PREFERENCE,
                    preference_value=forget_value,
                    raw_text=text,
                )

        # ---- Preference rules -----------------------------------------
        # A durable preference may appear before a same-turn recommendation
        # request. This check must precede the normal ``我平时喜欢…`` rule:
        # otherwise the entire sentence is stored as a preference and the
        # recommendation half is never dispatched.
        compound_like = _extract_compound_durable_like(normalized)
        if compound_like is not None:
            return Intent(
                type=IntentType.CHAT,
                preference_kind=_kind_from_text(compound_like),
                preference_value=compound_like,
                preference_sentiment="like",
                raw_text=text,
            )

        # A preference statement must be an explicit assertion ("我喜欢 X")
        # or an explicit memory command ("记住我喜欢 X"). Anything that
        # smells like a question falls through to CHAT — we'd rather send
        # the user to the LLM than poison the long-term memory with a
        # half-formed value like "谁吗" or "什么吗".
        if not _is_question(normalized):
            dislike_value = _extract_preference_value(normalized, _DISLIKE_PATTERNS)
            if dislike_value is not None:
                return Intent(
                    type=IntentType.REMEMBER_PREFERENCE,
                    preference_kind=_kind_from_text(dislike_value),
                    preference_value=dislike_value,
                    preference_sentiment="dislike",
                    raw_text=text,
                )

            like_value = _extract_preference_value(normalized, _LIKE_PATTERNS)
            if like_value is not None:
                return Intent(
                    type=IntentType.REMEMBER_PREFERENCE,
                    preference_kind=_kind_from_text(like_value),
                    preference_value=like_value,
                    preference_sentiment="like",
                    raw_text=text,
                )

        # 3) Volume control.  These are local playback actions: do not let
        # the LLM acknowledge them without changing the actual player.
        volume_match = re.search(r"(?:音量|声音).*?(\d{1,3})\s*%?", normalized)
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

        if re.search(
            r"(?:音量|声音).{0,6}?(?:小(?:一点)?|低(?:一点)?|调小|降低)"
            r"|(?:调小|降低)(?:音量|声音)?(?:一点)?$"
            r"|^小声(?:一点)?$",
            normalized,
        ):
            return Intent(
                type=IntentType.SET_VOLUME,
                volume_delta=-15,
                raw_text=text,
            )

        if re.search(
            r"(?:音量|声音).{0,6}?(?:大(?:一点)?|高(?:一点)?|调大|提高)"
            r"|(?:调大|提高)(?:音量|声音)?(?:一点)?$"
            r"|^大声(?:一点)?$",
            normalized,
        ):
            return Intent(
                type=IntentType.SET_VOLUME,
                volume_delta=15,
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

        if any(word in normalized for word in _PLAYBACK_STATS_KEYWORDS):
            return Intent(type=IntentType.SHOW_PLAYBACK_STATS, raw_text=text)

        if any(word in normalized for word in _HISTORY_KEYWORDS):
            return Intent(type=IntentType.SHOW_HISTORY, raw_text=text)

        # 5) Search prefixes (search/找一下/帮我找/搜一下).
        search_match = re.match(r"^(搜索|搜一下|找一下|帮我找)\s*(.+)$", normalized)
        if search_match:
            return Intent(
                type=IntentType.SEARCH_MUSIC,
                query=search_match.group(2).strip(),
                raw_text=text,
            )

        # 6) Play commands. See _match_play_command for the prefix rules.
        play_intent = _match_play_command(normalized)
        if play_intent is not None:
            play_intent.raw_text = text
            return play_intent

        # 7) Otherwise treat as chat.
        return Intent(
            type=IntentType.CHAT,
            confidence=0.8,
            raw_text=text,
        )
