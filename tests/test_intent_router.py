from __future__ import annotations

import pytest

from app.intent_router import IntentRouter
from app.schemas import IntentType


@pytest.fixture
def router() -> IntentRouter:
    return IntentRouter()


def test_search_keyword(router: IntentRouter) -> None:
    intent = router.route("搜索周杰伦")
    assert intent.type == IntentType.SEARCH_MUSIC
    assert intent.query == "周杰伦"


def test_find_keyword(router: IntentRouter) -> None:
    intent = router.route("找一下晴天")
    assert intent.type == IntentType.SEARCH_MUSIC
    assert intent.query == "晴天"


def test_help_me_find(router: IntentRouter) -> None:
    intent = router.route("帮我找陈奕迅")
    assert intent.type == IntentType.SEARCH_MUSIC
    assert intent.query == "陈奕迅"


def test_play_bare(router: IntentRouter) -> None:
    intent = router.route("播放")
    assert intent.type == IntentType.PLAY
    assert intent.query is None
    assert intent.index is None


def test_play_second_track_cn(router: IntentRouter) -> None:
    intent = router.route("播放第二首")
    assert intent.type == IntentType.PLAY
    assert intent.index == 1
    assert intent.query is None


def test_play_second_track_digit(router: IntentRouter) -> None:
    intent = router.route("播放第2首")
    assert intent.type == IntentType.PLAY
    assert intent.index == 1
    assert intent.query is None


def test_play_by_name(router: IntentRouter) -> None:
    intent = router.route("播放晴天")
    assert intent.type == IntentType.PLAY
    assert intent.query == "晴天"
    assert intent.index is None


def test_resume_takes_priority_over_play(router: IntentRouter) -> None:
    intent = router.route("继续播放")
    assert intent.type == IntentType.RESUME


def test_pause(router: IntentRouter) -> None:
    intent = router.route("暂停")
    assert intent.type == IntentType.PAUSE


def test_pause_alt(router: IntentRouter) -> None:
    intent = router.route("停一下")
    assert intent.type == IntentType.PAUSE


def test_next(router: IntentRouter) -> None:
    intent = router.route("下一首")
    assert intent.type == IntentType.NEXT


def test_previous(router: IntentRouter) -> None:
    intent = router.route("上一首")
    assert intent.type == IntentType.PREVIOUS


def test_volume_50(router: IntentRouter) -> None:
    intent = router.route("音量50")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume == 50


def test_volume_set_to(router: IntentRouter) -> None:
    intent = router.route("把音量调到80")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume == 80


def test_volume_out_of_range_is_friendly(router: IntentRouter) -> None:
    intent = router.route("音量101")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume is None


def test_now_playing(router: IntentRouter) -> None:
    intent = router.route("现在播放什么")
    assert intent.type == IntentType.NOW_PLAYING


def test_show_queue(router: IntentRouter) -> None:
    intent = router.route("当前队列")
    assert intent.type == IntentType.SHOW_QUEUE


def test_show_queue_alt(router: IntentRouter) -> None:
    intent = router.route("播放列表")
    assert intent.type == IntentType.SHOW_QUEUE


def test_like_artist(router: IntentRouter) -> None:
    intent = router.route("我喜欢周杰伦")
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_value == "周杰伦"
    assert intent.preference_sentiment == "like"
    assert intent.preference_kind in {"artist", "general"}


def test_like_genre(router: IntentRouter) -> None:
    intent = router.route("我喜欢爵士")
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_kind == "genre"
    assert intent.preference_sentiment == "like"


def test_dislike(router: IntentRouter) -> None:
    intent = router.route("我不喜欢摇滚")
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_value == "摇滚"
    assert intent.preference_sentiment == "dislike"
    assert intent.preference_kind == "genre"


def test_dislike_alt_phrase(router: IntentRouter) -> None:
    intent = router.route("我不爱听民谣")
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_sentiment == "dislike"
    assert intent.preference_value == "民谣"


def test_remember_like(router: IntentRouter) -> None:
    intent = router.route("记住我喜欢陈奕迅")
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_value == "陈奕迅"
    assert intent.preference_sentiment == "like"


def test_chat_falls_through(router: IntentRouter) -> None:
    intent = router.route("今天心情不太好")
    assert intent.type == IntentType.CHAT


# ---------------------------------------------------------------- question rules


@pytest.mark.parametrize(
    "text",
    [
        "你还记得我喜欢谁吗",
        "你记得我喜欢什么吗",
        "我喜欢谁",
        "我喜欢什么",
        "你知道我喜欢谁吗",
        "还记得我不喜欢什么吗",
        "我之前说过喜欢谁",
        "我喜欢周杰伦吗",
        "我是不是喜欢周杰伦",
        "我喜欢哪个歌手",
        "我喜欢哪一首",
        "我喜欢哪些歌曲",
        "我喜欢几首歌",
        "我喜欢多少首歌",
    ],
)
def test_question_about_like_does_not_save(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.preference_value is None
    assert intent.preference_sentiment is None


@pytest.mark.parametrize(
    "text",
    [
        "你还记得我不喜欢什么吗",
        "你知道我不喜欢谁吗",
        "我不喜欢谁",
        "我不喜欢什么",
    ],
)
def test_question_about_dislike_does_not_save(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.preference_value is None
    assert intent.preference_sentiment is None


def test_question_with_remember_phrase_is_still_chat(router: IntentRouter) -> None:
    intent = router.route("你还记得我喜欢什么")
    assert intent.type == IntentType.CHAT
    assert intent.preference_value is None


# ---------------------------------------------------------------- explicit positives


@pytest.mark.parametrize(
    "text,expected_value",
    [
        ("我喜欢周杰伦", "周杰伦"),
        ("我喜欢  周杰伦  ", "周杰伦"),
        ("我喜欢周杰伦。", "周杰伦"),
        ("我不喜欢摇滚", "摇滚"),
        ("请记住我不喜欢重金属", "重金属"),
        ("记住我喜欢陈奕迅", "陈奕迅"),
        ("帮我记住我喜欢陈奕迅", "陈奕迅"),
        ("我不爱听民谣", "民谣"),
    ],
)
def test_explicit_preference_statements_match(
    router: IntentRouter, text: str, expected_value: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.REMEMBER_PREFERENCE, (text, intent)
    assert intent.preference_value == expected_value, (text, intent)
    if "不喜欢" in text or "不爱听" in text:
        assert intent.preference_sentiment == "dislike"
    else:
        assert intent.preference_sentiment == "like"


# ----------------------------------------------------------------- name false-positives


@pytest.mark.parametrize(
    "text,expected_value",
    [
        ("我喜欢哪吒", "哪吒"),
        ("我喜欢几米", "几米"),
        ("我喜欢五月天", "五月天"),
        ("记住我喜欢哪吒", "哪吒"),
        ("请记住我喜欢几米", "几米"),
        ("帮我记住我喜欢五月天", "五月天"),
    ],
)
def test_names_with_question_characters_match(
    router: IntentRouter, text: str, expected_value: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.REMEMBER_PREFERENCE, (text, intent)
    assert intent.preference_value == expected_value, (text, intent)
    assert intent.preference_sentiment == "like"


def test_ambiguous_phrase_what_band_is_chat(router: IntentRouter) -> None:
    """Product decision: "我喜欢什么乐队" is semantically ambiguous.

    We conservatively treat it as a CHAT intent so we don't pollute long-term
    memory with the literal text "什么乐队". The router therefore refuses
    to write a preference.
    """
    intent = router.route("我喜欢什么乐队")
    assert intent.type == IntentType.CHAT
    assert intent.preference_value is None
    assert intent.preference_sentiment is None


# ----------------------------------------------------------------- trailing punctuation


@pytest.mark.parametrize(
    "text",
    [
        "我喜欢周杰伦吗",
        "我喜欢周杰伦吗？",
        "我喜欢周杰伦吗。",
        "我喜欢周杰伦吗！",
        "我不喜欢摇滚吗。",
        "记住我喜欢周杰伦吗。",
    ],
)
def test_questions_with_trailing_punct_are_chat(
    router: IntentRouter, text: str
) -> None:
    """A trailing "。" / "？" / "！" / "," / ";" / ":" must not be saved as part
    of a preference value. These sentences are questions and must route to CHAT.
    """
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.preference_value is None
    assert intent.preference_sentiment is None


@pytest.mark.parametrize(
    "text,expected_value",
    [
        ("我喜欢周杰伦。", "周杰伦"),
        ("我喜欢哪吒。", "哪吒"),
        ("我喜欢几米！", "几米"),
        ("记住我喜欢陈奕迅。", "陈奕迅"),
    ],
)
def test_statements_with_trailing_punct_still_save(
    router: IntentRouter, text: str, expected_value: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.REMEMBER_PREFERENCE, (text, intent)
    assert intent.preference_value == expected_value, (text, intent)
    assert intent.preference_sentiment == "like"


def test_volume_zero(router: IntentRouter) -> None:
    intent = router.route("音量0")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume == 0


# ------------------------------------------------------------- FORGET_PREFERENCE


@pytest.mark.parametrize(
    "text,expected_value",
    [
        ("忘记周杰伦", "周杰伦"),
        ("忘掉周杰伦", "周杰伦"),
        ("请忘记周杰伦。", "周杰伦"),
        ("忘记我喜欢周杰伦", "周杰伦"),
        ("忘掉我不喜欢摇滚", "摇滚"),
        ("请忘记我喜欢丁世光", "丁世光"),
        ("别再记得我喜欢陈奕迅", "陈奕迅"),
    ],
)
def test_forget_preference_extracts_value(
    router: IntentRouter, text: str, expected_value: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.FORGET_PREFERENCE, (text, intent)
    assert intent.preference_value == expected_value, (text, intent)
    assert intent.preference_sentiment is None


@pytest.mark.parametrize(
    "text",
    [
        "你忘记我喜欢谁了吗",
        "你是不是忘了我喜欢周杰伦",
        "还记得我喜欢谁吗",
        "我忘记自己喜欢谁了",
    ],
)
def test_forget_questions_do_not_match(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.preference_value is None


@pytest.mark.parametrize(
    "text",
    [
        "忘记我的所有偏好",
        "清空我的记忆",
        "删除全部偏好",
        "什么都别记了",
        "忘记。",  # empty value after the verb
    ],
)
def test_bulk_or_empty_forget_does_not_match(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    # Bulk / empty instructions are explicitly OUT OF SCOPE in Phase 1 —
    # they fall through to CHAT instead of triggering a delete.
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.preference_value is None


def test_forget_takes_priority_over_remember(router: IntentRouter) -> None:
    """A sentence like "忘记我喜欢周杰伦" must classify as FORGET, not
    as REMEMBER_PREFERENCE: the user is asking the assistant to drop
    a stored preference, not to write a new one.
    """
    intent = router.route("忘记我喜欢周杰伦")
    assert intent.type == IntentType.FORGET_PREFERENCE
    assert intent.preference_value == "周杰伦"
