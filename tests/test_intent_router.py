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


def test_volume_zero(router: IntentRouter) -> None:
    intent = router.route("音量0")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume == 0
