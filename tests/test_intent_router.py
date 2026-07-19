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


def test_volume_accepts_voice_synonym_and_percent(router: IntentRouter) -> None:
    intent = router.route("声音调整为10%")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume == 10


def test_volume_relative_down_is_local_intent(router: IntentRouter) -> None:
    intent = router.route("声音小一点")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume_delta == -15


def test_volume_relative_up_is_local_intent(router: IntentRouter) -> None:
    intent = router.route("把音量调大一点")
    assert intent.type == IntentType.SET_VOLUME
    assert intent.volume_delta == 15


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


def test_playback_record_query_is_not_a_play_command(router: IntentRouter) -> None:
    intent = router.route("播放记录查询")
    assert intent.type == IntentType.SHOW_HISTORY
    assert intent.query is None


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


def test_durable_preference_with_recommendation_stays_chat_but_carries_memory(
    router: IntentRouter,
) -> None:
    intent = router.route("我平时喜欢听华语流行音乐，有什么合适的推荐吗？")
    assert intent.type == IntentType.CHAT
    assert intent.preference_value == "华语流行音乐"
    assert intent.preference_sentiment == "like"
    assert intent.preference_kind == "genre"


def test_durable_preference_with_direct_song_recommendation_stays_chat(
    router: IntentRouter,
) -> None:
    intent = router.route("我平时喜欢听民谣，推荐一首歌")
    assert intent.type == IntentType.CHAT
    assert intent.preference_value == "民谣"
    assert intent.preference_sentiment == "like"
    assert intent.preference_kind == "genre"


def test_durable_preference_with_request_bridge_stores_only_preference(
    router: IntentRouter,
) -> None:
    intent = router.route("我平时喜欢民谣，给我推荐首歌")
    assert intent.type == IntentType.CHAT
    assert intent.preference_value == "民谣"
    assert intent.preference_sentiment == "like"
    assert intent.preference_kind == "genre"


@pytest.mark.parametrize(
    ("text", "expected_value"),
    [
        ("我平时喜欢听点摇滚，给我推荐一首", "摇滚"),
        ("我喜欢听些民谣", "民谣"),
        ("我通常爱听一点电子", "电子"),
    ],
)
def test_spoken_genre_fillers_are_not_saved_as_preference_content(
    router: IntentRouter, text: str, expected_value: str
) -> None:
    intent = router.route(text)
    assert intent.preference_value == expected_value
    assert intent.preference_kind == "genre"


@pytest.mark.parametrize(
    "text",
    [
        "我喜欢听些民谣，给我推荐几首",
        "我喜欢听些民谣，给我推荐一首",
    ],
)
def test_simple_like_with_same_turn_recommendation_stays_chat(
    router: IntentRouter, text: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.CHAT
    assert intent.preference_value == "民谣"
    assert intent.preference_kind == "genre"


def test_spoken_genre_normalization_does_not_change_artist_name(
    router: IntentRouter,
) -> None:
    intent = router.route("我喜欢一点周杰伦")
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_value == "一点周杰伦"


def test_query_preferences_shortcut(router: IntentRouter) -> None:
    intent = router.route("查询喜好")
    assert intent.type == IntentType.SHOW_PREFERENCES


def test_query_preferences_what_do_i_like(router: IntentRouter) -> None:
    intent = router.route("我喜欢什么")
    assert intent.type == IntentType.SHOW_PREFERENCES


def test_chat_falls_through(router: IntentRouter) -> None:
    intent = router.route("今天心情不太好")
    assert intent.type == IntentType.CHAT


# ---------------------------------------------------------------- question rules


@pytest.mark.parametrize(
    "text",
    [
        "你还记得我喜欢谁吗",
        "我喜欢谁",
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


# ----------------------------------------------- fuzzy-but-imperative play commands


@pytest.mark.parametrize(
    "text,expected_query",
    [
        ("播放一首摇滚乐", "摇滚乐"),
        ("放首摇滚乐", "摇滚乐"),
        ("放一首轻音乐", "轻音乐"),
        ("放点爵士", "爵士"),
        ("来首轻音乐", "轻音乐"),
        ("来一首民谣", "民谣"),
        ("来点爵士", "爵士"),
        ("给我放首民谣", "民谣"),
        ("给我放一首摇滚乐", "摇滚乐"),
        ("帮我放首轻音乐", "轻音乐"),
        ("播放周杰伦的晴天", "周杰伦的晴天"),
    ],
)
def test_play_imperative_with_query(
    router: IntentRouter, text: str, expected_query: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query, (text, intent)
    assert intent.index is None


@pytest.mark.parametrize(
    "text,expected_index",
    [
        ("播放第一首", 0),
        ("播放第1首", 0),
        ("放第二首", 1),
        ("来第三首", 2),
    ],
)
def test_play_with_ordinal(
    router: IntentRouter, text: str, expected_index: int
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.index == expected_index, (text, intent)
    assert intent.query is None


# ----------------------------------- content resolution belongs to model tools


@pytest.mark.parametrize(
    "text,expected_artist,expected_track",
    [
        ("播放周杰伦的晴天", "周杰伦", "晴天"),
        ("给我放丁世光的小师妹", "丁世光", "小师妹"),
        ("帮我放陈奕迅的十年", "陈奕迅", "十年"),
        ("放 周杰伦的晴天", "周杰伦", "晴天"),
        ("播放王菲的红豆", "王菲", "红豆"),
        ("播放刀郎的西海情歌", "刀郎", "西海情歌"),
    ],
)
def test_play_keeps_artist_and_track_text_for_model_resolution(
    router: IntentRouter, text: str, expected_artist: str, expected_track: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, intent
    assert intent.artist is None
    assert intent.track_name is None
    assert intent.query is not None and expected_artist in intent.query
    assert intent.query is not None and expected_track in intent.query


@pytest.mark.parametrize(
    "text",
    [
        "播放晴天",
        "放首摇滚乐",
        "来点轻音乐",
        # Possessor pronouns must not become artists.
        "播放我的未来不是梦",
        "播放你的答案",
        "播放我们的歌",
        "播放周杰伦",  # only artist, no " 的 Y"
        # Common false-positive shapes that look like "X 的 Y" but
        # are really one or two unrelated tokens. None of these may
        # be split into artist / track_name.
        "播放夏天的风",
        "播放爱的代价",
        "播放适合睡觉的音乐",
        "播放下雨天的歌",
        "播放好听的音乐",
        "播放学习的音乐",
        "播放开车的歌曲",
    ],
)
def test_play_does_not_split_when_no_clear_artist_track(
    router: IntentRouter, text: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, intent
    assert intent.artist is None, (text, intent)
    assert intent.track_name is None, (text, intent)


@pytest.mark.parametrize(
    "text,expected_query,expected_artist",
    [
        ("播放周杰伦的歌", "周杰伦的歌", "周杰伦"),
        ("放一首周杰伦的歌曲", "周杰伦的歌曲", "周杰伦"),
        ("放一首周杰伦的歌。😔", "周杰伦的歌", "周杰伦"),
    ],
)
def test_play_keeps_generic_artist_phrase_for_model_resolution(
    router: IntentRouter, text: str, expected_query: str, expected_artist: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, intent
    if text.endswith("。😔"):
        assert intent.query == expected_query + "。😔"
    else:
        assert intent.query == expected_query
    assert intent.artist is None
    assert intent.track_name is None


@pytest.mark.parametrize(
    "text,expected_query",
    [
        ("播放一生所爱", "一生所爱"),
        ("播放一点点", "一点点"),
        ("播放第一滴泪", "第一滴泪"),
    ],
)
def test_play_does_not_strip_real_song_names(
    router: IntentRouter, text: str, expected_query: str
) -> None:
    """Quantifier stripping must be word-boundary aware. A song name like
    "一生所爱" / "一点点" / "第一滴泪" must not lose its first character.
    """
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query, (text, intent)
    assert intent.index is None


@pytest.mark.parametrize(
    "text",
    [
        "推荐一首摇滚乐",
        "给我推荐一首摇滚乐",
        "推荐点轻音乐",
        "有什么爵士乐推荐",
        "推荐一首丁世光的歌",
    ],
)
def test_recommendation_routes_to_chat(router: IntentRouter, text: str) -> None:
    """Recommendation sentences do NOT include a play command — they stay
    on the chat path so the LLM (or a future recommender) can answer.
    """
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.query is None
    assert intent.index is None


@pytest.mark.parametrize(
    "text",
    [
        "播放",
        "放一首",
        "来点",
        "给我放首",
        "帮我放",
    ],
)
def test_play_without_query_yields_none(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query is None
    assert intent.index is None


@pytest.mark.parametrize(
    "text,expected_query",
    [
        ("播放 一首轻音乐", "轻音乐"),
        ("给我放 一首民谣", "民谣"),
        ("来 点爵士", "爵士"),
    ],
)
def test_play_tolerates_bridge_whitespace(
    router: IntentRouter, text: str, expected_query: str
) -> None:
    """A single bridge space between the prefix and the query (or
    between the quantifier and the query) is tolerated. Whitespace
    *inside* the prefix itself ("播 放" / "给 我 放") is NOT — see
    test_false_positive_command_words for the failure cases.
    """
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query, (text, intent)
    assert intent.index is None


# ----------------------------------------------------------- false-positive guards


@pytest.mark.parametrize(
    "text",
    [
        # Sentences that contain "第二首" but have NO play prefix must
        # NOT trigger a PLAY intent. (They can route to CHAT or to
        # another non-PLAY intent, but never to PLAY.)
        "第二首是谁唱的",
        "你推荐第二首吧",
        "我觉得第二首更好",
        "第三首叫什么",
        "有什么第二首的说法",
        "播放列表里的第二首",
    ],
)
def test_ordinal_alone_does_not_play(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type != IntentType.PLAY, (text, intent)
    assert intent.index is None
    assert intent.query is None


@pytest.mark.parametrize(
    "text",
    [
        # "来" is only a play command when followed by an ordinal or a
        # quantifier; ordinary words beginning with "来" must stay CHAT.
        "来不及",
        "来生缘",
        "来自哪里",
        "来日方长",
        "来看看",
        "来一杯咖啡",
        "来周杰伦",
    ],
)
def test_lai_false_positives_stay_chat(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.query is None
    assert intent.index is None


@pytest.mark.parametrize(
    "text,expected_query",
    [
        # A weak "放" is a model-resolved candidate only. It must not
        # start audio locally, but this envelope lets the model distinguish
        # song titles such as "屋顶" from ordinary words like "放假".
        ("放屋顶", "屋顶"),
        ("放学了吗", "学了吗"),
        ("放心吧", "心吧"),
        ("放假去哪", "假去哪"),
        ("放弃这个想法", "弃这个想法"),
        ("放大一点", "大一点"),
    ],
)
def test_fang_without_separator_is_model_resolved_candidate(
    router: IntentRouter, text: str, expected_query: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query
    assert intent.index is None


@pytest.mark.parametrize(
    "text,expected_query",
    [
        ("放 晴天", "晴天"),
        ("给我放晴天", "晴天"),
        ("帮我放晴天", "晴天"),
    ],
)
def test_fang_with_bridge_space_plays(router: IntentRouter, text: str, expected_query: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query, (text, intent)
    assert intent.index is None


@pytest.mark.parametrize(
    "text,expected_query",
    [
        ("给我放 晴天", "晴天"),
        ("帮我放 一首民谣", "民谣"),
        ("播放 一首轻音乐", "轻音乐"),
    ],
)
def test_strong_prefix_with_bridge_space(router: IntentRouter, text: str, expected_query: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query, (text, intent)
    assert intent.index is None


# ------------------------------------------------ ordinal + interrogative tail


@pytest.mark.parametrize(
    "text",
    [
        "播放第二首是谁唱的",
        "播放第三首叫什么",
        "播放第一首怎么样",
        "播放第2首好听吗",
        "播放第二首是什么歌",
        "播放第二首谁唱的",
        "播放第二首是谁唱的？",
        "播放第三首叫什么!",
    ],
)
def test_ordinal_with_question_tail_stays_chat(
    router: IntentRouter, text: str
) -> None:
    """A 'play … ordinal + question' sentence is a question, not a play
    command. The router must not silently enter PLAY even though the
    sentence begins with the strong prefix.
    """
    intent = router.route(text)
    assert intent.type == IntentType.CHAT, (text, intent)
    assert intent.index is None
    assert intent.query is None


@pytest.mark.parametrize(
    "text,expected_query",
    [
        ("播放第一滴泪", "第一滴泪"),
        ("播放第二人生", "第二人生"),
        ("播放第三人称", "第三人称"),
    ],
)
def test_song_names_with_first_or_second_keep_their_characters(
    router: IntentRouter, text: str, expected_query: str
) -> None:
    """Real song / phrase names that begin with '第一/第二/第三' but are
    NOT '第N首' must stay as the song query. The ordinal-question guard
    must not over-match.
    """
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.query == expected_query, (text, intent)
    assert intent.index is None


@pytest.mark.parametrize(
    "text,expected_index",
    [
        ("播放第二首", 1),
        ("放第二首", 1),
        ("来第三首", 2),
    ],
)
def test_ordinal_alone_still_plays(
    router: IntentRouter, text: str, expected_index: int
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.PLAY, (text, intent)
    assert intent.index == expected_index, (text, intent)
    assert intent.query is None


@pytest.mark.parametrize(
    "text",
    ["播放统计", "听歌统计", "最常听的歌手", "我最常听谁", "我常听什么歌"],
)
def test_playback_statistics_queries_route_locally(
    router: IntentRouter, text: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.SHOW_PLAYBACK_STATS


@pytest.mark.parametrize(
    "text",
    ["你记得我喜欢什么吗", "我的偏好是什么", "你记得我的偏好吗", "我保存的偏好"],
)
def test_explicit_preference_queries_route_locally(router: IntentRouter, text: str) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.SHOW_PREFERENCES


@pytest.mark.parametrize(
    ("text", "sentiment", "value"),
    [
        ("我一直喜欢周杰伦", "like", "周杰伦"),
        ("我平时爱听民谣", "like", "民谣"),
        ("我通常不听金属", "dislike", "金属"),
        ("我一直不爱听说唱", "dislike", "说唱"),
    ],
)
def test_durable_preference_statements_are_saved_locally(
    router: IntentRouter, text: str, sentiment: str, value: str
) -> None:
    intent = router.route(text)
    assert intent.type == IntentType.REMEMBER_PREFERENCE
    assert intent.preference_sentiment == sentiment
    assert intent.preference_value == value


@pytest.mark.parametrize("text", ["给我放周杰伦", "我想听民谣", "推荐一些摇滚"])
def test_one_off_music_requests_do_not_become_durable_preferences(
    router: IntentRouter, text: str
) -> None:
    assert router.route(text).type != IntentType.REMEMBER_PREFERENCE
