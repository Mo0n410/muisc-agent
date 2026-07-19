from app.voice.speech_text import prepare_speech_text


def test_numbered_recommendations_are_compact_for_speech() -> None:
    reply = """我为你推荐以下歌曲：
1. 《慢慢喜欢你》- 莫文蔚
2. 《消愁》- 毛不易
3. 《Love Story》- Taylor Swift
你想播放哪一首？例如说“播放第一首”。"""

    assert prepare_speech_text(reply) == "为你推荐 3 首歌，请说播放第几首。"


def test_single_recommendation_keeps_only_title_for_speech() -> None:
    reply = "我推荐《Perfect (Live)》- Ed Sheeran，需要直接播放吗？"

    assert prepare_speech_text(reply) == "推荐 Perfect，需要播放吗？"


def test_playback_acknowledgement_omits_artist_and_preserves_english() -> None:
    reply = "正在播放：Shape Of You (Live) - Ed Sheeran"

    assert prepare_speech_text(reply) == "正在播放 Shape Of You。"


def test_non_chinese_song_title_is_preserved_for_the_provider() -> None:
    reply = "我推荐《처음 그날》- My Little Memory，需要直接播放吗？"

    assert prepare_speech_text(reply) == "推荐 처음 그날，需要播放吗？"


def test_long_chat_reply_is_truncated_at_a_natural_boundary() -> None:
    reply = "这是第一句，已经讲完。第二句内容很长，需要继续说明很多细节，超过播报上限以后不应继续朗读。"

    assert prepare_speech_text(reply, max_chars=18) == "这是第一句，已经讲完。"


def test_default_preserves_a_complete_story_under_two_hundred_characters() -> None:
    reply = (
        "从前，有一只住在森林里的小松鼠，它总是在秋天把松果藏在不同的树洞里。"
        "可到了冬天，它常常忘记藏在哪儿。结果，这些被遗忘的松果在春天长成了新的松树。"
        "你看，有时候小小的糊涂，也会带来美好的意外呢。"
    )

    assert len(reply) > 60
    assert len(reply) < 200
    assert prepare_speech_text(reply) == reply
