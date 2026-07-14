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

    assert prepare_speech_text(reply) == "推荐 perfect，需要播放吗？"


def test_playback_acknowledgement_omits_artist_and_normalises_english() -> None:
    reply = "正在播放：Shape Of You (Live) - Ed Sheeran"

    assert prepare_speech_text(reply) == "正在播放 shape of you。"


def test_unsupported_song_script_becomes_a_short_spoken_description() -> None:
    reply = "我推荐《처음 그날》- My Little Memory，需要直接播放吗？"

    assert prepare_speech_text(reply) == "推荐一首外语歌曲，需要播放吗？"


def test_long_chat_reply_is_truncated_at_a_natural_boundary() -> None:
    reply = "这是第一句，已经讲完。第二句内容很长，需要继续说明很多细节，超过播报上限以后不应继续朗读。"

    assert prepare_speech_text(reply, max_chars=18) == "这是第一句，已经讲完。"
