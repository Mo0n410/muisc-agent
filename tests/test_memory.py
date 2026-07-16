from __future__ import annotations

from pathlib import Path

from app.db import Database
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.preference_repository import PreferenceRepository


def test_save_and_read_messages(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = ConversationRepository(db)
    repo.add_message("s1", "u1", "user", "hi")
    repo.add_message("s1", "u1", "assistant", "hello")

    rows = repo.recent_messages("s1", limit=10)
    assert len(rows) == 2
    assert rows[0]["role"] == "user"
    assert rows[0]["content"] == "hi"
    assert rows[1]["role"] == "assistant"
    assert rows[1]["content"] == "hello"


def test_only_reads_specified_session(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = ConversationRepository(db)
    repo.add_message("s1", "u1", "user", "A")
    repo.add_message("s2", "u1", "user", "B")

    s1_rows = repo.recent_messages("s1", limit=10)
    s2_rows = repo.recent_messages("s2", limit=10)
    assert [r["content"] for r in s1_rows] == ["A"]
    assert [r["content"] for r in s2_rows] == ["B"]


def test_limit_recent_messages(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = ConversationRepository(db)
    for i in range(5):
        repo.add_message("s1", "u1", "user", f"u{i}")
        repo.add_message("s1", "u1", "assistant", f"a{i}")

    rows = repo.recent_messages("s1", limit=4)
    contents = [r["content"] for r in rows]
    assert contents == ["u3", "a3", "u4", "a4"]


def test_message_order_is_chronological(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = ConversationRepository(db)
    repo.add_message("s1", "u1", "user", "first")
    repo.add_message("s1", "u1", "assistant", "second")
    repo.add_message("s1", "u1", "user", "third")

    rows = repo.recent_messages("s1", limit=10)
    assert [r["content"] for r in rows] == ["first", "second", "third"]


def test_invalid_role_rejected(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = ConversationRepository(db)
    try:
        repo.add_message("s1", "u1", "system", "oops")
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid role")


def test_preference_upsert_insert_and_update(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    rows = repo.list_for_user("u1")
    assert len(rows) == 1
    assert rows[0]["value"] == "周杰伦"
    assert rows[0]["sentiment"] == "like"

    # second insert with same key updates in place (still 1 row)
    repo.upsert("u1", "artist", "周杰伦", "like")
    rows = repo.list_for_user("u1")
    assert len(rows) == 1


def test_preference_sentiment_can_be_overwritten(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "genre", "摇滚", "like")
    repo.upsert("u1", "genre", "摇滚", "dislike")
    rows = repo.list_for_user("u1")
    assert len(rows) == 1
    assert rows[0]["sentiment"] == "dislike"


def test_preferences_isolated_per_user(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    repo.upsert("u2", "artist", "陈奕迅", "like")

    u1 = repo.list_for_user("u1")
    u2 = repo.list_for_user("u2")
    assert [r["value"] for r in u1] == ["周杰伦"]
    assert [r["value"] for r in u2] == ["陈奕迅"]


def test_preference_kind_validation(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    try:
        repo.upsert("u1", "mood", "happy", "like")
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid kind")


# ----------------------------------------------- delete_by_value (FORGET_PREFERENCE)


def test_delete_by_value_returns_row_count(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    assert repo.delete_by_value("u1", "周杰伦") == 1
    # Second call removes nothing.
    assert repo.delete_by_value("u1", "周杰伦") == 0


def test_delete_by_value_exact_match_only(temp_db_path: Path) -> None:
    """LIKE-style partial matches must NOT happen: only the exact value
    row is removed, and similar names (suffix / prefix / substring) stay.
    """
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    repo.upsert("u1", "artist", "周杰伦现场版", "like")
    repo.upsert("u1", "artist", "最喜欢周杰伦", "like")

    removed = repo.delete_by_value("u1", "周杰伦")
    assert removed == 1
    remaining = repo.list_for_user("u1")
    remaining_values = sorted(r["value"] for r in remaining)
    assert remaining_values == ["周杰伦现场版", "最喜欢周杰伦"]


def test_delete_legacy_compound_value_repairs_only_known_bad_tails(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "genre", "民谣，给我", "like")
    repo.upsert("u1", "genre", "民谣，推荐一首歌", "like")
    repo.upsert("u1", "artist", "周杰伦现场版", "like")

    assert repo.delete_exact_or_legacy_compound_value("u1", "民谣") == 2
    assert [row["value"] for row in repo.list_for_user("u1")] == ["周杰伦现场版"]
    assert repo.delete_exact_or_legacy_compound_value("u1", "周杰伦") == 0
    assert [row["value"] for row in repo.list_for_user("u1")] == ["周杰伦现场版"]


def test_list_for_user_repairs_legacy_spoken_genre_without_touching_names(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    db.execute(
        "INSERT INTO preferences (user_id, kind, value, sentiment, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            "u1",
            "genre",
            "点摇滚",
            "like",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
        ),
    )
    repo.upsert("u1", "artist", "一点周杰伦", "like")

    assert repo.list_for_user("u1") == [
        {"kind": "artist", "value": "一点周杰伦", "sentiment": "like"},
        {"kind": "genre", "value": "摇滚", "sentiment": "like"},
    ]
    assert [row["value"] for row in db.fetchall("SELECT value FROM preferences ORDER BY id")] == [
        "摇滚",
        "一点周杰伦",
    ]


def test_list_for_user_repairs_legacy_genre_recommendation_tail(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "genre", "民谣，给我推荐一首", "like")
    repo.upsert("u1", "genre", "民谣，给我推荐几首", "like")

    assert repo.list_for_user("u1") == [
        {"kind": "genre", "value": "民谣", "sentiment": "like"}
    ]


def test_delete_by_value_isolates_per_user(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    repo.upsert("u2", "artist", "周杰伦", "like")

    removed = repo.delete_by_value("u1", "周杰伦")
    assert removed == 1

    # u1's row is gone, u2's row is untouched.
    assert repo.list_for_user("u1") == []
    assert [r["value"] for r in repo.list_for_user("u2")] == ["周杰伦"]


def test_delete_by_value_covers_all_kinds(temp_db_path: Path) -> None:
    """The same (user, value) may exist in multiple ``kind`` buckets if
    it was re-stored (e.g. once as 'artist' and later as 'general'). Both
    rows must be removed by a single delete_by_value() call.
    """
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    repo.upsert("u1", "general", "周杰伦", "dislike")

    removed = repo.delete_by_value("u1", "周杰伦")
    assert removed == 2
    assert repo.list_for_user("u1") == []


def test_delete_by_value_empty_raises(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦", "like")
    for empty in ("", "   ", None):
        try:
            repo.delete_by_value("u1", empty)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for empty={empty!r}")
    # Nothing was deleted by any of the empty attempts.
    assert repo.list_for_user("u1") == [
        {"kind": "artist", "value": "周杰伦", "sentiment": "like"}
    ]


def test_delete_by_value_nonexistent_returns_zero(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    repo = PreferenceRepository(db)
    assert repo.delete_by_value("u1", "不存在") == 0


def test_playback_history_is_user_and_session_scoped(temp_db_path: Path) -> None:
    from app.repositories.playback_history_repository import PlaybackHistoryRepository
    from app.schemas import TrackDTO

    db = Database(temp_db_path)
    db.initialize()
    repo = PlaybackHistoryRepository(db)
    track = TrackDTO(id="t1", name="晴天", artists=["周杰伦"], source="mock")
    repo.add("u1", "s1", track)
    repo.add("u2", "s2", track)

    assert repo.recent_for_user("u1")[0]["track_name"] == "晴天"
    assert repo.recent_for_user("u1", session_id="s2") == []
    assert repo.recent_for_user("u2")[0]["session_id"] == "s2"
    assert repo.recent_tracks_for_user("u1", session_id="s1") == [track]


def test_listening_stats_uses_actual_plays_and_is_user_scoped(temp_db_path: Path) -> None:
    from app.repositories.playback_history_repository import PlaybackHistoryRepository
    from app.schemas import TrackDTO

    db = Database(temp_db_path)
    db.initialize()
    repo = PlaybackHistoryRepository(db)
    sunny_day = TrackDTO(id="t1", name="晴天", artists=["周杰伦"], source="mock")
    rice = TrackDTO(id="t2", name="稻香", artists=["周杰伦"], source="mock")
    decade = TrackDTO(id="t3", name="十年", artists=["陈奕迅"], source="mock")

    repo.add("u1", "s1", sunny_day)
    repo.add("u1", "s2", sunny_day)
    repo.add("u1", "s1", rice)
    repo.add("u1", "s1", decade)
    repo.add("u2", "s3", decade)

    stats = repo.listening_stats_for_user("u1", limit=2)

    assert stats == {
        "total_plays": 4,
        "artists": [
            {"name": "周杰伦", "play_count": 3},
            {"name": "陈奕迅", "play_count": 1},
        ],
        "tracks": [
            {
                "track_id": "t1",
                "name": "晴天",
                "artists": ["周杰伦"],
                "play_count": 2,
            },
            {
                "track_id": "t2",
                "name": "稻香",
                "artists": ["周杰伦"],
                "play_count": 1,
            },
        ],
    }
