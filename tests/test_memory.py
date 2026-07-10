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
