import sqlite3
import pytest

from eco_ai import history_store


@pytest.fixture
def history_db(tmp_path, monkeypatch):
    database_path = tmp_path / "eco_test.db"
    monkeypatch.setattr(history_store, "DATABASE_PATH", database_path)

    with sqlite3.connect(database_path) as connection:
        connection.execute("""
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT
            )
        """)
        connection.execute("INSERT INTO users (id) VALUES (1)")
        connection.execute("INSERT INTO users (id) VALUES (2)")

    history_store.init_db()
    return database_path


def sample_snapshot(timestamp="2026-11-12T10:00:00+00:00"):
    return {
        "timestamp_utc": timestamp,
        "eco_ai_status": "success",
        "system": {
            "cpu": {"usage_percent": 25.5},
            "memory": {"usage_percent": 70.0},
        },
        "water": {
            "direct_cooling_water": {
                "litres": None,
                "status": "unknown_cooling_type",
            }
        },
    }


def test_save_and_list_snapshot(history_db):
    snapshot = sample_snapshot()

    record_id = history_store.save_snapshot(1, snapshot)
    records = history_store.list_snapshots(1)

    assert record_id > 0
    assert len(records) == 1
    assert records[0]["id"] == record_id
    assert records[0]["snapshot"] == snapshot
    assert records[0]["captured_at"] == snapshot["timestamp_utc"]


def test_user_cannot_read_another_users_history(history_db):
    history_store.save_snapshot(1, sample_snapshot())

    assert history_store.list_snapshots(2) == []


def test_history_is_isolated_between_users(history_db):
    first = sample_snapshot("2026-11-12T10:00:00+00:00")
    second = sample_snapshot("2026-11-12T11:00:00+00:00")

    history_store.save_snapshot(1, first)
    history_store.save_snapshot(2, second)

    assert history_store.list_snapshots(1)[0]["snapshot"] == first
    assert history_store.list_snapshots(2)[0]["snapshot"] == second


@pytest.mark.parametrize("user_id", [0, -1, True, "1", None])
def test_invalid_user_id_is_rejected(history_db, user_id):
    with pytest.raises(ValueError):
        history_store.list_snapshots(user_id)


@pytest.mark.parametrize("snapshot", [None, [], "invalid", 123])
def test_invalid_snapshot_type_is_rejected(history_db, snapshot):
    with pytest.raises(ValueError):
        history_store.save_snapshot(1, snapshot)


def test_snapshot_requires_timestamp(history_db):
    with pytest.raises(ValueError, match="timestamp_utc"):
        history_store.save_snapshot(1, {"system": {}})


def test_snapshot_rejects_non_json_values(history_db):
    snapshot = sample_snapshot()
    snapshot["invalid"] = object()

    with pytest.raises(ValueError, match="invalid JSON"):
        history_store.save_snapshot(1, snapshot)


@pytest.mark.parametrize("limit", [0, -1, 501, True, "10"])
def test_invalid_history_limit_is_rejected(history_db, limit):
    with pytest.raises(ValueError):
        history_store.list_snapshots(1, limit=limit)


def test_history_limit_and_newest_first_order(history_db):
    older = sample_snapshot("2026-11-12T10:00:00+00:00")
    middle = sample_snapshot("2026-11-12T11:00:00+00:00")
    newest = sample_snapshot("2026-11-12T12:00:00+00:00")

    history_store.save_snapshot(1, older)
    history_store.save_snapshot(1, middle)
    history_store.save_snapshot(1, newest)

    records = history_store.list_snapshots(1, limit=2)

    assert len(records) == 2
    assert records[0]["snapshot"] == newest
    assert records[1]["snapshot"] == middle


def test_init_db_is_safe_to_run_more_than_once(history_db):
    history_store.init_db()
    history_store.save_snapshot(1, sample_snapshot())

    assert len(history_store.list_snapshots(1)) == 1


def test_snapshot_table_has_user_foreign_key(history_db):
    with sqlite3.connect(history_db) as connection:
        foreign_keys = connection.execute(
            "PRAGMA foreign_key_list(eco_ai_history)"
        ).fetchall()

    assert any(
        row[2] == "users" and row[3] == "user_id"
        for row in foreign_keys
    )
