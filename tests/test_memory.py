"""Memory store, action log, repo index and summary tests (local SQLite only)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from backend.db import init_db
from backend.memory import action_log, recall, repo_index, store, summarizer


@pytest.fixture(scope="module", autouse=True)
def prepared_db():
    init_db()


def unique(prefix: str) -> str:
    return f"{prefix} {uuid.uuid4().hex[:8]}"


def test_memory_roundtrip():
    key = unique("test preference")
    store.upsert_memory(key, "uses dark mode")
    assert any(item["key"] == key for item in store.list_memories(limit=500))

    updated = store.upsert_memory(key, "uses light mode")
    assert updated["value"] == "uses light mode"

    assert store.get_memory(key)["value"] == "uses light mode"
    assert store.delete_memory(key) is True
    assert store.get_memory(key) is None
    assert store.delete_memory(key) is False


def test_memory_rejects_secrets():
    fake = "ghp_" + "b" * 36
    with pytest.raises(store.MemoryError):
        store.upsert_memory(unique("token"), fake)


def test_memory_rejects_invalid_key():
    with pytest.raises(store.MemoryError):
        store.upsert_memory("-bad key-", "value")


def test_chat_turns_are_persisted_and_cleared():
    session = uuid.uuid4().hex
    store.add_chat_turn(session, "user", "hello")
    store.add_chat_turn(session, "assistant", "hi there", provider="groq")
    turns = store.list_chat_turns(session)
    assert [turn["role"] for turn in turns] == ["user", "assistant"]
    assert store.clear_chat(session) == 2
    assert store.list_chat_turns(session) == []


def test_action_log_roundtrip_and_filters():
    repo = f"octo/test-{uuid.uuid4().hex[:6]}"
    action_id = action_log.log_action(
        "list_repos",
        "read",
        inputs={"visibility": "all"},
        result_summary="Found 3 repositories.",
        repo=repo,
        success=True,
        duration_ms=12,
    )
    assert action_id is not None

    item = action_log.get_action(action_id)
    assert item and item["tool_name"] == "list_repos"
    assert item["repo"] == repo

    items, total = action_log.list_actions(repo=repo)
    assert total >= 1
    assert items[0]["id"] == action_id

    stats = action_log.action_stats(days=30)
    assert stats["total"] >= 1


def test_action_log_redacts_secret_inputs():
    fake = "sk-" + "c" * 32
    action_id = action_log.log_action("test_secret", "read", inputs={"key": fake})
    item = action_log.get_action(action_id)
    assert fake not in str(item["inputs"])


def test_repo_index_upsert_and_search():
    name = f"octo/indexed-{uuid.uuid4().hex[:6]}"
    repo_index.index_repo(
        {
            "full_name": name,
            "name": name.split("/")[-1],
            "description": "A tiny demo project",
            "language": "Python",
            "topics": ["demo"],
            "stargazers_count": 3,
            "private": True,
        }
    )
    found = repo_index.search_index("indexed-", limit=50)
    assert any(item["repo_full_name"] == name for item in found)
    assert repo_index.get_indexed_repo(name)["stars"] == 3
    stats = repo_index.index_stats()
    assert stats["total"] >= 1


def test_recall_combines_sources():
    key = unique("recall test")
    store.upsert_memory(key, "remember the release checklist")
    result = recall.search("recall", limit=10)
    assert result["summary"]
    assert any(item["key"] == key for item in result["memories"])


def test_summary_period_keys():
    assert summarizer._period_key("daily", "2026-01-02") == "2026-01-02"
    with pytest.raises(ValueError):
        summarizer._period_key("hourly")
    with pytest.raises(ValueError):
        summarizer._period_key("daily", "not-a-date")


def test_summary_fallback_wording():
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    text = summarizer._fallback_summary("daily", "2026-01-02", [])
    assert "2026-01-02" in text
    assert isinstance(start, datetime)
