"""One memory across the hub, Instagram and GitHub: people, hooks, write-through."""
from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.agent import loop as github_loop
from backend.agent import tool_registry
from backend.memory import action_log, shared
from backend.memory import store as memory_store
from hub import chat as hub_chat
from hub import memory
from hub.app import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _uid() -> str:
    return uuid.uuid4().hex[:8]


def test_people_roundtrip_find_and_delete():
    uid = _uid()
    name, alias = f"yathin-{uid}", f"alias-{uid}"
    pid = memory.add_person(name, aliases=[alias], instagram_handle="@yathinkumar_2008",
                            github_handle="playingkinggame", notes="owner")
    try:
        found = memory.find_person(alias)
        assert found and found["id"] == pid
        assert found["instagram_handle"] == "yathinkumar_2008"
        assert memory.find_person("@playingkinggame")["id"] == pid
        assert memory.update_person(pid, notes="the owner")["notes"] == "the owner"
        assert any(person["id"] == pid for person in memory.people())
    finally:
        assert memory.delete_person(pid) is True
    assert memory.find_person(name) is None


def test_upsert_person_merges_aliases_and_handles():
    uid = _uid()
    name, alias = f"person-{uid}", f"nick-{uid}"
    pid = memory.upsert_person(name, aliases=[alias], instagram_handle=f"ig_{uid}")
    try:
        assert memory.upsert_person(alias, aliases=[f"second-{uid}"], github_handle=f"gh_{uid}") == pid
        person = memory.find_person(name)
        assert person["instagram_handle"] == f"ig_{uid}" and person["github_handle"] == f"gh_{uid}"
        assert f"second-{uid}" in person["aliases"]
    finally:
        memory.delete_person(pid)


def test_hub_facts_never_store_secrets():
    fake = "ghp_" + "a" * 36
    assert memory.add_fact("deploy token " + fake) == ""
    assert not any(fake in item["text"] for item in memory.facts())
    refused = asyncio.run(hub_chat._hub_tool("remember", {"fact": "token " + fake}, "s", "", {}))
    assert refused["ok"] is False


def test_instagram_remember_rejects_secrets(client):
    from instagram import app as ig

    fake = "ghp_" + "z" * 36
    # The local JSON and the shared facts both stay clean.
    assert asyncio.run(ig.run_tool("remember", {"fact": fake}))["ok"] is False
    assert not any(fake in item["text"] for item in memory.facts())
    assert not any(fake in fact["text"] for fact in ig.load_mem()["facts"])


def test_shared_context_has_facts_people_and_recent_actions():
    uid = _uid()
    pid = memory.add_person(f"person-{uid}", aliases=[f"nick-{uid}"], instagram_handle=f"ig_{uid}",
                            github_handle=f"gh_{uid}")
    fid = memory.add_fact(f"person-{uid} prefers short captions")
    marker = f"marker-{uid}"
    action_log.log_action("zytest_action", "read", result_summary=marker)
    try:
        block = memory.shared_context()
        assert f"person-{uid}" in block and f"ig_{uid}" in block and f"gh_{uid}" in block
        assert "prefers short captions" in block
        assert marker in block
    finally:
        memory.delete_person(pid)
        memory.del_fact(fid)


def test_hub_startup_registers_the_shared_memory(client):
    assert shared.is_registered()
    uid = _uid()
    pid = memory.add_person(f"person-{uid}", github_handle=f"gh_{uid}")
    try:
        assert f"gh_{uid}" in shared.shared_context()
    finally:
        memory.delete_person(pid)


def test_github_remember_and_forget_write_through(client):
    key = f"zytest {_uid()}"
    try:
        asyncio.run(tool_registry.execute_tool(
            "remember", {"key": key, "value": "likes squash merges"}, tool_registry.ToolContext()))
        assert any(item["text"] == f"{key}: likes squash merges" for item in memory.facts())
        assert "likes squash merges" in shared.shared_context()
        asyncio.run(tool_registry.execute_tool("forget", {"key": key}, tool_registry.ToolContext()))
        assert not any(key in item["text"] for item in memory.facts())
    finally:
        memory_store.delete_memory(key)
        memory.forget(key)


def test_instagram_remember_forget_and_alias_write_through(client):
    from instagram import app as ig

    uid = _uid()
    fact, nick = f"zytest insta {uid}", f"nick-{uid}"
    person = None
    try:
        asyncio.run(ig.run_tool("remember", {"fact": fact}))
        assert any(item["text"] == fact for item in memory.facts())
        asyncio.run(ig.run_tool("save_alias", {"nickname": nick, "username": f"ig_{uid}"}))
        person = memory.find_person(nick)
        assert person and person["instagram_handle"] == f"ig_{uid}"
        assert ig.match_contacts(nick)[0] == (f"ig_{uid}", 1.0)
        asyncio.run(ig.run_tool("forget", {"query": fact}))
        assert not any(item["text"] == fact for item in memory.facts())
    finally:
        memory.forget(fact)
        if person:
            memory.delete_person(person["id"])


def test_github_who_is_checks_shared_people_first(client):
    uid = _uid()
    name = f"person-{uid}"
    pid = memory.add_person(name, instagram_handle=f"ig_{uid}", github_handle=f"gh_{uid}")
    try:
        result = asyncio.run(tool_registry.execute_tool("who_is", {"name": name}, tool_registry.ToolContext()))
        assert result.data["instagram_handle"] == f"ig_{uid}"
        assert result.data["github_handle"] == f"gh_{uid}"
    finally:
        memory.delete_person(pid)


def test_github_system_prompt_carries_shared_memory(client):
    uid = _uid()
    pid = memory.add_person(f"person-{uid}", github_handle=f"gh_{uid}")
    try:
        context = github_loop._memory_context()
        assert "Shared memory" in context and f"gh_{uid}" in context
    finally:
        memory.delete_person(pid)


def test_hub_who_is_and_recall_activity(client):
    uid = _uid()
    name, marker = f"person-{uid}", f"zytest-marker-{uid}"
    pid = memory.add_person(name, instagram_handle=f"ig_{uid}")
    action_log.log_action("zytest_action", "read", result_summary=marker)
    try:
        who = asyncio.run(hub_chat._hub_tool("who_is", {"name": name}, "s", "", {}))
        assert who["instagram_handle"] == f"ig_{uid}"
        found = asyncio.run(hub_chat._hub_tool("recall_activity", {"query": marker}, "s", "", {}))
        assert found["items"] and marker in found["items"][0]["detail"]
    finally:
        memory.delete_person(pid)


def test_hub_remember_person_records_both_handles(client):
    uid = _uid()
    name, alias = f"yathin-{uid}", f"y-{uid}"
    result = asyncio.run(hub_chat._hub_tool(
        "remember_person",
        {"name": name, "aliases": [alias], "instagram_handle": "@yathinkumar_2008",
         "github_handle": "playingkinggame"},
        "s", "", {},
    ))
    try:
        assert result["ok"] is True
        assert result["person"]["github_handle"] == "playingkinggame"
        person = memory.find_person(alias)
        assert person["instagram_handle"] == "yathinkumar_2008"
    finally:
        memory.delete_person(result["id"])


def test_people_api_lists_and_deletes(client):
    uid = _uid()
    pid = memory.add_person(f"person-{uid}", github_handle=f"gh_{uid}")
    assert any(row["id"] == pid for row in client.get("/api/hub/people").json())
    assert client.delete(f"/api/hub/people/{pid}").json() == {"ok": True}
    assert not any(row["id"] == pid for row in client.get("/api/hub/people").json())


def test_apps_keep_working_without_the_hub():
    """Standalone GitHub app: local memory works, nothing is mirrored anywhere."""
    shared.reset()
    key = f"zytest standalone {_uid()}"
    try:
        assert not shared.is_registered()
        assert shared.shared_context() == ""
        asyncio.run(tool_registry.execute_tool(
            "remember", {"key": key, "value": "works alone"}, tool_registry.ToolContext()))
        assert memory_store.get_memory(key)["value"] == "works alone"
        assert not any(key in item["text"] for item in memory.facts())
        assert shared.find_person("anyone") is None
    finally:
        memory_store.delete_memory(key)
