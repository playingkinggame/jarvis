"""Commitment memory + reminders: time parsing, capture from plain speech, due-firing, API, chat paths."""
from __future__ import annotations

import time
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from hub import chat as hub_chat
from hub import commitments, memory
from hub.app import app

# Thursday 3 December 2026, 15:00:00 in the owner's timezone.
NOW = datetime(2026, 12, 3, 15, 0, 0, tzinfo=commitments._tz())


@pytest.fixture(autouse=True)
def clean_table():
    memory._q("delete from commitments")
    yield
    memory._q("delete from commitments")


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def at(text: str):
    due, rest = commitments.parse_when(text, NOW)
    return (due.strftime("%a %d %H:%M:%S") if due else None), rest


@pytest.mark.parametrize(
    "phrase, due, rest",
    [
        ("submit the assignment tonight", "Thu 03 21:00:00", "submit the assignment"),
        ("drink water in 10 seconds", "Thu 03 15:00:10", "drink water"),
        ("call mom in half an hour", "Thu 03 15:30:00", "call mom"),
        ("email Raj at 5pm", "Thu 03 17:00:00", "email Raj"),
        ("meet at 9am", "Fri 04 09:00:00", "meet"),  # 9am already passed today
        ("call the bank tomorrow morning", "Fri 04 09:00:00", "call the bank"),
        ("send the report on friday at 3:30pm", "Fri 04 15:30:00", "send the report"),
        ("finish slides next monday", "Mon 07 09:00:00", "finish slides"),
        ("stretch in 2 minutes", "Thu 03 15:02:00", "stretch"),
        ("pay rent 2026-12-05 18:30:15", "Sat 05 18:30:15", "pay rent"),
        ("take medicine at 5", "Thu 03 17:00:00", "take medicine"),  # next 5 o'clock
        ("review the PR by eod", "Thu 03 18:00:00", "review the PR"),
        ("go home in an hour", "Thu 03 16:00:00", "go home"),
    ],
)
def test_parse_when(phrase, due, rest):
    assert at(phrase) == (due, rest)


def test_no_time_in_text():
    assert commitments.parse_when("do the laundry", NOW)[0] is None


def test_tonight_said_late_still_lands_in_the_future():
    late = datetime(2026, 12, 3, 21, 30, tzinfo=commitments._tz())
    due, _ = commitments.parse_when("finish it tonight", late)
    assert due and due > late and due.hour == 23


def test_past_iso_is_not_a_due_time():
    assert commitments.parse_when("pay rent 2020-01-01 10:00", NOW)[0] is None


def _texts(items):
    return [(i["text"], i["due_text"] != "no time set") for i in items]


def test_capture_promise_with_time():
    saved = commitments.capture("I'll submit the assignment tonight")
    assert _texts(saved) == [("Submit the assignment", True)]


def test_capture_remind_me_with_relative_time():
    saved = commitments.capture("remind me in 90 seconds to stretch")
    assert _texts(saved) == [("Stretch", True)]
    assert 85 < saved[0]["due_ts"] - time.time() < 95


def test_capture_two_promises_in_one_sentence():
    saved = commitments.capture("Tonight I will finish the report and I have to email Raj tomorrow at 9am")
    assert [i["text"] for i in saved] == ["Finish the report", "Email Raj"]
    assert saved[1]["due_text"].startswith("tomorrow")


def test_capture_undated_promise_is_kept_without_a_time():
    saved = commitments.capture("I need to call the bank")
    assert _texts(saved) == [("Call the bank", False)]


def test_undated_promise_can_be_switched_off():
    memory._q("delete from commitments")
    assert commitments.capture("I need to call the bank", allow_undated=False) == []


@pytest.mark.parametrize(
    "chatter",
    ["I'll be back soon", "I'll see", "will you remind me?", "how do I attach a folder?", "I'll let you know", "I will", "hello there"],
)
def test_chatter_is_not_a_commitment(chatter):
    assert commitments.capture(chatter) == []


def test_order_for_an_app_is_not_a_promise_but_remind_me_still_counts():
    assert commitments.capture("I'll post a photo on instagram tonight", explicit_only=True) == []
    saved = commitments.capture("remind me to post on instagram at 6pm", explicit_only=True)
    assert [i["text"] for i in saved] == ["Post on instagram"]


def test_secrets_are_never_stored():
    assert commitments.capture("remind me to use ghp_abcdefghijklmnopqrstuvwxyz0123456789ab tonight") == []


def test_duplicates_are_merged():
    a = commitments.add("Call dad", NOW)
    b = commitments.add("call dad", NOW)
    assert a["id"] == b["id"] and commitments.open_count() == 1


def test_fire_due_nudges_once():
    soon = commitments.add("Stretch", time.time() + 1)
    later = commitments.add("Later", time.time() + 3600)
    assert commitments.fire_due(time.time()) == []          # not yet
    fired = commitments.fire_due(time.time() + 2)
    assert [i["id"] for i in fired] == [soon["id"]]
    assert commitments.fire_due(time.time() + 2) == []      # second tab gets nothing
    assert commitments.next_due() == pytest.approx(later["due_ts"])


def test_snooze_rearms_and_done_stops():
    item = commitments.add("Stretch", time.time() + 1)
    commitments.fire_due(time.time() + 2)
    snoozed = commitments.snooze(item["id"], 10)
    assert snoozed["notified"] is False and 590 < snoozed["due_ts"] - time.time() < 610
    commitments.set_status(item["id"], "done")
    assert commitments.fire_due(time.time() + 9999) == [] and commitments.open_count() == 0


def test_find_matches_all_words():
    commitments.add("Submit the chemistry assignment", NOW)
    commitments.add("Submit the tax form", NOW)
    assert len(commitments.find("submit")) == 2
    assert [i["text"] for i in commitments.find("submit chemistry")] == ["Submit the chemistry assignment"]


def test_list_request_detection():
    for yes in ("what are my reminders?", "show my reminders", "list my commitments", "my reminders", "what did I promise?"):
        assert commitments.is_list_request(yes), yes
    for no in ("remind me to drink water", "I'll call mom", "hello"):
        assert not commitments.is_list_request(no), no


# ------------------------------------------------------------------ chat paths (no model configured)
@pytest.mark.asyncio
async def test_pure_promise_is_answered_without_a_model():
    res = await hub_chat.hub_chat([{"role": "user", "content": "I'll submit the assignment tonight"}], "c1")
    assert res["provider"] is None
    assert "Submit the assignment" in res["reply"] and res["commitments"][0]["text"] == "Submit the assignment"


@pytest.mark.asyncio
async def test_list_is_answered_from_the_table():
    commitments.add("Call dad", NOW)
    res = await hub_chat.hub_chat([{"role": "user", "content": "what are my reminders?"}], "c2")
    assert "Call dad" in res["reply"] and res["provider"] is None


@pytest.mark.asyncio
async def test_hub_tools_add_update_and_snooze():
    acc = {"steps": [], "suggestions": [], "pending": None, "commitments": [], "pointer": None}
    out = await hub_chat._hub_tool("add_commitment", {"text": "Water the plants", "when": "in 5 minutes"}, "s", "x", acc)
    assert out["ok"] and acc["commitments"][0]["text"] == "Water the plants"
    again = await hub_chat._hub_tool("add_commitment", {"text": "water the plants", "when": "in 5 minutes"}, "s", "x", acc)
    assert again["ok"] and commitments.open_count() == 1          # the same promise is never saved twice
    snoozed = await hub_chat._hub_tool("update_commitment", {"query": "plants", "action": "snooze", "minutes": 30}, "s", "x", acc)
    assert snoozed["ok"] and snoozed["snoozed"] == "Water the plants"
    done = await hub_chat._hub_tool("update_commitment", {"query": "plants", "action": "done"}, "s", "x", acc)
    assert done == {"ok": True, "done": "Water the plants"} and commitments.open_count() == 0
    missing = await hub_chat._hub_tool("update_commitment", {"query": "zebra", "action": "done"}, "s", "x", acc)
    assert missing["ok"] is False


@pytest.mark.asyncio
async def test_regex_capture_and_model_tool_do_not_double_save():
    commitments.capture("remind me in 5 minutes to water the plants and also check my repos")
    acc = {"steps": [], "suggestions": [], "pending": None, "commitments": [], "pointer": None}
    await hub_chat._hub_tool("add_commitment", {"text": "Water the plants", "when": "in 5 minutes"}, "s", "x", acc)
    assert commitments.open_count() == 1


def test_reminder_words_select_the_reminder_tools():
    names = {t["function"]["name"] for t in hub_chat._tools_for("don't let me forget the passport")}
    assert {"add_commitment", "update_commitment", "list_commitments"} <= names
    assert len(hub_chat._tools_for("remind me tomorrow")) <= hub_chat.MAX_HUB_TOOLS


# ------------------------------------------------------------------ API
def test_api_roundtrip(client):
    r = client.post("/api/hub/commitments", json={"text": "Call the bank", "when": "in 2 hours"})
    assert r.status_code == 200, r.text
    cid = r.json()["id"]
    items = client.get("/api/hub/commitments").json()
    assert any(i["id"] == cid for i in items["items"]) and abs(items["now"] - time.time()) < 5
    assert client.get("/api/hub/status").json()["reminders"]["open"] >= 1
    assert client.post(f"/api/hub/commitments/{cid}/snooze", json={"minutes": 5}).json()["notified"] is False
    assert client.post(f"/api/hub/commitments/{cid}/reschedule", json={"when": "tomorrow at 9am"}).status_code == 200
    assert client.post(f"/api/hub/commitments/{cid}/done").json() == {"ok": True}
    assert not any(i["id"] == cid for i in client.get("/api/hub/commitments").json()["items"])
    assert client.delete(f"/api/hub/commitments/{cid}").json() == {"ok": True}
    assert client.delete(f"/api/hub/commitments/{cid}").status_code == 404


def test_api_rejects_unreadable_time_and_empty_text(client):
    assert client.post("/api/hub/commitments", json={"text": "x y z", "when": "whenever dude"}).status_code == 400
    assert client.post("/api/hub/commitments", json={"text": ""}).status_code == 422


def test_api_due_fires_once(client):
    commitments.add("Stretch", time.time() - 1)
    first = client.get("/api/hub/reminders/due").json()
    assert [i["text"] for i in first["items"]] == ["Stretch"]
    assert client.get("/api/hub/reminders/due").json()["items"] == []
