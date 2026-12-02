"""The 24-hour DM window must not depend on auto-reply having seen the message live."""

from __future__ import annotations

import time

import pytest

from instagram import app as ig

USER = "yathinkumar_2008"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for path in (ig.INBOX, ig.features.LAST_SEEN()):
        if path.exists():
            path.unlink()
    monkeypatch.setattr(ig, "dry", lambda: False)
    yield
    for path in (ig.INBOX, ig.features.LAST_SEEN()):
        if path.exists():
            path.unlink()


def test_message_noted_outside_auto_reply_opens_the_window():
    ig.features.note_incoming(USER, time.time() - 14 * 3600)  # "last night"
    window = ig.features.dm_window(USER)
    assert window["open"] is True
    assert 13 <= window["age_hours"] <= 15


def test_note_incoming_keeps_the_newest_and_ignores_older():
    now = time.time()
    ig.features.note_incoming(USER, now - 100)
    ig.features.note_incoming(USER, now - 9000)
    assert abs(ig.features.last_incoming(USER) - (now - 100)) < 1


def test_unreadable_inbox_file_does_not_crash_or_lose_the_window():
    ig.features.note_incoming(USER, time.time() - 3600)
    ig.INBOX.write_text("{ not json", encoding="utf-8")
    assert ig.features.dm_window(USER)["open"] is True


@pytest.mark.asyncio
async def test_sync_window_reads_instagram_when_nothing_is_recorded(monkeypatch):
    yesterday = time.time() - 12 * 3600
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime(yesterday))

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"data": [{"messages": {"data": [
                {"id": "m2", "from": {"id": "999", "username": "me"}, "created_time": stamp},
                {"id": "m1", "from": {"id": "42", "username": USER}, "created_time": stamp},
            ]}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(ig, "load_contacts", lambda: {USER: "42"})
    monkeypatch.setitem(ig.features.G, "load_contacts", lambda: {USER: "42"})
    monkeypatch.setattr(ig.features.httpx, "AsyncClient", FakeClient)

    assert ig.features.dm_window(USER)["open"] is False  # local stores know nothing
    await ig.features.sync_window(USER)
    window = ig.features.dm_window(USER)
    assert window["open"] is True
    assert 11 <= window["age_hours"] <= 13


@pytest.mark.asyncio
async def test_sync_window_failure_keeps_the_local_answer(monkeypatch):
    class BoomClient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("network down")

    monkeypatch.setitem(ig.features.G, "load_contacts", lambda: {USER: "42"})
    monkeypatch.setattr(ig.features.httpx, "AsyncClient", BoomClient)
    assert await ig.features.sync_window(USER) is None
    assert ig.features.dm_window(USER)["open"] is False
