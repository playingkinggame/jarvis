"""Fast DM path, small tool sets and ledger-backed replies after an LLM outage."""

from __future__ import annotations

import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.agent import ledger
from backend.llm import LLMError, LLMResult, ToolCall, router
from hub import chat as hub_chat
from hub import plugins
from hub.app import app as hub_app
from instagram import app as ig


def _open_dm_window(username: str = "yathin_handle") -> None:
    ig._jsave(ig.INBOX, {"1": {"username": username, "messages": [
        {"role": "user", "content": "hey", "ts": time.time()}]}})


def _fake_instagram(monkeypatch, sent: list[tuple[str, str]]):
    monkeypatch.setattr(ig, "dry", lambda: False)

    async def resolved(name):
        return ("yathin_handle", [])

    async def fake_dm(igsid, text):
        sent.append((igsid, text))
        return True, None

    monkeypatch.setattr(ig, "resolve", resolved)
    monkeypatch.setattr(ig, "graph_dm", fake_dm)
    monkeypatch.setattr(ig, "load_contacts", lambda: {"yathin_handle": "igsid-1"})
    _open_dm_window()


async def _no_llm(*args, **kwargs):
    raise AssertionError("the deterministic DM path must not call the LLM")


@pytest.mark.asyncio
async def test_simple_dm_fast_path_sends_once_and_is_idempotent(monkeypatch):
    ledger.clear()
    sent: list[tuple[str, str]] = []
    _fake_instagram(monkeypatch, sent)
    monkeypatch.setattr(ig, "complete", _no_llm)
    try:
        first = await ig.chat(ig.Chat(
            messages=[{"role": "user", "content": "send yathin hi in instgram"}],
            session="fast-dm-test",
        ))
        assert first["reply"].startswith("Sent your DM to @yathin_handle")
        assert len(first["actions"]) == 1

        second = await ig.chat(ig.Chat(
            messages=[{"role": "user", "content": "send yathin hi in instgram"}],
            session="fast-dm-test",
        ))
        assert "Already done" in second["reply"]
        assert sent == [("igsid-1", "hi")], "the DM must be sent exactly once"
    finally:
        ig._jsave(ig.INBOX, {})
        ledger.clear()


@pytest.mark.asyncio
async def test_hub_simple_dm_uses_the_same_fast_path_and_zero_llm_calls(monkeypatch):
    ledger.clear()
    sent: list[tuple[str, str]] = []
    _fake_instagram(monkeypatch, sent)
    monkeypatch.setattr(hub_chat, "complete", _no_llm)
    try:
        first = await hub_chat.hub_chat(
            [{"role": "user", "content": "send yathin hi in instgram"}], session_id="hub-fast-dm"
        )
        assert first["mode"] == "direct" and first["plugin"] == "instagram"
        assert first["reply"].startswith("Sent your DM")

        second = await hub_chat.hub_chat(
            [{"role": "user", "content": "send yathin hi in instgram"}], session_id="hub-fast-dm"
        )
        assert "Already done" in second["reply"]
        assert sent == [("igsid-1", "hi")]
    finally:
        ig._jsave(ig.INBOX, {})
        ledger.clear()


@pytest.mark.asyncio
async def test_hub_sends_at_most_ten_short_tools(monkeypatch):
    seen: list[list[dict]] = []

    async def fake_complete(messages, tools=None, **kwargs):
        seen.append(list(tools or []))
        return LLMResult(content="hello", provider="fake", model="m", tool_calls=[])

    monkeypatch.setattr(hub_chat, "complete", fake_complete)
    result = await hub_chat.hub_chat([{"role": "user", "content": "explain what a python decorator is"}], session_id="tools-hub")

    assert result["reply"] == "hello"
    assert len(seen) == 1
    assert len(seen[0]) <= 10
    assert all(len(tool["function"]["description"]) <= 180 for tool in seen[0])


@pytest.mark.asyncio
async def test_instagram_sends_at_most_ten_short_tools(monkeypatch):
    seen: list[list[dict]] = []

    async def fake_complete(messages, tools=None, **kwargs):
        seen.append(list(tools or []))
        return SimpleNamespace(content="ok", tool_calls=None), "fake"

    monkeypatch.setattr(ig, "complete", fake_complete)
    result = await ig.chat(ig.Chat(
        messages=[{"role": "user", "content": "show insights and comments, post a photo tomorrow at 5pm"}],
        session="tools-ig",
    ))

    assert result["reply"] == "ok"
    assert len(seen) == 1
    assert len(seen[0]) <= 10
    assert all(len(tool["function"]["description"]) <= 160 for tool in seen[0])


@pytest.mark.asyncio
async def test_hub_caps_llm_calls_and_summarises_the_ledger(monkeypatch):
    calls: list[int] = []

    async def fake_complete(messages, tools=None, **kwargs):
        calls.append(1)
        return LLMResult(
            content="",
            provider="fake",
            model="m",
            tool_calls=[ToolCall(str(len(calls)), "who_is", {"name": "nobody"})],
        )

    monkeypatch.setattr(hub_chat, "complete", fake_complete)
    result = await hub_chat.hub_chat([{"role": "user", "content": "explain what a python decorator is"}], session_id="cap-hub")

    assert len(calls) == hub_chat.MAX_STEPS == 4
    assert result["reply"].startswith("Done:")


def test_hub_relays_app_reply_without_a_second_llm_call(monkeypatch):
    calls: list[int] = []

    async def fake_complete(messages, tools=None, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return LLMResult(
                content="",
                provider="fake",
                model="m",
                tool_calls=[ToolCall("1", "ask_instagram", {"request": "send a dm to yathin"})],
            )
        raise LLMError("All LLM providers failed: boom")

    step = {"plugin": "instagram", "tool": "send_instagram_dm", "title": "DM to @yathin",
            "ok": True, "lines": ["hi"], "error": None, "note": None, "url": None, "media": []}

    async def fake_instagram(msgs, sid, project_path=None):
        return {"plugin": "instagram", "reply": "Sent.", "provider": "fake", "steps": [step],
                "pending": None, "suggestions": []}

    monkeypatch.setattr(hub_chat, "complete", fake_complete)
    monkeypatch.setitem(plugins.RUNNERS, "instagram", fake_instagram)

    with TestClient(hub_app) as client:
        response = client.post("/api/hub/chat", json={
            "messages": [{"role": "user", "content": "explain what a python decorator is"}]})

    assert response.status_code == 200, response.text
    body = response.json()
    # The Instagram agent already wrote the reply: no second supervisor call.
    assert calls == [1]
    assert body["reply"] == "Sent."
    assert not body.get("degraded")

def test_hub_returns_200_with_ledger_summary_after_final_llm_failure(monkeypatch):
    calls: list[int] = []

    async def fake_complete(messages, tools=None, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return LLMResult(
                content="",
                provider="fake",
                model="m",
                tool_calls=[ToolCall("1", "ask_instagram", {"request": "send a dm to yathin"}),
                            ToolCall("2", "plugin_status", {})],
            )
        raise LLMError("All LLM providers failed: boom")

    step = {"plugin": "instagram", "tool": "send_instagram_dm", "title": "DM to @yathin",
            "ok": True, "lines": ["hi"], "error": None, "note": None, "url": None, "media": []}

    async def fake_instagram(msgs, sid, project_path=None):
        return {"plugin": "instagram", "reply": "Sent.", "provider": "fake", "steps": [step],
                "pending": None, "suggestions": []}

    monkeypatch.setattr(hub_chat, "complete", fake_complete)
    monkeypatch.setitem(plugins.RUNNERS, "instagram", fake_instagram)

    with TestClient(hub_app) as client:
        response = client.post("/api/hub/chat", json={
            "messages": [{"role": "user", "content": "explain what a python decorator is"}]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["reply"].startswith("Done:")
    assert "yathin" in body["reply"].lower()
    assert body.get("degraded") is True

def test_five_plain_dm_requests_over_http_never_return_502(monkeypatch):
    """The reported bug: five identical requests must all answer 200, one send."""
    ledger.clear()
    sent: list[tuple[str, str]] = []
    _fake_instagram(monkeypatch, sent)
    monkeypatch.setattr(ig, "complete", _no_llm)
    sid = "http-dm-" + uuid4().hex[:8]
    try:
        with TestClient(hub_app) as client:
            for _ in range(5):
                response = client.post("/api/hub/chat", json={
                    "messages": [{"role": "user", "content": "send yathin hi in instgram"}],
                    "session_id": sid,
                })
                assert response.status_code == 200, response.text
                assert response.json()["reply"]
        assert sent == [("igsid-1", "hi")], "only the first request sends the DM"
    finally:
        ig._jsave(ig.INBOX, {})
        ledger.clear()


@pytest.mark.asyncio
async def test_gemini_answers_when_groq_key_is_empty(monkeypatch):
    """An empty GROQ_API_KEY simply removes Groq; it is not an error."""
    settings = router.get_settings()
    monkeypatch.setattr(settings, "groq_api_key", "", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "gemini-key", raising=False)
    monkeypatch.setattr(settings, "gemini_model", "gemini-model", raising=False)
    monkeypatch.setattr(settings, "gemini_fallback_model", "", raising=False)
    monkeypatch.setattr(settings, "groq_model", "groq-model", raising=False)
    calls: list[str] = []

    async def gemini(messages, tools, *, model, **kwargs):
        calls.append(model)
        return LLMResult(content="from gemini", provider="gemini", model=model)

    monkeypatch.setattr(router.gemini_client, "chat", gemini)
    router.reset_router_state()

    result = await router.complete([{"role": "user", "content": "hi"}], turn="only-gemini")

    assert result.provider == "gemini"
    assert calls == ["gemini-model"]
    assert [name for name, *_ in router._attempts()] == ["gemini"]


def test_hub_returns_one_friendly_sentence_when_nothing_ran(monkeypatch):
    """No tools ran and no provider is reachable: a sentence, never a 502 dump."""
    async def broken_complete(*args, **kwargs):
        raise LLMError("All LLM providers failed: groq: HTTP 429; gemini: HTTP 500")

    monkeypatch.setattr(hub_chat, "complete", broken_complete)

    with TestClient(hub_app) as client:
        response = client.post("/api/hub/chat", json={
            "messages": [{"role": "user", "content": "explain what a python decorator is"}]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["reply"].startswith("The AI providers are busy right now.")
    assert "groq" not in body["reply"].lower() and "gemini" not in body["reply"].lower()
    assert body.get("degraded") is True

@pytest.mark.asyncio
async def test_instagram_returns_friendly_200_when_no_provider_answers(monkeypatch):
    async def broken_complete(*args, **kwargs):
        raise LLMError("All LLM providers failed: groq: HTTP 429; gemini: HTTP 500")

    monkeypatch.setattr(ig, "complete", broken_complete)

    result = await ig.chat(ig.Chat(
        messages=[{"role": "user", "content": "tell me a joke"}], session="ig-broken"))

    assert result["reply"].startswith("The AI providers are busy right now.")
    assert "groq" not in result["reply"].lower() and "gemini" not in result["reply"].lower()
    assert result.get("degraded") is True


@pytest.mark.asyncio
async def test_instagram_still_reports_503_when_nothing_is_configured(monkeypatch):
    from fastapi import HTTPException
    from backend.llm import LLMNotConfigured

    async def missing_complete(*args, **kwargs):
        raise LLMNotConfigured("No LLM provider is configured.")

    monkeypatch.setattr(ig, "complete", missing_complete)

    with pytest.raises(HTTPException) as caught:
        await ig.chat(ig.Chat(
            messages=[{"role": "user", "content": "tell me a joke"}], session="ig-missing"))

    assert caught.value.status_code == 503

@pytest.mark.parametrize("text,expected", [
    ("send yathin hi in instgram", {"username": "yathin", "text": "hi"}),
    ("send yathin hi on instagram", {"username": "yathin", "text": "hi"}),
    ("send a dm to yathin saying hi", {"username": "yathin", "text": "hi"}),
    ("dm yathin hello", {"username": "yathin", "text": "hello"}),
    ("send @yathin_handle hi", {"username": "yathin_handle", "text": "hi"}),
])
def test_plain_dm_requests_are_recognised(text, expected):
    assert ig.parse_simple_dm(text) == expected


@pytest.mark.parametrize("text", [
    "send yathin the report",
    "send yathin a photo",
    "send yathin hi tomorrow",
    "send yathin hi on whatsapp",
    "send yathin wish her happy birthday",
    "message me the link",
])
def test_ambiguous_requests_stay_on_the_agent_path(text):
    assert ig.parse_simple_dm(text) is None
