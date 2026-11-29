"""One-call "write and send" DM, plus the closed-window crash it uncovered.

Real log: "send it like an good huge para to yathin good evening" took five
sequential model calls (who_is, ask_instagram, check_dm_window, send, reply).
"""

from __future__ import annotations

import time

import pytest

from backend.agent import ledger
from backend.llm import LLMError
from hub import chat as hub_chat
from hub import memory
from instagram import app as ig

# ----------------------------------------------------------------- compose DM parsing
@pytest.mark.parametrize("text", [
    "can u send it like an good huge para to yathin good evening",
    "send a long birthday message to yathin",
    "wish yathin good morning in a nice paragraph",
    "message yathin a good night paragraph",
])
def test_parse_compose_dm_accepts_write_and_send_requests(text):
    parsed = ig.parse_compose_dm(text)
    assert parsed and parsed["name"].lower() == "yathin"


@pytest.mark.parametrize("text", [
    "send yathin hi in instagram",                         # plain DM: zero-model fast path
    "wish yathin happy birthday at 4:40 pm today",         # scheduling stays with the agent
    "send this poster to yathin",                          # media
    "post the poster as my story and send it to yathin",   # media / publish
    "send the report to github",                           # another app
    "what is the weather in chennai",                      # not a DM
    "can u send it like an good huge para",                # nobody named
    "send it to yathin",                                   # nothing to write: a media request
    "send this to yathin",
])
def test_parse_compose_dm_rejects_everything_else(text):
    assert ig.parse_compose_dm(text) is None


def test_fit_dm_strips_wrappers_and_respects_instagram_size_limit():
    assert ig._fit_dm('"Good evening, Yathin!"') == "Good evening, Yathin!"
    assert ig._fit_dm("Here's the message: Hello there") == "Hello there"
    long = ("This is a sentence that keeps going. " * 60).strip()
    fitted = ig._fit_dm(long)
    assert len(fitted.encode("utf-8")) <= ig._DM_MAX_BYTES
    assert fitted.endswith(".")


# ----------------------------------------------------------------- compose DM end to end
def _fake_instagram(monkeypatch, sent: list[tuple[str, str]], window_open: bool = True):
    monkeypatch.setattr(ig, "dry", lambda: False)

    async def resolved(name):
        return ("yathin_handle", [])

    async def fake_dm(igsid, text):
        sent.append((igsid, text))
        return True, None

    async def window(args):
        if window_open:
            return {"ok": True, "open": True, "to": "yathin_handle"}
        return {"ok": True, "open": False, "to": "yathin_handle", "last_incoming": 1.0, "age_hours": 72}

    monkeypatch.setattr(ig, "resolve", resolved)
    monkeypatch.setattr(ig, "graph_dm", fake_dm)
    monkeypatch.setattr(ig, "load_contacts", lambda: {"yathin_handle": "igsid-1"})
    monkeypatch.setattr(ig.features, "check_dm_window", window)
    monkeypatch.setattr(ig.features, "dm_window", lambda user, now=None: (
        {"open": True, "last_incoming": time.time(), "age_hours": 0.1} if window_open
        else {"open": False, "last_incoming": 1.0, "age_hours": 72.0}))


def _writer(monkeypatch, calls: list, text: str = "Good evening, Yathin! I hope your day went well."):
    async def fake_complete(messages, tools=None, **kw):
        calls.append({"tools": tools, "turn": kw.get("turn")})
        from types import SimpleNamespace
        return SimpleNamespace(content=text, tool_calls=None), "gemini"

    monkeypatch.setattr(ig, "complete", fake_complete)


REQUEST = "can u send it like an good huge para to yathin good evening"


@pytest.mark.asyncio
async def test_compose_dm_uses_exactly_one_llm_call_and_sends_once(monkeypatch):
    ledger.clear()
    sent: list = []
    llm: list = []
    _fake_instagram(monkeypatch, sent)
    _writer(monkeypatch, llm)

    first = await ig.chat(ig.Chat(messages=[{"role": "user", "content": REQUEST}], session="compose-1"))
    assert first["reply"].startswith("Sent your DM to @yathin_handle")
    assert len(llm) == 1 and not llm[0]["tools"], "one writing call, no tools"
    assert sent == [("igsid-1", "Good evening, Yathin! I hope your day went well.")]

    again = await ig.chat(ig.Chat(messages=[{"role": "user", "content": REQUEST}], session="compose-1"))
    assert "Already done" in again["reply"]
    assert len(sent) == 1 and len(llm) == 1, "a repeat neither writes nor sends again"
    ledger.clear()


@pytest.mark.asyncio
async def test_compose_dm_checks_the_window_before_spending_a_model_call(monkeypatch):
    ledger.clear()
    sent: list = []
    llm: list = []
    _fake_instagram(monkeypatch, sent, window_open=False)
    _writer(monkeypatch, llm)

    res = await ig.chat(ig.Chat(messages=[{"role": "user", "content": REQUEST}], session="compose-2"))
    assert "24 hours" in res["reply"]
    assert llm == [] and sent == []
    ledger.clear()


@pytest.mark.asyncio
async def test_compose_dm_with_an_unknown_person_falls_back_to_the_agent(monkeypatch):
    ledger.clear()
    sent: list = []
    llm: list = []
    _fake_instagram(monkeypatch, sent)

    async def nobody(name):
        return (None, [])

    monkeypatch.setattr(ig, "resolve", nobody)

    async def agent_complete(messages, tools=None, **kw):
        llm.append(tools)
        from types import SimpleNamespace
        return SimpleNamespace(content="Who is that? Give me their @username.", tool_calls=None), "gemini"

    monkeypatch.setattr(ig, "complete", agent_complete)
    res = await ig.chat(ig.Chat(messages=[{"role": "user", "content": REQUEST}], session="compose-3"))
    assert "username" in res["reply"] and sent == []
    ledger.clear()


@pytest.mark.asyncio
async def test_compose_dm_when_every_provider_fails_sends_nothing_and_stays_friendly(monkeypatch):
    ledger.clear()
    sent: list = []
    _fake_instagram(monkeypatch, sent)

    async def broken(messages, tools=None, **kw):
        raise LLMError("All LLM providers failed: gemini: busy")

    monkeypatch.setattr(ig, "complete", broken)
    res = await ig.chat(ig.Chat(messages=[{"role": "user", "content": REQUEST}], session="compose-4"))
    assert "busy" in res["reply"].lower() and sent == []
    assert "org_" not in res["reply"]
    ledger.clear()


@pytest.mark.asyncio
async def test_compose_dm_dry_run_never_calls_the_graph_api(monkeypatch):
    ledger.clear()
    sent: list = []
    llm: list = []
    _fake_instagram(monkeypatch, sent)
    monkeypatch.setattr(ig, "dry", lambda: True)
    _writer(monkeypatch, llm)

    res = await ig.chat(ig.Chat(messages=[{"role": "user", "content": REQUEST}], session="compose-5"))
    assert "DRY_RUN" in res["reply"] and sent == []
    ledger.clear()


# ----------------------------------------------------------------- hub routing
def test_hub_routes_compose_requests_to_instagram_only_for_known_people(monkeypatch):
    monkeypatch.setattr(memory, "find_person", lambda name: {"name": "Yathin"} if name.lower() == "yathin" else None)
    monkeypatch.setattr(ig, "match_contacts", lambda q, limit=3: [])
    assert hub_chat._compose_dm(REQUEST) is True
    assert hub_chat._compose_dm("send a long note to stranger") is False
    assert hub_chat._compose_dm("send the latest news to yathin") is False      # live data stays with the supervisor
    assert hub_chat._compose_dm("send a poster about diwali to yathin") is False  # creative stays with the supervisor


@pytest.mark.asyncio
async def test_hub_compose_request_skips_the_supervisor_and_the_media_note(monkeypatch):
    ledger.clear()
    sent: list = []
    llm: list = []
    _fake_instagram(monkeypatch, sent)
    _writer(monkeypatch, llm)
    monkeypatch.setattr(memory, "find_person", lambda name: {"name": "Yathin"})

    async def supervisor(*a, **k):
        raise AssertionError("the supervisor must not run for a compose-and-send DM")

    monkeypatch.setattr(hub_chat, "complete", supervisor)
    # Even with a poster in the session, "send it like a para" is about TEXT.
    from hub import media
    media.add("compose-hub", filename="poster-x.jpg", source="poster", topic="x", state=hub_chat.SESSIONS.setdefault("compose-hub", {}))

    res = await hub_chat.hub_chat([{"role": "user", "content": REQUEST}], session_id="compose-hub")
    assert res["mode"] == "direct" and res["plugin"] == "instagram"
    assert res["reply"].startswith("Sent your DM")
    assert len(llm) == 1 and len(sent) == 1
    ledger.clear()


@pytest.mark.asyncio
async def test_closed_window_returns_the_friendly_result_instead_of_crashing(monkeypatch):
    """send_dm used features._ago (does not exist): a closed window raised AttributeError."""
    monkeypatch.setattr(ig, "dry", lambda: False)

    async def resolved(name):
        return ("yathin_handle", [])

    monkeypatch.setattr(ig, "resolve", resolved)
    monkeypatch.setattr(ig, "load_contacts", lambda: {"yathin_handle": "igsid-1"})
    monkeypatch.setattr(ig.features, "dm_window", lambda user, now=None: {
        "open": False, "last_incoming": 1.0, "age_hours": 72.0})

    result = await ig.send_dm("yathin", "hello")
    assert result["ok"] is False and result["code"] == "DM_WINDOW_CLOSED"
    assert "24 hours" in result["error"]


def test_simple_dm_no_longer_treats_a_describing_word_as_the_person():
    assert ig.parse_simple_dm("send a long birthday message to yathin") is None
    assert ig.parse_simple_dm("message yathin a good night paragraph") is None
    # the plain forms still take the zero-model path
    assert ig.parse_simple_dm("send yathin hi in instgram") == {"username": "yathin", "text": "hi"}
    assert ig.parse_simple_dm("Message @yathinkumar_2008: hi") == {"username": "yathinkumar_2008", "text": "hi"}
    assert ig.parse_simple_dm("dm yathin saying hello to everyone")["username"] == "yathin"
