"""Voice: speakable text, token endpoint, status, and the chat's voice flag."""

from __future__ import annotations

import jwt
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from hub import chat as hub_chat_module
from hub.app import app
from voice import launcher
from voice.speakable import SCREEN_NOTE, speakable


# ---------- speakable ----------
def test_markdown_links_ids_and_emoji_are_not_read_aloud():
    text = (
        "**Done!** 🎉 I sent the DM to @yathinkumar_2008.\n\n"
        "- Job ID: `70d960f2-70f3-4c82-ac79-8deff7ef2db0`\n"
        "- Repo: [playingkinggame/jarvis](https://github.com/playingkinggame/jarvis)\n"
        "See https://example.com/x?y=1 for more.\n"
        "Suggestions: Check insights | Post a story"
    )
    out = speakable(text)
    assert "http" not in out and "`" not in out and "**" not in out and "🎉" not in out
    assert "70d960f2" not in out
    assert "Suggestions" not in out
    assert "I sent the DM to @yathinkumar_2008" in out
    assert "playingkinggame/jarvis" in out  # link text is kept, the URL is not


def test_long_replies_are_cut_at_a_sentence_and_point_to_the_screen():
    text = " ".join(f"Sentence number {i} says something useful." for i in range(60))
    out = speakable(text, max_chars=200)
    assert out.endswith(SCREEN_NOTE)
    body = out[: -len(SCREEN_NOTE)].strip()
    assert body.endswith(".") and len(body) <= 200


def test_short_and_empty_text():
    assert speakable("") == "" and speakable(None) == ""
    assert speakable("Sure thing") == "Sure thing."
    assert speakable("```python\nprint(1)\n```") == ""


# ---------- token + status ----------
@pytest.fixture()
def livekit_keys(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "livekit_url", "https://demo-abc123.livekit.cloud", raising=False)
    monkeypatch.setattr(s, "livekit_api_key", "APIkeyDemo", raising=False)
    monkeypatch.setattr(s, "livekit_api_secret", "s" * 40, raising=False)
    monkeypatch.setattr(launcher, "start_worker", lambda: True)
    monkeypatch.setattr(launcher, "worker_running", lambda: True)


def test_status_says_what_is_missing(monkeypatch):
    s = get_settings()
    for field in ("livekit_url", "livekit_api_key", "livekit_api_secret"):
        monkeypatch.setattr(s, field, "", raising=False)
    client = TestClient(app)
    data = client.get("/api/voice/status").json()
    assert data["configured"] is False and "LIVEKIT_URL" in data["reason"]
    assert client.post("/api/voice/token").status_code == 503


def test_token_is_signed_for_one_room_and_dispatches_the_worker(livekit_keys):
    client = TestClient(app)
    res = client.post("/api/voice/token")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["url"] == "wss://demo-abc123.livekit.cloud"
    claims = jwt.decode(body["token"], "s" * 40, algorithms=["HS256"], options={"verify_aud": False})
    assert claims["iss"] == "APIkeyDemo" and claims["sub"] == "owner"
    assert claims["video"]["room"] == body["room"] and claims["video"]["roomJoin"] is True
    dispatch = claims["roomConfig"]["agents"][0]
    assert dispatch["agentName"] == "jarvis"
    assert claims["exp"] - claims["nbf"] <= 3700  # short-lived
    assert "s" * 40 not in res.text  # the secret never leaves the server


def test_each_connection_gets_its_own_room(livekit_keys):
    client = TestClient(app)
    assert client.post("/api/voice/token").json()["room"] != client.post("/api/voice/token").json()["room"]


# ---------- chat voice flag ----------
def test_voice_note_only_added_in_voice_mode():
    assert "read aloud" in hub_chat_module.VOICE_NOTE
    assert "read aloud" not in hub_chat_module._system("sid")


# ---------- worker: the agent only listens and hands text over ----------
@pytest.mark.asyncio
async def test_agent_hands_the_utterance_to_the_browser_and_never_answers():
    pytest.importorskip("livekit.agents")
    from types import SimpleNamespace

    from livekit.agents import StopResponse

    from voice.agent import JarvisVoice

    heard: list[str] = []

    async def on_heard(text: str) -> None:
        heard.append(text)

    agent = JarvisVoice(on_heard)
    with pytest.raises(StopResponse):
        await agent.on_user_turn_completed(None, SimpleNamespace(text_content="  send yathin good morning  "))
    assert heard == ["send yathin good morning"]

    with pytest.raises(StopResponse):  # silence / empty transcript: nothing sent, still no reply
        await agent.on_user_turn_completed(None, SimpleNamespace(text_content="   "))
    assert heard == ["send yathin good morning"]


def test_launcher_reports_missing_setup(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "livekit_url", "", raising=False)
    state = launcher.status()
    assert state["configured"] is False and state["keys"] is False
    assert launcher.start_worker() is False  # never starts without keys


def test_masked_livekit_secret_is_treated_as_unset(monkeypatch):
    """A secret copied as dots from the LiveKit dashboard must not reach token signing."""
    from backend import config
    from voice import launcher

    monkeypatch.setenv("LIVEKIT_URL", "wss://demo.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIdemo")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "\u2022" * 32)
    config.get_settings.cache_clear()
    try:
        assert config.masked_secret("LIVEKIT_API_SECRET")
        state = launcher.status()
        assert state["configured"] is False
        assert "only dots" in state["reason"]
    finally:
        config.get_settings.cache_clear()
