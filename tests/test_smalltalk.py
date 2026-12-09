"""A plain "hi" / "thanks" is answered instantly, without any model, tool or app agent."""
from __future__ import annotations

import pytest

from hub import chat as hub_chat
from hub import smalltalk


@pytest.mark.parametrize("text", ["hi", "Hi!", "hello jarvis", "hey there", "good morning jarvis", "hi jarvis"])
def test_greetings_get_an_instant_reply(text):
    assert smalltalk.reply(text, "Yathin")


@pytest.mark.parametrize("text", ["thx jarvis", "thanks", "Thank you so much!", "bye", "good night", "how are you", "what's up"])
def test_thanks_bye_and_how_are_you_too(text):
    assert smalltalk.reply(text)


@pytest.mark.parametrize("text", ["hi, show my repos", "ok", "yes", "thanks, now push it", "hello world program in python",
                                  "hi can you push my changes", "", "post it"])
def test_anything_more_than_small_talk_goes_to_the_model(text):
    assert smalltalk.reply(text) is None


def test_the_time_of_day_is_honoured():
    assert smalltalk.reply("good morning", "Yathin", hour=8).startswith("Good morning, Yathin")
    assert smalltalk.reply("good evening", hour=20).startswith("Good evening")


@pytest.mark.asyncio
async def test_hi_after_a_github_request_never_reaches_an_agent_or_model(monkeypatch):
    async def boom(*a, **k):
        pytest.fail("small talk must not call a model or an app agent")

    monkeypatch.setattr(hub_chat, "complete", boom)
    monkeypatch.setattr(hub_chat, "_delegate", boom)
    hub_chat.SESSIONS["st1"] = {"last": "github"}              # the owner was just working with GitHub
    for word in ("hi", "thx jarvis", "bye"):
        res = await hub_chat.hub_chat([{"role": "user", "content": word}], "st1")
        assert res["mode"] == "smalltalk" and res["reply"] and res["provider"] is None and not res["steps"]
    assert hub_chat.SESSIONS["st1"]["last"] == "github"        # "thanks" does not change which app a follow-up means
