"""Session media memory, typed poster intent and the deterministic card endpoint."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.creative import export, poster
from backend.creative.image_providers import GeneratedImage
from hub import actions, chat as hub_chat, media, memory, plugins
from hub.app import app
from instagram import app as ig

BRIEF = {
    "headline": "Drive the future",
    "subline": "A BMW built for the long road ahead.",
    "call_to_action": "Save this post",
    "image_prompt": "A dark BMW on a wet city street at night",
    "palette": ["#00FF00", "#101020"],
    "caption": "The new BMW, on the road tonight.",
    "hashtags": ["#BMW"],
}


def _png(color=(40, 60, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    poster.clear()
    monkeypatch.setattr(ig, "dry", lambda: True)
    yield
    poster.clear()


@pytest.fixture()
def draft(monkeypatch):
    """A real poster (files plus saved background) registered as session media."""

    async def fake_brief(topic, style="", language="English"):
        return poster.normalize_brief(BRIEF)

    async def fake_generate(*args, **kwargs):
        return GeneratedImage(data=_png(), provider="fake", content_type="image/png")

    monkeypatch.setattr(poster, "build_brief", fake_brief)
    monkeypatch.setattr(poster.image_providers, "generate", fake_generate)

    async def make(sid: str, **overrides) -> dict:
        result = await poster.create_poster("BMW car", session_id=sid, out_dir=ig.UPLOADS, **overrides)
        assert result["ok"], result
        for name in reversed(result["files"]):  # the first preview stays the newest
            media.add(sid, filename=name, topic=result["topic"], caption=result["caption"],
                      hashtags=result["hashtags"], background_file=result["background_file"],
                      brief=result["brief"], dark=result["dark"], ai_label=result["ai_label"])
        assert media.recent(sid)[0]["background_file"], "the saved artwork drives every re-export"
        return result

    return make


@pytest.fixture()
def instant(monkeypatch):
    """Deterministic settings: test run on, no tunnel needed, approval card required."""
    monkeypatch.setattr(actions, "get_settings", lambda: SimpleNamespace(
        dry_run=True, auto_approve=False, public_base_url="http://127.0.0.1:8000"))
    monkeypatch.setattr(export, "reachability_problem", lambda: None)


def test_references_resolve_this_it_and_the_last_two():
    entries = [{"filename": f"p{index}.jpg", "kind": "image"} for index in range(3)]
    assert media.reference("post this", entries) == entries[:1]
    assert media.reference("send it to yathin", entries) == entries[:1]
    assert media.reference("the last two posters", entries) == entries[:2]
    assert media.reference("the first one", entries) == entries[2:]
    assert media.reference("what is the weather", entries) == []


def test_the_last_poster_survives_a_restart():
    sid = uuid4().hex[:8]
    media.add(sid, filename="poster-bmw.jpg", topic="BMW car")
    hub_chat.SESSIONS.clear()  # a fresh process: the in-memory session is gone
    try:
        assert media.note(sid, "post this") == "[Attached: poster-bmw.jpg (image)]"
    finally:
        memory.clear_media(sid)


@pytest.mark.asyncio
async def test_a_reference_is_attached_in_both_routing_paths(monkeypatch):
    sid = uuid4().hex[:8]
    media.add(sid, filename="poster-bmw.jpg", topic="BMW car")
    seen: list[str] = []

    async def fake_runner(messages, session, project_path=None):
        seen.append(messages[-1]["content"])
        return {"plugin": "instagram", "reply": "ok", "provider": "fake", "steps": [], "pending": None,
                "suggestions": []}

    monkeypatch.setitem(plugins.RUNNERS, "instagram", fake_runner)
    text = "add a caption to this image for my dms"
    try:
        direct = await hub_chat.hub_chat([{"role": "user", "content": text}], sid)
        assert direct["mode"] == "direct"
        acc = {"steps": [], "suggestions": [], "pending": None}
        await hub_chat._hub_tool("ask_instagram", {"request": "write a caption"}, sid, text, acc)
    finally:
        memory.clear_media(sid)
    assert "[Attached: poster-bmw.jpg (image)]" in seen[0]
    assert "[Attached: poster-bmw.jpg (image)]" in seen[1]


@pytest.mark.asyncio
async def test_post_this_as_a_story_needs_no_model(draft, instant, monkeypatch):
    sid = uuid4().hex[:8]
    await draft(sid)

    async def boom(*args, **kwargs):
        raise AssertionError("a card action must never call the model")

    monkeypatch.setattr(hub_chat, "complete", boom)
    try:
        res = await hub_chat.hub_chat([{"role": "user", "content": "post this as a story"}], sid)
    finally:
        memory.clear_media(sid)
    queued = res["pending"]["actions"]
    assert len(queued) == 1 and queued[0]["kind"] == "story"
    assert queued[0]["files"][0].endswith("-story.jpg")
    with Image.open(ig.UPLOADS / queued[0]["files"][0]) as story:
        assert story.size == (1080, 1920)
    assert "story" in res["reply"].lower()


@pytest.mark.asyncio
async def test_post_and_send_offers_the_24_hour_options(draft, instant, monkeypatch):
    sid = uuid4().hex[:8]
    await draft(sid)
    ig._jsave(ig.INBOX, {})  # they never messaged: the window is closed

    async def resolved(name):
        return "yathinkumar_2008", []

    monkeypatch.setattr(ig, "resolve", resolved)
    try:
        res = await hub_chat.hub_chat(
            [{"role": "user", "content": "post this as a post and also send it to yathin"}], sid)
    finally:
        memory.clear_media(sid)
    assert res["pending"]["actions"][0]["kind"] == "post"
    assert "24 hours" in res["reply"]
    labels = [choice["label"] for step in res["steps"] for choice in step.get("choices", [])]
    assert any("when they message" in label for label in labels)
    assert any("share link" in label.lower() for label in labels)


@pytest.mark.asyncio
async def test_carousel_with_the_last_two_slides(draft, instant):
    sid = uuid4().hex[:8]
    result = await draft(sid, variants=2)
    res = await hub_chat.hub_chat([{"role": "user", "content": "make it a carousel with the last two"}], sid)
    try:
        queued = res["pending"]["actions"][0]
        assert queued["kind"] == "carousel" and len(queued["files"]) == 2
        for name in queued["files"]:
            with Image.open(ig.UPLOADS / name) as slide:
                assert slide.size == (1080, 1350)  # every slide shares the feed ratio
        assert queued["files"][0] == f"{Path(result['files'][0]).stem}-carousel.jpg"
    finally:
        memory.clear_media(sid)


def test_card_action_publishes_without_the_model(draft, instant, monkeypatch):
    sid = uuid4().hex[:8]
    result = asyncio.run(draft(sid))

    async def boom(*args, **kwargs):
        raise AssertionError("the card endpoint must not call the model")

    monkeypatch.setattr(hub_chat, "complete", boom)
    seen: dict = {}

    async def capture(args):
        seen.update(args)
        return {"ok": True, "dry_run": True}

    monkeypatch.setitem(ig.features.HANDLERS, "publish_instagram", capture)
    try:
        with TestClient(app) as client:
            posted = client.post("/api/hub/action", json={"session_id": sid, "action": "publish",
                                                          "destination": "story",
                                                          "media": result["files"][0]})
            assert posted.status_code == 200, posted.text
            body = posted.json()
            assert body["pending"]["actions"][0]["kind"] == "story"
            approved = client.post("/api/hub/confirm", json={"session_id": sid,
                                                             "id": body["pending"]["id"], "approve": True})
            assert approved.status_code == 200, approved.text
    finally:
        memory.clear_media(sid)
    assert seen["kind"] == "story"
    assert seen["files"][0].endswith("-story.jpg")


@pytest.mark.asyncio
async def test_markdown_image_in_a_reply_becomes_a_media_card(monkeypatch):
    async def fake_chat(_body):
        return {"reply": "Here it is\n\n![Poster preview](/insta/media/poster-x.jpg)\nEnjoy!",
                "actions": [], "suggestions": [], "provider": "fake"}

    monkeypatch.setattr(ig, "chat", fake_chat)
    res = await plugins.run_instagram([{"role": "user", "content": "show the poster"}], "s")
    assert "![" not in res["reply"]
    assert "Here it is" in res["reply"]
    card = next(step for step in res["steps"] if step["media"])
    assert card["media"] == ["/insta/media/poster-x.jpg"]
    assert card["choices"] and card["choices"][0]["label"] == "Post"
