"""Destination exports (feed/story/reel) and Instagram's 24-hour DM window."""
from __future__ import annotations

import io
import time
from uuid import uuid4

import pytest
from PIL import Image

from backend.creative import export, poster
from hub import media
from instagram import app as ig

ACCENT = (0, 255, 0)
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
    monkeypatch.setattr(ig, "dry", lambda: False)
    for path in (ig.INBOX, ig.features.PENDING_DMS()):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    yield
    poster.clear()
    for path in (ig.INBOX, ig.features.PENDING_DMS()):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


@pytest.fixture()
def entry():
    """One rendered poster with the artwork and brief kept beside it."""
    sid = uuid4().hex[:8]
    brief = poster.normalize_brief(BRIEF)
    background = _png()
    (ig.UPLOADS / "bg-export.jpg").write_bytes(background)
    poster.render_poster(brief, background, ig.UPLOADS, filename="poster-export.jpg")
    return media.add(sid, filename="poster-export.jpg", topic="BMW car", caption="A BMW poster.",
                     background_file="bg-export.jpg", brief=brief)


def _accent_pixels(image: Image.Image, box: tuple[int, int, int, int], step: int = 4) -> int:
    """Count accent-coloured pixels inside ``box`` (the typography blocks are solid)."""
    crop = image.crop(box).convert("RGB")
    return sum(1 for y in range(0, crop.height, step) for x in range(0, crop.width, step)
               if all(abs(channel - want) < 28 for channel, want in zip(crop.getpixel((x, y)), ACCENT)))


def test_story_export_is_9_16_with_text_inside_the_safe_zone(entry):
    result = export.export_for(entry, "story", out_dir=ig.UPLOADS)
    assert result["ok"], result
    with Image.open(ig.UPLOADS / result["filename"]) as story:
        assert story.size == (1080, 1920)
        assert story.format == "JPEG" and story.mode == "RGB"
        assert _accent_pixels(story, (0, 0, 1080, export.STORY_SAFE_TOP)) == 0
        assert _accent_pixels(story, (0, 1920 - export.STORY_SAFE_BOTTOM, 1080, 1920)) == 0
        assert _accent_pixels(story, (0, export.STORY_SAFE_TOP, 1080, 1920 - export.STORY_SAFE_BOTTOM)) > 0


def test_feed_export_keeps_the_4_by_5_frame(entry):
    result = export.export_for(entry, "post", out_dir=ig.UPLOADS)
    assert result["ok"], result
    with Image.open(ig.UPLOADS / result["filename"]) as feed:
        assert feed.size == (1080, 1350)


def test_reel_export_explains_that_it_needs_a_video(entry):
    result = export.export_for(entry, "reel", out_dir=ig.UPLOADS)
    assert result["ok"] is False and result["code"] == "NEEDS_VIDEO"
    assert "story" in result["error"] and result["suggestions"] == ["story", "post"]


def test_a_missing_background_falls_back_to_the_saved_poster(entry):
    (ig.UPLOADS / entry["background_file"]).unlink()
    result = export.export_for(entry, "story", out_dir=ig.UPLOADS)
    assert result["ok"], result
    with Image.open(ig.UPLOADS / result["filename"]) as story:
        assert story.size == (1080, 1920)


def _resolved(username: str):
    async def resolve(name):
        return (username, []) if name else (None, [])

    return resolve


@pytest.mark.asyncio
async def test_a_closed_window_returns_options_and_never_calls_the_api(monkeypatch):
    monkeypatch.setattr(ig, "resolve", _resolved("yathinkumar_2008"))
    ig._jsave(ig.INBOX, {})
    (ig.UPLOADS / "poster-window.jpg").write_bytes(b"x")
    calls: list[tuple] = []

    async def never(*args, **kwargs):
        calls.append((args, kwargs))
        return True, {}

    monkeypatch.setattr(ig.features, "api", never)
    result = await ig.features.HANDLERS["send_dm_media"]({"username": "yathin",
                                                         "file": "poster-window.jpg"})
    assert result["ok"] is False and result["code"] == "DM_WINDOW_CLOSED"
    assert "24 hours" in result["error"]
    assert [option["id"] for option in result["options"]] == ["queue", "tag", "link", "cancel"]
    assert result["share_url"].endswith("/insta/media/poster-window.jpg")
    assert calls == []


@pytest.mark.asyncio
async def test_an_old_message_closes_the_window(monkeypatch):
    monkeypatch.setattr(ig, "resolve", _resolved("yathinkumar_2008"))
    ig._jsave(ig.INBOX, {"1": {"username": "yathinkumar_2008", "messages": [
        {"role": "user", "content": "hi", "ts": time.time() - 3 * 86400}]}})
    (ig.UPLOADS / "poster-old.jpg").write_bytes(b"x")
    result = await ig.features.HANDLERS["send_dm_media"]({"username": "yathin", "file": "poster-old.jpg"})
    assert result["code"] == "DM_WINDOW_CLOSED"
    assert "3d ago" in result["error"]


def test_a_fresh_message_opens_the_window(monkeypatch):
    ig._jsave(ig.INBOX, {"1": {"username": "yathinkumar_2008", "messages": [
        {"role": "user", "content": "hey", "ts": time.time() - 600}]}})
    window = ig.features.dm_window("yathinkumar_2008")
    assert window["open"] is True and window["age_hours"] < 1


@pytest.mark.asyncio
async def test_a_queued_dm_is_delivered_when_that_person_messages(monkeypatch):
    monkeypatch.setattr(ig, "resolve", _resolved("yathinkumar_2008"))
    (ig.UPLOADS / "poster-queue.jpg").write_bytes(b"x")
    queued = await ig.features.HANDLERS["queue_dm"]({"username": "yathin", "file": "poster-queue.jpg",
                                                     "text": "Here is the poster"})
    assert queued["ok"] and queued["to"] == "yathinkumar_2008"
    assert ig.features.pending_dm_list("yathinkumar_2008")

    ig._jsave(ig.INBOX, {"1": {"username": "yathinkumar_2008", "messages": [
        {"role": "user", "content": "hello", "ts": time.time() - 5}]}})
    sent: list[dict] = []

    async def fake_api(method, path, **kwargs):
        sent.append(kwargs.get("json") or {})
        return True, {"id": "m1"}

    async def fake_dm(igsid, text):
        sent.append({"text": text})
        return True, None

    monkeypatch.setattr(ig.features, "api", fake_api)
    monkeypatch.setattr(ig, "graph_dm", fake_dm)
    result = await ig.features.deliver_pending("yathinkumar_2008", "igsid-1")
    assert result == {"ok": True, "sent": 1, "failed": 0}
    assert any("attachment" in payload.get("message", {}) for payload in sent)
    assert any(payload.get("text") == "Here is the poster" for payload in sent)
    assert ig.features.pending_dm_list("yathinkumar_2008") == []


def test_shared_memory_resolves_a_known_name_before_asking(monkeypatch):
    from backend.memory import shared

    shared.register(find_person=lambda name: (
        {"name": "Yathin", "aliases": ["yathin"], "instagram_handle": "yathinkumar_2008"}
        if "yathin" in str(name).lower() else None))
    try:
        assert ig.match_contacts("yathin") == [("yathinkumar_2008", 1.0)]
        assert ig.match_contacts("Yathin")[0][0] == "yathinkumar_2008"
    finally:
        shared.reset()
