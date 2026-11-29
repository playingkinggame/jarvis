"""Poster studio: provider fallback, brief validation, text fitting and approval state."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from backend.creative import image_providers, poster
from backend.creative.image_providers import GeneratedImage, ImageProviderError


def _png(color=(18, 32, 54)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def _clean_poster(monkeypatch):
    monkeypatch.setattr(image_providers, "BACKOFF_SECONDS", 0.0)
    poster.clear()
    yield
    poster.clear()


@pytest.fixture()
def providers(monkeypatch):
    """Point settings at (or away from) Cloudflare for one test."""
    from backend.config import get_settings

    def apply(*, cloudflare: bool = False) -> None:
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account123" if cloudflare else "")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token123" if cloudflare else "")
        monkeypatch.setenv("POLLINATIONS_TOKEN", "")
        get_settings.cache_clear()

    yield apply
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_cloudflare_is_tried_first_and_decodes_base64(providers):
    providers(cloudflare=True)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"result": {"image": base64.b64encode(_png()).decode()}})

    result = await image_providers.generate("festive diya background", transport=httpx.MockTransport(handler))
    assert result.provider == "cloudflare"
    assert result.content_type == "image/png"
    assert result.data.startswith(b"\x89PNG")
    assert len(calls) == 1 and "api.cloudflare.com" in calls[0]


@pytest.mark.asyncio
async def test_cloudflare_failure_falls_through_to_pollinations(providers):
    providers(cloudflare=True)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "api.cloudflare.com" in str(request.url):
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, content=_png(), headers={"content-type": "image/png"})

    result = await image_providers.generate("diwali lights", transport=httpx.MockTransport(handler))
    assert result.provider == "pollinations"
    assert any("api.cloudflare.com" in url for url in calls)
    assert any("pollinations.ai" in url for url in calls)


@pytest.mark.asyncio
async def test_auth_failure_is_not_retried(providers):
    providers(cloudflare=True)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "api.cloudflare.com" in str(request.url):
            return httpx.Response(401, text="bad token")
        return httpx.Response(200, content=_png(), headers={"content-type": "image/png"})

    result = await image_providers.generate("poster", transport=httpx.MockTransport(handler))
    assert result.provider == "pollinations"
    assert sum("api.cloudflare.com" in url for url in calls) == 1


@pytest.mark.asyncio
async def test_without_a_cloudflare_key_only_pollinations_is_called(providers):
    providers(cloudflare=False)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=_png(), headers={"content-type": "image/png"})

    result = await image_providers.generate("minimal poster", transport=httpx.MockTransport(handler))
    assert result.provider == "pollinations"
    assert len(calls) == 1 and "image.pollinations.ai" in calls[0]


@pytest.mark.asyncio
async def test_all_providers_failing_raises_a_clear_error(providers):
    providers(cloudflare=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream down")

    with pytest.raises(ImageProviderError) as info:
        await image_providers.generate("anything", transport=httpx.MockTransport(handler))
    assert "No image provider" in str(info.value)


def test_brief_validation_trims_headline_and_hashtags():
    raw = {
        "headline": "One two three four five six seven eight",
        "subline": "A practical safety reminder for every home.",
        "call_to_action": "Save this post",
        "image_prompt": "Warm diyas on a dark doorstep, bokeh, no text",
        "palette": ["#112233", "not-a-colour", "#445566"],
        "caption": "Keep your Diwali safe and bright.",
        "hashtags": [f"#tag{i}" for i in range(20)],
    }
    brief = poster.normalize_brief(raw)
    assert len(brief["headline"].split()) == poster.MAX_HEADLINE_WORDS
    assert len(brief["hashtags"]) == poster.MAX_HASHTAGS
    assert brief["palette"] == ["#112233", "#445566"]


def test_incomplete_brief_is_rejected():
    with pytest.raises(poster.PosterError):
        poster.normalize_brief({"headline": "Only a headline"})


def test_text_fit_wraps_long_copy_inside_the_safe_margin():
    canvas = Image.new("RGB", poster.POSTER_SIZE)
    draw = ImageDraw.Draw(canvas)
    width = poster.POSTER_SIZE[0] - poster.SIDE_MARGIN * 2
    font, lines = poster.fit_text(draw, "A very long headline about keeping every home safe this Diwali season",
                                 bold=True, max_width=width, max_size=104, min_size=44, max_lines=3)
    assert 1 <= len(lines) <= 3
    assert all(draw.textlength(line, font=font) <= width for line in lines)


def test_render_writes_a_1080x1350_jpeg(tmp_path):
    brief = poster.normalize_brief({
        "headline": "A brighter, safer Diwali",
        "subline": "Keep lights away from curtains and never leave diyas unattended.",
        "call_to_action": "Share this tip",
        "image_prompt": "Warm diyas on a doorstep at dusk",
        "palette": ["#7C5CFF", "#FFB86B"],
        "caption": "Small habits keep the festival bright.",
        "hashtags": ["#Diwali", "#Safety"],
    })
    path = poster.render_poster(brief, _png((150, 40, 90)), tmp_path, watermark="yathin", ai_label=True)
    assert path.exists()
    with Image.open(path) as rendered:
        assert rendered.size == poster.POSTER_SIZE
        assert rendered.format == "JPEG"
        assert rendered.mode == "RGB"


def test_explicit_and_impersonation_requests_are_refused():
    assert poster.safety_error("a deepfake poster of a famous actor")
    assert poster.safety_error("explicit content poster")
    assert poster.safety_error("Diwali safety tips for families") is None


@pytest.mark.asyncio
async def test_create_poster_edits_reuse_the_artwork(tmp_path, monkeypatch):
    async def fake_brief(topic, style="", language="English"):
        return poster.normalize_brief({
            "headline": "Diwali safety first",
            "subline": "Keep diyas away from curtains and children.",
            "call_to_action": "Share this tip",
            "image_prompt": "Warm diyas on a stone doorstep",
            "palette": ["#FF9933", "#2B1A44"],
            "caption": "Celebrate safely.",
            "hashtags": ["#Diwali", "#Safety"],
        })

    async def fake_generate(*args, **kwargs):
        return GeneratedImage(data=_png(), provider="fake", content_type="image/png")

    monkeypatch.setattr(poster, "build_brief", fake_brief)
    monkeypatch.setattr(poster.image_providers, "generate", fake_generate)
    first = await poster.create_poster("Diwali safety tips", session_id="s1", out_dir=tmp_path)
    assert first["ok"] and len(first["files"]) == 1
    assert Path(tmp_path / first["files"][0]).exists()
    assert first["previews"][0].startswith("/insta/media/")

    second = await poster.create_poster("Diwali safety tips", session_id="s1", out_dir=tmp_path,
                                        headline="Change the headline")
    assert second["ok"] and second["headline"] == "Change the headline"
    assert second["revision"] is True
    assert second["provider"] == "fake"          # artwork was reused, not regenerated

    pending = poster.request_approval("s1")
    assert pending and pending["plugin"] == "instagram" and pending["preview"].startswith("/insta/media/")
    assert poster.pending_for("s1", pending["id"])
    assert poster.take_pending(pending["id"])["files"] == second["files"]


@pytest.mark.asyncio
async def test_create_poster_refuses_unsafe_topics_before_calling_a_model(tmp_path):
    result = await poster.create_poster("a deepfake poster of a politician", session_id="s2", out_dir=tmp_path)
    assert result["ok"] is False and "won't" in result["error"]
    assert poster.draft_for("s2") is None


def _avg_brightness(path: Path) -> int:
    """Mean luminance of a rendered JPEG, enough to spot a missing dark overlay."""
    with Image.open(path) as image:
        return image.convert("L").resize((1, 1), Image.BOX).getpixel((0, 0))


@pytest.fixture()
def stubbed_models(monkeypatch):
    """Deterministic brief and flat artwork, so two renders differ only by the overlay."""

    async def fake_brief(topic, style="", language="English"):
        return poster.normalize_brief({
            "headline": "Diwali safety first",
            "subline": "Keep diyas away from curtains and children.",
            "call_to_action": "Share this tip",
            "image_prompt": "Warm diyas on a stone doorstep",
            "palette": ["#FF9933", "#2B1A44"],
            "caption": "Celebrate safely.",
            "hashtags": ["#Diwali", "#Safety"],
        })

    async def fake_generate(*args, **kwargs):
        return GeneratedImage(data=_png((150, 40, 90)), provider="fake", content_type="image/png")

    monkeypatch.setattr(poster, "build_brief", fake_brief)
    monkeypatch.setattr(poster.image_providers, "generate", fake_generate)


@pytest.mark.asyncio
async def test_multi_variant_draft_queues_one_image_for_publishing(tmp_path, stubbed_models):
    """Variants are alternatives, not carousel items: a feed post is one image."""
    draft = await poster.create_poster("Diwali safety tips", session_id="multi", out_dir=tmp_path, variants=3)
    assert draft["ok"] and len(draft["files"]) == 3
    pending = poster.request_approval("multi")
    assert pending
    queued = poster.pending_for("multi", pending["id"])
    assert queued["files"] == [draft["files"][0]]
    assert len(queued["previews"]) == 3          # the preview card still shows every variant
    assert "Only the first of the 3 previews" in pending["summary"]
    assert poster.take_pending(pending["id"])["files"] == [draft["files"][0]]


@pytest.mark.asyncio
async def test_headline_edit_keeps_the_darker_overlay(tmp_path, stubbed_models):
    """"Make it darker" belongs to the draft, so a later headline edit must stay dark."""
    first = await poster.create_poster("Diwali safety tips", session_id="dark", out_dir=tmp_path, darker=True)
    edited = await poster.create_poster("Diwali safety tips", session_id="dark", out_dir=tmp_path,
                                        headline="Brand new headline")
    plain = await poster.create_poster("Diwali safety tips", session_id="plain", out_dir=tmp_path,
                                       headline="Brand new headline")
    assert first["ok"] and edited["ok"] and plain["ok"]
    assert edited["headline"] == plain["headline"] == "Brand new headline"
    assert poster.draft_for("dark")["dark"] is True
    dark_y = _avg_brightness(tmp_path / edited["files"][0])
    plain_y = _avg_brightness(tmp_path / plain["files"][0])
    assert dark_y < plain_y - 5
