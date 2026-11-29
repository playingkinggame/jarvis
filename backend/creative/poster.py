"""AI poster pipeline: brief -> background -> typography -> Instagram-ready JPEG.

The LLM writes the copy (models draw text badly), a background model paints the
art, and Pillow renders the headline, subline and call to action with bundled
Open Font License typography. State is kept per chat session so the owner can
say "change the headline", "make it darker" or "regenerate" without redoing
everything.
"""

from __future__ import annotations

import io
import json
import logging
import random
import re
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

from backend.config import ROOT_DIR, get_settings
from backend.creative import image_providers
from backend.llm.router import complete
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

POSTER_SIZE = (1080, 1350)          # Instagram 4:5 feed post
SIDE_MARGIN = 72
MEDIA_PREFIX = "/insta/media"
FONT_DIR = ROOT_DIR / "assets" / "fonts"
FONT_REGULAR = FONT_DIR / "Poppins-Regular.ttf"
FONT_BOLD = FONT_DIR / "Poppins-Bold.ttf"
DEFAULT_PALETTE = ["#7C5CFF", "#FFB86B", "#17122B"]
MAX_HEADLINE_WORDS = 6
MAX_HASHTAGS = 12
MAX_DRAFT_SESSIONS = 20
MAX_VARIANTS = 3


class PosterError(RuntimeError):
    """The poster could not be planned or rendered."""


_DRAFTS: dict[str, dict] = {}
_PENDING: dict[str, dict] = {}

#: Obvious requests that must never reach an image model.
_UNSAFE = [
    (re.compile(r"\b(impersonat\w*|deep[- ]?fake\w*|face[- ]?swap\w*|pretend(?:ing)? to be)\b", re.I),
     "impersonating a real person"),
    (re.compile(r"\b(nsfw|nude|naked|porn\w*|explicit\s+(?:sex\w*|content|material|images?)|sexual(?:ly)? explicit)\b", re.I),
     "explicit content"),
    (re.compile(r"\b(hate speech|racial slur|communal violence|genocide|ethnic cleansing)\b", re.I), "hateful content"),
    (re.compile(r"\b(fake news|disinformation|misinformation|hoax|fake quote)\b", re.I), "fake news"),
]


def safety_error(topic: str) -> str | None:
    """Return a refusal reason for disallowed poster topics, else ``None``."""
    for pattern, reason in _UNSAFE:
        if pattern.search(topic or ""):
            return f"I won't make that poster: it asks for {reason}."
    return None


# --------------------------------------------------------------------------- brief
_BRIEF_SYSTEM = """You are a senior art director writing a poster brief.
Return ONE JSON object and nothing else. Schema:
{
  "headline": "at most 6 words, punchy, no hashtags",
  "subline": "one short supporting sentence",
  "call_to_action": "2-5 words, e.g. 'Save this tip'",
  "image_prompt": "a rich visual description for an image model; no text, letters, logos or watermarks",
  "palette": ["#RRGGBB", "#RRGGBB", "#RRGGBB"],
  "caption": "Instagram caption in the requested language, warm and useful, max 90 words",
  "hashtags": ["#tag"]
}
Rules: max 12 hashtags; never invent quotes, statistics or news; never depict real people or brand logos;
the image itself must contain no words because the poster text is drawn separately."""


async def _complete_text(system: str, user: str) -> str:
    """Call the shared Groq -> Gemini router without tools."""
    result = await complete([{"role": "system", "content": system}, {"role": "user", "content": user}], tools=None)
    return (result.content or "").strip()


def _extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of an LLM reply."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _clean_text(value: object, limit: int) -> str:
    """Collapse whitespace and cap a user-facing string."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def _limit_words(text: str, count: int) -> str:
    """Keep at most ``count`` words (headline brevity is a hard rule)."""
    words = text.split()
    return " ".join(words[:count]).strip(" .,-")


def _palette(value: object) -> list[str]:
    """Keep valid hex colours, falling back to the studio palette."""
    if isinstance(value, str):
        value = [part.strip() for part in re.split(r"[,;\s]+", value) if part.strip()]
    colors = []
    for item in value if isinstance(value, list) else []:
        color = str(item or "").strip()
        if re.fullmatch(r"#[0-9a-fA-F]{6}", color) and color.upper() not in colors:
            colors.append(color.upper())
    return colors[:5] or list(DEFAULT_PALETTE)


def _hashtags(value: object) -> list[str]:
    """Normalise hashtags: leading #, no spaces, at most twelve."""
    if isinstance(value, str):
        value = re.split(r"[\s,]+", value)
    tags = []
    for item in value if isinstance(value, list) else []:
        tag = re.sub(r"[^\w]", "", str(item or "").lstrip("#"), flags=re.UNICODE)
        if tag and f"#{tag}" not in tags:
            tags.append(f"#{tag}"[:60])
    return tags[:MAX_HASHTAGS]


def normalize_brief(raw: dict | None) -> dict:
    """Validate and normalise the brief JSON; raise :class:`PosterError` when unusable."""
    if not isinstance(raw, dict):
        raise PosterError("the reply was not a JSON object")
    headline = _limit_words(_clean_text(raw.get("headline"), 120), MAX_HEADLINE_WORDS)
    subline = _clean_text(raw.get("subline"), 220)
    cta = _limit_words(_clean_text(raw.get("call_to_action"), 60), 6) or "Save this post"
    image_prompt = _clean_text(raw.get("image_prompt"), 900)
    caption = _clean_text(raw.get("caption"), 900)
    if not headline:
        raise PosterError("headline is missing")
    if not subline:
        raise PosterError("subline is missing")
    if not image_prompt:
        raise PosterError("image_prompt is missing")
    if not caption:
        raise PosterError("caption is missing")
    return {
        "headline": headline,
        "subline": subline,
        "call_to_action": cta,
        "image_prompt": image_prompt,
        "palette": _palette(raw.get("palette")),
        "caption": caption,
        "hashtags": _hashtags(raw.get("hashtags")),
    }


async def build_brief(topic: str, style: str = "", language: str = "English") -> dict:
    """Ask the LLM for a poster brief, validating the JSON and retrying once."""
    language = _clean_text(language, 40) or "English"
    style = _clean_text(style, 80)
    prompt = (f"Topic: {_clean_text(topic, 400)}\nLanguage for the copy: {language}\n"
              f"Visual style: {style or 'bold, modern, high contrast'}\n"
              "Return only the JSON object described in the system message.")
    problem = ""
    for _ in range(2):
        text = await _complete_text(_BRIEF_SYSTEM, prompt + problem)
        raw = _extract_json(text)
        try:
            return normalize_brief(raw)
        except PosterError as exc:
            problem = f"\nYour previous reply was invalid ({exc}). Reply with JSON only, no markdown fences."
            logger.info("poster brief rejected: %s", exc)
    raise PosterError(f"the model did not return a usable poster brief ({problem.strip()})")


def _background_prompt(brief: dict, topic: str, style: str) -> str:
    """Compose an image prompt that keeps the artwork free of lettering."""
    parts = [brief["image_prompt"]]
    if topic and topic.lower() not in brief["image_prompt"].lower():
        parts.append(f"Theme: {_clean_text(topic, 160)}.")
    if style:
        parts.append(f"Style: {style}.")
    parts.append("Vertical poster background, generous clean space at the top and bottom for typography, "
                 "no text, no letters, no words, no numbers, no logos, no brands, no watermark, no signature.")
    return " ".join(parts)[:1800]


def _caption(brief: dict, include_ai_label: bool) -> str:
    """Caption plus hashtags and the optional AI-generated note."""
    text = brief["caption"].strip()
    if brief["hashtags"]:
        text += "\n\n" + " ".join(brief["hashtags"])
    if include_ai_label and "ai-generated" not in text.lower():
        text += "\n\nAI-generated image."
    return text[:2200]


# --------------------------------------------------------------------------- typography
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bundled font; fall back to Pillow's built-in font when missing."""
    try:
        return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), max(8, int(size)))
    except OSError:
        try:
            return ImageFont.load_default(size=max(8, int(size)))
        except TypeError:  # very old Pillow
            return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    """Pixel width of ``text`` in ``font``."""
    return draw.textlength(text, font=font)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: float) -> list[str]:
    """Greedy word wrap; overlong words are split instead of overflowing."""
    words, lines, current = (text or "").split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        if _text_width(draw, word, font) <= max_width:
            current = word
            continue
        piece = ""
        for char in word:
            if _text_width(draw, piece + char, font) <= max_width:
                piece += char
            else:
                lines.append(piece)
                piece = char
        current = piece
    if current:
        lines.append(current)
    return lines or [""]


def fit_text(draw: ImageDraw.ImageDraw, text: str, *, bold: bool, max_width: float,
             max_size: int, min_size: int, max_lines: int) -> tuple[object, list[str]]:
    """Shrink until the text wraps into at most ``max_lines`` inside ``max_width``."""
    size = max_size
    while size >= min_size:
        font = _font(size, bold=bold)
        lines = wrap_text(draw, text, font, max_width)
        if len(lines) <= max_lines and all(_text_width(draw, line, font) <= max_width for line in lines):
            return font, lines
        size -= 2
    font = _font(min_size, bold=bold)
    lines = wrap_text(draw, text, font, max_width)
    if len(lines) > max_lines:  # last resort: keep the poster readable, clip extra lines
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip() + "…"
    return font, lines


def _luminance(color: str) -> float:
    """Relative brightness of ``#RRGGBB`` (0-1), used to pick readable text."""
    h = color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize/crop an image to fill ``size`` without distortion."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = max(size[0] / image.width, size[1] / image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    left = max(0, (resized.width - size[0]) // 2)
    top = max(0, (resized.height - size[1]) // 2)
    return resized.crop((left, top, left + size[0], top + size[1]))


def cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Public version of :func:`_cover`, used when re-exporting an upload."""
    return _cover(image, size)


def _shade(image: Image.Image, top_alpha: int, bottom_alpha: int) -> Image.Image:
    """Composite a vertical dark gradient for readable typography."""
    width, height = image.size
    gradient = Image.linear_gradient("L").resize((width, height))
    mask = gradient.point(lambda value: int(top_alpha + (bottom_alpha - top_alpha) * value / 255))
    layer = Image.new("RGBA", image.size, (7, 5, 20, 255))
    layer.putalpha(mask)
    return Image.alpha_composite(image.convert("RGBA"), layer)


def _draw_lines(draw: ImageDraw.ImageDraw, lines: list[str], x: int, y: int, font, fill,
                spacing: float = 1.16) -> int:
    """Draw wrapped lines and return the y coordinate below the last one."""
    step = max(1, int(getattr(font, "size", 32) * spacing))
    for line in lines:
        draw.text((x + 2, y + 3), line, font=font, fill=(0, 0, 0))
        draw.text((x, y), line, font=font, fill=fill)
        y += step
    return y


def render_poster(brief: dict, background: bytes, out_dir: Path, *, dark: bool = False,
                  ai_label: bool = False, watermark: str = "", filename: str | None = None,
                  size: tuple[int, int] | None = None, safe_top: int = 0,
                  safe_bottom: int = 0) -> Path:
    """Render the final JPEG and return its path.

    ``size`` defaults to the 1080x1350 feed post. ``safe_top``/``safe_bottom``
    keep the headline and the call to action clear of the areas Instagram draws
    its own UI over, so the same layout can serve a 9:16 story.
    """
    try:
        art = Image.open(io.BytesIO(background))
        art.load()
    except Exception as exc:
        raise PosterError(f"the background image could not be decoded ({exc})") from exc
    canvas = _cover(art, size or POSTER_SIZE)
    if dark:
        canvas = ImageEnhance.Brightness(canvas).enhance(0.72)
    canvas = _shade(canvas, 214 if dark else 176, 0)
    canvas = _shade(canvas, 0, 245 if dark else 228)
    draw = ImageDraw.Draw(canvas)

    width, height = size or POSTER_SIZE
    inner = width - SIDE_MARGIN * 2
    accent = brief["palette"][0]

    headline_font, headline_lines = fit_text(draw, brief["headline"], bold=True, max_width=inner - 26,
                                             max_size=104, min_size=44, max_lines=3)
    sub_font, sub_lines = fit_text(draw, brief["subline"], bold=False, max_width=inner,
                                   max_size=42, min_size=25, max_lines=3)

    y = 150 + safe_top
    headline_step = int(getattr(headline_font, "size", 64) * 1.16)
    block_height = headline_step * len(headline_lines)
    draw.rounded_rectangle((SIDE_MARGIN, y + 8, SIDE_MARGIN + 8, y + block_height - 12), radius=4, fill=accent)
    y = _draw_lines(draw, headline_lines, SIDE_MARGIN + 26, y, headline_font, (255, 255, 255))
    y += 26
    _draw_lines(draw, sub_lines, SIDE_MARGIN, y, sub_font, (240, 234, 250), spacing=1.24)

    # Call-to-action pill, bottom left, in the palette accent.
    cta_text = brief["call_to_action"]
    cta_size = 36
    while cta_size > 24 and _text_width(draw, cta_text, _font(cta_size, bold=True)) + 76 > inner:
        cta_size -= 2
    cta_font = _font(cta_size, bold=True)
    text_w = _text_width(draw, cta_text, cta_font)
    pill_w = min(inner, int(text_w) + 76)
    pill_h = 82
    pill_y = height - SIDE_MARGIN - pill_h - safe_bottom
    draw.rounded_rectangle((SIDE_MARGIN, pill_y, SIDE_MARGIN + pill_w, pill_y + pill_h), radius=pill_h // 2, fill=accent)
    text_fill = (22, 16, 40) if _luminance(accent) > 0.62 else (255, 255, 255)
    draw.text((SIDE_MARGIN + 38, pill_y + (pill_h - getattr(cta_font, "size", 36)) // 2 - 5),
              cta_text, font=cta_font, fill=text_fill)

    if watermark:
        mark_font = _font(28, bold=True)
        mark = watermark if watermark.startswith("@") else f"@{watermark}"
        mark_w = _text_width(draw, mark, mark_font)
        mark_y = 58 + (safe_top // 3 if safe_top else 0)
        draw.text((width - SIDE_MARGIN - mark_w, mark_y), mark, font=mark_font, fill=(238, 233, 248))

    if ai_label:
        label_font = _font(22, bold=False)
        label = "AI-generated image"
        label_w = _text_width(draw, label, label_font)
        draw.text((width - SIDE_MARGIN - label_w, pill_y + pill_h - 30), label, font=label_font,
                  fill=(220, 214, 235))

    out_dir.mkdir(parents=True, exist_ok=True)
    name = filename or f"poster-{uuid4().hex[:10]}.jpg"
    path = out_dir / name
    canvas.convert("RGB").save(path, "JPEG", quality=92, optimize=True)
    return path


# --------------------------------------------------------------------------- orchestration
def _remember(session_id: str, draft: dict) -> None:
    """Keep the newest draft per chat, evicting the oldest sessions."""
    _DRAFTS[session_id] = draft
    while len(_DRAFTS) > MAX_DRAFT_SESSIONS:
        _DRAFTS.pop(next(iter(_DRAFTS)), None)


def draft_for(session_id: str) -> dict | None:
    """The most recent poster draft for a chat, if any."""
    return _DRAFTS.get(session_id)


def _slug(text: str) -> str:
    words = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (words or "poster")[:32]


def _save_background(data: bytes, out_dir: Path, name: str) -> str:
    """Keep the artwork beside the poster so another destination can re-render it."""
    try:
        art = Image.open(io.BytesIO(data))
        art.load()
        out_dir.mkdir(parents=True, exist_ok=True)
        art.convert("RGB").save(out_dir / name, "JPEG", quality=92)
        return name
    except Exception:  # the poster itself is still usable without the artwork
        logger.debug("could not save the poster background", exc_info=True)
        return ""


async def create_poster(topic: str, *, session_id: str, out_dir: Path, style: str = "",
                        language: str = "English", variants: int = 1, headline: str = "",
                        subline: str = "", call_to_action: str = "", darker: bool = False,
                        regenerate: bool = False, ai_label: bool | None = None,
                        transport=None) -> dict:
    """Create (or revise) poster drafts and return preview paths and copy."""
    topic = _clean_text(topic, 500)
    if not topic:
        return {"ok": False, "error": "Tell me what the poster should be about."}
    refusal = safety_error(topic)
    if refusal:
        return {"ok": False, "error": refusal}
    settings = get_settings()
    try:
        variants = max(1, min(int(variants or 1), MAX_VARIANTS))
    except (TypeError, ValueError):
        variants = 1

    previous = _DRAFTS.get(session_id)
    same_topic = bool(previous and previous.get("topic", "").lower() == topic.lower())
    revision = bool(previous and same_topic and (headline or subline or call_to_action or darker or regenerate))
    brief = previous["brief"] if (same_topic and previous and not regenerate) else None

    try:
        if brief is None:
            brief = await build_brief(topic, style, language)
        else:
            brief = {**brief, "palette": list(brief["palette"]), "hashtags": list(brief["hashtags"])}
        if headline:
            brief["headline"] = _limit_words(_clean_text(headline, 120), MAX_HEADLINE_WORDS) or brief["headline"]
        if subline:
            brief["subline"] = _clean_text(subline, 220) or brief["subline"]
        if call_to_action:
            brief["call_to_action"] = _limit_words(_clean_text(call_to_action, 60), 6) or brief["call_to_action"]
        label = settings.ai_label_default if ai_label is None else bool(ai_label)
        caption = _caption(brief, label)
        watermark = settings.owner_name.strip()
        if watermark.lower() in ("your name", "the owner"):
            watermark = ""
        elif " " in watermark:  # use a handle-like first name rather than a full name
            watermark = re.sub(r"[^0-9A-Za-z_.]", "", watermark.split()[0])

        reuse_background = bool(previous and same_topic and previous.get("background") and not regenerate and not style)
        backgrounds: list[bytes] = []
        providers: list[str] = []
        if reuse_background:
            backgrounds = [previous["background"]]
            providers = [previous.get("provider") or "cached"]
        else:
            prompt = _background_prompt(brief, topic, style)
            for index in range(variants):
                generated = await image_providers.generate(
                    prompt, width=1024, height=1024,
                    seed=random.randint(1, 2**31 - 1) + index, transport=transport,
                )
                backgrounds.append(generated.data)
                providers.append(generated.provider)
    except image_providers.ImageProviderError as exc:
        return {"ok": False, "error": f"I couldn't create the artwork. {redact_secrets(str(exc))}"}
    except PosterError as exc:
        return {"ok": False, "error": f"I couldn't plan the poster: {exc}"}
    except Exception as exc:  # the LLM router raises its own errors; keep the chat alive
        return {"ok": False, "error": f"I couldn't create the poster: {redact_secrets(str(exc))}"}

    # Keep the overlay through later edits: "make it darker" applies to the draft, not one render.
    dark = bool(darker or (same_topic and previous and previous.get("dark")))
    files: list[str] = []
    background_name = ""
    try:
        background_name = _save_background(backgrounds[0], out_dir, f"bg-{_slug(topic)}-{uuid4().hex[:8]}.jpg")
        for index, background in enumerate(backgrounds):
            name = f"poster-{_slug(topic)}-{uuid4().hex[:8]}.jpg"
            render_poster(brief, background, out_dir, dark=dark, ai_label=label,
                          watermark=watermark, filename=name)
            files.append(name)
    except (PosterError, OSError) as exc:
        return {"ok": False, "error": f"I couldn't render the poster: {exc}"}

    previews = [f"{MEDIA_PREFIX}/{name}" for name in files]
    base = settings.public_base_url.rstrip("/")
    draft = {
        "topic": topic, "style": _clean_text(style, 80), "language": _clean_text(language, 40) or "English",
        "brief": brief, "caption": caption, "files": files, "previews": previews,
        "background": backgrounds[0], "background_file": background_name, "provider": providers[0],
        "dark": dark, "ai_label": label, "watermark": watermark, "created": len(_DRAFTS),
    }
    _remember(session_id, draft)
    return {
        "ok": True, "topic": topic, "headline": brief["headline"], "subline": brief["subline"],
        "call_to_action": brief["call_to_action"], "caption": caption, "hashtags": brief["hashtags"],
        "palette": brief["palette"], "provider": ", ".join(dict.fromkeys(providers)), "files": files,
        "previews": previews, "urls": [f"{base}{path}" for path in previews],
        "variants": len(files), "revision": revision, "style": draft["style"], "language": draft["language"],
        "brief": brief, "dark": dark, "ai_label": label, "background_file": background_name,
        "note": "Preview only. Nothing has been posted yet.",
    }


# --------------------------------------------------------------------------- approval state
_KIND_WORD = {"story": " as a story", "carousel": " as a carousel", "reel": " as a reel"}


def _approval_summary(actions: list[dict], headline: str, draft: dict | None) -> str:
    """One sentence naming every action the card will run, in order."""
    parts: list[str] = []
    for action in actions:
        if action.get("type") == "dm":
            parts.append(f"send it to @{action['username']}")
            continue
        word = _KIND_WORD.get(action.get("kind") or "post", "")
        parts.append(f'publish “{headline}” to Instagram{word}' if headline else f"publish it to Instagram{word}")
    summary = (" and ".join(parts) or "publish it").capitalize() + "?"
    single = any(a.get("type") == "publish" and len(a.get("files") or []) == 1 for a in actions)
    if draft is not None and single and len(draft.get("files") or []) > 1:
        # Variants are alternative designs, not carousel items: one image makes one post.
        summary += f" Only the first of the {len(draft['files'])} previews is posted."
    return summary


def request_approval(session_id: str, when: str = "", *, files: list[str] | None = None,
                     kind: str = "post", caption: str | None = None, actions: list[dict] | None = None,
                     headline: str = "", previews: list[str] | None = None,
                     summary: str = "") -> dict | None:
    """Queue poster work for the UI's Approve/Cancel card.

    ``actions`` lets one card carry several steps - "post it and also put it in
    my story", or a feed post plus a DM - and they run in order on approval.
    Without ``actions`` the newest draft becomes the default single feed post.
    """
    draft = _DRAFTS.get(session_id)
    scheduled = when.strip()[:16]
    queued = [dict(action) for action in (actions or []) if isinstance(action, dict)]
    if not queued:
        chosen = [Path(str(f)).name for f in
                  (files if files is not None else ([draft["files"][0]] if draft else []))]
        if not chosen:
            return None
        queued = [{"type": "publish", "kind": kind, "files": chosen[:10],
                   "caption": (draft["caption"] if draft else "") if caption is None else caption,
                   "when": scheduled}]
    primary = next((a for a in queued if a.get("type") == "publish"), queued[0])
    cards = list(previews) if previews is not None else (list(draft["previews"]) if draft else [])
    headline = headline or (draft["brief"]["headline"] if draft else "")
    queued_files = [Path(str(f)).name for f in primary.get("files") or []]
    pending_id = f"poster-{uuid4().hex[:10]}"
    _PENDING[pending_id] = {"session_id": session_id, "files": queued_files,
                            "kind": primary.get("kind") or "post", "caption": primary.get("caption") or "",
                            "when": scheduled or (primary.get("when") or ""), "actions": queued,
                            "headline": headline, "previews": cards}
    if not summary:
        summary = _approval_summary(queued, headline, draft)
    if scheduled and not any(a.get("when") for a in queued):
        summary += f" Scheduled for {scheduled}."
    elif get_settings().dry_run:
        summary += " DRY_RUN is on, so this is a test run."
    preview = cards[0] if cards else (f"{MEDIA_PREFIX}/{queued_files[0]}" if queued_files else None)
    return {
        "plugin": "instagram", "id": pending_id, "tool": "publish_poster", "risk": "publish",
        "summary": summary, "session_id": session_id, "needs_repo_name": False, "repo": None,
        "preview": preview, "kind": _PENDING[pending_id]["kind"], "actions": queued,
    }


def pending_for(session_id: str, pending_id: str) -> dict | None:
    """Return a queued poster approval for this chat and id."""
    item = _PENDING.get(pending_id)
    return item if item and item["session_id"] == session_id else None


def take_pending(pending_id: str) -> dict | None:
    """Remove and return a queued poster approval (single use)."""
    return _PENDING.pop(pending_id, None)


def clear(session_id: str | None = None) -> None:
    """Forget drafts and approvals (tests)."""
    if session_id is None:
        _DRAFTS.clear()
    else:
        _DRAFTS.pop(session_id, None)
    for key in [key for key, value in _PENDING.items() if session_id is None or value["session_id"] == session_id]:
        _PENDING.pop(key, None)
