"""Re-export a saved poster for one Instagram destination.

The artwork is generated once.  A story or a carousel slide is the same layout
re-rendered on the saved background with the saved brief, so switching
destinations costs no image-model call and keeps the poster looking the same.
A file whose background is gone falls back to a blurred copy of the poster
itself, which keeps the design instead of inventing a new one.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageFilter

from backend import observability
from backend.config import get_settings
from backend.creative import poster

#: Target canvas per destination. Carousel slides share the feed aspect ratio so
#: Instagram never crops one slide differently from the others.
DESTINATIONS: dict[str, tuple[int, int]] = {
    "post": poster.POSTER_SIZE,
    "carousel": poster.POSTER_SIZE,
    "story": (1080, 1920),
}
#: Instagram draws its own chrome over a story: profile/close at the top, the
#: reply box at the bottom. Key text stays clear of both.
STORY_SAFE_TOP = 250
STORY_SAFE_BOTTOM = 340
STORY_RATIO = 1080 / 1920
MAX_BYTES = 8 * 1024 * 1024
#: Instagram's accepted feed aspect ratios (4:5 through 1.91:1).
MIN_RATIO, MAX_RATIO = 0.8, 1.91
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "0.0.0.0", "::1", "[::1]"}
#: Always re-render from the source, never from an earlier export.
_SUFFIXES = tuple(f"-{name}" for name in ("post", "story", "carousel", "reel"))


class ExportError(RuntimeError):
    """A saved poster could not be turned into a publishable file."""

    def __init__(self, message: str, *, code: str = "EXPORT_FAILED") -> None:
        super().__init__(message)
        self.code = code


def destination_size(destination: str) -> tuple[int, int] | None:
    """Canvas size for ``destination`` (``None`` for a reel, which keeps its video)."""
    return DESTINATIONS.get((destination or "").strip().lower())


def _stem(filename: str) -> str:
    """Filename stem with any earlier destination suffix removed."""
    stem = Path(str(filename or "")).stem or "poster"
    for suffix in _SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _brief(entry: dict) -> dict | None:
    """The normalised poster brief stored with this media, if it has one."""
    raw = entry.get("brief") or entry.get("brief_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return None
    if not isinstance(raw, dict):
        return None
    try:
        return poster.normalize_brief(raw)
    except poster.PosterError:
        return None


def _background(entry: dict, out_dir: Path) -> bytes | None:
    """Read the saved background artwork beside the poster."""
    name = Path(str(entry.get("background_file") or "")).name
    if not name:
        return None
    try:
        return (out_dir / name).read_bytes()
    except OSError:
        return None


def _fallback_background(entry: dict, out_dir: Path) -> bytes | None:
    """A blurred copy of the poster, so a missing background still looks like the draft."""
    try:
        with Image.open(out_dir / Path(str(entry.get("filename") or "")).name) as image:
            art = image.convert("RGB")
    except (OSError, ValueError):
        return None
    small = art.resize((max(1, art.width // 8), max(1, art.height // 8)), Image.BILINEAR)
    blurred = small.resize(art.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(18))
    buffer = io.BytesIO()
    blurred.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def _plain(entry: dict, out_dir: Path, size: tuple[int, int], destination: str, name: str) -> dict:
    """Cover-crop a file that has no brief (an upload) to the destination canvas."""
    try:
        with Image.open(out_dir / Path(str(entry.get("filename") or "")).name) as image:
            canvas = poster.cover(image, size)
    except (OSError, ValueError) as exc:
        return {"ok": False, "code": "NO_MEDIA", "error": f"I don't have that image any more ({exc}). Attach it again."}
    path = out_dir / name
    canvas.save(path, "JPEG", quality=92, optimize=True)
    problem = validate(path, destination)
    if problem:
        return {"ok": False, "code": "INVALID_EXPORT", "error": problem}
    observability.log_api("EXPORT", f"{destination} {size[0]}x{size[1]} OK")
    return {"ok": True, "filename": name, "path": str(path), "destination": destination, "size": list(size),
            "note": f"Resized from the saved image at {size[0]}x{size[1]}."}


def export_for(entry: dict, destination: str = "post", *, out_dir: Path) -> dict:
    """Return an Instagram-ready file for ``entry`` at ``destination``.

    ``{"ok": True, "filename": ...}`` on success, or a structured failure with
    ``code`` (``NEEDS_VIDEO``, ``NO_MEDIA``, ``INVALID_EXPORT``) that the chat
    can explain in one friendly line.
    """
    started = time.perf_counter()
    destination = (destination or "post").strip().lower()
    if poster_kind(entry) == "video":  # a video is published as it is, at any destination
        return {"ok": True, "filename": entry["filename"], "destination": destination or "story", "size": None,
                "note": "The saved video is published as it is."}
    if destination == "reel":
        if (entry.get("kind") or poster_kind(entry)) != "video":
            observability.log_api("EXPORT", "reel", status="NEEDS_VIDEO")
            return {"ok": False, "code": "NEEDS_VIDEO",
                    "error": "A reel needs a video, and this is a still poster. "
                             "I can post it as a story or a feed post instead.",
                    "suggestions": ["story", "post"]}
        return {"ok": True, "filename": entry["filename"], "destination": "reel", "size": None,
                "note": "The saved video is published as it is."}
    size = destination_size(destination)
    if size is None:
        return {"ok": False, "code": "BAD_DESTINATION",
                "error": f"I don't know how to publish a {destination}."}
    source = str(entry.get("filename") or "")
    if not source:
        return {"ok": False, "code": "NO_MEDIA", "error": "I don't have that image any more. Attach it again."}
    name = f"{_stem(source)}-{destination}.jpg"
    brief = _brief(entry)
    background = _background(entry, out_dir) or _fallback_background(entry, out_dir)
    if brief is None or background is None:
        return _plain(entry, out_dir, size, destination, name)
    try:
        poster.render_poster(
            brief, background, out_dir, dark=bool(entry.get("dark")),
            ai_label=bool(entry.get("ai_label")), watermark=str(entry.get("watermark") or ""),
            filename=name, size=size,
            safe_top=STORY_SAFE_TOP if destination == "story" else 0,
            safe_bottom=STORY_SAFE_BOTTOM if destination == "story" else 0,
        )
    except (poster.PosterError, OSError) as exc:
        return {"ok": False, "code": "RENDER_FAILED",
                "error": f"I couldn't re-render that poster for {destination}: {exc}"}
    problem = validate(out_dir / name, destination)
    if problem:
        return {"ok": False, "code": "INVALID_EXPORT", "error": problem}
    observability.log_api("EXPORT", f"{destination} {size[0]}x{size[1]}", seconds=time.perf_counter() - started)
    return {"ok": True, "filename": name, "path": str(out_dir / name), "destination": destination,
            "size": list(size), "note": f"Re-rendered from the saved artwork at {size[0]}x{size[1]}."}


def poster_kind(entry: dict) -> str:
    """``image`` or ``video`` for a media entry."""
    suffix = Path(str(entry.get("filename") or "")).suffix.lower()
    return "video" if suffix in {".mp4", ".mov", ".m4v"} else "image"


def validate(path: Path, destination: str = "post") -> str | None:
    """Check a file before publishing: JPEG, RGB, under 8 MB, accepted ratio."""
    path = Path(path)
    if not path.exists():
        return "That file isn't on this computer any more. Attach it again."
    if path.stat().st_size > MAX_BYTES:
        return f"That image is larger than {MAX_BYTES // (1024 * 1024)} MB, which Instagram rejects."
    try:
        with Image.open(path) as image:
            image.load()
            fmt, mode, size = image.format, image.mode, image.size
    except (OSError, ValueError):
        return "That file isn't a readable image."
    if (destination or "").lower() == "reel":
        return None
    if fmt != "JPEG":
        return f"Instagram needs a JPEG here, not {fmt}."
    if mode != "RGB":
        return "Instagram needs a plain RGB JPEG (no transparency)."
    width, height = size
    ratio = width / height if height else 0
    if (destination or "").lower() == "story":
        if abs(ratio - STORY_RATIO) > 0.01:
            return f"{width}x{height} isn't a 9:16 story."
    elif not MIN_RATIO <= ratio <= MAX_RATIO:
        return f"{width}x{height} isn't an aspect ratio Instagram accepts for a {destination}."
    return None


def media_url(filename: str) -> str:
    """Public URL of a media file (the address Instagram downloads from)."""
    base = get_settings().public_base_url.rstrip("/")
    return f"{base}{poster.MEDIA_PREFIX}/{Path(str(filename or '')).name}"


def reachability_problem() -> str | None:
    """Explain a loopback ``PUBLIC_BASE_URL`` before publishing is even attempted."""
    base = get_settings().public_base_url or ""
    host = (urlparse(base).hostname or "").lower()
    if not host or host in LOOPBACK_HOSTS:
        return ("Instagram can't reach your computer. Start your tunnel (ngrok or cloudflared), set "
                "PUBLIC_BASE_URL to its https address, then try again.")
    return None
