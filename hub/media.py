"""Session media memory: the poster or upload this chat is talking about.

``SESSIONS[session_id]["media"]`` is a newest-first list of the images and
videos this chat produced or received, and the same metadata is stored in the
hub's SQLite memory so it survives a restart.  Reference resolution turns "post
this", "it", "the last two posters" into concrete filenames, so JARVIS never
asks the owner to attach a file it already has.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from . import memory

MEDIA_PREFIX = "/insta/media"
MAX_ENTRIES = 30
KINDS = {
    ".jpg": "image", ".jpeg": "image", ".png": "image", ".webp": "image", ".gif": "image", ".bmp": "image",
    ".mp4": "video", ".mov": "video", ".m4v": "video",
}

_ATTACH = re.compile(r"\[Attached:\s*([^\]]*)\]", re.I)
_ATTACH_ITEM = re.compile(r"([^\s,]+)\s*\((\w+)\)")
_REFERENCE = re.compile(r"\b(this|it|that|these|those|poster|image|picture|photo|design|banner|thumbnail)s?\b", re.I)
_COUNT = re.compile(r"\b(?:last|recent|latest)\s+(two|three|four|2|3|4)\b|\bboth\b", re.I)
_ORDINAL = re.compile(r"\b(?:the\s+)?(first|second|third|last)\s+(?:one|image|poster|picture|photo)\b", re.I)
_COUNT_WORDS = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
_ORDINALS = {"first": -1, "second": 1, "third": 2, "last": 0}


def kind_of(filename: str) -> str:
    """``image``, ``video`` or ``file`` for a filename."""
    return KINDS.get(Path(str(filename or "")).suffix.lower(), "file")


def _ago(stamp: float) -> str:
    """Short human age, used in the system prompt line."""
    seconds = max(0.0, time.time() - float(stamp or 0))
    if seconds < 90:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} d ago"


def recent(sid: str, state: dict | None = None, limit: int = MAX_ENTRIES) -> list[dict]:
    """Newest-first media for this chat, hydrated from SQLite on first use."""
    holder = state if state is not None else {}
    if "media" not in holder:
        holder["media"] = memory.media_for(sid, MAX_ENTRIES)
    return list(holder["media"])[:limit]


def add(sid: str, *, filename: str, kind: str = "", source: str = "poster", topic: str = "",
        caption: str = "", hashtags: list[str] | None = None, background_file: str = "",
        brief: dict | None = None, dark: bool = False, ai_label: bool = False, watermark: str = "",
        state: dict | None = None) -> dict | None:
    """Remember one image or video for this chat (in memory and across restarts)."""
    name = Path(str(filename or "")).name
    if not name:
        return None
    entry = {
        "filename": name, "kind": kind or kind_of(name), "source": source,
        "created_at": time.time(), "topic": str(topic or "")[:160], "caption": str(caption or "")[:600],
        "hashtags": [str(tag).lstrip("#") for tag in (hashtags or [])][:12],
        "background_file": Path(str(background_file)).name if background_file else "",
        "brief": brief if isinstance(brief, dict) else {},
        "dark": bool(dark), "ai_label": bool(ai_label), "watermark": str(watermark or "")[:60],
    }
    memory.add_media(sid, entry)
    if state is not None:
        state["media"] = [entry] + [e for e in recent(sid, state) if e["filename"] != name]
    return entry


def _on_disk(filename: str) -> bool:
    """True when the upload really is in the Instagram media folder."""
    try:
        from instagram import app as ig
        return (ig.UPLOADS / filename).exists()
    except Exception:  # the app is not importable here: trust the note
        return True


def record_attachments(sid: str, text: str, state: dict | None = None) -> list[dict]:
    """Register the files the owner attached in this message as session media."""
    stored: list[dict] = []
    for match in _ATTACH.finditer(text or ""):
        for name, kind in _ATTACH_ITEM.findall(match.group(1)):
            filename = Path(name).name
            if not filename or not Path(filename).suffix or not _on_disk(filename):
                continue
            entry = add(sid, filename=filename, kind=kind, source="upload", state=state)
            if entry:
                stored.append(entry)
    return stored


def reference(text: str, entries: list[dict]) -> list[dict]:
    """Which media do "this", "it" or "the last two posters" mean? Newest first."""
    if not entries or not (_REFERENCE.search(text or "") or _COUNT.search(text or "")
                           or _ORDINAL.search(text or "")):
        return []
    images = [entry for entry in entries if entry.get("kind") == "image"] or list(entries)
    count = 1
    counted = _COUNT.search(text or "")
    if counted:
        word = (counted.group(1) or "").lower()
        count = _COUNT_WORDS.get(word, 2 if counted.group(0).lower() == "both" else 1)
    ordinal = _ORDINAL.search(text or "")
    if ordinal and not counted:
        index = _ORDINALS.get(ordinal.group(1).lower(), 0)
        if index == -1:  # "the first one" is the oldest of the recent set
            return images[-1:]
        return images[index:index + 1] or images[:1]
    return images[:max(1, count)]


def attach_note(entries: list[dict]) -> str:
    """The note the apps already understand: ``[Attached: a.jpg (image)]``."""
    return "[Attached: " + ", ".join(f"{entry['filename']} ({entry.get('kind') or 'image'})"
                                     for entry in entries) + "]"


def note(sid: str, text: str, state: dict | None = None) -> str | None:
    """The attachment line a media reference should add, if the owner attached nothing."""
    if _ATTACH.search(text or ""):
        return None
    picked = reference(text, recent(sid, state))
    return attach_note(picked) if picked else None


def find(sid: str, filename: str | None = None, state: dict | None = None) -> dict | None:
    """One entry by filename, or the newest image when no filename is given."""
    entries = recent(sid, state)
    name = Path(str(filename or "")).name
    if name:
        return next((entry for entry in entries if entry["filename"] == name), None)
    return next((entry for entry in entries if entry.get("kind") == "image"), entries[0] if entries else None)


def images(sid: str, filenames: list[str] | None = None, limit: int = 4,
           state: dict | None = None) -> list[dict]:
    """Carousel slides: the named files in order, or the newest images."""
    entries = recent(sid, state)
    if filenames:
        chosen = [next((entry for entry in entries if entry["filename"] == Path(str(f)).name), None)
                  for f in filenames]
        return [entry for entry in chosen if entry]
    return [entry for entry in entries if entry.get("kind") == "image"][:max(1, limit)]


def summary(sid: str, limit: int = 5) -> str:
    """Prompt block: which media this chat already has, with a short age."""
    entries = recent(sid, limit=limit)
    if not entries:
        return ""
    lines = [f"- {entry['filename']} ({(entry.get('topic') or entry.get('source') or 'media')[:40]}, "
             f"{_ago(entry.get('created_at'))})" for entry in entries]
    return "Recent media in this chat:\n" + "\n".join(lines)
