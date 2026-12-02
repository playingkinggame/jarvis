"""Deterministic hub actions: post, story, carousel, schedule, DM, share link.

The chat UI posts a card action straight here, so a button press never spends a
token, never waits on the model and cannot lose the poster that is already in
the session.  A typed sentence reaches the same functions through
:func:`parse`, which turns "post this as a story" into one of these payloads.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.config import get_settings
from backend.creative import export, poster

from . import media, memory, plugins

VERBS = {"post": "post it", "story": "post it as a story", "carousel": "post it as a carousel",
         "reel": "post it as a reel"}
PUBLISH_ACTIONS = ("publish", "post", "story", "carousel", "reel", "schedule")

_PUBLISH = re.compile(r"\b(post|publish|share|upload)\b", re.I)
_CAROUSEL = re.compile(r"\bcarousel\b", re.I)
_STORY = re.compile(r"\bstor(?:y|ies)\b", re.I)
_REEL = re.compile(r"\breels?\b", re.I)
_SEND = re.compile(r"\b(send|dm|message|mail)\b", re.I)
_TO = re.compile(r"\b(?:to|for)\s+@?([\w.]{2,30})\b", re.I)
_SEND_NAME = re.compile(r"\b(?:send|dm|message|mail)\s+@?([\w.]{2,30})\b", re.I)
_STOP = {"this", "it", "that", "these", "those", "the", "a", "an", "my", "him", "her", "them", "poster",
         "image", "picture", "photo", "story", "post", "reel", "carousel", "and", "also", "in", "on", "as",
         "please", "me", "us", "with", "at"}


# --------------------------------------------------------------------------- typed sentences
def _name(text: str) -> str:
    """The person a message names ("to yathin", "send yathin the poster")."""
    for pattern in (_TO, _SEND_NAME):
        for match in pattern.finditer(text or ""):
            word = match.group(1).strip().lstrip("@")
            if word.lower() not in _STOP:
                return word
    return ""


def parse(text: str, entries: list[dict]) -> dict | None:
    """Turn a plain sentence into an action payload, or ``None`` to use the LLM."""
    if not entries:
        return None
    cleaned = text or ""
    picked = media.reference(cleaned, entries)  # empty unless the sentence points at media
    destination = ("story" if _STORY.search(cleaned) else "carousel" if _CAROUSEL.search(cleaned)
                   else "reel" if _REEL.search(cleaned) else "")
    publishes = bool(picked) and (bool(_PUBLISH.search(cleaned)) or bool(destination))
    sends = bool(picked) and bool(_SEND.search(cleaned))
    if not (publishes or sends):
        return None
    payload: dict = {"action": "publish" if publishes else "dm", "destination": destination or "post"}
    if picked:
        payload["media"] = picked[0]["filename"]
    if len(picked) > 1:
        payload["files"] = [entry["filename"] for entry in picked]
    if sends:
        payload["dm"] = _name(cleaned)
    return payload


# --------------------------------------------------------------------------- result shapes
def _step(title: str, lines: list[str] | None = None, *, ok: bool = True, media_urls: list[str] | None = None,
          choices: list[dict] | None = None, error: str | None = None) -> dict:
    return {"plugin": "instagram", "tool": "action", "title": title, "ok": ok, "lines": lines or [],
            "error": error, "note": None, "url": None, "media": media_urls or [], "choices": choices or []}


def _reply(text: str, steps: list[dict] | None = None, *, pending: dict | None = None) -> dict:
    return {"plugin": "instagram", "reply": text, "provider": None, "steps": steps or [],
            "pending": pending, "suggestions": []}


def _entries(sid: str, payload: dict) -> list[dict]:
    """The media an action works on: named files, or the newest image."""
    files = payload.get("files") or []
    if isinstance(files, str):
        files = [files]
    if files:
        return media.images(sid, list(files), limit=len(files))
    entry = media.find(sid, payload.get("media") or payload.get("filename"))
    if not entry:
        return []
    destination = str(payload.get("destination") or payload.get("action") or "").lower()
    if destination == "carousel":  # "make it a carousel with the last two"
        ordered = [entry["filename"]] + [e["filename"] for e in media.recent(sid)
                                         if e["filename"] != entry["filename"]]
        return media.images(sid, ordered, limit=4)[:4] or [entry]
    return [entry]


def _preview_step(entry: dict, files: list[str], caption: str, *, source: str = "") -> dict:
    previews = [f"{poster.MEDIA_PREFIX}/{Path(str(name)).name}" for name in files]
    step = plugins.poster_step({"headline": entry.get("topic") or "Poster", "caption": caption,
                                "previews": previews}, source=source or entry.get("filename") or "")
    return step


def _who_choices(entry: dict) -> list[dict]:
    """People JARVIS already knows, so "send it to yathin" needs no typing."""
    choices = []
    for person in memory.people():
        handle = person.get("instagram_handle")
        if not handle:
            continue
        choices.append({"label": person["name"] + " @" + handle,
                        "payload": {"action": "dm", "username": handle, "media": entry["filename"]}})
    return choices[:4]


# --------------------------------------------------------------------------- entry point
async def run(sid: str, payload: dict) -> dict:
    """Run one card action and return the same shape as a chat turn."""
    action = str(payload.get("action") or "").strip().lower()
    if action in PUBLISH_ACTIONS:
        return await _publish(sid, payload, action)
    if action in ("dm", "send"):
        return await _dm(sid, payload)
    if action == "queue_dm":
        return await _queue_dm(sid, payload)
    if action == "tag":
        return await _tag(sid, payload)
    if action == "link":
        return _link(sid, payload)
    if action == "save":
        return _save(sid, payload)
    if action == "cancel":
        return _reply("Okay, I won't send it. The poster is still here if you change your mind.")
    if action == "text":
        return _reply("Tell me what to change and I'll update the poster.")
    return _reply(f"I don't know the action '{action}'.",
                  [_step("Nothing to do", ok=False, error="Unknown action.")])


# --------------------------------------------------------------------------- publishing
async def _publish(sid: str, payload: dict, action: str) -> dict:
    """Export for the destination, then queue one approval card (or run it under AUTO_APPROVE)."""
    fallback = {"story": "story", "carousel": "carousel", "reel": "reel"}.get(action, "post")
    destination = str(payload.get("destination") or fallback).strip().lower()
    if destination not in export.DESTINATIONS and destination != "reel":
        destination = "post"
    when = str(payload.get("when") or "").strip()
    if action == "schedule" and not when:
        return _reply("When should I post it? Give me a time like 2026-12-01 18:00 and I'll hold it until then.",
                      [_step("Schedule", ["Say the time, for example 2026-12-01 18:00."])])

    entries = _entries(sid, payload)
    if not entries:
        return _reply("I don't have that image in this chat any more. Attach it once and I'll take it from there.",
                      [_step("No media", ok=False, error="Nothing to publish.")])

    from instagram import app as ig
    exported, slides = [], []
    for entry in entries[:10]:
        result = export.export_for(entry, destination, out_dir=ig.UPLOADS)
        if not result.get("ok"):
            choices = [{"label": label, "payload": {"action": "publish", "destination": other,
                                                    "media": entry["filename"]}}
                       for other, label in (("story", "Post as a story"), ("post", "Post to the feed"))]
            return _reply(str(result.get("error") or "I couldn't prepare that file."),
                          [_step("Export failed", ok=False, error=str(result.get("error") or ""), choices=choices)])
        exported.append(result["filename"])
        slides.append(f"{poster.MEDIA_PREFIX}/{result['filename']}")

    if destination == "carousel" and len(exported) < 2:
        return _reply("A carousel needs at least two images. Make one more poster first, then ask me again.",
                      [_step("Carousel needs two images", ok=False)])
    caption = payload.get("caption")
    if caption is None:
        caption = entries[0].get("caption") or ""
    unreachable = None if get_settings().dry_run else export.reachability_problem()
    if unreachable:
        return _reply(unreachable, [_step("Public URL needed", ok=False, error=unreachable)])

    actions: list[dict] = [{"type": "publish", "kind": destination, "files": exported,
                            "caption": caption, "when": when}]
    tags = [str(tag).lstrip("@") for tag in payload.get("user_tags") or [] if str(tag).strip()]
    if tags:
        actions[0]["user_tags"] = tags[:3]

    dm_note, dm_step = "", None
    if payload.get("dm"):
        prepared = await _prepare_dm(entries[0], str(payload.get("dm") or ""), payload)
        if prepared.get("action"):
            actions.append(prepared["action"])
        else:
            dm_note = str(prepared.get("reply") or "")
            dm_step = prepared.get("step")

    draft = poster.draft_for(sid)
    headline = (draft["brief"]["headline"] if draft else "") or entries[0].get("topic") or "your poster"
    steps = [_preview_step(entries[0], exported, caption or "", source=entries[0].get("filename") or "")]
    if dm_step:
        steps.append(dm_step)
    pending = poster.request_approval(sid, when, actions=actions, headline=headline, previews=slides)
    if not pending:
        return _reply("I couldn't queue that for approval.", steps)

    if get_settings().auto_approve:
        item = poster.take_pending(pending["id"])
        result = await plugins.run_pending(item) if item else _reply("That approval expired before it ran.", steps)
        if dm_note:
            result["reply"] = f"{result['reply']} {dm_note}"
        return result

    verb = VERBS.get(destination, "publish it")
    reply = f"Approve the card and I'll {verb}" + (f" at {when}" if when else "") + "."
    if dm_note:
        reply = f"{reply} {dm_note}"
    if get_settings().dry_run:
        reply += " DRY_RUN is on, so nothing will actually be published."
    return _reply(reply, steps, pending=pending)


# --------------------------------------------------------------------------- DMs
async def _prepare_dm(entry: dict, username: str, payload: dict) -> dict:
    """Resolve the person, then either add a DM action or explain the 24-hour window."""
    from instagram import app as ig
    username = str(username or "").lstrip("@").strip()
    if not username:
        return {"reply": "Who should I send it to? Tell me their name or @handle.",
                "step": _step("Send to…", ["Name or @handle"], choices=_who_choices(entry))}
    try:
        user, candidates = await ig.resolve(username)
    except Exception:
        user, candidates = username.lower(), []
    if not user and candidates:
        return {"reply": "Which one did you mean?",
                "step": _step("Choose a contact", choices=[
                    {"label": "@" + candidate,
                     "payload": {"action": "dm", "username": candidate, "media": entry["filename"]}}
                    for candidate in candidates[:4]])}
    user = user or username.lower()
    await ig.features.sync_window(user)
    window = ig.features.dm_window(user)
    if window["open"]:
        action = {"type": "dm", "username": user, "file": entry["filename"]}
        if payload.get("text"):
            action["text"] = str(payload["text"]).strip()
        return {"action": action}
    closed = ig.features.window_closed(user, window, media=entry.get("filename") or "")
    return {"reply": closed["error"],
            "step": _step(f"DM to @{user} is blocked by the 24-hour rule", [closed["error"]], ok=False,
                          choices=plugins.dm_choices(closed))}


async def _dm(sid: str, payload: dict) -> dict:
    """Queue one DM for approval (only when Instagram's window is open)."""
    entry = media.find(sid, payload.get("media") or payload.get("filename"))
    if not entry:
        return _reply("Attach the image first, then I'll send it.")
    prepared = await _prepare_dm(entry, str(payload.get("username") or payload.get("to") or ""), payload)
    if not prepared.get("action"):
        return _reply(str(prepared.get("reply") or "I can't send that right now."),
                      [prepared["step"]] if prepared.get("step") else [])
    action = prepared["action"]
    pending = poster.request_approval(sid, "", actions=[action],
                                      headline=entry.get("topic") or "your poster",
                                      previews=[f"{poster.MEDIA_PREFIX}/{entry['filename']}"])
    if not pending:
        return _reply("I couldn't queue that message.")
    if get_settings().auto_approve:
        item = poster.take_pending(pending["id"])
        return await plugins.run_pending(item) if item else _reply("That approval expired before it ran.")
    step = _preview_step(entry, [entry["filename"]], entry.get("caption") or "",
                         source=entry.get("filename") or "")
    return _reply(f"Approve the card and I'll send it to @{action['username']}.", [step], pending=pending)


async def _queue_dm(sid: str, payload: dict) -> dict:
    """Hold the DM until the person messages, so it can be sent inside the window."""
    from instagram import app as ig
    entry = media.find(sid, payload.get("media") or payload.get("filename"))
    username = str(payload.get("username") or "").lstrip("@").strip()
    if not entry or not username:
        return _reply("Tell me who to send it to and which image.")
    result = await ig.features.HANDLERS["queue_dm"]({"username": username, "file": entry["filename"],
                                                     "text": str(payload.get("text") or "")})
    if not result.get("ok"):
        return _reply(str(result.get("error") or "I couldn't queue that message."))
    return _reply(f"Queued for @{result.get('to') or username}. I'll send it as soon as they message you, "
                  f"which is when Instagram's 24-hour window reopens. The queue expires in "
                  f"{result.get('expires_in_days', 7)} days.")


async def _tag(sid: str, payload: dict) -> dict:
    """Tag the person in a feed post instead of DMing them."""
    username = str(payload.get("username") or "").lstrip("@").strip()
    if not username:
        return _reply("Who should I tag?")
    return await _publish(sid, {**payload, "destination": "post", "dm": None, "user_tags": [username]}, "publish")


def _link(sid: str, payload: dict) -> dict:
    """A public link the owner can send by hand (WhatsApp, the Instagram app, anywhere)."""
    entry = media.find(sid, payload.get("media") or payload.get("filename"))
    if not entry:
        return _reply("Attach the image first and I'll give you a link.")
    url = export.media_url(entry["filename"])
    step = _step("Share link", [url], media_urls=[f"{poster.MEDIA_PREFIX}/{entry['filename']}"])
    return {"plugin": "instagram", "reply": f"Here's a direct link you can send anywhere: {url}",
            "provider": None, "steps": [step], "pending": None, "suggestions": []}


def _save(sid: str, payload: dict) -> dict:
    """Keep the poster in the drafts list that survives a restart."""
    entry = media.find(sid, payload.get("media") or payload.get("filename"))
    if not entry:
        return _reply("Attach the image first and I'll keep it.")
    memory.set_media_saved(sid, entry["filename"])
    return _reply(f"Saved {entry['filename']} for later. Ask me for the saved posters any time.")
