"""Plugin registry: what apps exist, how to reach them, how to route a request, how to read their results.

Adding LinkedIn or X later = add an entry to APPS, a keyword rule, and a run_<name>() function."""
from __future__ import annotations

import re
import time
from datetime import timezone
from pathlib import Path
from typing import Any

APPS = [
    {"id": "instagram", "label": "Instagram", "path": "/insta/", "color": "#D62976"},
    {"id": "github", "label": "GitHub", "path": "/github/", "color": "#7c5cff"},
    {"id": "linkedin", "label": "LinkedIn", "soon": True},
    {"id": "x", "label": "X (Twitter)", "soon": True},
]

_RULES = {
    "instagram": [r"\binsta(gram)?\b", r"\bdms?\b", r"direct message", r"\bstor(y|ies)\b", r"\breels?\b", r"\bcaptions?\b",
                  r"\bhashtags?\b", r"auto-?repl", r"\bcarousel\b", r"\[attached:", r"\bmessage @", r"\bbirthday\b",
                  r"\b(photo|image|picture|video)s?\b", r"\binbox\b"],
    "github": [r"\bgit(hub)?\b", r"\brepos?\b", r"\brepositor", r"\bcommits?\b", r"\bpush(ed|ing)?\b", r"pull requests?|\bprs?\b",
               r"\bissues?\b", r"\bbranch(es)?\b", r"\bworkflows?\b|github actions|\bci\b", r"\breleases?\b", r"\bforks?\b",
               r"\.zip\b", r"\bdependabot\b|secret scanning", r"\bmerge\b", r"\bpublish\b"],
}
_FOLLOWUP = re.compile(r"^(yes|yep|yeah|no|nope|ok|okay|sure|do it|go ahead|proceed|cancel|the (first|second|third|last) one|that one)\b", re.I)
#: Poster/design asks belong to the creative supervisor, not the Instagram agent.
_CREATIVE = re.compile(r"\b(posters?|banners?|flyers?|thumbnails?|graphics?|designs?|creative)\b", re.I)
#: Live-data asks need the realtime tools, so the supervisor must handle them.
_LIVE = re.compile(r"\b(weather|forecast|temperature|rainfall|raining|stocks?|share price|stock price|price of|"
                   r"crypto|bitcoin|ethereum|currency|exchange rate|news|headlines?|web search|search the web|"
                   r"latest|current(ly)?|scores?|match result)\b", re.I)
#: With a project attached, these words mean "work on that folder", even when GitHub is not named.
_PROJECT_WORDS = re.compile(r"\b(push(ed|ing|es)?|publish(ed|ing|es)?|commit(s|ted|ting)?|upload(s|ed|ing)?|folders?|zips?|changes?|repos?(itory|itories)?)\b", re.I)


def route(text: str, last: str | None = None, project_attached: bool = False) -> list[str]:
    """Which apps does this message belong to? [] = general chat, 2+ = needs the supervisor."""
    t = (text or "").lower()
    if _CREATIVE.search(t) or _LIVE.search(t):
        return []   # the hub supervisor owns posters and live-data questions
    hits = [name for name, pats in _RULES.items() if any(re.search(p, t) for p in pats)]
    if not hits and project_attached and _PROJECT_WORDS.search(t):
        hits = ["github"]   # an attached folder makes push/publish/upload mean the repo, not a photo
    if hits:
        return hits
    if last and (_FOLLOWUP.match(t.strip()) or len(t.split()) <= 4):
        return [last]
    return []


# ---------------------------------------------------------------- result shaping
def _title(tool: str) -> str:
    return tool.replace("_", " ").capitalize()


def _flat(r: dict) -> list[str]:
    out = []
    for k, v in r.items():
        if k in ("ok", "dry_run", "error", "would"):
            continue
        if isinstance(v, list):
            for x in v[:6]:
                out.append(" · ".join(f"{a}: {b}" for a, b in x.items() if b not in (None, "")) if isinstance(x, dict) else str(x))
        elif isinstance(v, dict):
            out.append(" · ".join(f"{a}: {b}" for a, b in v.items() if b not in (None, "")))
        elif v not in (None, ""):
            out.append(f"{k}: {v}")
    return [x[:200] for x in out[:8]]


def _ig_step(a: dict) -> dict:
    tool, args, r = a["tool"], a.get("args") or {}, a.get("result") or {}
    step = {"plugin": "instagram", "tool": tool, "title": _title(tool), "ok": r.get("ok") is not False,
            "lines": _flat(r), "error": r.get("error"), "note": "Test run: nothing was changed." if r.get("dry_run") else None,
            "url": r.get("url") if isinstance(r.get("url"), str) and r["url"].startswith("http") else None, "media": []}
    if tool in ("send_instagram_dm", "send_dm_media"):
        step["title"] = "DM to @" + str(r.get("to") or args.get("username", "")).lstrip("@")
        step["lines"] = ([args.get("text", "")[:300]] if args.get("text") else []) + (
            ["Attached " + str(args.get("file"))] if args.get("file") else [])
    elif tool == "schedule_dm":
        step["title"] = "Scheduled DM to @" + str(r.get("to") or args.get("username", "")).lstrip("@")
        step["lines"] = ([args.get("text", "")[:300]] if args.get("text") else []) + [
            "Scheduled for " + str(r.get("when", args.get("when", ""))) + " (not sent yet)"]
        if r.get("duplicate"):
            step["note"] = f"Already done at {r.get('already_done_at')}; I did not schedule it twice."
    elif tool in ("create_poster", "publish_poster"):
        previews = [p for p in (r.get("previews") or []) if isinstance(p, str)]
        step["media"] = previews[:4]
        if tool == "create_poster":
            step["title"] = "Poster draft · " + str(r.get("headline") or "untitled")
            step["lines"] = [x for x in (r.get("headline"), r.get("subline"), (r.get("caption") or "")[:300]) if x]
            step["note"] = r.get("note") or "Preview only. Nothing is posted until you approve."
        else:
            step["title"] = "Scheduled post" if r.get("scheduled") else ("Test run (DRY_RUN)" if r.get("dry_run") else "Instagram post")
            step["lines"] = [args.get("caption", "")[:300]] if args.get("caption") else []
    elif tool == "publish_instagram":
        files = [args["files"]] if isinstance(args.get("files"), str) else list(args.get("files") or [])
        step["title"] = ("Scheduled " if args.get("when") else "New ") + str(args.get("kind") or "post")
        step["media"] = [f"/insta/media/{Path(str(f)).name}" for f in files[:4]]
        step["lines"] = ([args["caption"][:300]] if args.get("caption") else []) + (["Scheduled for " + str(r.get("when"))] if r.get("scheduled") else [])
    if step["media"] and kind_of_media(step["media"][0]) == "image":
        step["choices"] = choices_for(Path(str(step["media"][0])).name)
    if r.get("code") == "DM_WINDOW_CLOSED":
        step["choices"] = dm_choices(r)
    return step


def kind_of_media(url: str) -> str:
    """``image`` or ``video`` for a media URL."""
    return "video" if re.search(r"\.(mp4|mov|m4v)$", str(url or ""), re.I) else "image"


#: ``![alt](/insta/media/x.jpg)`` in a model reply, which the chat should show as a card.
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def media_from_markdown(reply: str) -> tuple[str, list[str]]:
    """Pull markdown images out of a reply so the UI draws a real preview card."""
    images = [url for url in _MD_IMAGE.findall(reply or "") if url]
    if not images:
        return (reply or ""), []
    text = re.sub(r"\n{3,}", "\n\n", _MD_IMAGE.sub("", reply or "")).strip()
    return text, images


def _gh_steps(calls: list) -> list[dict]:
    """Attach success + summary from the GitHub action log (the agent only returns the call names)."""
    try:
        from backend.memory import action_log
        recent = action_log.recent_actions(len(calls) + 6)
    except Exception:
        recent = []
    steps = []
    for c in calls:
        row = next((x for x in recent if x["tool_name"] == c.name), None)
        if row:
            recent.remove(row)
        steps.append({"plugin": "github", "tool": c.name, "title": _title(c.name), "ok": bool(row["success"]) if row else True,
                      "lines": [row["result_summary"][:300]] if row and row.get("result_summary") else [],
                      "error": row.get("error") if row and not row["success"] else None, "note": None, "url": None, "media": []})
    return steps


def choices_for(filename: str) -> list[dict]:
    """Instant card buttons for one image; the UI posts them to /api/hub/action."""
    name = Path(str(filename or "")).name
    if not name:
        return []
    return [
        {"label": "Post", "payload": {"action": "publish", "destination": "post", "media": name}},
        {"label": "Story", "payload": {"action": "publish", "destination": "story", "media": name}},
        {"label": "Carousel", "payload": {"action": "publish", "destination": "carousel", "media": name}},
        {"label": "Send to…", "payload": {"action": "dm", "media": name}},
        {"label": "Schedule", "payload": {"action": "schedule", "media": name}},
        {"label": "Regenerate", "payload": {"action": "text", "text": "regenerate the poster"}},
        {"label": "Edit headline", "payload": {"action": "text", "text": "change the headline to "}},
        {"label": "Download", "payload": {"action": "link", "media": name}},
    ]


def dm_choices(result: dict) -> list[dict]:
    """Buttons for a closed 24-hour DM window, built from the app's structured options."""
    to = str(result.get("to") or "").lstrip("@")
    media = Path(str(result.get("media") or "")).name
    choices = []
    for option in result.get("options") or []:
        option_id = str(option.get("id") or "")
        payload = {"action": option_id}
        if option_id in ("queue", "tag", "dm"):
            payload["username"] = to
        if media:
            payload["media"] = media
        choices.append({"label": option.get("label") or option_id.replace("_", " ").capitalize(),
                        "payload": payload})
    return choices


def poster_step(preview: dict, *, source: str = "") -> dict:
    """Shape a poster preview as a normal hub step (image + copy + buttons)."""
    lines = [preview.get("headline") or "", preview.get("subline") or "", (preview.get("caption") or "")[:240]]
    previews = list(preview.get("previews") or [])
    first = source or (Path(str(previews[0])).name if previews else "")
    return {"plugin": "instagram", "tool": "create_poster",
            "title": "Poster draft · " + (preview.get("headline") or "untitled"), "ok": True,
            "lines": [line for line in lines if line], "error": None,
            "note": "Preview only. Nothing is posted until you approve.", "url": None,
            "media": previews, "choices": choices_for(first)}


def _draft_preview(draft: dict) -> dict:
    return {"headline": draft["brief"]["headline"], "subline": draft["brief"]["subline"],
            "caption": draft["caption"], "previews": draft["previews"]}


async def _publish_pending(pending: dict) -> dict:
    """Run every approved action in order (publish and/or DM), DRY_RUN respected."""
    from instagram import app as ig
    actions = pending.get("actions") or [{"type": "publish", "kind": pending.get("kind") or "post",
                                          "files": list(pending.get("files") or []),
                                          "caption": pending.get("caption") or "",
                                          "when": pending.get("when") or ""}]
    steps, sentences = [], []
    for action in actions:
        if action.get("type") == "dm":
            args = {"username": action["username"], "file": action["file"]}
            if action.get("text"):
                args["text"] = action["text"]
            result = await ig.features.HANDLERS["send_dm_media"](args)
            steps.append(_ig_step({"tool": "send_dm_media", "args": args, "result": result}))
        else:
            args = {"kind": action.get("kind") or "post", "files": list(action.get("files") or []),
                    "caption": action.get("caption") or ""}
            if action.get("when"):
                args["when"] = action["when"]
            if action.get("user_tags"):
                args["user_tags"] = action["user_tags"]
            result = await ig.features.HANDLERS["publish_instagram"](args)
            steps.append(_ig_step({"tool": "publish_instagram", "args": args, "result": result}))
        sentences.append(_outcome(action, result))
    preview = poster_step({"headline": pending.get("headline"), "caption": pending.get("caption") or "",
                           "previews": pending.get("previews") or []},
                          source=(pending.get("files") or [""])[0])
    return {"plugin": "instagram", "reply": " ".join(sentences), "provider": None,
            "steps": [preview, *steps], "pending": None, "suggestions": []}


def _outcome(action: dict, result: dict) -> str:
    """One friendly sentence per action, never claiming more than the API returned."""
    if action.get("type") == "dm":
        if result.get("code") == "DM_WINDOW_CLOSED":
            return str(result.get("error") or "Instagram's 24-hour window is closed, so I couldn't send it.")
        if result.get("ok") is False:
            return "The DM didn't go through: " + str(result.get("error") or "unknown error")
        if result.get("dry_run"):
            return f"Test run: the DM to @{result.get('to')} would have been sent (DRY_RUN is on)."
        return f"Sent it to @{result.get('to')}."
    kind = action.get("kind") or "post"
    if result.get("ok") is False:
        return f"I couldn't publish the {kind}: " + str(result.get("error") or "unknown error")
    if result.get("scheduled"):
        return f"Scheduled the {kind} for {result.get('when')}; it publishes then if the app is running."
    if result.get("dry_run"):
        return f"Test run: the {kind} would have been published (DRY_RUN is on)."
    return f"Published the {kind}" + (f": {result['url']}" if result.get("url") else ".")


async def run_pending(pending: dict) -> dict:
    """Run an approved card immediately (AUTO_APPROVE, or a card action)."""
    return await _publish_pending(pending)


async def poster_approval(sid: str, when: str = "") -> dict | None:
    """Queue the newest poster draft for approval (or publish it under AUTO_APPROVE)."""
    from backend.config import get_settings
    from backend.creative import poster
    draft = poster.draft_for(sid)
    if not draft:
        return None
    pending = poster.request_approval(sid, when)
    if not pending:
        return None
    if get_settings().auto_approve:
        item = poster.take_pending(pending["id"])
        return await _publish_pending(item) if item else None
    return {"plugin": "instagram",
            "reply": f'Post it? Approve the card and I\'ll publish “{draft["brief"]["headline"]}” to Instagram.' +
                     (" This is a test run because DRY_RUN is on." if get_settings().dry_run else ""),
            "provider": None, "steps": [poster_step(_draft_preview(draft))], "pending": pending, "suggestions": []}


async def confirm(sid: str, cid: str, approve: bool, repo_name: str | None) -> dict:
    """Dispatch an approval card to the poster queue or the GitHub agent."""
    from backend.creative import poster
    item = poster.pending_for(sid, cid)
    if item:
        poster.take_pending(cid)
        if not approve:
            draft = poster.draft_for(sid)
            steps = [poster_step(_draft_preview(draft))] if draft else []
            return {"plugin": "instagram", "reply": "Okay, I won't post it. The draft is still here if you change your mind.",
                    "provider": None, "steps": steps, "pending": None, "suggestions": []}
        return await _publish_pending(item)
    return await confirm_github(sid, cid, approve, repo_name)


def _pending(p: Any, sid: str) -> dict:
    return {"plugin": "github", "id": p.id, "tool": p.tool_name, "risk": p.risk, "summary": p.summary, "session_id": sid,
            "needs_repo_name": p.tool_name == "delete_repo", "repo": (p.arguments or {}).get("repo")}


# ---------------------------------------------------------------- run an app's own agent
async def run_github(messages: list[dict], sid: str, project_path: str | None = None) -> dict:
    from backend.agent import run_agent
    gh_sid = f"{sid}-gh"
    run = await run_agent(messages, session_id=gh_sid, project_path=project_path)
    return {"plugin": "github", "reply": run.reply, "provider": run.provider, "steps": _gh_steps(run.tool_calls),
            "pending": _pending(run.pending, gh_sid) if run.pending else None, "suggestions": []}


async def run_instagram(messages: list[dict], sid: str, project_path: str | None = None) -> dict:
    from instagram import app as ig
    # The hub session is the duplicate-protection key: the same request twice in
    # ten minutes must not send a second DM.
    r = await ig.chat(ig.Chat(messages=messages, session=sid))
    steps = [_ig_step(a) for a in r.get("actions", []) if a["tool"] != "find_contact"]
    reply, images = media_from_markdown(r.get("reply", ""))
    if images:  # a model-written markdown image becomes the same preview card
        steps.append(preview_card(images))
    return {"plugin": "instagram", "reply": reply, "provider": r.get("provider"), "steps": steps,
            "pending": None, "suggestions": r.get("suggestions", [])}


def preview_card(images: list[str], *, title: str = "Poster preview") -> dict:
    """A media-only step for images that arrived inside a reply."""
    media = [image if image.startswith(("/", "http")) else f"/insta/media/{image}" for image in images]
    return {"plugin": "instagram", "tool": "poster_preview", "title": title, "ok": True, "lines": [],
            "error": None, "note": None, "url": None, "media": media[:4],
            "choices": choices_for(Path(media[0]).name)}


RUNNERS = {"github": run_github, "instagram": run_instagram}


async def confirm_github(sid: str, cid: str, approve: bool, repo_name: str | None) -> dict:
    from backend.agent import resolve_confirmation
    run = await resolve_confirmation(sid, cid, approve=approve, repo_name=repo_name)
    return {"plugin": "github", "reply": run.reply, "provider": run.provider, "steps": _gh_steps(run.tool_calls),
            "pending": _pending(run.pending, sid) if run.pending else None, "suggestions": []}


# ---------------------------------------------------------------- status + cross-app activity
async def status() -> list[dict]:
    out = []
    for app in APPS:
        item = dict(app)
        if app["id"] == "github":
            from backend.config import get_settings
            s = get_settings()
            item.update(connected=s.github_configured, detail=("@" + s.github_username) if s.github_username else None)
        elif app["id"] == "instagram":
            from instagram import app as ig
            inbox = ig._jload(ig.INBOX, {})
            item.update(connected=bool(ig.TOKEN), badge=sum(1 for p in inbox.values() if p.get("unread")),
                        detail="auto-reply on" if ig.AUTO["enabled"] else None)
        out.append(item)
    from backend.config import get_settings
    settings = get_settings()
    search = settings.search_providers
    out.append({"id": "web", "label": "Web", "path": None, "color": "#2EA88B", "nav": False,
                "connected": True,
                "detail": ("search via " + ", ".join(search)) if search else "weather, markets & crypto (keyless)"})
    return out


def activity(limit: int = 40) -> list[dict]:
    items: list[dict] = []
    try:
        from instagram import app as ig
        for x in ig.load_mem().get("log", [])[-limit:]:
            ts = time.mktime(time.strptime(x["ts"], "%Y-%m-%d %H:%M"))
            items.append({"ts": ts, "plugin": "instagram", "title": f"{x['type']} {x.get('to', '')}".strip(),
                          "detail": x.get("text", ""), "ok": True})
    except Exception:
        pass
    try:
        from backend.memory import action_log
        for r in action_log.recent_actions(limit):
            c = r["created_at"]
            ts = (c if c.tzinfo else c.replace(tzinfo=timezone.utc)).timestamp()
            items.append({"ts": ts, "plugin": "github", "title": _title(r["tool_name"]) + (f" · {r['repo']}" if r.get("repo") else ""),
                          "detail": r.get("result_summary") or "", "ok": bool(r["success"])})
    except Exception:
        pass
    return sorted(items, key=lambda x: -x["ts"])[:limit]
