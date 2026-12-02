"""Extra Instagram features (official API only): publishing (post/reel/story/carousel), scheduling, DM media,
comments, moderation, mentions, hashtags, insights, profile, product tags. Wired into main.py via init()."""
import asyncio, json, time, uuid
from datetime import datetime
from pathlib import Path

import httpx

from backend import observability

G = {}
def init(g):
    global G
    G = g  # live view of main.py's globals (GRAPH, TOKEN, dry, UPLOADS, ...)

KINDS = {".jpg": "image", ".jpeg": "image", ".png": "image", ".mp4": "video", ".mov": "video", ".m4v": "video",
         ".mp3": "audio", ".m4a": "audio", ".wav": "audio", ".aac": "audio", ".pdf": "file"}
kind_of = lambda name: KINDS.get(Path(name).suffix.lower(), "file")
public_base = lambda: (G["env"]("PUBLIC_BASE_URL") or "").rstrip("/")
truthy = lambda v: str(v).strip().lower() in ("true", "1", "yes", "on")
_short = lambda value: " ".join(str(value or "").split())[:70]

async def api(method: str, path: str, **kw):
    """One Graph API call -> (ok, data or error message)."""
    started, label = time.perf_counter(), f"{method} {_short(path.split('?')[0])}"
    try:
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.request(method, f"{G['GRAPH']}/{path.lstrip('/')}",
                                headers={"Authorization": f"Bearer {G['TOKEN']}"}, **kw)
        d = r.json() if r.content else {}
        if r.status_code >= 400:
            observability.log_api("INSTAGRAM", label, status="FAILED",
                                  code=d.get("error", {}).get("code") or r.status_code,
                                  seconds=time.perf_counter() - started)
            return False, d.get("error", {}).get("message", r.text)
        observability.log_api("INSTAGRAM", label, seconds=time.perf_counter() - started)
        return True, d
    except Exception as e:
        observability.log_api("INSTAGRAM", label, status="FAILED", code="NETWORK")
        return False, str(e)

_UID = None
async def uid():
    """Instagram account id: 'me' for Instagram Login tokens, the linked IG account for Facebook (Page) tokens."""
    global _UID
    if not _UID:
        if G["env"]("IG_USER_ID"):
            _UID = G["env"]("IG_USER_ID")
        elif "graph.facebook.com" in G["GRAPH"]:
            ok, d = await api("GET", "me", params={"fields": "instagram_business_account"})
            _UID = d.get("instagram_business_account", {}).get("id") if ok else None
        else:
            _UID = "me"
    return _UID

# ---------------- publishing ----------------
async def _wait(cid: str, tries: int):
    for _ in range(tries):
        ok, d = await api("GET", cid, params={"fields": "status_code"})
        code = d.get("status_code") if ok else None
        if code == "FINISHED":
            return None
        if code in ("ERROR", "EXPIRED"):
            return f"Instagram couldn't process the media ({code})."
        await asyncio.sleep(3)
    return "Instagram is still processing the media. Try again in a minute."

async def _preflight(files):
    b = public_base()
    if not b:
        return "Set PUBLIC_BASE_URL in .env to your tunnel's https URL."
    from backend.creative import export
    unreachable = export.reachability_problem()
    if unreachable:  # a loopback base URL means Instagram downloads nothing
        return unreachable
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as c:
        for f in files:
            try:
                r = await c.head(f"{b}{G['MEDIA_PATH']}/{f}", headers={"User-Agent": "facebookexternalhit/1.1"})
            except Exception as e:
                return f"Can't reach {b}. Is the tunnel running? ({e})"
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith(("image/", "video/")):
                return (f"Your public URL isn't serving {f} (got {r.status_code}, {r.headers.get('content-type')}). "
                        "Check PUBLIC_BASE_URL matches the running tunnel.")
    return None

async def _publish_now(kind, files, caption, product_ids, user_tags=None, collaborators=None):
    err = await _preflight(files)
    if err:
        return {"ok": False, "error": err}
    me, b = await uid(), public_base()
    if not me:
        return {"ok": False, "error": "Couldn't find your Instagram account id. Set IG_USER_ID in .env."}
    url = lambda f: f"{b}{G['MEDIA_PATH']}/{f}"
    is_vid = lambda f: kind_of(f) == "video"
    if kind == "carousel":
        ids = []
        for f in files:
            p = {"is_carousel_item": True, "video_url" if is_vid(f) else "image_url": url(f)}
            if is_vid(f):
                p["media_type"] = "VIDEO"
            elif user_tags:  # user tags are set on the carousel items, not the container
                p["user_tags"] = user_tags
            ok, d = await api("POST", f"{me}/media", json=p)
            if not ok:
                return {"ok": False, "error": d}
            ids.append(d["id"])
        for i in ids:
            e = await _wait(i, 60)
            if e:
                return {"ok": False, "error": e}
        params = {"media_type": "CAROUSEL", "children": ",".join(ids), "caption": caption}
        if collaborators:
            params["collaborators"] = collaborators
    elif kind == "reel":
        params = {"media_type": "REELS", "video_url": url(files[0]), "caption": caption, "share_to_feed": True}
        if user_tags:
            params["user_tags"] = user_tags
        if collaborators:
            params["collaborators"] = collaborators
    elif kind == "story":
        params = {"media_type": "STORIES", "video_url" if is_vid(files[0]) else "image_url": url(files[0])}
        if user_tags:
            params["user_tags"] = user_tags
    else:
        params = {"image_url": url(files[0]), "caption": caption}
        if product_ids:
            params["product_tags"] = [{"product_id": p, "x": 0.5, "y": 0.5} for p in product_ids]
        if user_tags:
            params["user_tags"] = user_tags
        if collaborators:
            params["collaborators"] = collaborators
    ok, d = await api("POST", f"{me}/media", json=params)
    if not ok:
        return {"ok": False, "error": d}
    cid = d["id"]
    e = await _wait(cid, 60 if kind in ("reel", "carousel") or is_vid(files[0]) else 20)
    if e:
        return {"ok": False, "error": e}
    ok, d = await api("POST", f"{me}/media_publish", json={"creation_id": cid})
    if not ok:
        return {"ok": False, "error": d}
    mid = d["id"]
    ok, p = await api("GET", mid, params={"fields": "permalink"})
    G["log_action"]("publish", text=f"{kind}: {caption[:80]}")
    observability.log_api("INSTAGRAM", f"publish {kind}", media_id=mid)
    return {"ok": True, "url": p.get("permalink") if ok else None, "media_id": mid}

def _check(kind, files):
    if kind not in ("post", "reel", "story", "carousel"):
        return "kind must be post, reel, story or carousel."
    if not files:
        return "Attach at least one file first."
    for f in files:
        if not (G["UPLOADS"] / f).exists():
            return f"File {f} not found. Attach it again."
    kinds = [kind_of(f) for f in files]
    if kind == "post" and (len(files) != 1 or kinds[0] != "image"):
        return "A feed post needs exactly one image (use a reel for video, a carousel for several)."
    if kind == "reel" and (len(files) != 1 or kinds[0] != "video"):
        return "A reel needs exactly one video."
    if kind == "story" and (len(files) != 1 or kinds[0] not in ("image", "video")):
        return "A story needs exactly one image or video."
    if kind == "carousel" and (not 2 <= len(files) <= 10 or any(k not in ("image", "video") for k in kinds)):
        return "A carousel needs 2-10 images/videos."
    return None

def _parse_when(when: str):
    try:
        ts = datetime.strptime(when.strip().replace("T", " ")[:16], "%Y-%m-%d %H:%M").timestamp()
    except ValueError:
        return None, "I couldn't read that time. Use YYYY-MM-DD HH:MM."
    if ts < time.time() + 30:
        return None, "That time is in the past. Pick a time at least 30 seconds from now."
    return ts, None

SCHED = lambda: G["BASE"] / "scheduled.json"
def _jobs():
    return json.loads(SCHED().read_text(encoding="utf-8")) if SCHED().exists() else []
def _save_jobs(j):
    SCHED().write_text(json.dumps(j[-100:], indent=2, ensure_ascii=False), encoding="utf-8")

def _tags(value):
    """Normalise tags into the Graph API's [{username, x, y}] shape (centre of the image)."""
    items = (value.split(",") if isinstance(value, str) else value) or []
    tags = []
    for item in items:
        if isinstance(item, dict):
            username = str(item.get("username") or "").lstrip("@").strip().lower()
            if not username:
                continue
            tags.append({"username": username, "x": float(item.get("x", 0.5)), "y": float(item.get("y", 0.5))})
            continue
        username = str(item or "").lstrip("@").strip().lower()
        if username:
            tags.append({"username": username, "x": 0.5, "y": 0.5})
    return tags[:3]


def _collaborators(value):
    items = (value.split(",") if isinstance(value, str) else value) or []
    return [str(item).lstrip("@").strip().lower() for item in items if str(item or "").strip()][:3]


async def publish_instagram(a):
    kind = (a.get("kind") or "post").lower()
    files = [Path(f).name for f in ([a["files"]] if isinstance(a.get("files"), str) else a.get("files") or [])]
    caption = a.get("caption") or ""
    pids = [x.strip() for x in str(a.get("product_ids") or "").split(",") if x.strip()]
    tags, collabs = _tags(a.get("user_tags")), _collaborators(a.get("collaborators"))
    err = _check(kind, files)
    if err:
        return {"ok": False, "error": err}
    when = (a.get("when") or "").strip()
    if when:
        ts, err = _parse_when(when)
        if err:
            return {"ok": False, "error": err}
        jobs = _jobs() + [{"id": uuid.uuid4().hex[:6], "kind": kind, "files": files, "caption": caption,
                           "product_ids": pids, "user_tags": tags, "collaborators": collabs,
                           "when": ts, "when_text": when[:16], "status": "pending"}]
        _save_jobs(jobs)
        return {"ok": True, "scheduled": True, "when": when[:16], "id": jobs[-1]["id"]}
    if G["dry"]():
        return {"ok": True, "dry_run": True}
    return await _publish_now(kind, files, caption, pids, user_tags=tags, collaborators=collabs)

async def _run_job(j):
    if G["dry"]():
        return {"ok": True, "dry_run": True}
    if j.get("kind") == "dm":
        window = dm_window(j["username"])
        if not window["open"]:
            observability.log_api("INSTAGRAM", f"dm @{j['username']}", status="BLOCKED", code="DM_WINDOW_CLOSED",
                                  last_incoming=age_text(window["age_hours"]))
            return window_closed(j["username"], window)
        igsid = G["load_contacts"]().get(j["username"])
        if not igsid:
            await G["refresh_contacts"]()
            igsid = G["load_contacts"]().get(j["username"])
        if not igsid:
            return {"ok": False, "error": f"@{j['username']} hasn't DMed you recently, so Instagram won't allow the message."}
        ok, err = await G["graph_dm"](igsid, j["caption"])
        if ok:
            G["log_action"]("dm", to="@" + j["username"], text=j["caption"][:100])
        return {"ok": True} if ok else {"ok": False, "error": err}
    return await _publish_now(j["kind"], j["files"], j["caption"], j["product_ids"],
                              user_tags=j.get("user_tags"), collaborators=j.get("collaborators"))

async def schedule_dm(a):
    user, cands = await G["resolve"](a.get("username", ""))
    text, when = (a.get("text") or "").strip(), (a.get("when") or "").strip()
    if not user and G["dry"]():
        user = (a.get("username") or "").lstrip("@")
    if not text:
        return {"ok": False, "error": "What should the message say?"}
    if not user:
        return {"ok": False, "error": ("Not sure who you mean: " + ", ".join("@" + c for c in cands) + ". Ask which one.")
                if cands else f"No contact looks like '{a.get('username')}'."}
    ts, err = _parse_when(when)
    if err:
        return {"ok": False, "error": err}
    jobs = _jobs() + [{"id": uuid.uuid4().hex[:6], "kind": "dm", "username": user, "files": [], "caption": text,
                       "product_ids": [], "when": ts, "when_text": when[:16], "status": "pending"}]
    _save_jobs(jobs)
    return {"ok": True, "scheduled": True, "to": user, "when": when[:16], "id": jobs[-1]["id"],
            "note": "Sends only if their 24h window is still open at that time."}

async def scheduler_loop():
    """Publishes scheduled posts when due (this app must be running at that time)."""
    while True:
        await asyncio.sleep(10)
        try:
            due = [j["id"] for j in _jobs() if j["status"] == "pending" and j["when"] <= time.time()]
            for jid in due:
                jobs = _jobs()
                j = next((x for x in jobs if x["id"] == jid), None)
                if not j:
                    continue
                j["status"] = "running"
                _save_jobs(jobs)
                res = await _run_job(j)
                jobs = _jobs()
                j = next((x for x in jobs if x["id"] == jid), None)
                if j:
                    j["status"] = "done" if res.get("ok") else "failed"
                    j["result"] = res.get("url") or res.get("error") or ("test run" if res.get("dry_run") else "sent")
                    _save_jobs(jobs)
        except Exception as e:
            print("scheduler error:", e)

async def list_scheduled_posts(a):
    jobs = _jobs()
    show = [j for j in jobs if j["status"] == "pending"] + [j for j in jobs if j["status"] != "pending"][-5:]
    return {"ok": True, "scheduled": [{"id": j["id"], "kind": j["kind"], "when": j["when_text"], "status": j["status"],
            "to": j.get("username"), "caption": j["caption"][:60], "result": j.get("result", "")} for j in show]}

async def cancel_scheduled_post(a):
    jobs = _jobs()
    j = next((x for x in jobs if x["id"] == a.get("id") and x["status"] == "pending"), None)
    if not j:
        return {"ok": False, "error": "No pending scheduled post with that id."}
    j["status"] = "canceled"
    _save_jobs(jobs)
    return {"ok": True, "canceled": j["id"]}

# ---------------- DM media ----------------
# ---------------- the 24-hour DM window (a platform rule, never bypassed) ----------------
DM_WINDOW_HOURS = 24
PENDING_DAYS = 7
DM_OPTIONS = [
    {"id": "queue", "label": "Send automatically when they message me"},
    {"id": "tag", "label": "Tag them in the post instead"},
    {"id": "link", "label": "Get a share link"},
    {"id": "cancel", "label": "Cancel"},
]

def age_text(hours: float | None) -> str:
    if hours is None:
        return "unknown"
    if hours < 1:
        return "just now"
    if hours < 48:
        return f"{int(hours)}h ago"
    return f"{int(hours // 24)}d ago"

LAST_SEEN = lambda: G["BASE"] / "last_seen.json"

def _clean_user(username) -> str:
    return str(username or "").lstrip("@").strip().lower()

def _load_seen() -> dict:
    try:
        data = json.loads(LAST_SEEN().read_text(encoding="utf-8")) if LAST_SEEN().exists() else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}

def note_incoming(username: str, ts: float | None) -> None:
    """Remember the newest message this person sent us, whatever auto-reply did with it.

    The 24-hour rule depends only on *when they last wrote*.  It used to be read
    from the auto-reply inbox, which skips old messages, messages that arrived
    while the app was off and everything when auto-reply was disabled; so a DM
    from last night could be missing and the window looked "never opened".
    """
    user = _clean_user(username)
    try:
        stamp = float(ts or 0)
    except (TypeError, ValueError):
        return
    if not user or stamp <= 0:
        return
    seen = _load_seen()
    if stamp <= float(seen.get(user) or 0):
        return
    seen[user] = stamp
    path = LAST_SEEN()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(seen, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash can never leave a half-written file

def last_incoming(username: str) -> float | None:
    """Timestamp of this person's newest DM to the account (inbox store + last-seen store)."""
    user = _clean_user(username)
    if not user:
        return None
    try:
        panels = G["_jload"](G["INBOX"], {})
    except (OSError, ValueError):
        panels = {}
    stamps = [float(message.get("ts") or 0) for panel in panels.values()
              if str(panel.get("username") or "").lower() == user
              for message in panel.get("messages", []) if message.get("role") == "user"]
    seen = float(_load_seen().get(user) or 0)
    best = max(stamps + [seen]) if (stamps or seen) else 0.0
    return best or None

async def sync_window(username: str) -> float | None:
    """Ask Instagram itself when this person last wrote, if our local record says "closed".

    Local stores only know what this app saw live.  Instagram knows everything, so
    when we have no record, or the record is older than the window, the
    conversation is read from the Graph API and the answer is remembered.  Never
    raises: on any problem the local answer stands.
    """
    user = _clean_user(username)
    local = last_incoming(user)
    if not user or G["dry"]():
        return local
    if local and (time.time() - local) / 3600 < DM_WINDOW_HOURS:
        return local  # already open: nothing to check
    try:
        igsid = G["load_contacts"]().get(user)
        if not igsid:
            return local
        headers = {"Authorization": f"Bearer {G['TOKEN']}"}
        fields = "messages.limit(25){id,from,created_time}"
        newest = 0.0
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{G['GRAPH']}/me/conversations", headers=headers,
                            params={"platform": "instagram", "user_id": igsid, "fields": fields})
            if r.status_code != 200:  # older API setups: list recent conversations instead
                r = await c.get(f"{G['GRAPH']}/me/conversations", headers=headers,
                                params={"platform": "instagram", "limit": 50, "fields": fields})
        if r.status_code != 200:
            return local
        for conv in r.json().get("data", []):
            for message in (conv.get("messages") or {}).get("data", []):
                sender = message.get("from") or {}
                if str(sender.get("id") or "") != str(igsid) and _clean_user(sender.get("username")) != user:
                    continue
                try:
                    stamp = datetime.strptime(message["created_time"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
                except (KeyError, ValueError):
                    continue
                newest = max(newest, stamp)
        if newest:
            note_incoming(user, newest)
        return last_incoming(user)
    except Exception:
        return local

def dm_window(username: str, now: float | None = None) -> dict:
    """Can the account message @username right now, under Instagram's 24-hour rule?"""
    stamp = last_incoming(username)
    now = time.time() if now is None else now
    if not stamp:
        return {"open": False, "last_incoming": None, "age_hours": None, "reason": "they have not messaged you"}
    age = max(0.0, (now - stamp) / 3600)
    return {"open": age < DM_WINDOW_HOURS, "last_incoming": stamp, "age_hours": round(age, 1),
            "reason": None if age < DM_WINDOW_HOURS else f"their last message was {age_text(age)}"}

def window_closed(username: str, window: dict, *, media: str = "") -> dict:
    """Structured, friendly explanation plus the four things the owner can do instead."""
    from backend.creative import export
    user = str(username or "").lstrip("@")
    reason = (f"Their last message was {age_text(window.get('age_hours'))}, so I can't send it directly."
              if window.get("last_incoming") else
              "They haven't messaged your account recently, so I can't send it directly.")
    return {"ok": False, "to": user, "code": "DM_WINDOW_CLOSED", "last_incoming": window.get("last_incoming"),
            "age_hours": window.get("age_hours"), "options": [dict(option) for option in DM_OPTIONS],
            "media": Path(str(media or "")).name, "share_url": export.media_url(media) if media else "",
            "error": f"Instagram only lets me message @{user} within 24 hours of their last message to you. {reason}"}

async def check_dm_window(a) -> dict:
    user, _ = await G["resolve"](a.get("username", ""))
    user = user or str(a.get("username") or "").lstrip("@").lower()
    await sync_window(user)
    window = dm_window(user)
    return {"ok": True, "to": user, "open": window["open"], "last_incoming": window["last_incoming"],
            "age_hours": window["age_hours"], "reason": window["reason"]}

# ---------------- queued DMs: deliver the moment the window reopens ----------------
PENDING_DMS = lambda: G["BASE"] / "pending_dms.json"

def _pending_dms() -> list[dict]:
    path = PENDING_DMS()
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except (OSError, ValueError):
        return []

def _save_pending_dms(items: list[dict]) -> None:
    PENDING_DMS().write_text(json.dumps(items[-100:], indent=2, ensure_ascii=False), encoding="utf-8")

def pending_dm_list(username: str | None = None) -> list[dict]:
    """Queued DMs that have not expired yet."""
    now = time.time()
    items = [item for item in _pending_dms()
             if item.get("status") == "pending" and item.get("expires_at", 0) > now]
    if username:
        wanted = str(username).lstrip("@").strip().lower()
        items = [item for item in items if str(item.get("username") or "").lower() == wanted]
    return items

async def queue_dm(a) -> dict:
    """Hold a DM until the person messages, so it can be delivered inside the window."""
    user, cands = await G["resolve"](a.get("username", ""))
    f = Path(a.get("file", "")).name
    text = (a.get("text") or "").strip()
    if not G["dry"]() and not user:
        return {"ok": False, "error": ("Not sure who you mean: " + ", ".join("@" + c for c in cands) + ". Ask which one.")
                if cands else f"No contact looks like '{a.get('username')}'."}
    user = user or str(a.get("username") or "").lstrip("@").lower()
    if not text and not f:
        return {"ok": False, "error": "What should I send?"}
    if f and not (G["UPLOADS"] / f).exists():
        return {"ok": False, "error": "File not found. Attach it again."}
    now = time.time()
    item = {"id": uuid.uuid4().hex[:6], "username": user, "file": f, "text": text,
            "created_at": now, "expires_at": now + PENDING_DAYS * 86400, "status": "pending"}
    _save_pending_dms(_pending_dms() + [item])
    G["log_action"]("dm-queued", to="@" + user, text=(f or text)[:100])
    return {"ok": True, "to": user, "id": item["id"], "expires_in_days": PENDING_DAYS,
            "note": "I'll send it as soon as they message you, inside their 24-hour window."}

async def list_pending_dms(a) -> dict:
    return {"ok": True, "pending": [{key: item.get(key) for key in ("id", "username", "file", "text", "expires_at")}
                                     for item in pending_dm_list()]}

async def cancel_pending_dm(a) -> dict:
    items, target = _pending_dms(), (a.get("id") or "").strip()
    found = next((item for item in items if item.get("id") == target and item.get("status") == "pending"), None)
    if not found:
        return {"ok": False, "error": "No queued message with that id."}
    found["status"] = "canceled"
    _save_pending_dms(items)
    return {"ok": True, "canceled": target}

async def _send_queued(item: dict, igsid: str) -> dict:
    """Send one queued DM: the file first, then the text."""
    file = Path(str(item.get("file") or "")).name
    if file:
        ok, d = await api("POST", "me/messages", json={"recipient": {"id": igsid}, "message": {"attachment": {
            "type": kind_of(file), "payload": {"url": f"{public_base()}{G['MEDIA_PATH']}/{file}"}}}})
        if not ok:
            return {"ok": False, "detail": d}
    text = str(item.get("text") or "").strip()
    if text:
        ok, err = await G["graph_dm"](igsid, text)
        if not ok:
            return {"ok": False, "detail": err}
    return {"ok": True}

async def deliver_pending(username: str, igsid: str | None = None) -> dict:
    """Send queued DMs for someone who just messaged, because the window is open again."""
    wanted = str(username or "").lstrip("@").strip().lower()
    if not wanted:
        return {"ok": False, "error": "no username"}
    now, sent, failed = time.time(), 0, 0
    items = _pending_dms()
    for item in items:
        if item.get("status") != "pending" or str(item.get("username") or "").lower() != wanted:
            continue
        if item.get("expires_at", 0) <= now:
            item["status"] = "expired"
            continue
        if G["dry"]():
            item["status"] = "dry-run"
            continue
        target = igsid or G["load_contacts"]().get(wanted)
        if not target:
            item["status"], item["result"], failed = "failed", "no conversation id", failed + 1
            continue
        outcome = await _send_queued(item, target)
        item["status"] = "sent" if outcome.get("ok") else "failed"
        item["result"] = str(outcome.get("detail") or "")
        sent, failed = (sent + 1, failed) if outcome.get("ok") else (sent, failed + 1)
        igsid = target
    _save_pending_dms(items)
    if sent or failed:
        observability.log_api("INSTAGRAM", f"queued dm @{wanted}", status="OK" if not failed else "PARTIAL",
                              sent=sent, failed=failed)
        G["log_action"]("dm-queued-sent", to="@" + wanted, text=f"{sent} sent")
    return {"ok": True, "sent": sent, "failed": failed}

async def send_dm_media(a):
    user, cands = await G["resolve"](a.get("username", ""))
    f = Path(a.get("file", "")).name
    if not (G["UPLOADS"] / f).exists():
        return {"ok": False, "error": "File not found. Attach it again."}
    if G["dry"]():
        return {"ok": True, "dry_run": True, "to": user or a.get("username", "").lstrip("@"), "media": f}
    if not user:
        return {"ok": False, "error": ("Not sure who you mean: " + ", ".join("@" + c for c in cands) + ". Ask which one.")
                if cands else f"No contact looks like '{a.get('username')}'."}
    window = dm_window(user)
    if not window["open"]:
        observability.log_api("INSTAGRAM", f"dm @{user}", status="BLOCKED", code="DM_WINDOW_CLOSED",
                              last_incoming=age_text(window["age_hours"]))
        return window_closed(user, window, media=f)
    igsid = G["load_contacts"]().get(user)
    if not igsid or not public_base():
        return {"ok": False, "to": user, "media": f, "error": f"@{user} hasn't DMed you recently." if not igsid
                else "Set PUBLIC_BASE_URL in .env so Instagram can download the file."}
    ok, d = await api("POST", "me/messages", json={"recipient": {"id": igsid}, "message": {"attachment": {
        "type": kind_of(f), "payload": {"url": f"{public_base()}{G['MEDIA_PATH']}/{f}"}}}})
    if not ok:
        return {"ok": False, "to": user, "media": f, "error": d}
    if a.get("text"):
        await G["graph_dm"](igsid, a["text"])
    G["log_action"]("dm-media", to="@" + user, text=f)
    observability.log_api("INSTAGRAM", f"dm @{user}", note="media sent")
    return {"ok": True, "to": user, "media": f}

# ---------------- posts, comments, moderation ----------------
async def list_my_posts(a):
    ok, d = await api("GET", f"{await uid()}/media", params={
        "fields": "id,caption,media_type,permalink,timestamp,like_count,comments_count",
        "limit": min(int(float(a.get("limit") or 5)), 15)})
    if not ok:
        return {"ok": False, "error": d}
    return {"ok": True, "posts": [{"id": p["id"], "type": p.get("media_type"), "date": p.get("timestamp", "")[:10],
            "likes": p.get("like_count"), "comments": p.get("comments_count"), "caption": (p.get("caption") or "")[:70],
            "url": p.get("permalink")} for p in d.get("data", [])]}

async def _latest():
    ok, d = await api("GET", f"{await uid()}/media", params={"limit": 1})
    return d["data"][0]["id"] if ok and d.get("data") else None

async def get_comments(a):
    mid = a.get("media_id") or await _latest()
    if not mid:
        return {"ok": False, "error": "No posts found."}
    ok, d = await api("GET", f"{mid}/comments", params={"fields": "id,text,username,timestamp,hidden",
                      "limit": min(int(float(a.get("limit") or 20)), 50)})
    if not ok:
        return {"ok": False, "error": d}
    return {"ok": True, "media_id": mid, "comments": [{"id": c["id"], "user": c.get("username"),
            "text": (c.get("text") or "")[:160], "hidden": c.get("hidden", False)} for c in d.get("data", [])]}

async def reply_to_comment(a):
    cid, text, private = a.get("comment_id", ""), a.get("text", ""), (a.get("mode") or "public").lower() == "private"
    if not cid or not text:
        return {"ok": False, "error": "Need comment_id and text."}
    if G["dry"]():
        return {"ok": True, "dry_run": True}
    ok, d = await api("POST", "me/messages", json={"recipient": {"comment_id": cid}, "message": {"text": text}}) \
        if private else await api("POST", f"{cid}/replies", json={"message": text})
    return {"ok": True, "mode": "private" if private else "public"} if ok else {"ok": False, "error": d}

async def moderate_comment(a):
    cid, act = a.get("comment_id", ""), (a.get("action") or "").lower()
    if not cid or act not in ("hide", "unhide", "delete"):
        return {"ok": False, "error": "Need comment_id and action hide, unhide or delete."}
    if G["dry"]():
        return {"ok": True, "dry_run": True}
    ok, d = await api("DELETE", cid) if act == "delete" else await api("POST", cid, json={"hide": act == "hide"})
    return {"ok": True, "action": act} if ok else {"ok": False, "error": d}

async def set_comments_enabled(a):
    mid = a.get("media_id") or await _latest()
    if G["dry"]():
        return {"ok": True, "dry_run": True}
    ok, d = await api("POST", mid, json={"comment_enabled": truthy(a.get("enabled"))})
    return {"ok": True, "media_id": mid, "enabled": truthy(a.get("enabled"))} if ok else {"ok": False, "error": d}

# ---------------- mentions, hashtags, products ----------------
MENT = lambda: G["BASE"] / "mentions.json"
def record_webhook(data):
    new = [{**ch.get("value", {}), "time": time.strftime("%Y-%m-%d %H:%M")}
           for e in data.get("entry", []) for ch in (e.get("changes") or []) if ch.get("field") == "mentions"]
    if new:
        old = json.loads(MENT().read_text()) if MENT().exists() else []
        MENT().write_text(json.dumps((old + new)[-50:], indent=2))

async def read_mentions(a):
    stored = json.loads(MENT().read_text()) if MENT().exists() else []
    ok, d = await api("GET", f"{await uid()}/tags", params={"fields": "id,caption,permalink,username,timestamp", "limit": 10})
    tagged = [{"user": t.get("username"), "date": t.get("timestamp", "")[:10], "caption": (t.get("caption") or "")[:70],
               "url": t.get("permalink")} for t in d.get("data", [])] if ok else []
    out = {"ok": True, "mentions": stored[-10:], "tagged_posts": tagged}
    if not ok:
        out["note"] = f"Tagged posts unavailable: {d}"
    return out

async def search_hashtag(a):
    tag = (a.get("hashtag") or "").lstrip("#").strip()
    if "graph.instagram.com" in G["GRAPH"]:
        return {"ok": False, "error": "Hashtag search isn't available with an Instagram Login token. It needs the Facebook "
                "Login setup (IG_GRAPH_BASE=https://graph.facebook.com/v23.0 with a Page token) and Meta's Instagram "
                "Public Content Access feature."}
    me = await uid()
    ok, d = await api("GET", "ig_hashtag_search", params={"user_id": me, "q": tag})
    if not ok or not d.get("data"):
        return {"ok": False, "error": d if not ok else "Hashtag not found."}
    which = "recent_media" if (a.get("kind") or "").lower() == "recent" else "top_media"
    ok, d = await api("GET", f"{d['data'][0]['id']}/{which}", params={"user_id": me, "limit": 10,
                      "fields": "id,caption,media_type,permalink,like_count,comments_count"})
    return {"ok": True, "hashtag": tag, "posts": [{"type": p.get("media_type"), "likes": p.get("like_count"),
            "comments": p.get("comments_count"), "caption": (p.get("caption") or "")[:70], "url": p.get("permalink")}
            for p in d.get("data", [])]} if ok else {"ok": False, "error": d}

async def find_products(a):
    me = await uid()
    ok, d = await api("GET", f"{me}/available_catalogs")
    if not ok or not d.get("data"):
        return {"ok": False, "error": d if not ok else "No product catalog connected to this account (needs Instagram Shopping)."}
    ok, d = await api("GET", f"{me}/catalog_product_search", params={"catalog_id": d["data"][0]["catalog_id"], "q": a.get("query", "")})
    return {"ok": True, "products": [{"id": p.get("product_id"), "name": p.get("product_name"), "price": p.get("price")}
            for p in d.get("data", [])[:10]]} if ok else {"ok": False, "error": d}

# ---------------- profile + insights ----------------
async def get_profile(a):
    ok, d = await api("GET", await uid(), params={"fields": "username,name,biography,followers_count,follows_count,media_count"})
    return {"ok": True, "profile": {k: v for k, v in d.items() if k != "id"}} if ok else {"ok": False, "error": d}

async def get_analytics(a):
    days = max(1, min(int(float(a.get("days") or 7)), 30))
    end = int(time.time())
    prof = await get_profile({})
    out = {"ok": True, "days": days, "profile": prof.get("profile"), "totals": {}}
    me = await uid()
    for m in ("reach", "views", "accounts_engaged", "total_interactions", "likes", "comments", "shares", "saves", "profile_views"):
        ok, d = await api("GET", f"{me}/insights", params={"metric": m, "period": "day", "metric_type": "total_value",
                          "since": end - days * 86400, "until": end})
        if ok and d.get("data"):
            out["totals"][m] = d["data"][0].get("total_value", {}).get("value")
    if not out["totals"]:
        out["note"] = "No insight numbers returned (accounts need to be Professional and have enough activity)."
    return out

async def get_post_insights(a):
    mid = a.get("media_id") or await _latest()
    if not mid:
        return {"ok": False, "error": "No posts found."}
    out = {"ok": True, "media_id": mid, "metrics": {}}
    for m in ("reach", "views", "likes", "comments", "shares", "saved", "total_interactions"):
        ok, d = await api("GET", f"{mid}/insights", params={"metric": m})
        if ok and d.get("data"):
            vals = d["data"][0].get("values") or [{}]
            out["metrics"][m] = vals[0].get("value")
    return out

# ---------------- tool registry ----------------
def _t(name, desc, props=None, required=()):
    sch = {}
    for k, v in (props or {}).items():
        typ, dsc = v if isinstance(v, tuple) else ("string", v)
        sch[k] = {"type": typ, "description": dsc, **({"items": {"type": "string"}} if typ == "array" else {})}
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": sch, "required": list(required)}}}

TOOLS = [
    _t("publish_instagram", "Publish (or schedule) a post, reel, story or carousel from attached files.",
       {"kind": "post (1 image) | reel (1 video) | story (1 image or video) | carousel (2-10 images/videos)",
        "files": ("array", "Filenames from the [Attached: ...] note, in order"), "caption": "Caption (not used for stories)",
        "when": "Optional: schedule for this local time, format YYYY-MM-DD HH:MM", "product_ids": "Optional product ids, comma separated (feed posts)"},
       ["kind", "files"]),
    _t("schedule_dm", "Send a text DM later at a given local time (the app holds it and sends it).",
       {"username": "Name or username as typed", "text": "Full message text", "when": "Local time, format YYYY-MM-DD HH:MM"},
       ["username", "text", "when"]),
    _t("list_scheduled_posts", "List scheduled posts and scheduled DMs."),
    _t("cancel_scheduled_post", "Cancel a pending scheduled post.", {"id": "Scheduled post id"}, ["id"]),
    _t("send_dm_media", "Send an attached image, video, audio file or PDF in a DM.",
       {"username": "Name or username as typed", "file": "Filename from the [Attached: ...] note", "text": "Optional text to send after it"},
       ["username", "file"]),
    _t("list_my_posts", "List the user's recent posts with likes and comment counts.", {"limit": ("integer", "How many, default 5")}),
    _t("get_comments", "Read comments on a post (latest post if media_id is empty).",
       {"media_id": "Post id", "limit": ("integer", "Default 20")}),
    _t("reply_to_comment", "Reply to a comment publicly, or privately by DM.",
       {"comment_id": "Comment id", "text": "Reply text", "mode": "public or private"}, ["comment_id", "text"]),
    _t("moderate_comment", "Hide, unhide or delete a comment.", {"comment_id": "Comment id", "action": "hide | unhide | delete"},
       ["comment_id", "action"]),
    _t("set_comments_enabled", "Turn comments on or off for a post (latest if media_id empty).",
       {"media_id": "Post id", "enabled": ("boolean", "true to allow comments")}, ["enabled"]),
    _t("read_mentions", "Show recent mentions of the account and posts it is tagged in."),
    _t("search_hashtag", "Look up top or recent public posts for a hashtag.", {"hashtag": "Hashtag", "kind": "top or recent"}, ["hashtag"]),
    _t("find_products", "Search the connected product catalog (for product tags).", {"query": "Search text"}, ["query"]),
    _t("get_profile", "Account profile and follower counts."),
    _t("get_analytics", "Account insights (reach, views, engagement) for the last N days.", {"days": ("integer", "1-30, default 7")}),
    _t("get_post_insights", "Insights for one post (latest if media_id empty).", {"media_id": "Post id"}),
    _t("check_dm_window", "Check whether Instagram's 24-hour rule still lets you DM someone before trying.",
       {"username": "Name or @handle"}, ["username"]),
    _t("queue_dm", "Queue a DM (image and/or text) to send automatically when that person next messages you.",
       {"username": "Name or @handle", "file": "Filename from the [Attached: ...] note", "text": "Optional message"},
       ["username"]),
    _t("list_pending_dms", "List DMs waiting for the person to message you."),
    _t("cancel_pending_dm", "Cancel a DM queued for the next time that person messages.", {"id": "Queued message id"}, ["id"]),
]
HANDLERS = {f.__name__: f for f in (schedule_dm, publish_instagram, list_scheduled_posts, cancel_scheduled_post, send_dm_media,
            list_my_posts, get_comments, reply_to_comment, moderate_comment, set_comments_enabled, read_mentions,
            search_hashtag, find_products, get_profile, get_analytics, get_post_insights, check_dm_window,
            queue_dm, list_pending_dms, cancel_pending_dm)}
