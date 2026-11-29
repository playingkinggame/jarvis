"""JARVIS's own memory: durable facts, people across apps, and the unified chat history."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from backend.pipeline.sensitive import find_secret_in_text
from backend.security import redact_secrets

DB_PATH = Path(os.getenv("JARVIS_DB_PATH") or Path(__file__).resolve().parent.parent / "data" / "jarvis.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()
_db = sqlite3.connect(DB_PATH, check_same_thread=False)
_db.row_factory = sqlite3.Row
_db.executescript("""
create table if not exists facts(id text primary key, text text, ts real);
create table if not exists chat(id integer primary key autoincrement, ts real, role text, content text, plugin text, meta text);
create table if not exists people(id text primary key, name text, aliases text, instagram_handle text,
                                  github_handle text, notes text, ts real);
create table if not exists media(id integer primary key autoincrement, session_id text, filename text, kind text,
                                 source text, topic text, caption text, hashtags text, background_file text,
                                 brief text, dark integer, ai_label integer, watermark text, saved integer,
                                 created_at real);
create index if not exists media_session on media(session_id, created_at desc);
""")

#: Small metadata only: enough to re-render or re-send a poster after a restart.
MAX_MEDIA_ROWS = 60


def _q(sql: str, args: tuple = ()) -> list[dict]:
    with _lock:
        cur = _db.execute(sql, args)
        _db.commit()
        return [dict(r) for r in cur.fetchall()]


def _text(value: str | None, limit: int = 300) -> str:
    """Collapse whitespace, cap the length and redact credentials."""
    return redact_secrets(" ".join(str(value or "").split()))[:limit]


def _handle(value: str | None) -> str | None:
    cleaned = _text(value, 80).lstrip("@").strip().lower()
    return cleaned or None


def _norm(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lstrip("@").lower())


# --------------------------------------------------------------------------- facts
def add_fact(text: str) -> str:
    raw = " ".join(str(text or "").split())[:300]
    if not raw or find_secret_in_text(raw):
        return ""
    text = redact_secrets(raw)[:300]
    old = _q("select id from facts where lower(text)=?", (text.lower(),))
    if old:
        return old[0]["id"]
    fid = uuid.uuid4().hex[:6]
    _q("insert into facts values(?,?,?)", (fid, text, time.time()))
    return fid


def facts() -> list[dict]:
    return _q("select id,text from facts order by ts")


def del_fact(fid: str) -> None:
    _q("delete from facts where id=?", (fid,))


def forget(query: str) -> int:
    query = query.strip().lower()
    if not query:
        return 0
    n = len(_q("select 1 from facts where lower(text) like ?", (f"%{query}%",)))
    _q("delete from facts where lower(text) like ?", (f"%{query}%",))
    return n


# --------------------------------------------------------------------------- people
def _person(row: dict) -> dict:
    try:
        aliases = json.loads(row["aliases"] or "[]")
    except (TypeError, ValueError):
        aliases = []
    return {
        "id": row["id"],
        "name": row["name"],
        "aliases": [a for a in aliases if isinstance(a, str)],
        "instagram_handle": row["instagram_handle"],
        "github_handle": row["github_handle"],
        "notes": row["notes"] or "",
        "ts": row["ts"],
    }


def people() -> list[dict]:
    """Everyone JARVIS knows, shared by both apps."""
    return [_person(row) for row in _q("select * from people order by name collate nocase")]


def add_person(
    name: str,
    aliases: list[str] | None = None,
    instagram_handle: str | None = None,
    github_handle: str | None = None,
    notes: str | None = None,
) -> str:
    """Create a person and return the new id."""
    cleaned = _text(name, 120)
    if not cleaned:
        raise ValueError("A person needs a name")
    pid = uuid.uuid4().hex[:8]
    _q(
        "insert into people(id,name,aliases,instagram_handle,github_handle,notes,ts) values(?,?,?,?,?,?,?)",
        (pid, cleaned, json.dumps(_alias_list(aliases), ensure_ascii=False),
         _handle(instagram_handle), _handle(github_handle), _text(notes, 500), time.time()),
    )
    return pid


def _alias_list(aliases: list[str] | None) -> list[str]:
    out: list[str] = []
    for alias in aliases or []:
        cleaned = _text(alias, 80)
        if cleaned and cleaned.casefold() not in {item.casefold() for item in out}:
            out.append(cleaned)
    return out


def update_person(
    pid: str,
    *,
    name: str | None = None,
    aliases: list[str] | None = None,
    instagram_handle: str | None = None,
    github_handle: str | None = None,
    notes: str | None = None,
) -> dict | None:
    """Update the fields that are passed; ``None`` keeps the current value."""
    row = next(iter(_q("select * from people where id=?", (pid,))), None)
    if row is None:
        return None
    current = _person(row)
    new_name = _text(name, 120) if name is not None else current["name"]
    if not new_name:
        raise ValueError("A person needs a name")
    new_ig = current["instagram_handle"] if instagram_handle is None else _handle(instagram_handle)
    new_gh = current["github_handle"] if github_handle is None else _handle(github_handle)
    new_notes = current["notes"] if notes is None else _text(notes, 500)
    new_aliases = current["aliases"] if aliases is None else _alias_list(aliases)
    _q(
        "update people set name=?,aliases=?,instagram_handle=?,github_handle=?,notes=? where id=?",
        (new_name, json.dumps(new_aliases, ensure_ascii=False), new_ig, new_gh, new_notes, pid),
    )
    row = next(iter(_q("select * from people where id=?", (pid,))), None)
    return _person(row) if row else None


def upsert_person(
    name: str,
    aliases: list[str] | None = None,
    instagram_handle: str | None = None,
    github_handle: str | None = None,
    notes: str | None = None,
) -> str:
    """Find a person by name/alias/handle and merge, or create them."""
    cleaned = _text(name, 120)
    if not cleaned:
        raise ValueError("A person needs a name")
    existing = (
        find_person(cleaned)
        or (find_person(instagram_handle) if instagram_handle else None)
        or (find_person(github_handle) if github_handle else None)
    )
    if existing is None:
        return add_person(cleaned, aliases, instagram_handle, github_handle, notes)
    merged = list(existing["aliases"])
    for alias in [cleaned, *(_alias_list(aliases))]:
        if alias.casefold() not in {item.casefold() for item in merged}:
            merged.append(alias)
    update_person(existing["id"], aliases=merged, instagram_handle=instagram_handle,
                  github_handle=github_handle, notes=notes)
    return existing["id"]


def find_person(query: str) -> dict | None:
    """Match a name, nickname, alias or @handle across both apps."""
    raw = str(query or "").strip()
    if not raw:
        return None
    wanted = raw.lstrip("@").casefold()
    normal = _norm(raw)
    rows = people()
    for person in rows:
        labels = [person["name"], *person["aliases"]]
        if any(wanted == str(label).casefold() for label in labels if label):
            return person
        if wanted and wanted in (person["instagram_handle"], person["github_handle"]):
            return person
    if normal:
        for person in rows:
            if normal in {_norm(label) for label in [person["name"], *person["aliases"]]}:
                return person
        for person in rows:
            if normal in {_norm(person["instagram_handle"]), _norm(person["github_handle"])}:
                return person
        for person in rows:
            labels = [person["name"], *person["aliases"], person["instagram_handle"], person["github_handle"]]
            if any(label and normal in _norm(label) for label in labels):
                return person
    return None


# --------------------------------------------------------------------------- session media
def _media_row(row: dict) -> dict:
    """Decode one stored media row into the entry the hub works with."""
    def loaded(key: str, default: str):
        try:
            return json.loads(row.get(key) or default)
        except (TypeError, ValueError):
            return json.loads(default)

    return {
        "filename": row["filename"],
        "kind": row["kind"] or "image",
        "source": row["source"] or "poster",
        "created_at": row["created_at"] or 0.0,
        "topic": row["topic"] or "",
        "caption": row["caption"] or "",
        "hashtags": loaded("hashtags", "[]"),
        "background_file": row["background_file"] or "",
        "brief": loaded("brief", "{}"),
        "dark": bool(row["dark"]),
        "ai_label": bool(row["ai_label"]),
        "watermark": row["watermark"] or "",
        "saved": bool(row["saved"]),
    }


def add_media(session_id: str, entry: dict) -> None:
    """Remember one poster or upload for a chat (metadata only, never the image bytes)."""
    name = Path(str(entry.get("filename") or "")).name
    if not name:
        return
    sid = _text(session_id, 80)
    values = (
        sid, name[:200], _text(entry.get("kind") or "image", 20)[:20], _text(entry.get("source") or "poster", 20)[:20],
        _text(entry.get("topic"), 160), _text(entry.get("caption"), 600),
        json.dumps([str(tag).lstrip("#") for tag in entry.get("hashtags") or []][:12], ensure_ascii=False),
        Path(str(entry.get("background_file") or "")).name[:200],
        json.dumps(entry.get("brief") or {}, ensure_ascii=False)[:6000],
        1 if entry.get("dark") else 0, 1 if entry.get("ai_label") else 0,
        _text(entry.get("watermark"), 80), 1 if entry.get("saved") else 0,
        float(entry.get("created_at") or time.time()),
    )
    _q("delete from media where session_id=? and filename=?", (sid, name[:200]))
    _q(
        "insert into media(session_id,filename,kind,source,topic,caption,hashtags,background_file,brief,"
        "dark,ai_label,watermark,saved,created_at) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        values,
    )
    _q("delete from media where id in (select id from media where session_id=? order by created_at desc limit -1 offset ?)",
       (sid, MAX_MEDIA_ROWS))


def media_for(session_id: str, limit: int = 20) -> list[dict]:
    """Newest-first media remembered for one chat."""
    rows = _q("select * from media where session_id=? order by created_at desc, id desc limit ?",
              (_text(session_id, 80), max(1, min(int(limit), 100))))
    return [_media_row(row) for row in rows]


def set_media_saved(session_id: str, filename: str, saved: bool = True) -> bool:
    """Mark one poster as kept for later."""
    name = Path(str(filename or "")).name
    if not name:
        return False
    if not _q("select 1 from media where session_id=? and filename=?", (_text(session_id, 80), name)):
        return False
    _q("update media set saved=? where session_id=? and filename=?",
       (1 if saved else 0, _text(session_id, 80), name))
    return True


def clear_media(session_id: str | None = None) -> None:
    """Forget remembered media (tests)."""
    if session_id is None:
        _q("delete from media")
    else:
        _q("delete from media where session_id=?", (_text(session_id, 80),))


def person_hint(text: str) -> str:
    """Name the known people a message mentions, so an app never asks for a known handle."""
    lowered = " ".join(str(text or "").split()).casefold()
    if not lowered:
        return ""
    hits: list[str] = []
    for person in people():
        handle = person.get("instagram_handle")
        if not handle:
            continue
        labels = [person["name"], *(person.get("aliases") or [])]
        if any(label and re.search(r"(?<!\w)" + re.escape(str(label).casefold()) + r"(?!\w)", lowered) for label in labels):
            hits.append(f"{person['name']} = @{handle}")
    if not hits:
        return ""
    return "Known person: " + "; ".join(hits[:3]) + ". Use this handle; don't ask for it."


def delete_person(pid: str) -> bool:
    if not _q("select 1 from people where id=?", (pid,)):
        return False
    _q("delete from people where id=?", (pid,))
    return True


def shared_context(limit: int = 8) -> str:
    """A short prompt block: facts, people and the last actions across both apps."""
    parts: list[str] = []
    if facts():
        parts.append("Facts:\n" + "\n".join("- " + item["text"] for item in facts()[-12:]))
    rows = people()
    if rows:
        lines = []
        for person in rows[:12]:
            bits = []
            if person["aliases"]:
                bits.append("aka " + ", ".join(person["aliases"]))
            if person["instagram_handle"]:
                bits.append("Instagram @" + person["instagram_handle"])
            if person["github_handle"]:
                bits.append("GitHub @" + person["github_handle"])
            if person["notes"]:
                bits.append(person["notes"])
            lines.append("- " + person["name"] + (": " + " · ".join(bits) if bits else ""))
        parts.append("People:\n" + "\n".join(lines))
    try:
        from . import plugins

        actions = plugins.activity(max(1, min(int(limit), 20)))
    except Exception:  # activity is a convenience; memory must never break a turn
        actions = []
    if actions:
        lines = []
        for item in reversed(actions):
            detail = (item.get("detail") or "").strip()
            lines.append(f"- {time.strftime('%b %d %H:%M', time.localtime(item['ts']))} [{item['plugin']}] {item['title']}"
                         + (f" · {detail[:160]}" if detail else ""))
        parts.append("Recent actions:\n" + "\n".join(lines))
    if not parts:
        return ""
    return redact_secrets("Shared memory (JARVIS, all apps):\n" + "\n".join(parts))


# --------------------------------------------------------------------------- chat history
def add_chat(role: str, content: str, plugin: str | None = None, meta: dict | None = None) -> None:
    _q("insert into chat(ts,role,content,plugin,meta) values(?,?,?,?,?)",
       (time.time(), role, content[:8000], plugin, json.dumps(meta or {}, default=str)[:20000]))
    _q("delete from chat where id <= (select max(id) from chat) - 500")


def history(limit: int = 40) -> list[dict]:
    rows = list(reversed(_q("select role,content,plugin,meta,ts from chat order by id desc limit ?", (limit,))))
    for r in rows:
        r["meta"] = json.loads(r["meta"] or "{}")
    return rows


def clear_chat() -> None:
    _q("delete from chat")
