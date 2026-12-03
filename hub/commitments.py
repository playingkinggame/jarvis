"""Commitment memory and reminders.

JARVIS listens for things the owner says they will do ("I'll submit the assignment
tonight", "remind me in 90 seconds to stretch"), saves them, and nudges the owner
when one is due, to the second.

* ``parse_when``  turns a phrase like "tonight", "in 10 minutes", "tomorrow at 9am"
  or ``2026-12-03 18:30:15`` into a moment in the owner's timezone.
* ``capture``     finds commitments in a chat message without calling a model
  (zero tokens, instant) and saves them.
* ``fire_due``    returns the commitments that are due and marks them as nudged,
  so two open tabs never nudge twice.

Everything lives in the hub's own SQLite file next to the facts and people.
"""
from __future__ import annotations

import re
import time
import uuid
from datetime import datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

from backend.config import get_settings
from backend.pipeline.sensitive import find_secret_in_text

from . import memory

memory._db.executescript(
    """
create table if not exists commitments(
    id text primary key,
    text text not null,
    due_ts real,              -- epoch seconds; null = no time given
    created_ts real not null,
    status text not null default 'open',   -- open | done | dismissed
    notified_ts real,         -- set when the nudge was delivered
    source text default 'chat'
);
create index if not exists commitments_status_due on commitments(status, due_ts);
"""
)

MAX_TEXT = 200
MAX_OPEN = 200
STATUSES = ("open", "done", "dismissed")


# --------------------------------------------------------------------------- time
def _tz() -> tzinfo:
    try:
        return ZoneInfo(get_settings().timezone or "Asia/Kolkata")
    except Exception:  # no tzdata on this machine: fall back to the PC's own zone
        return datetime.now().astimezone().tzinfo or ZoneInfo("UTC")


def now_dt() -> datetime:
    return datetime.now(_tz())


_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "forty five": 45, "fifty": 50, "sixty": 60, "ninety": 90,
}
_NUM = r"(\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty[\s-]five|forty|fifty|sixty|ninety)"
_UNIT_SECONDS = (
    (r"seconds?|secs?|s", 1),
    (r"minutes?|mins?|m", 60),
    (r"hours?|hrs?|h", 3600),
    (r"days?|d", 86400),
    (r"weeks?|w", 604800),
)
_REL = re.compile(
    r"\b(?:in|after|within)\s+(?:about\s+|around\s+)?(?:(half)\s+an?\s+(hour)|" + _NUM + r"\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|[smhdw])\b)",
    re.I,
)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:[T\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?\b")
_CLOCK = re.compile(
    r"\b(?:at|by|around|@)?\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)(?!\w)"
    r"|\b(?:at|by|@)\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?(?!\w|\s*(?:am|pm))"
    r"|\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\b",
    re.I,
)
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY = re.compile(r"\b(?:on\s+)?(next\s+)?(" + "|".join(_DAYS) + r")\b", re.I)
_PARTS = {  # default clock time for a part of the day
    "morning": (9, 0), "noon": (12, 0), "afternoon": (15, 0), "evening": (19, 0),
    "tonight": (21, 0), "night": (21, 0), "midnight": (23, 59), "eod": (18, 0),
}
_PART_RE = re.compile(
    r"\b(this\s+)?(morning|afternoon|evening|tonight|noon|midnight)\b|\bend of (?:the )?day\b|\beod\b|\bnight\b", re.I
)
_DAYWORD = re.compile(r"\b(today|tomorrow|day after tomorrow|next week)\b", re.I)


def _num(word: str) -> float:
    word = word.lower().replace("-", " ")
    return float(_NUM_WORDS[word]) if word in _NUM_WORDS else float(word)


def _unit_seconds(unit: str) -> int:
    for pattern, seconds in _UNIT_SECONDS:
        if re.fullmatch(pattern, unit.lower()):
            return seconds
    return 60


def _clock_from(match: re.Match) -> tuple[int, int, int, bool] | None:
    """(hour, minute, second, had_meridiem) from a _CLOCK match."""
    g = match.groups()
    if g[3]:  # 5pm / 5:30:10 pm
        h, m, s, mer = int(g[0]), int(g[1] or 0), int(g[2] or 0), g[3].lower().replace(".", "")
        if not 1 <= h <= 12 or m > 59 or s > 59:
            return None
        h = h % 12 + (12 if mer == "pm" else 0)
        return h, m, s, True
    if g[4] is not None:  # at 5 / at 17:30
        h, m, s = int(g[4]), int(g[5] or 0), int(g[6] or 0)
        if h > 23 or m > 59 or s > 59:
            return None
        return h, m, s, h >= 13 or h == 0
    if g[7] is not None:  # 17:30
        return int(g[7]), int(g[8]), int(g[9] or 0), True
    return None


def parse_when(text: str, now: datetime | None = None) -> tuple[datetime | None, str]:
    """Find a due moment in ``text``.

    Returns ``(due, rest)``: ``due`` is timezone-aware (or None) and ``rest`` is the
    text with the time phrase removed.  Only moments in the future are returned.
    """
    now = (now or now_dt()).astimezone(_tz())
    src = " ".join(str(text or "").split())
    if not src:
        return None, ""

    # 1) exact stamp: 2026-12-03 18:30:15
    m = _ISO.search(src)
    if m:
        try:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            hh, mi, ss = int(m.group(4) or 9), int(m.group(5) or 0), int(m.group(6) or 0)
            due = datetime(y, mo, d, hh, mi, ss, tzinfo=_tz())
            # an explicit date wins over every other hint; one in the past is not a due time
            return (due, _strip(src, m.span())) if due > now else (None, src)
        except ValueError:
            pass

    # 2) relative: in 10 minutes / in half an hour / in 45s
    m = _REL.search(src)
    if m:
        secs = 1800 if m.group(1) else _num(m.group(3)) * _unit_seconds(m.group(4))
        if 0 < secs <= 365 * 86400:
            return now + timedelta(seconds=secs), _strip(src, m.span())

    # 3) day + part of day + clock time, any combination
    rest, span_cuts = src, []
    base = now
    day_offset: int | None = None
    explicit_part: str | None = None

    dm = _DAYWORD.search(rest)
    if dm:
        word = dm.group(1).lower()
        day_offset = {"today": 0, "tomorrow": 1, "day after tomorrow": 2, "next week": 7}[word]
        span_cuts.append(dm.span())
    wm = _WEEKDAY.search(rest)
    if wm and day_offset is None:
        target = _DAYS.index(wm.group(2).lower())
        # the coming one; if that is today, a week from now ("next monday" said on a Monday)
        day_offset = (target - now.weekday()) % 7 or 7
        span_cuts.append(wm.span())
    pm = _PART_RE.search(rest)
    if pm:
        word = (pm.group(2) or ("eod" if "end of" in pm.group(0).lower() or "eod" in pm.group(0).lower() else "night")).lower()
        explicit_part = word
        span_cuts.append(pm.span())
    cm = _CLOCK.search(rest)
    clock = _clock_from(cm) if cm else None
    if cm and clock:
        span_cuts.append(cm.span())

    if day_offset is None and explicit_part is None and clock is None:
        return None, src

    hh = mi = ss = None
    if clock:
        hh, mi, ss, had_meridiem = clock
        if not had_meridiem:  # "at 5": the next 5 o'clock, am or pm
            if explicit_part in ("evening", "tonight", "night", "afternoon"):
                hh = hh % 12 + 12
            elif explicit_part == "morning":
                hh = hh % 12
    elif explicit_part:
        hh, mi = _PARTS[explicit_part]
        ss = 0
    else:
        hh, mi, ss = 9, 0, 0  # a date with no time: 9 in the morning

    day = base.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=day_offset or 0)
    due = day.replace(hour=hh, minute=mi, second=ss)
    if clock and not had_meridiem and day_offset is None and explicit_part is None and hh <= 12:
        # bare "at 5": pick whichever of 05:00 / 17:00 comes next
        options = [day.replace(hour=hh % 12, minute=mi, second=ss), day.replace(hour=hh % 12 + 12, minute=mi, second=ss)]
        future = [o for o in options if o > now]
        due = future[0] if future else options[0] + timedelta(days=1)
    if due <= now:
        if day_offset is None and explicit_part == "tonight":
            # asked late in the evening: the nearest sensible time still ahead
            for hour, minute in ((23, 0), (23, 59)):
                alt = day.replace(hour=hour, minute=minute, second=0)
                if alt > now:
                    due = alt
                    break
            else:
                due += timedelta(days=1)
        elif day_offset is None:
            due += timedelta(days=1)  # "at 9am" said at 10am means tomorrow
        else:
            return None, src
    cleaned = src
    for start, end in sorted(span_cuts, reverse=True):
        cleaned = cleaned[:start] + " " + cleaned[end:]
    return due, _strip(cleaned, None)


def _strip(text: str, span: tuple[int, int] | None) -> str:
    out = text if span is None else text[: span[0]] + " " + text[span[1]:]
    out = re.sub(r"\s+", " ", out).strip(" ,.;:-")
    out = re.sub(r"^(?:to|that|about|and|then|please)\s+", "", out, flags=re.I)
    out = re.sub(r"\s+(?:at|by|on|in|for|around)$", "", out, flags=re.I)
    return out.strip(" ,.;:-")


def describe_due(due_ts: float | None, now: datetime | None = None) -> str:
    """A short human phrase: 'today at 9:00 PM', 'tomorrow at 9:00 AM', 'Fri 4 Dec at 6:30 PM'."""
    if not due_ts:
        return "no time set"
    now = (now or now_dt()).astimezone(_tz())
    due = datetime.fromtimestamp(due_ts, _tz())
    clock = due.strftime("%I:%M:%S %p" if due.second else "%I:%M %p").lstrip("0")
    delta = (due.date() - now.date()).days
    if delta == 0:
        return f"today at {clock}"
    if delta == 1:
        return f"tomorrow at {clock}"
    if 1 < delta < 7:
        return f"{due.strftime('%A')} at {clock}"
    return f"{due.strftime('%a %d %b')} at {clock}"


# --------------------------------------------------------------------------- storage
def _row(r: dict) -> dict:
    due = r["due_ts"]
    return {
        "id": r["id"], "text": r["text"], "due_ts": due, "created_ts": r["created_ts"],
        "status": r["status"], "notified": r["notified_ts"] is not None,
        "due_text": describe_due(due) if due else "no time set",
        "overdue": bool(due and due <= time.time() and r["status"] == "open"),
    }


def _clean_text(text: str) -> str:
    return " ".join(str(text or "").split())[:MAX_TEXT].strip(" ,.;:-")


def add(text: str, due: datetime | float | None = None, source: str = "chat") -> dict | None:
    """Save one commitment; returns it, or None when empty/looks like a credential."""
    clean = _clean_text(text)
    if len(clean) < 3 or find_secret_in_text(clean):
        return None
    due_ts = due.timestamp() if isinstance(due, datetime) else (float(due) if due else None)
    dup = memory._q(
        # same words and (within 90 s of) the same moment: the regex and the model both caught it
        "select * from commitments where status='open' and lower(text)=? and abs(coalesce(due_ts,0)-coalesce(?,0))<=90",
        (clean.lower(), due_ts),
    )
    if dup:
        return _row(dup[0])
    if memory._q("select count(*) n from commitments where status='open'")[0]["n"] >= MAX_OPEN:
        return None
    cid = uuid.uuid4().hex[:8]
    memory._q(
        "insert into commitments(id,text,due_ts,created_ts,status,notified_ts,source) values(?,?,?,?,?,?,?)",
        (cid, clean, due_ts, time.time(), "open", None, source),
    )
    return get(cid)


def get(cid: str) -> dict | None:
    rows = memory._q("select * from commitments where id=?", (cid,))
    return _row(rows[0]) if rows else None


def list_items(status: str = "open", limit: int = 100) -> list[dict]:
    limit = max(1, min(int(limit or 100), 300))
    if status == "all":
        rows = memory._q("select * from commitments order by coalesce(due_ts, 9e15), created_ts limit ?", (limit,))
    else:
        status = status if status in STATUSES else "open"
        rows = memory._q(
            "select * from commitments where status=? order by coalesce(due_ts, 9e15), created_ts limit ?",
            (status, limit),
        )
    return [_row(r) for r in rows]


def set_status(cid: str, status: str) -> bool:
    if status not in STATUSES:
        raise ValueError("unknown status")
    n = len(memory._q("select 1 from commitments where id=?", (cid,)))
    if n:
        memory._q("update commitments set status=? where id=?", (status, cid))
    return bool(n)


def snooze(cid: str, minutes: float = 10) -> dict | None:
    minutes = max(0.1, min(float(minutes or 10), 7 * 24 * 60))
    if not memory._q("select 1 from commitments where id=?", (cid,)):
        return None
    memory._q(
        "update commitments set due_ts=?, notified_ts=null, status='open' where id=?",
        (time.time() + minutes * 60, cid),
    )
    return get(cid)


def reschedule(cid: str, due: datetime) -> dict | None:
    if not memory._q("select 1 from commitments where id=?", (cid,)):
        return None
    memory._q("update commitments set due_ts=?, notified_ts=null, status='open' where id=?", (due.timestamp(), cid))
    return get(cid)


def delete(cid: str) -> bool:
    n = len(memory._q("select 1 from commitments where id=?", (cid,)))
    memory._q("delete from commitments where id=?", (cid,))
    return bool(n)


def find(query: str) -> list[dict]:
    """Open commitments whose text contains every word of ``query``."""
    words = [w for w in re.findall(r"[a-z0-9]+", str(query or "").lower()) if len(w) > 1]
    if not words:
        return []
    return [i for i in list_items("open", 300) if all(w in i["text"].lower() for w in words)]


def fire_due(now_ts: float | None = None) -> list[dict]:
    """Commitments that are due and not nudged yet.  Marks them nudged (once, across tabs)."""
    now_ts = now_ts or time.time()
    with memory._lock:
        cur = memory._db.execute(
            "select * from commitments where status='open' and due_ts is not null and due_ts<=? and notified_ts is null "
            "order by due_ts",
            (now_ts,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        for r in rows:
            memory._db.execute("update commitments set notified_ts=? where id=?", (now_ts, r["id"]))
        memory._db.commit()
    return [_row({**r, "notified_ts": now_ts}) for r in rows]


def next_due() -> float | None:
    rows = memory._q(
        "select min(due_ts) t from commitments where status='open' and due_ts is not null and notified_ts is null"
    )
    return rows[0]["t"] if rows and rows[0]["t"] else None


def open_count() -> int:
    return memory._q("select count(*) n from commitments where status='open'")[0]["n"]


# --------------------------------------------------------------------------- capture
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+")
_REMIND = re.compile(r"\bremind\s+me\b\s*(?:(?:to|about|that)\b\s*)?(?P<what>.+)", re.I)
_ILL = re.compile(
    r"\b(?:i['’]ll|i\s+will|i['’]m\s+going\s+to|i\s+am\s+going\s+to|i['’]m\s+gonna|i\s+need\s+to|i\s+have\s+to|"
    r"i['’]ve\s+got\s+to|i\s+gotta|i\s+got\s+to|i\s+must|i\s+promise\s+to|i\s+plan\s+to)\s+(?P<what>.+)",
    re.I,
)
# "I'll be back", "I'll see", "I'll let you know"... are chatter, not commitments.
_NOT_AN_ACTION = re.compile(
    r"^(?:also\s+|just\s+|probably\s+|maybe\s+|definitely\s+|really\s+|actually\s+)*"
    r"(?:be|see|try|let|think|say|guess|wait|ask\s+you|tell\s+you|show\s+you|need\s+you|want\s+you|"
    r"have\s+(?:a\s+look|to\s+think)|go\s+ahead|get\s+back\s+to\s+you|do\s+that|do\s+it|do\s+this|"
    r"take\s+it|take\s+that|check\s+if|know|figure|find\s+out\s+if|worry)\b",
    re.I,
)
_QUESTION_START = re.compile(r"^\s*(?:what|how|why|when|where|who|can|could|should|would|do|does|did|is|are|will)\b", re.I)


def _candidates(text: str) -> list[tuple[str, bool]]:
    """(action phrase, explicit) for each commitment-like clause in ``text``."""
    out: list[tuple[str, bool]] = []
    clauses: list[str] = []
    for chunk in _SENTENCES.split(str(text or "")):
        # "I'll finish the report and I have to email Raj": two promises, two reminders
        clauses.extend(re.split(r"\s*(?:,\s*|\s+)(?:and|then|&)\s+(?=i\b|i['’]ll\b)", chunk, flags=re.I))
    for sentence in clauses:
        sentence = sentence.strip()
        if not sentence or sentence.endswith("?") or _QUESTION_START.match(sentence):
            continue
        m = _REMIND.search(sentence)
        if m:
            # "remind me to X and also check my repos": the second half is another request
            what = re.split(r"\s*(?:,|\band\b)?\s*\b(?:also|and then|then)\b\s+", m.group("what"), maxsplit=1, flags=re.I)[0]
            out.append((what, True))
            continue
        m = _ILL.search(sentence)
        if m:
            what = m.group("what").strip()
            if _NOT_AN_ACTION.match(what) or len(what.split()) < 2:
                continue
            # keep the time words in front of the clause too: "Tonight I'll submit it"
            out.append(((sentence[: m.start()] + " " + what).strip(), False))
    return out


def capture(text: str, *, allow_undated: bool = True, explicit_only: bool = False) -> list[dict]:
    """Find and save the commitments in one chat message.  Never raises.

    ``explicit_only``: only ``remind me ...`` (used when the message also names an app,
    where "I need to post a photo" is an order for that app, not a promise).
    ``allow_undated``: also keep promises that carry no time ("I need to call the bank").
    """
    saved: list[dict] = []
    try:
        now = now_dt()
        for what, explicit in _candidates(text):
            if explicit_only and not explicit:
                continue
            due, rest = parse_when(what, now)
            body = rest if due else _strip(what, None)
            body = _strip(re.sub(r"\b(?:tomorrow|today|tonight)\b$", "", body, flags=re.I), None)
            if len(body) < 3:
                continue
            if not due and not explicit and not allow_undated:
                continue
            item = add(body[0].upper() + body[1:] if body else body, due, source="chat")
            if item:
                saved.append(item)
    except Exception:  # capturing must never break a chat turn
        return saved
    return saved


_PURE_STATEMENT = re.compile(r"[?]|\b(?:github|instagram|insta|repo|poster|dm|post|publish|weather|news|stock|price)\b", re.I)


def is_only_a_reminder(text: str, saved: list[dict]) -> bool:
    """True when the message was nothing but the commitment: JARVIS can answer without a model."""
    if not saved or _PURE_STATEMENT.search(text or ""):
        return False
    return len(_candidates(text)) >= 1 and len(str(text).split()) <= 40


def confirmation(saved: list[dict]) -> str:
    """One short sentence confirming what was saved (spoken aloud in voice mode)."""
    parts = []
    for item in saved[:3]:
        if item["due_ts"]:
            parts.append(f"“{item['text']}” {item['due_text']}")
        else:
            parts.append(f"“{item['text']}”")
    if not parts:
        return ""
    joined = "; ".join(parts)
    undated = [i for i in saved if not i["due_ts"]]
    tail = " Tell me when and I will remind you." if undated and len(undated) == len(saved) else ""
    return f"Got it. I'll hold you to {joined}.{tail}" if any(i["due_ts"] for i in saved) else f"Noted: {joined}.{tail}"


_LIST_RE = re.compile(
    r"^\s*(?:what(?:'s| is| are)?|show|list|any|do i have)?\s*(?:me\s+)?(?:my\s+)?(?:open\s+|pending\s+|upcoming\s+)?"
    r"(?:reminders?|commitments?|promises|to-?dos?)\b[\s\w]*[?.!]?\s*$",
    re.I,
)


def is_list_request(text: str) -> bool:
    t = str(text or "").strip()
    return bool(_LIST_RE.match(t)) or bool(
        re.match(r"^\s*(?:what|which)\s+(?:did\s+i\s+(?:promise|say i would)|have\s+i\s+committed)", t, re.I)
    )


def summary(items: list[dict], limit: int = 6) -> str:
    if not items:
        return "You have no open reminders."
    lines = [f"- {i['text']} ({i['due_text']})" for i in items[:limit]]
    more = len(items) - limit
    head = f"You have {len(items)} open reminder{'s' if len(items) != 1 else ''}:"
    return head + "\n" + "\n".join(lines) + (f"\n…and {more} more." if more > 0 else "")
