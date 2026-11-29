"""Turn ledger: never lose, and never repeat, a completed action.

Every write/destructive tool call is recorded while a turn runs, so a reply can
still be built when the model cannot write the final sentence (providers down,
rate limited, a broken tool signature).  A content hash of the last successful
calls makes a repeated request a no-op instead of a duplicate DM or post.

The ledger is deliberately provider-agnostic: the Instagram agent, the hub
supervisor and the GitHub agent all record into the same shape.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend import observability

#: Tools that change the outside world.  Read tools are never deduplicated.
WRITE_TOOLS = frozenset(
    {
        # Instagram
        "send_instagram_dm",
        "send_dm_media",
        "schedule_dm",
        "publish_instagram",
        "publish_poster",
        "queue_dm",
        "cancel_pending_dm",
        "cancel_scheduled_post",
        "reply_to_comment",
        "moderate_comment",
        "set_comments_enabled",
        # Hub
        "ask_instagram",
        "ask_github",
        # GitHub
        "publish_job",
        "publish_project",
        "push_changes",
        "delete_repo",
        "delete_branch",
        "delete_file",
        "merge_branch",
        "merge_pull",
        "create_or_update_file",
        "create_branch",
        "change_repo_visibility",
        "create_release",
        "create_issue",
        "comment_issue",
        "close_issue",
        "create_pull",
    }
)

#: How long a successful action blocks an identical repeat.
DUPLICATE_WINDOW_SECONDS = 10 * 60

#: A request that says this overrides the duplicate guard on purpose.
_FORCE_RE = re.compile(r"\b(again|resend|re-?send|repeat|anyway|force)\b", re.I)


def is_write_tool(name: str) -> bool:
    """True when repeating this tool would duplicate a real side effect."""
    return str(name or "") in WRITE_TOOLS


def force_requested(text: str) -> bool:
    """True when the owner explicitly asked to send it again."""
    return bool(_FORCE_RE.search(text or ""))


def _clean_value(value: Any) -> Any:
    if isinstance(value, str):
        text = " ".join(value.split())
        return text.lower() if len(text) > 0 and "@" not in text[:1] else text
    if isinstance(value, list):
        return [_clean_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _clean_value(item) for key, item in sorted(value.items())}
    return value


def normalize_args(arguments: dict[str, Any]) -> dict[str, Any]:
    """Canonical, whitespace-insensitive view of tool arguments for hashing."""
    cleaned: dict[str, Any] = {}
    for key, value in (arguments or {}).items():
        if key in {"file", "files", "media"}:
            if isinstance(value, str):
                cleaned[key] = Path(value).name.lower()
            elif isinstance(value, list):
                cleaned[key] = [Path(str(item)).name.lower() for item in value]
            else:
                cleaned[key] = value
            continue
        if key in {"username", "to", "recipient", "name"} and isinstance(value, str):
            cleaned[key] = value.lstrip("@").strip().lower()
            continue
        cleaned[str(key)] = _clean_value(value)
    return cleaned


def action_key(session_id: str, tool: str, arguments: dict[str, Any]) -> str:
    """Stable key for ``hash(session, tool, normalized args)``."""
    payload = json.dumps(
        {"session": str(session_id or ""), "tool": str(tool or ""), "args": normalize_args(arguments)},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def clock(stamp: float | None = None) -> str:
    """``HH:MM`` in local time for a timestamp (default: now)."""
    return time.strftime("%H:%M", time.localtime(stamp if stamp is not None else time.time()))


def _day_word(when: str) -> str:
    """``today``/``tomorrow``/``on <date>`` for a ``YYYY-MM-DD HH:MM`` value."""
    text = str(when or "").strip()
    match = re.match(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})", text)
    if not match:
        return text
    today = time.strftime("%Y-%m-%d")
    tomorrow = time.strftime("%Y-%m-%d", time.localtime(time.time() + 86400))
    if match.group(1) == today:
        return f"{match.group(2)} today"
    if match.group(1) == tomorrow:
        return f"{match.group(2)} tomorrow"
    return f"{match.group(2)} on {match.group(1)}"


def _quote(text: str, limit: int = 90) -> str:
    value = " ".join(str(text or "").split())
    if not value:
        return ""
    if len(value) > limit:
        value = value[: limit - 3].rstrip() + "..."
    return f' (message: "{value}")'


@dataclass
class Entry:
    """One executed tool call in this turn."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    dry_run: bool = False
    ts: float = field(default_factory=time.time)
    step: dict[str, Any] | None = None

    def sentence(self) -> str:
        """A short, truthful line about what happened."""
        return _sentence(self.tool, self.args, self.result, self.ok, self.dry_run, self.step)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly ledger row (also returned to the UI as ``steps``)."""
        return {
            "tool": self.tool,
            "args": normalize_args(self.args),
            "ok": self.ok,
            "dry_run": self.dry_run,
            "result": self.result,
            "ts": self.ts,
        }


def _sentence(
    tool: str,
    args: dict[str, Any],
    result: dict[str, Any],
    ok: bool,
    dry_run: bool,
    step: dict[str, Any] | None = None,
) -> str:
    """Build one deterministic sentence per tool, never claiming more than the result."""
    if not ok or result.get("ok") is False:
        reason = str(result.get("error") or "").strip() or "unknown error"
        return f"{tool.replace('_', ' ')} failed: {reason}"
    when = str(result.get("when") or args.get("when") or "").strip()
    to = str(result.get("to") or args.get("username") or "").lstrip("@")
    if tool == "schedule_dm":
        return f"scheduled a DM to @{to} for {_day_word(when)} (not sent yet)" + _quote(
            str(args.get("text") or result.get("text") or "")
        )
    if tool in {"send_instagram_dm", "send_dm_media"}:
        if dry_run or result.get("dry_run"):
            return f"the DM to @{to} would have been sent (DRY_RUN is on)"
        if result.get("duplicate"):
            return f"the DM to @{to} was already sent at {result.get('already_done_at')}"
        return f"sent the DM to @{to}"
    if tool in {"queue_dm", "queue_dm_media"}:
        return f"queued a DM to @{to} for their next message"
    if tool == "reply_to_comment":
        return "replied to the comment"
    if tool == "moderate_comment":
        return f"{str(args.get('action') or 'moderated')}d a comment"
    if tool == "publish_instagram":
        kind = str(result.get("kind") or args.get("kind") or "post").lower()
        if result.get("scheduled"):
            return f"scheduled the {kind} for {_day_word(when)} (not published yet)"
        if dry_run or result.get("dry_run"):
            return f"the {kind} would have been published (DRY_RUN is on)"
        url = result.get("url")
        return f"published the {kind}" + (f" at {url}" if url else "")
    if tool == "publish_poster":
        return "queued the poster for approval" if not result.get("ok") is False else "could not publish the poster"
    if tool in {"cancel_scheduled_post", "cancel_pending_dm"}:
        return "cancelled the scheduled item"
    if step is not None:
        title = str(step.get("title") or tool.replace("_", " ").capitalize()).strip()
        lines = [str(line).strip() for line in (step.get("lines") or []) if str(line).strip()]
        body = f": {lines[0]}" if lines else ""
        text = f"{title[:1].lower() + title[1:]}{body}"
        if dry_run or step.get("note") and "Test run" in str(step.get("note")):
            return text + " (test run, nothing was changed)"
        return text
    title = tool.replace("_", " ").capitalize()
    if dry_run or result.get("dry_run"):
        return f"{title} (test run, nothing was changed)"
    return f"{title} finished"


class Ledger:
    """Per-turn record of executed tools, plus the reply built from it."""

    def __init__(self, session_id: str = "") -> None:
        self.session_id = session_id
        self.entries: list[Entry] = []

    def __bool__(self) -> bool:
        return bool(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def record(
        self,
        tool: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        *,
        step: dict[str, Any] | None = None,
    ) -> Entry:
        """Record one executed tool and log it for the terminal / web log panel."""
        ok = isinstance(result, dict) and result.get("ok") is not False
        entry = Entry(
            tool=str(tool or ""),
            args=dict(arguments or {}),
            result=result if isinstance(result, dict) else {"ok": ok},
            ok=ok,
            dry_run=bool(isinstance(result, dict) and result.get("dry_run")),
            step=step,
        )
        self.entries.append(entry)
        target = str(entry.args.get("username") or entry.result.get("to") or "").lstrip("@")
        detail = f"{entry.tool}" + (f" @{target}" if target else "")
        if entry.result.get("duplicate"):
            observability.log_api(
                "TOOL",
                detail,
                status="DUPLICATE",
                code=f"already done {entry.result.get('already_done_at')}",
            )
        else:
            note = ""
            if entry.tool == "schedule_dm":
                note = "scheduled " + _day_word(str(entry.result.get("when") or ""))
            elif entry.result.get("scheduled"):
                note = "scheduled " + _day_word(str(entry.result.get("when") or ""))
            observability.log_api(
                "TOOL",
                detail,
                status="OK" if ok else "FAILED",
                code=str(entry.result.get("code") or ""),
                note=note,
                dry_run="yes" if entry.dry_run else "",
            )
        self._publish(entry)
        return entry

    def record_step(self, step: dict[str, Any], *, tool: str = "", arguments: dict[str, Any] | None = None) -> Entry:
        """Record a hub step produced by a delegated app.

        Step cards keep the target/time in their title and lines, so copy them
        into the ledger result: a provider outage must still produce a truthful
        "sent to @name" or "scheduled for ..." confirmation.
        """
        title = str(step.get("title") or "")
        lines = " ".join(str(line) for line in (step.get("lines") or []))
        note = str(step.get("note") or "")
        result: dict[str, Any] = {
            "ok": bool(step.get("ok", True)),
            "error": step.get("error"),
            "note": note,
            "dry_run": bool(step.get("dry_run")) or "test run" in note.lower() or "dry_run" in note.lower(),
            "scheduled": bool(step.get("scheduled"))
            or "not sent yet" in lines.lower()
            or "not published yet" in lines.lower(),
        }
        when = re.search(r"\b(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2})\b", f"{title} {lines}")
        if when:
            result["when"] = when.group(1)
        target = re.search(r"@([\w.]+)", title)
        if target:
            result["to"] = target.group(1)
        return self.record(tool or str(step.get("tool") or "step"), arguments or {}, result, step=step)

    def _publish(self, entry: Entry) -> None:
        try:
            from backend.events import publish_event

            publish_event(
                f"{entry.tool}: {entry.sentence()}",
                type="tool",
                level="success" if entry.ok else "error",
            )
        except Exception:  # pragma: no cover - visibility must never break a turn
            pass

    def steps(self) -> list[dict[str, Any]]:
        """Hub-style step cards for everything that ran."""
        return [entry.step for entry in self.entries if entry.step]

    def summary(self) -> list[dict[str, Any]]:
        """Structured ``steps`` returned to the UI when the model cannot answer."""
        return [entry.as_dict() for entry in self.entries]

    def reply(self, *, retry_in: int | None = None) -> str:
        """Deterministic confirmation built without any LLM."""
        sentences = [entry.sentence() for entry in self.entries]
        if not sentences:
            return "Nothing ran, so there is nothing to confirm."
        head = "Done: " + "; ".join(sentences) + "."
        note = ""
        if self.entries and all(entry.dry_run for entry in self.entries):
            note = " This was a test run because DRY_RUN is on."
        wait = f" Try again in about {retry_in}s." if retry_in else " Try again in a moment."
        return (
            head
            + note
            + " I couldn't write a longer reply because the AI providers were busy."
            + wait
        )


_EXECUTED: dict[str, dict[str, Any]] = {}


def prior_result(key: str, *, window: int = DUPLICATE_WINDOW_SECONDS) -> dict[str, Any] | None:
    """Return the remembered successful result for this key, if still fresh."""
    item = _EXECUTED.get(key)
    if not item:
        return None
    if time.time() - float(item.get("ts") or 0) > window:
        _EXECUTED.pop(key, None)
        return None
    return item


def remember_result(key: str, result: dict[str, Any]) -> None:
    """Remember one successful write so an identical repeat is a no-op."""
    _EXECUTED[key] = {"ts": time.time(), "result": dict(result or {})}
    # Bounded: the window is short and the map must not grow forever.
    if len(_EXECUTED) > 500:
        oldest = sorted(_EXECUTED.items(), key=lambda item: item[1].get("ts") or 0)
        for stale, _ in oldest[: len(_EXECUTED) - 500]:
            _EXECUTED.pop(stale, None)


def duplicate_result(previous: dict[str, Any]) -> dict[str, Any]:
    """Return the earlier result, marked as already done at its own time."""
    result = dict(previous.get("result") or {})
    at = clock(float(previous.get("ts") or time.time()))
    result.update(
        {
            "ok": True,
            "duplicate": True,
            "already_done_at": at,
            "note": f"Already done at {at}; I did not repeat it. Say 'send again' to force it.",
        }
    )
    return result


def clear() -> None:
    """Forget remembered actions (tests and a fresh chat)."""
    _EXECUTED.clear()
