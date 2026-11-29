"""Confirmation tokens for destructive actions.

A pending action is single-use, bound to one chat session, and expires after a
short window.  Arguments are redacted before they reach the UI or logs.
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from backend.schemas import PendingConfirmation
from backend.security import redact_secrets, redact_value

DEFAULT_TTL_SECONDS = 600


class ConfirmationError(RuntimeError):
    """Base class for confirmation failures."""


class ConfirmationNotFound(ConfirmationError):
    """The token is unknown or expired."""


class ConfirmationMismatch(ConfirmationError):
    """The token belongs to another session."""


@dataclass
class PendingAction:
    """A destructive call waiting for explicit approval."""

    id: str
    session_id: str
    tool_name: str
    risk: str
    summary: str
    arguments: dict[str, Any]
    remaining_calls: list[dict[str, Any]]
    created_at: float
    expires_at: float


_STORE: dict[str, PendingAction] = {}


def _prune() -> None:
    now = time.time()
    expired = [token for token, pending in _STORE.items() if pending.expires_at <= now]
    for token in expired:
        _STORE.pop(token, None)


def summarize(tool_name: str, arguments: dict[str, Any]) -> str:
    """Build a short, redacted description of the pending call."""
    safe_args = redact_value(arguments or {})
    details = json.dumps(safe_args, ensure_ascii=False, default=str)
    if len(details) > 400:
        details = details[:397] + "..."
    return redact_secrets(f"{tool_name} {details}")


def create_pending(
    *,
    session_id: str,
    tool_name: str,
    risk: str,
    arguments: dict[str, Any],
    remaining_calls: list[dict[str, Any]],
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
) -> PendingAction:
    """Register a one-time pending action."""
    _prune()
    now = time.time()
    pending = PendingAction(
        id=secrets.token_urlsafe(18),
        session_id=session_id,
        tool_name=tool_name,
        risk=risk,
        summary=summarize(tool_name, arguments),
        arguments=dict(arguments or {}),
        remaining_calls=list(remaining_calls),
        created_at=now,
        expires_at=now + max(30, ttl_seconds),
    )
    _STORE[pending.id] = pending
    return pending


def get_pending(token: str) -> PendingAction | None:
    """Look up a pending action without consuming it."""
    _prune()
    return _STORE.get(token)


def pop_pending(token: str) -> PendingAction | None:
    """Consume a pending action (single use)."""
    _prune()
    return _STORE.pop(token, None)


def pending_for_session(session_id: str) -> PendingAction | None:
    """Return the oldest pending action for a session, if any."""
    _prune()
    for pending in _STORE.values():
        if pending.session_id == session_id:
            return pending
    return None


def discard_for_session(session_id: str) -> None:
    """Drop any pending actions for a session that started a new turn."""
    for token, pending in list(_STORE.items()):
        if pending.session_id == session_id:
            _STORE.pop(token, None)


def to_schema(pending: PendingAction) -> PendingConfirmation:
    """Convert a stored pending action to its API representation."""
    return PendingConfirmation(
        id=pending.id,
        tool_name=pending.tool_name,
        risk=pending.risk,  # type: ignore[arg-type]
        summary=pending.summary,
        arguments=redact_value(pending.arguments),
        expires_at=datetime.fromtimestamp(pending.expires_at, tz=timezone.utc),
    )
