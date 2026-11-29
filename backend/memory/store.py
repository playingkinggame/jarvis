"""Small, safe key/value memory for the owner and assistant.

Memory is local-only.  Values are redacted before storage and credentials are
rejected instead of being silently persisted.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from backend.db import SessionLocal, session_scope
from backend.models import ChatTurn, UserMemory
from backend.pipeline.sensitive import find_secret_in_text
from backend.security import redact_secrets

_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,119}$")
_MAX_VALUE = 8000


class MemoryError(ValueError):
    """An invalid memory key or value."""


def _check_key(key: str) -> str:
    cleaned = (key or "").strip()
    if not _KEY_RE.match(cleaned):
        raise MemoryError(
            "Memory keys must start with a letter or number and contain only letters, "
            "numbers, spaces, dots, underscores or hyphens."
        )
    return cleaned


def _check_value(value: str) -> str:
    text = str(value or "").strip()
    if len(text) > _MAX_VALUE:
        raise MemoryError(f"Memory values are limited to {_MAX_VALUE} characters.")
    reason = find_secret_in_text(text)
    if reason:
        raise MemoryError(f"Refusing to store a value that looks like a {reason}.")
    return redact_secrets(text)


def list_memories(limit: int = 100) -> list[dict[str, Any]]:
    """Return stored memory entries, newest first."""
    with SessionLocal() as session:
        rows = (
            session.execute(
                select(UserMemory).order_by(UserMemory.updated_at.desc()).limit(max(1, min(500, limit)))
            )
            .scalars()
            .all()
        )
        return [
            {
                "key": row.key,
                "value": redact_secrets(row.value or ""),
                "updated_at": row.updated_at,
            }
            for row in rows
        ]


def get_memory(key: str) -> dict[str, Any] | None:
    """Return one memory entry or None."""
    with SessionLocal() as session:
        row = session.get(UserMemory, _check_key(key))
        if row is None:
            return None
        return {"key": row.key, "value": redact_secrets(row.value or ""), "updated_at": row.updated_at}


def upsert_memory(key: str, value: str) -> dict[str, Any]:
    """Create or update a memory entry."""
    cleaned_key = _check_key(key)
    cleaned_value = _check_value(value)
    with session_scope() as session:
        row = session.get(UserMemory, cleaned_key)
        if row is None:
            row = UserMemory(key=cleaned_key, value=cleaned_value)
            session.add(row)
        else:
            row.value = cleaned_value
            row.updated_at = datetime.now(timezone.utc)
        result = {"key": row.key, "value": row.value, "updated_at": row.updated_at}
    return result


def delete_memory(key: str) -> bool:
    """Delete one memory entry, returning whether it existed."""
    cleaned = _check_key(key)
    with session_scope() as session:
        row = session.get(UserMemory, cleaned)
        if row is None:
            return False
        session.delete(row)
    return True


def memory_context(limit: int = 30) -> list[tuple[str, str]]:
    """Return key/value pairs for the assistant system prompt."""
    return [(item["key"], item["value"]) for item in list_memories(limit=limit)]


def add_chat_turn(
    session_id: str,
    role: str,
    content: str,
    *,
    provider: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> None:
    """Persist one chat message for reloads and history."""
    if role not in {"user", "assistant"}:
        raise MemoryError("Only user and assistant chat turns are persisted.")
    sid = (session_id or "").strip()
    if not sid:
        return
    text = redact_secrets(str(content or "").strip())[:20000]
    if not text:
        return
    with session_scope() as session:
        session.add(
            ChatTurn(
                session_id=sid[:64],
                role=role,
                content=text,
                provider=provider,
                tool_calls_json=json.dumps(tool_calls or [], ensure_ascii=False),
            )
        )


def list_chat_turns(session_id: str, limit: int = 100) -> list[dict[str, Any]]:
    """Return persisted turns for a chat session, oldest first."""
    with SessionLocal() as session:
        rows = (
            session.execute(
                select(ChatTurn)
                .where(ChatTurn.session_id == (session_id or "")[:64])
                .order_by(ChatTurn.id.asc())
                .limit(max(1, min(500, limit)))
            )
            .scalars()
            .all()
        )
        return [
            {
                "id": row.id,
                "role": row.role,
                "content": row.content,
                "provider": row.provider,
                "tool_calls": json.loads(row.tool_calls_json or "[]"),
                "created_at": row.created_at,
            }
            for row in rows
        ]


def clear_chat(session_id: str) -> int:
    """Delete persisted turns for a session and return the number removed."""
    with session_scope() as session:
        rows = session.execute(select(ChatTurn).where(ChatTurn.session_id == (session_id or "")[:64])).scalars().all()
        for row in rows:
            session.delete(row)
        return len(rows)
