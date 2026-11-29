"""Profile snapshot cache backed by the local database."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from backend.db import SessionLocal, session_scope
from backend.github_api.profile import fetch_profile
from backend.models import ProfileSnapshot, from_json, to_json


def get_cached_profile(username: str | None = None) -> dict[str, Any] | None:
    """Return the cached profile when it matches the requested login."""
    with SessionLocal() as session:
        row = session.get(ProfileSnapshot, 1)
        if row is None or not row.payload_json:
            return None
        if username and row.username and row.username.lower() != username.strip().lower():
            return None
        data = from_json(row.payload_json, {})
        if not isinstance(data, dict) or not data:
            return None
        return {
            "username": row.username,
            "fetched_at": row.fetched_at,
            "data": data,
        }


def store_profile(username: str, data: dict[str, Any]) -> dict[str, Any]:
    """Persist a complete (already sanitized) profile payload."""
    fetched_at = datetime.now(timezone.utc)
    with session_scope() as session:
        row = session.get(ProfileSnapshot, 1)
        if row is None:
            row = ProfileSnapshot(id=1, username=username[:120], payload_json=to_json(data), fetched_at=fetched_at)
            session.add(row)
        else:
            row.username = username[:120]
            row.payload_json = to_json(data)
            row.fetched_at = fetched_at
    return {"username": username, "fetched_at": fetched_at, "data": data}


async def refresh_profile(
    username: str | None = None,
    *,
    include_checks: bool = True,
) -> dict[str, Any]:
    """Fetch a fresh profile from GitHub and cache it."""
    data = await fetch_profile(username=username, include_checks=include_checks)
    return store_profile(str(data.get("username") or username or ""), data)


def invalidate_profile() -> None:
    """Drop the cached snapshot."""
    with session_scope() as session:
        row = session.get(ProfileSnapshot, 1)
        if row is not None:
            session.delete(row)
