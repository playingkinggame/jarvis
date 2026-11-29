"""Durable action log used by the Memory and Activity pages."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, or_, select

from backend.db import SessionLocal, session_scope
from backend.models import ActionLog, from_json, to_json
from backend.security import redact_secrets, redact_value

logger = logging.getLogger(__name__)


def log_action(
    tool_name: str,
    risk: str = "read",
    *,
    inputs: dict[str, Any] | None = None,
    result_summary: str = "",
    repo: str | None = None,
    provider: str | None = None,
    success: bool = True,
    error: str | None = None,
    duration_ms: int | None = None,
    job_id: str | None = None,
) -> int | None:
    """Persist one action, never letting logging break the caller."""
    try:
        safe_inputs = redact_value(inputs or {})
        with session_scope() as session:
            row = ActionLog(
                tool_name=(tool_name or "unknown")[:120],
                risk=risk if risk in {"read", "write", "destructive"} else "read",
                inputs_json=to_json(safe_inputs),
                result_summary=redact_secrets(str(result_summary or ""))[:8000],
                repo=(repo or None),
                provider=(provider or None),
                success=bool(success),
                error=redact_secrets(str(error or ""))[:4000] or None,
                duration_ms=duration_ms,
                job_id=job_id,
            )
            session.add(row)
            session.flush()
            return int(row.id)
    except Exception:  # pragma: no cover - logging is best effort
        logger.debug("Could not write action log", exc_info=True)
        return None


def _serialize(row: ActionLog) -> dict[str, Any]:
    return {
        "id": row.id,
        "created_at": row.created_at,
        "tool_name": row.tool_name,
        "risk": row.risk,
        "inputs": from_json(row.inputs_json, {}),
        "result_summary": row.result_summary,
        "repo": row.repo,
        "provider": row.provider,
        "success": row.success,
        "error": row.error,
        "duration_ms": row.duration_ms,
        "job_id": row.job_id,
    }


def list_actions(
    *,
    limit: int = 50,
    offset: int = 0,
    tool_name: str | None = None,
    repo: str | None = None,
    success: bool | None = None,
    risk: str | None = None,
    query: str | None = None,
    since: datetime | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Return a filtered action page and total count."""
    limit = max(1, min(200, int(limit)))
    offset = max(0, int(offset))
    filters = []
    if tool_name:
        filters.append(ActionLog.tool_name == tool_name)
    if repo:
        filters.append(ActionLog.repo == repo)
    if success is not None:
        filters.append(ActionLog.success.is_(bool(success)))
    if risk:
        filters.append(ActionLog.risk == risk)
    if since:
        filters.append(ActionLog.created_at >= since)
    if query:
        pattern = f"%{query.strip()}%"
        filters.append(
            or_(
                ActionLog.tool_name.ilike(pattern),
                ActionLog.result_summary.ilike(pattern),
                ActionLog.repo.ilike(pattern),
                ActionLog.error.ilike(pattern),
            )
        )
    with SessionLocal() as session:
        statement = select(ActionLog)
        count_statement = select(func.count(ActionLog.id))
        if filters:
            statement = statement.where(*filters)
            count_statement = count_statement.where(*filters)
        total = int(session.execute(count_statement).scalar_one())
        rows = (
            session.execute(
                statement.order_by(ActionLog.created_at.desc(), ActionLog.id.desc())
                .offset(offset)
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return [_serialize(row) for row in rows], total


def get_action(action_id: int) -> dict[str, Any] | None:
    """Return one action by id."""
    with SessionLocal() as session:
        row = session.get(ActionLog, int(action_id))
        return _serialize(row) if row else None


def recent_actions(limit: int = 20) -> list[dict[str, Any]]:
    """Return the newest actions."""
    items, _ = list_actions(limit=limit)
    return items


def action_stats(days: int = 30) -> dict[str, Any]:
    """Return aggregate counts for the Memory/Activity dashboard."""
    since = datetime.now(timezone.utc) - timedelta(days=max(1, min(365, days)))
    with SessionLocal() as session:
        rows = session.execute(
            select(ActionLog.tool_name, ActionLog.risk, ActionLog.success, ActionLog.repo)
            .where(ActionLog.created_at >= since)
        ).all()
    by_tool: dict[str, int] = {}
    by_risk = {"read": 0, "write": 0, "destructive": 0}
    by_success = {"success": 0, "failure": 0}
    repos: set[str] = set()
    for tool, risk, success, repo in rows:
        by_tool[tool] = by_tool.get(tool, 0) + 1
        by_risk[risk] = by_risk.get(risk, 0) + 1
        by_success["success" if success else "failure"] += 1
        if repo:
            repos.add(repo)
    return {
        "days": days,
        "total": len(rows),
        "by_tool": dict(sorted(by_tool.items(), key=lambda item: item[1], reverse=True)[:20]),
        "by_risk": by_risk,
        "by_success": by_success,
        "active_repos": sorted(repos)[:50],
    }


def actions_between(start: datetime, end: datetime) -> list[dict[str, Any]]:
    """Return actions in a time window for summary generation."""
    with SessionLocal() as session:
        rows = (
            session.execute(
                select(ActionLog)
                .where(ActionLog.created_at >= start, ActionLog.created_at < end)
                .order_by(ActionLog.created_at.asc())
            )
            .scalars()
            .all()
        )
        return [_serialize(row) for row in rows]


def purge_old_actions(days: int = 180) -> int:
    """Delete action rows older than the retention window."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(7, days))
    with session_scope() as session:
        rows = session.execute(select(ActionLog).where(ActionLog.created_at < cutoff)).scalars().all()
        for row in rows:
            session.delete(row)
        return len(rows)
