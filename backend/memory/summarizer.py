"""Rolling daily/weekly summaries of the owner's action history."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from backend.config import get_settings
from backend.db import SessionLocal, session_scope
from backend.llm import LLMError
from backend.llm.router import complete
from backend.memory import action_log
from backend.models import DailySummary
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

_ALLOWED_PERIODS = {"daily", "weekly"}


def _period_key(period: str, value: str | None = None) -> str:
    if period not in _ALLOWED_PERIODS:
        raise ValueError("period must be 'daily' or 'weekly'")
    if value:
        cleaned = value.strip()
        if period == "daily":
            datetime.strptime(cleaned, "%Y-%m-%d")
        else:
            datetime.strptime(cleaned + "-1", "%G-W%V-%u")
        return cleaned
    today = date.today()
    if period == "daily":
        return today.isoformat()
    iso = today.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _window(period: str, key: str) -> tuple[datetime, datetime]:
    if period == "daily":
        start_day = datetime.strptime(key, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return start_day, start_day + timedelta(days=1)
    start_day = datetime.strptime(key + "-1", "%G-W%V-%u").replace(tzinfo=timezone.utc)
    return start_day, start_day + timedelta(days=7)


def _fallback_summary(period: str, key: str, actions: list[dict[str, Any]]) -> str:
    if not actions:
        return f"{period.title()} {key}: no actions were recorded."
    tools: dict[str, int] = {}
    repos: set[str] = set()
    failures = 0
    for item in actions:
        tools[item["tool_name"]] = tools.get(item["tool_name"], 0) + 1
        if item.get("repo"):
            repos.add(str(item["repo"]))
        if not item.get("success"):
            failures += 1
    top = ", ".join(f"{name} ({count})" for name, count in sorted(tools.items(), key=lambda pair: pair[1], reverse=True)[:6])
    repo_text = ", ".join(sorted(repos)[:8]) or "no repositories"
    return (
        f"{period.title()} {key}: {len(actions)} action(s) across {repo_text}. "
        f"Most used tools: {top}. Failures: {failures}."
    )


async def _llm_summary(period: str, key: str, actions: list[dict[str, Any]], fallback: str) -> str:
    settings = get_settings()
    if not settings.groq_api_key and not settings.gemini_api_key:
        return fallback
    lines = [
        f"- {item['created_at']}: {item['tool_name']} on {item.get('repo') or 'no repo'}; "
        f"{'ok' if item.get('success') else 'failed'}; {item.get('result_summary', '')[:240]}"
        for item in actions[:150]
    ]
    prompt = (
        f"Write a concise {period} operations summary for a GitHub account owner. "
        "Use only the action records below. Mention outcomes, repositories and anything "
        "that needs attention. Do not invent work. Keep it under 160 words and use plain text.\n\n"
        f"Period: {key}\nActions:\n" + "\n".join(lines)
    )
    try:
        result = await complete(
            [
                {"role": "system", "content": "You summarize a local GitHub operations log. Be factual and concise."},
                {"role": "user", "content": prompt},
            ]
        )
        content = redact_secrets((result.content or "").strip())
        return content[:6000] or fallback
    except LLMError as exc:
        logger.warning("Summary generation fell back to deterministic text: %s", exc)
        return fallback


def list_summaries(limit: int = 30) -> list[dict[str, Any]]:
    """Return stored summaries, newest first."""
    with SessionLocal() as session:
        rows = (
            session.execute(
                select(DailySummary).order_by(DailySummary.created_at.desc()).limit(max(1, min(100, limit)))
            )
            .scalars()
            .all()
        )
        return [
            {
                "id": row.id,
                "period": row.period,
                "period_key": row.period_key,
                "summary": row.summary,
                "created_at": row.created_at,
            }
            for row in rows
        ]


def get_summary(period: str, period_key: str) -> dict[str, Any] | None:
    """Return one stored summary."""
    with SessionLocal() as session:
        row = session.execute(
            select(DailySummary).where(
                DailySummary.period == period, DailySummary.period_key == period_key
            )
        ).scalar_one_or_none()
        if row is None:
            return None
        return {
            "id": row.id,
            "period": row.period,
            "period_key": row.period_key,
            "summary": row.summary,
            "created_at": row.created_at,
        }


async def generate_summary(
    period: str = "daily",
    period_key: str | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Generate and upsert a summary for a day or ISO week."""
    period = (period or "daily").lower()
    key = _period_key(period, period_key)
    existing = get_summary(period, key)
    if existing and not force and existing["summary"]:
        return existing
    start, end = _window(period, key)
    actions = action_log.actions_between(start, end)
    fallback = _fallback_summary(period, key, actions)
    summary = await _llm_summary(period, key, actions, fallback) if actions else fallback
    with session_scope() as session:
        row = session.execute(
            select(DailySummary).where(
                DailySummary.period == period, DailySummary.period_key == key
            )
        ).scalar_one_or_none()
        if row is None:
            row = DailySummary(period=period, period_key=key, summary=summary)
            session.add(row)
            session.flush()
        else:
            row.summary = summary
            row.created_at = datetime.now(timezone.utc)
        result = {
            "id": row.id,
            "period": row.period,
            "period_key": row.period_key,
            "summary": row.summary,
            "created_at": row.created_at,
        }
    return result


def summary_context(limit: int = 3) -> str:
    """Return the most recent summaries for the assistant prompt."""
    summaries = list_summaries(limit=limit)
    return "\n".join(f"- {item['period']} {item['period_key']}: {item['summary']}" for item in summaries)
