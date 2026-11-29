"""SQLAlchemy ORM models used by GitPilot-AI.

SQLite stores JSON payloads as text for portability; helpers convert to and
from Python values.  Timestamps are UTC and timezone-aware at creation time.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def to_json(value: Any) -> str:
    """Serialize ``value`` to compact JSON, falling back to ``str``."""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return json.dumps(str(value))


def from_json(raw: str | None, default: Any) -> Any:
    """Parse a JSON text column, returning ``default`` on malformed data."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


class Base(DeclarativeBase):
    """Declarative base for all GitPilot-AI tables."""


class ActionLog(Base):
    """One executed tool/action, with secrets already redacted."""

    __tablename__ = "action_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    tool_name: Mapped[str] = mapped_column(String(120), index=True)
    risk: Mapped[str] = mapped_column(String(16), default="read")
    inputs_json: Mapped[str] = mapped_column(Text, default="{}")
    result_summary: Mapped[str] = mapped_column(Text, default="")
    repo: Mapped[str | None] = mapped_column(String(200), index=True, nullable=True)
    provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation for APIs and logs."""
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "tool_name": self.tool_name,
            "risk": self.risk,
            "inputs": from_json(self.inputs_json, {}),
            "result_summary": self.result_summary,
            "repo": self.repo,
            "provider": self.provider,
            "success": self.success,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "job_id": self.job_id,
        }


class Job(Base):
    """A publishing job (auto or manual mode) tracked from preview to push."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    kind: Mapped[str] = mapped_column(String(32), default="publish")
    mode: Mapped[str] = mapped_column(String(16), default="auto")
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    source: Mapped[str | None] = mapped_column(Text, nullable=True)
    repo_full_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation for APIs and SSE."""
        return {
            "id": self.id,
            "kind": self.kind,
            "mode": self.mode,
            "status": self.status,
            "source": self.source,
            "repo_full_name": self.repo_full_name,
            "summary": self.summary,
            "error": self.error,
            "payload": from_json(self.payload_json, {}),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class UserMemory(Base):
    """Small key/value store for owner preferences and assistant memory."""

    __tablename__ = "user_memory"

    key: Mapped[str] = mapped_column(String(120), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class DailySummary(Base):
    """LLM-written rolling summary for a day or ISO week."""

    __tablename__ = "daily_summaries"
    __table_args__ = (UniqueConstraint("period", "period_key", name="uq_summary_period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    period: Mapped[str] = mapped_column(String(16), default="daily")
    period_key: Mapped[str] = mapped_column(String(32), index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )


class RepoIndexEntry(Base):
    """Local index of every repository on the owner's account."""

    __tablename__ = "repo_index"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    repo_full_name: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str | None] = mapped_column(String(64), nullable=True)
    languages_json: Mapped[str] = mapped_column(Text, default="{}")
    topics_json: Mapped[str] = mapped_column(Text, default="[]")
    readme_digest: Mapped[str] = mapped_column(Text, default="")
    stars: Mapped[int] = mapped_column(Integer, default=0)
    forks: Mapped[int] = mapped_column(Integer, default=0)
    open_issues: Mapped[int] = mapped_column(Integer, default=0)
    private: Mapped[bool] = mapped_column(Boolean, default=False)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    size_kb: Mapped[int] = mapped_column(Integer, default=0)
    default_branch: Mapped[str] = mapped_column(String(120), default="main")
    html_url: Mapped[str] = mapped_column(Text, default="")
    pushed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class LinkedProject(Base):
    """A local folder linked to a GitHub repository.

    The link survives ``.git`` being removed, so the same folder is recognised
    as already published next time it is attached.  Only the public web URL is
    derived from ``owner``/``repo``; remote URLs (which may embed credentials)
    are never stored.
    """

    __tablename__ = "linked_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    local_path: Mapped[str] = mapped_column(String(1024), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    owner: Mapped[str] = mapped_column(String(120))
    repo: Mapped[str] = mapped_column(String(120))
    branch: Mapped[str] = mapped_column(String(120), default="main")
    last_commit_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    last_push_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_checked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class ProfileSnapshot(Base):
    """Cached GitHub profile payload; only one row is used (id=1)."""

    __tablename__ = "profile_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    username: Mapped[str] = mapped_column(String(120), default="")
    payload_json: Mapped[str] = mapped_column(Text, default="{}")
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class ChatTurn(Base):
    """Persisted assistant conversation turn (survives page reloads)."""

    __tablename__ = "chat_turns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text, default="")
    provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    tool_calls_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
