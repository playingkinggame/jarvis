"""Durable links between local project folders and GitHub repositories.

The link is written after every successful publish or push, so a folder is still
recognised when ``.git`` has been removed or the repository was published in an
earlier session.  Nothing here stores a remote URL or a token.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from backend.db import SessionLocal, session_scope
from backend.models import LinkedProject, utcnow

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


class LinkError(ValueError):
    """A link cannot be created or was not found."""


def normalize_local_path(path: str | Path) -> str:
    """Return the canonical absolute path used as the registry key."""
    resolved = Path(str(path)).expanduser().resolve()
    return str(resolved)


def _validate_repo(owner: str, repo: str) -> tuple[str, str]:
    clean_owner = (owner or "").strip()
    clean_repo = (repo or "").strip()
    if not _NAME_RE.match(clean_owner) or not _NAME_RE.match(clean_repo):
        raise LinkError("A valid GitHub owner and repository name are required")
    return clean_owner, clean_repo


def _path_filter(target: str):
    """Build a case-insensitive path filter on Windows, exact elsewhere."""
    column = LinkedProject.local_path
    if os.name == "nt":
        return func.lower(column) == target.casefold()
    return column == target


def as_dict(link: LinkedProject) -> dict[str, Any]:
    """Serialize a link without exposing anything remote/credential-like."""
    full_name = f"{link.owner}/{link.repo}"
    return {
        "id": link.id,
        "local_path": link.local_path,
        "path": link.local_path,
        "name": link.name or link.repo,
        "owner": link.owner,
        "repo": link.repo,
        "full_name": full_name,
        "branch": link.branch or "main",
        "html_url": f"https://github.com/{full_name}",
        "last_commit_sha": link.last_commit_sha,
        "created_at": link.created_at.isoformat() if link.created_at else None,
        "last_push_at": link.last_push_at.isoformat() if link.last_push_at else None,
        "last_checked_at": link.last_checked_at.isoformat() if link.last_checked_at else None,
    }


def get_link(path: str | Path) -> dict[str, Any] | None:
    """Return the link registered for a folder, if any."""
    try:
        target = normalize_local_path(path)
    except (OSError, RuntimeError):
        return None
    with SessionLocal() as session:
        row = session.execute(select(LinkedProject).where(_path_filter(target))).scalar_one_or_none()
        return as_dict(row) if row else None


def get_link_by_id(link_id: int) -> dict[str, Any] | None:
    """Return one link by its database id."""
    with SessionLocal() as session:
        row = session.get(LinkedProject, int(link_id))
        return as_dict(row) if row else None


def list_links(*, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent links, newest push first."""
    limit = max(1, min(200, int(limit)))
    with SessionLocal() as session:
        rows = (
            session.execute(
                select(LinkedProject)
                .order_by(
                    func.coalesce(LinkedProject.last_push_at, LinkedProject.created_at).desc(),
                    LinkedProject.id.desc(),
                )
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return [as_dict(row) for row in rows]


def upsert_link(
    local_path: str | Path,
    *,
    owner: str,
    repo: str,
    branch: str = "main",
    commit_sha: str | None = None,
    pushed: bool = False,
) -> dict[str, Any]:
    """Create or update the link for a folder and return it."""
    target = normalize_local_path(local_path)
    clean_owner, clean_repo = _validate_repo(owner, repo)
    clean_branch = (branch or "main").strip() or "main"
    display_name = Path(target).name or clean_repo
    now = utcnow()

    with session_scope() as session:
        row = session.execute(select(LinkedProject).where(_path_filter(target))).scalar_one_or_none()
        if row is None:
            row = LinkedProject(
                local_path=target,
                name=display_name,
                owner=clean_owner,
                repo=clean_repo,
                branch=clean_branch,
                created_at=now,
            )
            session.add(row)
        else:
            row.name = display_name
            row.owner = clean_owner
            row.repo = clean_repo
            row.branch = clean_branch
        row.last_checked_at = now
        if commit_sha:
            row.last_commit_sha = commit_sha[:64]
        if pushed:
            row.last_push_at = now
        session.flush()
        return as_dict(row)


def touch_push(
    *,
    path: str | Path | None = None,
    link_id: int | None = None,
    commit_sha: str | None = None,
) -> dict[str, Any] | None:
    """Record a successful push without changing the repository identity."""
    now = utcnow()
    with session_scope() as session:
        row: LinkedProject | None = None
        if link_id is not None:
            row = session.get(LinkedProject, int(link_id))
        elif path is not None:
            target = normalize_local_path(path)
            row = session.execute(
                select(LinkedProject).where(_path_filter(target))
            ).scalar_one_or_none()
        if row is None:
            return None
        row.last_push_at = now
        row.last_checked_at = now
        if commit_sha:
            row.last_commit_sha = commit_sha[:64]
        session.flush()
        return as_dict(row)


def delete_link(*, path: str | Path | None = None, link_id: int | None = None) -> bool:
    """Remove a link. Returns False when nothing matched."""
    with session_scope() as session:
        row: LinkedProject | None = None
        if link_id is not None:
            row = session.get(LinkedProject, int(link_id))
        elif path is not None:
            target = normalize_local_path(path)
            row = session.execute(
                select(LinkedProject).where(_path_filter(target))
            ).scalar_one_or_none()
        if row is None:
            return False
        session.delete(row)
        return True


def recent_paths(limit: int = 8) -> list[dict[str, Any]]:
    """Return recent links that still exist on disk."""
    items: list[dict[str, Any]] = []
    for link in list_links(limit=max(limit * 2, limit)):
        if Path(link["local_path"]).is_dir():
            items.append(link)
        if len(items) >= limit:
            break
    return items


def linked_repo_names() -> list[str]:
    """Return distinct ``owner/repo`` names for recall summaries."""
    with SessionLocal() as session:
        rows = session.execute(select(LinkedProject.owner, LinkedProject.repo)).all()
    names: list[str] = []
    for owner, repo in rows:
        value = f"{owner}/{repo}"
        if value not in names:
            names.append(value)
    return names


def latest_push(path: str | Path) -> dict[str, Any] | None:
    """Return the link plus its last push time for 'what did I push' answers."""
    link = get_link(path)
    if not link:
        return None
    return {
        "full_name": link["full_name"],
        "branch": link["branch"],
        "last_push_at": link["last_push_at"],
        "last_commit_sha": link["last_commit_sha"],
    }


def format_push_summary(link: dict[str, Any]) -> str:
    """Human-readable one-liner used by memory and tool summaries."""
    when = link.get("last_push_at") or "never"
    sha = (link.get("last_commit_sha") or "")[:8] or "unknown"
    return f"{link.get('full_name')} on {link.get('branch')} · last push {when} · {sha}"


def _parse_iso(value: str | None) -> datetime | None:
    """Best-effort ISO timestamp parsing (used by callers formatting dates)."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None
