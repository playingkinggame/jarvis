"""Repository index: a local, searchable mirror of the owner's repositories."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, or_, select

from backend.db import SessionLocal, session_scope
from backend.github_api import repos as repos_api
from backend.github_api.client import GitHubClient, get_client
from backend.models import RepoIndexEntry, from_json, to_json

logger = logging.getLogger(__name__)


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _index_item(row: RepoIndexEntry) -> dict[str, Any]:
    return {
        "repo_full_name": row.repo_full_name,
        "name": row.name,
        "description": row.description,
        "language": row.language,
        "languages": from_json(row.languages_json, {}),
        "topics": from_json(row.topics_json, []),
        "readme_digest": row.readme_digest,
        "stars": row.stars,
        "forks": row.forks,
        "open_issues": row.open_issues,
        "private": row.private,
        "archived": row.archived,
        "size_kb": row.size_kb,
        "default_branch": row.default_branch,
        "html_url": row.html_url,
        "pushed_at": row.pushed_at,
        "indexed_at": row.indexed_at,
    }


def index_repo(repo: dict[str, Any]) -> None:
    """Upsert one GitHub repository payload into the local index."""
    full_name = str(repo.get("full_name") or "").strip()
    if not full_name:
        return
    owner, _, name = full_name.partition("/")
    if not owner or not name:
        return
    with session_scope() as session:
        row = session.execute(
            select(RepoIndexEntry).where(RepoIndexEntry.repo_full_name == full_name)
        ).scalar_one_or_none()
        if row is None:
            row = RepoIndexEntry(repo_full_name=full_name, name=name)
            session.add(row)
        row.name = name
        row.description = str(repo.get("description") or "")
        row.language = repo.get("language")
        row.topics_json = to_json(list(repo.get("topics") or []))
        row.stars = int(repo.get("stargazers_count") or 0)
        row.forks = int(repo.get("forks_count") or 0)
        row.open_issues = int(repo.get("open_issues_count") or 0)
        row.private = bool(repo.get("private"))
        row.archived = bool(repo.get("archived"))
        row.size_kb = int(repo.get("size") or 0)
        row.default_branch = str(repo.get("default_branch") or "main")
        row.html_url = str(repo.get("html_url") or "")
        row.pushed_at = _parse_iso(repo.get("pushed_at"))
        row.indexed_at = datetime.now(timezone.utc)


async def refresh_repo_index_async(
    *,
    client: GitHubClient | None = None,
    limit: int = 300,
) -> int:
    """Refresh the local repository index from the GitHub API."""
    items = await repos_api.list_repos(
        visibility="all", limit=max(1, min(500, limit)), client=client or get_client()
    )
    for item in items:
        if isinstance(item, dict):
            index_repo(item)
    return len([item for item in items if isinstance(item, dict)])


def search_index(
    query: str = "",
    *,
    language: str | None = None,
    private: bool | None = None,
    archived: bool | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Search the local index by name, description, language or topic."""
    filters = []
    cleaned = (query or "").strip()
    if cleaned:
        pattern = f"%{cleaned}%"
        filters.append(
            or_(
                RepoIndexEntry.repo_full_name.ilike(pattern),
                RepoIndexEntry.description.ilike(pattern),
                RepoIndexEntry.language.ilike(pattern),
                RepoIndexEntry.topics_json.ilike(pattern),
            )
        )
    if language:
        filters.append(RepoIndexEntry.language == language)
    if private is not None:
        filters.append(RepoIndexEntry.private.is_(bool(private)))
    if archived is not None:
        filters.append(RepoIndexEntry.archived.is_(bool(archived)))
    with SessionLocal() as session:
        statement = select(RepoIndexEntry)
        if filters:
            statement = statement.where(*filters)
        rows = (
            session.execute(
                statement.order_by(RepoIndexEntry.pushed_at.desc(), RepoIndexEntry.indexed_at.desc())
                .limit(max(1, min(300, limit)))
            )
            .scalars()
            .all()
        )
        return [_index_item(row) for row in rows]


def get_indexed_repo(full_name: str) -> dict[str, Any] | None:
    """Return one indexed repository."""
    with SessionLocal() as session:
        row = session.execute(
            select(RepoIndexEntry).where(RepoIndexEntry.repo_full_name == full_name)
        ).scalar_one_or_none()
        return _index_item(row) if row else None


def index_stats() -> dict[str, Any]:
    """Return counts used by the Memory page."""
    with SessionLocal() as session:
        total = int(session.execute(select(func.count(RepoIndexEntry.id))).scalar_one())
        private = int(
            session.execute(
                select(func.count(RepoIndexEntry.id)).where(RepoIndexEntry.private.is_(True))
            ).scalar_one()
        )
        languages = session.execute(
            select(RepoIndexEntry.language, func.count(RepoIndexEntry.id))
            .where(RepoIndexEntry.language.is_not(None))
            .group_by(RepoIndexEntry.language)
            .order_by(func.count(RepoIndexEntry.id).desc())
            .limit(20)
        ).all()
        latest = session.execute(select(func.max(RepoIndexEntry.indexed_at))).scalar_one()
    return {
        "total": total,
        "private": private,
        "public": total - private,
        "languages": [{"name": name, "repos": count} for name, count in languages],
        "last_indexed_at": latest,
    }


def clear_index() -> int:
    """Remove every indexed repository (local data only)."""
    with session_scope() as session:
        rows = session.execute(select(RepoIndexEntry)).scalars().all()
        for row in rows:
            session.delete(row)
        return len(rows)
