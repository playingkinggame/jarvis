"""Repository, GitHub module and search API routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.config import get_settings
from backend.events import publish_event
from backend.github_api import branches, pulls, repos, search
from backend.github_api.client import (
    GitHubAuthError,
    GitHubClient,
    GitHubConflict,
    GitHubError,
    GitHubNotFound,
    GitHubPermissionError,
    GitHubRateLimitError,
    GitHubValidationError,
)
from backend.github_api.repo_settings import get_repo_settings, get_repo_stats
from backend.github_api.security_features import security_overview
from backend.memory import repo_index
from backend.schemas import RepoIndexItem, RepoListOut, RepoSummary
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/repos", tags=["repos"])
search_router = APIRouter(prefix="/api/search", tags=["search"])


def github_http_error(exc: Exception) -> HTTPException:
    """Map a GitHub client exception onto an HTTP error response."""
    detail = redact_secrets(str(exc))
    headers = {"X-Required-Scope": exc.scope or ""} if isinstance(exc, GitHubPermissionError) else None
    if isinstance(exc, GitHubAuthError):
        return HTTPException(status_code=401, detail=detail)
    if isinstance(exc, GitHubPermissionError):
        return HTTPException(status_code=403, detail=detail, headers=headers)
    if isinstance(exc, GitHubNotFound):
        return HTTPException(status_code=404, detail=detail)
    if isinstance(exc, (GitHubConflict, GitHubValidationError)):
        return HTTPException(status_code=409 if isinstance(exc, GitHubConflict) else 422, detail=detail)
    if isinstance(exc, GitHubRateLimitError):
        return HTTPException(status_code=429, detail=detail)
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=detail)
    if isinstance(exc, GitHubError):
        return HTTPException(status_code=502, detail=detail)
    return HTTPException(status_code=502, detail=detail or "GitHub request failed")


def _full_name(owner: str, repo: str) -> str:
    return f"{owner}/{repo}"


def _summary(item: dict[str, Any]) -> RepoSummary:
    return RepoSummary(
        full_name=str(item.get("full_name") or ""),
        name=str(item.get("name") or ""),
        description=item.get("description"),
        private=bool(item.get("private")),
        language=item.get("language"),
        stars=int(item.get("stargazers_count") or 0),
        forks=int(item.get("forks_count") or 0),
        open_issues=int(item.get("open_issues_count") or 0),
        default_branch=str(item.get("default_branch") or "main"),
        html_url=str(item.get("html_url") or ""),
        updated_at=item.get("updated_at"),
    )


def _index_item(item: dict[str, Any]) -> RepoIndexItem:
    return RepoIndexItem(
        repo_full_name=str(item.get("repo_full_name") or ""),
        description=str(item.get("description") or ""),
        language=item.get("language"),
        topics=list(item.get("topics") or []),
        stars=int(item.get("stars") or 0),
        private=bool(item.get("private")),
        html_url=str(item.get("html_url") or ""),
        pushed_at=item.get("pushed_at"),
    )


@router.get("", response_model=RepoListOut, summary="List repositories")
async def list_repositories(
    visibility: str = Query(default="all", pattern="^(all|public|private)$"),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=30, ge=1, le=100),
    query: str | None = Query(default=None, description="Filter by name or description"),
) -> RepoListOut:
    """List the owner's repositories, falling back to the local index offline."""
    settings = get_settings()
    if not settings.github_configured:
        items = repo_index.search_index(query or "", limit=per_page)
        return RepoListOut(
            items=[
                RepoSummary(
                    full_name=item["repo_full_name"],
                    name=item["repo_full_name"].split("/")[-1],
                    description=item["description"],
                    private=bool(item["private"]),
                    language=item["language"],
                    stars=int(item["stars"]),
                    default_branch="main",
                    html_url=item["html_url"],
                    updated_at=item.get("pushed_at"),
                )
                for item in items
            ],
            total=len(items),
            page=page,
            per_page=per_page,
        )

    try:
        fetched = await repos.list_repos(
            visibility=visibility, limit=min(500, page * per_page if query else per_page)
        )
    except Exception as exc:
        raise github_http_error(exc) from exc

    if query:
        needle = query.strip().lower()
        fetched = [
            item
            for item in fetched
            if needle in str(item.get("name") or "").lower()
            or needle in str(item.get("description") or "").lower()
        ]
    total = len(fetched)
    start = (page - 1) * per_page
    return RepoListOut(
        items=[_summary(item) for item in fetched[start : start + per_page]],
        total=total,
        page=page,
        per_page=per_page,
    )


@router.get("/index", response_model=list[RepoIndexItem], summary="Search the local index")
def list_index(
    query: str = Query(default=""),
    language: str | None = Query(default=None),
    private: bool | None = Query(default=None),
    archived: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=300),
) -> list[RepoIndexItem]:
    """Search indexed repositories without calling GitHub."""
    return [
        _index_item(item)
        for item in repo_index.search_index(
            query, language=language, private=private, archived=archived, limit=limit
        )
    ]


@router.post("/index/refresh", summary="Refresh the local repository index")
async def refresh_index(limit: int = Query(default=300, ge=1, le=500)) -> dict[str, Any]:
    """Fetch repositories from GitHub and upsert them into SQLite."""
    try:
        count = await repo_index.refresh_repo_index_async(limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc
    publish_event(f"Repository index refreshed ({count} repositories)", type="index", level="success")
    return {"refreshed": count, "stats": repo_index.index_stats()}


@router.get("/index/stats", summary="Local index statistics")
def index_stats() -> dict[str, Any]:
    """Return counts and language distribution for the Memory page."""
    return repo_index.index_stats()


@router.delete("/index", summary="Clear the local repository index")
def clear_index(confirm: bool = Query(default=False)) -> dict[str, Any]:
    """Remove indexed rows. Requires ``confirm=true`` because it discards cache."""
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Pass confirm=true to clear the local repository index.",
        )
    removed = repo_index.clear_index()
    publish_event(f"Repository index cleared ({removed} rows)", type="index", level="warning")
    return {"removed": removed}


@router.get("/{owner}/{repo}", summary="Repository detail")
async def repo_detail(owner: str, repo: str) -> dict[str, Any]:
    """Return metadata plus settings, topics and languages for one repository."""
    full_name = _full_name(owner, repo)
    try:
        settings = await get_repo_settings(full_name)
        languages = await repos.get_languages(full_name)
        topics = await repos.get_topics(full_name)
    except Exception as exc:
        raise github_http_error(exc) from exc
    settings["languages"] = languages
    settings["topics"] = topics
    return settings


@router.get("/{owner}/{repo}/branches", summary="List branches")
async def repo_branches(
    owner: str, repo: str, limit: int = Query(default=50, ge=1, le=100)
) -> dict[str, Any]:
    """List branches with their head commit SHAs."""
    try:
        items = await branches.list_branches(_full_name(owner, repo), limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/pulls", summary="List pull requests")
async def repo_pulls(
    owner: str,
    repo: str,
    state: str = Query(default="open", pattern="^(open|closed|all)$"),
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, Any]:
    """List pull requests for a repository."""
    try:
        items = await pulls.list_pulls(_full_name(owner, repo), state=state, limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/pulls/{number}", summary="Pull request detail")
async def repo_pull_detail(owner: str, repo: str, number: int) -> dict[str, Any]:
    """Return a pull request with its changed files."""
    full_name = _full_name(owner, repo)
    try:
        detail = await pulls.get_pull(full_name, number)
        detail["files"] = await pulls.list_pull_files(full_name, number, limit=100)
    except Exception as exc:
        raise github_http_error(exc) from exc
    return detail


@router.get("/{owner}/{repo}/issues", summary="List issues")
async def repo_issues(
    owner: str,
    repo: str,
    state: str = Query(default="open", pattern="^(open|closed|all)$"),
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, Any]:
    """List issues (pull requests excluded)."""
    from backend.github_api import issues as issues_api

    try:
        items = await issues_api.list_issues(_full_name(owner, repo), state=state, limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/releases", summary="List releases")
async def repo_releases(
    owner: str, repo: str, limit: int = Query(default=20, ge=1, le=100)
) -> dict[str, Any]:
    """List releases, newest first."""
    from backend.github_api import releases as releases_api

    try:
        items = await releases_api.list_releases(_full_name(owner, repo), limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/actions/runs", summary="List workflow runs")
async def repo_workflow_runs(
    owner: str, repo: str, limit: int = Query(default=20, ge=1, le=100)
) -> dict[str, Any]:
    """List recent GitHub Actions runs."""
    from backend.github_api import actions as actions_api

    try:
        items = await actions_api.list_workflow_runs(_full_name(owner, repo), limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/collaborators", summary="List collaborators")
async def repo_collaborators(owner: str, repo: str) -> dict[str, Any]:
    """List users with access to the repository."""
    from backend.github_api import collaborators as collaborators_api

    try:
        items = await collaborators_api.list_collaborators(_full_name(owner, repo))
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/webhooks", summary="List webhooks")
async def repo_webhooks(owner: str, repo: str) -> dict[str, Any]:
    """List configured webhooks (URLs only, never secrets)."""
    from backend.github_api import webhooks as webhooks_api

    try:
        items = await webhooks_api.list_webhooks(_full_name(owner, repo))
    except Exception as exc:
        raise github_http_error(exc) from exc
    return {"items": items}


@router.get("/{owner}/{repo}/security", summary="Security overview")
async def repo_security(owner: str, repo: str) -> dict[str, Any]:
    """Report Dependabot, code scanning and secret scanning availability."""
    try:
        return await security_overview(_full_name(owner, repo))
    except Exception as exc:
        raise github_http_error(exc) from exc


@router.get("/{owner}/{repo}/stats", summary="Traffic statistics")
async def repo_stats(owner: str, repo: str) -> dict[str, Any]:
    """Return traffic statistics when the token has push access."""
    try:
        return await get_repo_stats(_full_name(owner, repo))
    except Exception as exc:
        raise github_http_error(exc) from exc


def _client_or_500() -> GitHubClient:
    return GitHubClient()


@search_router.get("", summary="Combined GitHub search")
async def combined_search(
    q: str = Query(min_length=1, max_length=256),
    limit: int = Query(default=10, ge=1, le=50),
) -> dict[str, Any]:
    """Search repositories, issues and users in one call."""
    client = _client_or_500()
    try:
        repositories = await search.search_repositories(q, limit=limit, client=client)
        issues = await search.search_issues(q, limit=limit, client=client)
        users = await search.search_users(q, limit=limit, client=client)
    except Exception as exc:
        raise github_http_error(exc) from exc
    finally:
        await client.close()
    return {"query": q, "repositories": repositories, "issues": issues, "users": users}


@search_router.get("/repos", summary="Search repositories")
async def search_repos(
    q: str = Query(min_length=1, max_length=256),
    sort: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Search GitHub repositories."""
    try:
        return await search.search_repositories(q, sort=sort, limit=limit)
    except Exception as exc:
        raise github_http_error(exc) from exc


@search_router.get("/code", summary="Search code")
async def search_code(q: str = Query(min_length=1, max_length=256)) -> dict[str, Any]:
    """Search code inside repositories the token can read."""
    try:
        return await search.search_code(q)
    except Exception as exc:
        raise github_http_error(exc) from exc


@search_router.get("/issues", summary="Search issues and pull requests")
async def search_issues(q: str = Query(min_length=1, max_length=256)) -> dict[str, Any]:
    """Search issues and pull requests across GitHub."""
    try:
        return await search.search_issues(q)
    except Exception as exc:
        raise github_http_error(exc) from exc
