"""GitHub search endpoints: repositories, code, issues, users and commits."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client

_SORT_REPO = {"stars", "forks", "help-wanted-issues", "updated"}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _query(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError("search query is required")
    if len(cleaned) > 256:
        raise ValueError("search queries are limited to 256 characters")
    return cleaned


async def search_repositories(
    query: str,
    *,
    sort: str | None = None,
    order: str = "desc",
    limit: int = 20,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Search repositories."""
    if sort and sort not in _SORT_REPO:
        raise ValueError("sort must be stars, forks, help-wanted-issues or updated")
    if order not in {"asc", "desc"}:
        raise ValueError("order must be asc or desc")
    params: dict[str, Any] = {"q": _query(query), "order": order}
    if sort:
        params["sort"] = sort
    payload = await _client(client).request("GET", "/search/repositories", params=params)
    if not isinstance(payload, dict):
        return {"total": 0, "items": []}
    items = payload.get("items") if isinstance(payload.get("items"), list) else []
    return {
        "total": int(payload.get("total_count") or 0),
        "items": [
            {
                "full_name": item.get("full_name"),
                "description": item.get("description"),
                "language": item.get("language"),
                "stars": item.get("stargazers_count"),
                "forks": item.get("forks_count"),
                "private": bool(item.get("private")),
                "html_url": item.get("html_url"),
            }
            for item in items[: max(1, min(100, limit))]
            if isinstance(item, dict)
        ],
    }


async def search_code(
    query: str,
    *,
    limit: int = 20,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Search code. Requires the ``code`` search permission."""
    payload = await _client(client).request(
        "GET", "/search/code", params={"q": _query(query)}
    )
    if not isinstance(payload, dict):
        return {"total": 0, "items": []}
    items = payload.get("items") if isinstance(payload.get("items"), list) else []
    return {
        "total": int(payload.get("total_count") or 0),
        "items": [
            {
                "name": item.get("name"),
                "path": item.get("path"),
                "repository": (item.get("repository") or {}).get("full_name")
                if isinstance(item.get("repository"), dict)
                else None,
                "html_url": item.get("html_url"),
            }
            for item in items[: max(1, min(100, limit))]
            if isinstance(item, dict)
        ],
    }


async def search_issues(
    query: str,
    *,
    sort: str = "updated",
    order: str = "desc",
    limit: int = 20,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Search issues and pull requests."""
    if sort not in {"comments", "reactions", "created", "updated"}:
        raise ValueError("sort must be comments, reactions, created or updated")
    payload = await _client(client).request(
        "GET",
        "/search/issues",
        params={"q": _query(query), "sort": sort, "order": order},
    )
    if not isinstance(payload, dict):
        return {"total": 0, "items": []}
    items = payload.get("items") if isinstance(payload.get("items"), list) else []
    return {
        "total": int(payload.get("total_count") or 0),
        "items": [
            {
                "number": item.get("number"),
                "title": item.get("title"),
                "state": item.get("state"),
                "is_pull_request": "pull_request" in item,
                "html_url": item.get("html_url"),
            }
            for item in items[: max(1, min(100, limit))]
            if isinstance(item, dict)
        ],
    }


async def search_users(
    query: str, *, limit: int = 20, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Search users and organizations."""
    payload = await _client(client).request(
        "GET", "/search/users", params={"q": _query(query)}
    )
    if not isinstance(payload, dict):
        return {"total": 0, "items": []}
    items = payload.get("items") if isinstance(payload.get("items"), list) else []
    return {
        "total": int(payload.get("total_count") or 0),
        "items": [
            {
                "login": item.get("login"),
                "type": item.get("type"),
                "html_url": item.get("html_url"),
            }
            for item in items[: max(1, min(100, limit))]
            if isinstance(item, dict)
        ],
    }


async def search_commits(
    query: str, *, limit: int = 20, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Search commits."""
    payload = await _client(client).request(
        "GET", "/search/commits", params={"q": _query(query)}
    )
    if not isinstance(payload, dict):
        return {"total": 0, "items": []}
    items = payload.get("items") if isinstance(payload.get("items"), list) else []
    return {
        "total": int(payload.get("total_count") or 0),
        "items": [
            {
                "sha": item.get("sha"),
                "message": str((item.get("commit") or {}).get("message") or "").splitlines()[0][:200]
                if isinstance(item.get("commit"), dict)
                else "",
                "repository": (item.get("repository") or {}).get("full_name")
                if isinstance(item.get("repository"), dict)
                else None,
                "html_url": item.get("html_url"),
            }
            for item in items[: max(1, min(100, limit))]
            if isinstance(item, dict)
        ],
    }
