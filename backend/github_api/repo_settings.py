"""Repository settings helpers beyond basic metadata (traffic, stats, pages)."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


async def get_repo_stats(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return traffic and popularity statistics when permission allows."""
    api = _client(client)
    result: dict[str, Any] = {"repo": full_name}
    endpoints = {
        "views": repo_api_path(full_name, "/traffic/views"),
        "clones": repo_api_path(full_name, "/traffic/clones"),
        "referrers": repo_api_path(full_name, "/traffic/popular/referrers"),
        "paths": repo_api_path(full_name, "/traffic/popular/paths"),
    }
    for name, path in endpoints.items():
        try:
            payload = await api.request("GET", path)
            if isinstance(payload, dict):
                result[name] = {
                    "count": payload.get("count"),
                    "uniques": payload.get("uniques"),
                }
            elif isinstance(payload, list):
                result[name] = [
                    item for item in payload[:10] if isinstance(item, dict)
                ]
            else:
                result[name] = None
        except Exception as exc:  # push access is required for traffic
            result[name] = {"unavailable": type(exc).__name__}
    return result


async def get_pages(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return GitHub Pages configuration, or ``enabled: False``."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, "/pages"), allow_404=True
    )
    if not isinstance(payload, dict):
        return {"enabled": False}
    return {
        "enabled": True,
        "status": payload.get("status"),
        "url": payload.get("html_url"),
        "source": payload.get("source"),
    }


async def get_repo_settings(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return merge, security and feature settings in one compact payload."""
    payload = await _client(client).request("GET", repo_api_path(full_name))
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected repository payload")
    return {
        "full_name": payload.get("full_name"),
        "default_branch": payload.get("default_branch"),
        "visibility": payload.get("visibility"),
        "private": bool(payload.get("private")),
        "fork": bool(payload.get("fork")),
        "archived": bool(payload.get("archived")),
        "disabled": bool(payload.get("disabled")),
        "has_issues": bool(payload.get("has_issues")),
        "has_wiki": bool(payload.get("has_wiki")),
        "has_projects": bool(payload.get("has_projects")),
        "has_discussions": bool(payload.get("has_discussions")),
        "allow_squash_merge": bool(payload.get("allow_squash_merge")),
        "allow_merge_commit": bool(payload.get("allow_merge_commit")),
        "allow_rebase_merge": bool(payload.get("allow_rebase_merge")),
        "delete_branch_on_merge": bool(payload.get("delete_branch_on_merge")),
        "topics": list(payload.get("topics") or []),
        "license": (payload.get("license") or {}).get("spdx_id")
        if isinstance(payload.get("license"), dict)
        else None,
        "size_kb": payload.get("size"),
        "open_issues": payload.get("open_issues_count"),
    }


async def archive_repo(
    full_name: str, *, archived: bool = True, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Archive or unarchive a repository."""
    from backend.github_api.repos import update_repo

    repo = await update_repo(full_name, client=client, archived=bool(archived))
    return {"full_name": repo.get("full_name"), "archived": bool(repo.get("archived"))}


async def transfer_repo(
    full_name: str, *, new_owner: str, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Transfer a repository to another user or organization.

    Destructive: the tool layer marks this as requiring explicit approval.
    """
    owner = (new_owner or "").strip()
    if not owner:
        raise ValueError("new_owner is required")
    payload = await _client(client).request(
        "POST", repo_api_path(full_name, "/transfer"), json={"new_owner": owner}
    )
    if not isinstance(payload, dict):
        return {"transferred": full_name, "new_owner": owner}
    return {"transferred": payload.get("full_name"), "new_owner": owner}
