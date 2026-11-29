"""GitHub App, OAuth and installation helpers.

GitPilot-AI itself authenticates with a personal access token, but these read-only
helpers let the assistant explain an account's app and OAuth grants.  No client
secret is ever stored or returned.
"""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


async def list_installations(
    *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List GitHub App installations visible to the token."""
    items = await _client(client).get_list(
        "/user/installations", limit=max(1, min(100, limit))
    )
    return [
        {
            "id": item.get("id"),
            "account": (item.get("account") or {}).get("login")
            if isinstance(item.get("account"), dict)
            else None,
            "repository_selection": item.get("repository_selection"),
            "app_slug": item.get("app_slug"),
            "suspended": bool(item.get("suspended_at")),
        }
        for item in items
    ]


async def list_installation_repos(
    installation_id: int,
    *,
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List repositories reachable through one installation."""
    try:
        identifier = int(installation_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("installation_id must be an integer") from exc
    payload = await _client(client).request(
        "GET", f"/user/installations/{identifier}/repositories"
    )
    if not isinstance(payload, dict):
        return []
    items = payload.get("repositories")
    if not isinstance(items, list):
        return []
    return [
        {"full_name": item.get("full_name"), "private": bool(item.get("private"))}
        for item in items[: max(1, min(100, limit))]
        if isinstance(item, dict)
    ]


async def list_oauth_grants(
    *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List OAuth apps the owner has authorized (scopes only, no tokens)."""
    items = await _client(client).get_list(
        "/user/grants", limit=max(1, min(100, limit))
    )
    return [
        {
            "app": (item.get("app") or {}).get("name")
            if isinstance(item.get("app"), dict)
            else None,
            "scopes": list(item.get("scopes") or []),
            "created_at": item.get("created_at"),
            "revoked_at": item.get("revoked_at"),
        }
        for item in items
    ]


async def list_authorizations(
    *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List the token's own authorizations."""
    items = await _client(client).get_list(
        "/user/authorizations", limit=max(1, min(100, limit))
    )
    return [
        {
            "id": item.get("id"),
            "note": item.get("note"),
            "scopes": list(item.get("scopes") or []),
            "created_at": item.get("created_at"),
        }
        for item in items
    ]


async def app_summary(*, client: GitHubClient | None = None) -> dict[str, Any]:
    """Return a best-effort summary for the Settings page."""
    result: dict[str, Any] = {"installations": [], "oauth_apps": [], "available": True}
    try:
        result["installations"] = await list_installations(client=client)
    except Exception as exc:
        result["installations_error"] = type(exc).__name__
    try:
        result["oauth_apps"] = await list_oauth_grants(client=client)
    except Exception as exc:
        result["oauth_apps_error"] = type(exc).__name__
    if result.get("installations_error") and result.get("oauth_apps_error"):
        result["available"] = False
    return result
