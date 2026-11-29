"""Repository collaborator and invitation endpoints."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from backend.github_api.client import GitHubClient, get_client, repo_api_path

_PERMISSIONS = {"pull", "triage", "push", "maintain", "admin"}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _login(value: str) -> str:
    name = (value or "").strip()
    if not name:
        raise ValueError("username is required")
    return quote(name, safe="")


async def list_collaborators(
    full_name: str,
    *,
    affiliation: str = "all",
    limit: int = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List users with access to a repository."""
    if affiliation not in {"outside", "direct", "all"}:
        raise ValueError("affiliation must be outside, direct or all")
    items = await _client(client).get_list(
        repo_api_path(full_name, "/collaborators"),
        {"affiliation": affiliation},
        limit=max(1, min(200, limit)),
    )
    return [
        {
            "login": item.get("login"),
            "id": item.get("id"),
            "type": item.get("type"),
            "site_admin": bool(item.get("site_admin")),
            "avatar_url": item.get("avatar_url"),
            "permissions": item.get("permissions") if isinstance(item.get("permissions"), dict) else {},
            "role_name": item.get("role_name"),
        }
        for item in items
    ]


async def get_permission(
    full_name: str, username: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return one collaborator's permission level."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/collaborators/{_login(username)}/permission")
    )
    if not isinstance(payload, dict):
        return {"permission": None}
    return {
        "permission": payload.get("permission"),
        "role_name": payload.get("role_name"),
        "user": (payload.get("user") or {}).get("login") if isinstance(payload.get("user"), dict) else username,
    }


async def add_collaborator(
    full_name: str,
    username: str,
    *,
    permission: str = "push",
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Invite a collaborator (write: simulated in DRY_RUN)."""
    if permission not in _PERMISSIONS:
        raise ValueError("permission must be pull, triage, push, maintain or admin")
    payload = await _client(client).request(
        "PUT",
        repo_api_path(full_name, f"/collaborators/{_login(username)}"),
        json={"permission": permission},
    )
    if isinstance(payload, dict):
        return {
            "login": (payload.get("invitee") or {}).get("login") if isinstance(payload.get("invitee"), dict) else username,
            "permission": payload.get("permissions") or permission,
            "invited": True,
        }
    return {"login": username, "permission": permission, "invited": True}


async def remove_collaborator(
    full_name: str, username: str, *, client: GitHubClient | None = None
) -> None:
    """Remove a collaborator (destructive: requires approval)."""
    await _client(client).request(
        "DELETE", repo_api_path(full_name, f"/collaborators/{_login(username)}")
    )


async def list_invitations(
    full_name: str, *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List pending repository invitations."""
    items = await _client(client).get_list(
        repo_api_path(full_name, "/invitations"), limit=max(1, min(100, limit))
    )
    return [
        {
            "id": item.get("id"),
            "invitee": (item.get("invitee") or {}).get("login") if isinstance(item.get("invitee"), dict) else None,
            "inviter": (item.get("inviter") or {}).get("login") if isinstance(item.get("inviter"), dict) else None,
            "permissions": item.get("permissions"),
            "created_at": item.get("created_at"),
        }
        for item in items
    ]


async def list_org_members(
    org: str, *, limit: int = 100, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List public members of an organization (used by the Profile page)."""
    name = (org or "").strip()
    if not name:
        raise ValueError("org is required")
    items = await _client(client).get_list(
        f"/orgs/{quote(name, safe='')}/members", limit=max(1, min(200, limit))
    )
    return [{"login": item.get("login"), "avatar_url": item.get("avatar_url")} for item in items]
