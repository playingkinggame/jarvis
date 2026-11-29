"""GitHub Packages endpoints (container and npm registries)."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client
from backend.github_api.repos import get_authenticated_user


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _owner(owner: str | None, authenticated_login: str) -> str:
    name = (owner or "").strip() or authenticated_login
    if not name:
        raise ValueError("owner is required")
    return name


async def list_container_packages(
    *,
    owner: str | None = None,
    package_type: str | None = None,
    visibility: str = "all",
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List the owner's container packages.

    Requires a token with ``read:packages``; a 403 explains the missing scope.
    """
    if visibility not in {"all", "public", "private", "internal"}:
        raise ValueError("visibility must be all, public, private or internal")
    api = _client(client)
    if owner:
        login = owner.strip()
    else:
        user = await get_authenticated_user(client=api)
        login = str(user.get("login") or "")
    params: dict[str, Any] = {"package_type": package_type or "container", "visibility": visibility}
    items = await api.get_list(
        f"/users/{login}/packages", params, limit=max(1, min(100, limit))
    )
    return [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "package_type": item.get("package_type"),
            "visibility": item.get("visibility"),
            "html_url": item.get("html_url"),
            "version_count": item.get("version_count"),
        }
        for item in items
    ]


async def list_package_versions(
    package_name: str,
    *,
    owner: str | None = None,
    package_type: str = "container",
    limit: int = 30,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List versions published for one package."""
    name = (package_name or "").strip()
    if not name:
        raise ValueError("package_name is required")
    items = await _client(client).get_list(
        f"/users/{_owner(owner, '')}/packages/{package_type}/{name}/versions",
        limit=max(1, min(100, limit)),
    )
    return [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "created_at": item.get("created_at"),
            "tags": [str(tag) for tag in (item.get("metadata") or {}).get("container", {}).get("tags", [])]
            if isinstance(item.get("metadata"), dict)
            else [],
        }
        for item in items
    ]


async def delete_package_version(
    package_name: str,
    version_id: int,
    *,
    owner: str | None = None,
    package_type: str = "container",
    client: GitHubClient | None = None,
) -> None:
    """Delete one package version (destructive: requires approval)."""
    name = (package_name or "").strip()
    if not name:
        raise ValueError("package_name is required")
    await _client(client).request(
        "DELETE",
        f"/users/{_owner(owner, '')}/packages/{package_type}/{name}/versions/{int(version_id)}",
    )


async def packages_summary(
    *, owner: str | None = None, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Best-effort summary used by the Repos page.

    Package listing needs extra scopes, so a permission failure is reported as
    ``available: False`` instead of failing the whole page.
    """
    try:
        packages = await list_container_packages(owner=owner, client=client)
    except Exception as exc:  # permission or scope errors are expected here
        return {"available": False, "reason": type(exc).__name__, "count": 0, "packages": []}
    return {"available": True, "count": len(packages), "packages": packages}
