"""GitHub release endpoints."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _release_id(value: Any) -> int:
    try:
        release_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("release_id must be an integer") from exc
    if release_id < 1:
        raise ValueError("release_id must be a positive integer")
    return release_id


def _brief(item: dict[str, Any]) -> dict[str, Any]:
    author = item.get("author") if isinstance(item.get("author"), dict) else {}
    return {
        "id": item.get("id"),
        "tag_name": item.get("tag_name"),
        "name": item.get("name"),
        "draft": bool(item.get("draft")),
        "prerelease": bool(item.get("prerelease")),
        "author": author.get("login"),
        "created_at": item.get("created_at"),
        "published_at": item.get("published_at"),
        "html_url": item.get("html_url"),
        "assets": [
            {"name": asset.get("name"), "size": asset.get("size"), "downloads": asset.get("download_count")}
            for asset in item.get("assets") or []
            if isinstance(asset, dict)
        ][:30],
    }


async def list_releases(
    full_name: str, *, limit: int = 30, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List releases, newest first."""
    items = await _client(client).get_list(
        repo_api_path(full_name, "/releases"), limit=max(1, min(100, limit))
    )
    return [_brief(item) for item in items]


async def get_release(
    full_name: str,
    *,
    release_id: int | None = None,
    tag: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Fetch a release by id or tag."""
    if release_id is not None:
        path = repo_api_path(full_name, f"/releases/{_release_id(release_id)}")
    elif tag:
        path = repo_api_path(full_name, f"/releases/tags/{tag.strip()}")
    else:
        path = repo_api_path(full_name, "/releases/latest")
    payload = await _client(client).request("GET", path)
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected release payload")
    return payload


async def get_latest_release(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch the latest published release."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, "/releases/latest"), allow_404=True
    )
    if not isinstance(payload, dict):
        return {"tag_name": None, "exists": False}
    result = _brief(payload)
    result["exists"] = True
    return result


async def create_release(
    full_name: str,
    *,
    tag_name: str,
    name: str | None = None,
    body: str = "",
    target_commitish: str | None = None,
    draft: bool = False,
    prerelease: bool = False,
    generate_release_notes: bool = False,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a release."""
    tag = (tag_name or "").strip()
    if not tag:
        raise ValueError("tag_name is required")
    payload: dict[str, Any] = {
        "tag_name": tag[:250],
        "name": (name or tag)[:250],
        "body": (body or "")[:65536],
        "draft": bool(draft),
        "prerelease": bool(prerelease),
        "generate_release_notes": bool(generate_release_notes),
    }
    if target_commitish:
        payload["target_commitish"] = target_commitish.strip()
    result = await _client(client).request(
        "POST", repo_api_path(full_name, "/releases"), json=payload
    )
    if not isinstance(result, dict):
        raise ValueError("GitHub did not return the created release")
    return _brief(result)


async def update_release(
    full_name: str,
    release_id: Any,
    *,
    client: GitHubClient | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Update a release's name, body, draft or prerelease flags."""
    allowed = {"name", "body", "draft", "prerelease", "tag_name", "target_commitish"}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"Unsupported release fields: {', '.join(sorted(unknown))}")
    payload = {key: value for key, value in fields.items() if value is not None}
    if not payload:
        raise ValueError("Nothing to update")
    result = await _client(client).request(
        "PATCH", repo_api_path(full_name, f"/releases/{_release_id(release_id)}"), json=payload
    )
    return _brief(result) if isinstance(result, dict) else {}


async def delete_release(
    full_name: str, release_id: Any, *, client: GitHubClient | None = None
) -> None:
    """Delete a release (destructive: requires approval)."""
    await _client(client).request(
        "DELETE", repo_api_path(full_name, f"/releases/{_release_id(release_id)}")
    )


async def list_release_assets(
    full_name: str, release_id: Any, *, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List assets attached to a release."""
    items = await _client(client).get_list(
        repo_api_path(full_name, f"/releases/{_release_id(release_id)}/assets"), limit=100
    )
    return [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "size": item.get("size"),
            "downloads": item.get("download_count"),
            "content_type": item.get("content_type"),
        }
        for item in items
    ]
