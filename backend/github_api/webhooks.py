"""Repository webhook endpoints."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path

_EVENTS = {
    "push",
    "pull_request",
    "issues",
    "issue_comment",
    "release",
    "workflow_run",
    "star",
    "watch",
    "fork",
    "repository",
    "check_run",
    "create",
    "delete",
}
_CONTENT_TYPES = {"json", "form"}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _hook_id(value: Any) -> int:
    try:
        hook_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("hook_id must be an integer") from exc
    if hook_id < 1:
        raise ValueError("hook_id must be a positive integer")
    return hook_id


def _brief(item: dict[str, Any]) -> dict[str, Any]:
    config = item.get("config") if isinstance(item.get("config"), dict) else {}
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "active": bool(item.get("active")),
        "events": list(item.get("events") or []),
        "url": config.get("url"),
        "content_type": config.get("content_type"),
        "insecure_ssl": config.get("insecure_ssl"),
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
    }


async def list_webhooks(
    full_name: str, *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List repository webhooks (secret values are never returned)."""
    items = await _client(client).get_list(
        repo_api_path(full_name, "/hooks"), limit=max(1, min(100, limit))
    )
    return [_brief(item) for item in items]


async def get_webhook(
    full_name: str, hook_id: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one webhook."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/hooks/{_hook_id(hook_id)}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected webhook payload")
    return _brief(payload)


async def create_webhook(
    full_name: str,
    *,
    url: str,
    events: list[str] | None = None,
    secret: str | None = None,
    content_type: str = "json",
    active: bool = True,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a repository webhook. The secret is write-only."""
    target = (url or "").strip()
    if not target.startswith(("http://", "https://")):
        raise ValueError("Webhook url must be an absolute http(s) URL")
    if content_type not in _CONTENT_TYPES:
        raise ValueError("content_type must be json or form")
    chosen = [event for event in events or ["push"] if event in _EVENTS] or ["push"]
    config: dict[str, Any] = {"url": target, "content_type": content_type, "insecure_ssl": "0"}
    if secret:
        config["secret"] = secret
    payload = {"active": bool(active), "events": chosen[:40], "config": config, "name": "web"}
    result = await _client(client).request(
        "POST", repo_api_path(full_name, "/hooks"), json=payload
    )
    return _brief(result) if isinstance(result, dict) else {}


async def update_webhook(
    full_name: str,
    hook_id: Any,
    *,
    client: GitHubClient | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Update a webhook's URL, events or active flag."""
    allowed = {"url", "events", "active", "secret", "content_type"}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"Unsupported webhook fields: {', '.join(sorted(unknown))}")
    config = {
        key: fields.pop(key)
        for key in ("url", "secret", "content_type")
        if fields.get(key) is not None
    }
    payload = {key: value for key, value in fields.items() if value is not None}
    if config:
        payload["config"] = config
    if not payload:
        raise ValueError("Nothing to update")
    result = await _client(client).request(
        "PATCH", repo_api_path(full_name, f"/hooks/{_hook_id(hook_id)}"), json=payload
    )
    return _brief(result) if isinstance(result, dict) else {}


async def delete_webhook(
    full_name: str, hook_id: Any, *, client: GitHubClient | None = None
) -> None:
    """Delete a webhook (destructive: requires approval)."""
    await _client(client).request(
        "DELETE", repo_api_path(full_name, f"/hooks/{_hook_id(hook_id)}")
    )


async def ping_webhook(
    full_name: str, hook_id: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Send a ping event to verify a webhook's delivery."""
    await _client(client).request(
        "POST", repo_api_path(full_name, f"/hooks/{_hook_id(hook_id)}/pings")
    )
    return {"pinged": _hook_id(hook_id)}


async def list_deliveries(
    full_name: str, hook_id: Any, *, limit: int = 30, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List recent webhook deliveries."""
    items = await _client(client).get_list(
        repo_api_path(full_name, f"/hooks/{_hook_id(hook_id)}/deliveries"),
        limit=max(1, min(100, limit)),
    )
    return [
        {
            "id": item.get("id"),
            "event": item.get("event"),
            "status": item.get("status"),
            "status_code": item.get("status_code"),
            "delivered_at": item.get("delivered_at"),
            "duration": item.get("duration"),
        }
        for item in items
    ]
