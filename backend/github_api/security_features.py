"""Repository security feature endpoints (Dependabot, secret scanning, alerts)."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _state(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if cleaned not in {"open", "dismissed", "fixed", "resolved", "all"}:
        raise ValueError("state must be open, dismissed, fixed or all")
    return cleaned


async def get_vulnerability_alerts(
    full_name: str, *, state: str = "open", limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List Dependabot alerts (needs ``security_events`` or access to alerts)."""
    params = {"state": _state(state) or "open"}
    items = await _client(client).get_list(
        repo_api_path(full_name, "/dependabot/alerts"), params, limit=max(1, min(100, limit))
    )
    return [
        {
            "number": item.get("number"),
            "state": item.get("state"),
            "severity": ((item.get("security_advisory") or {}).get("severity"))
            if isinstance(item.get("security_advisory"), dict)
            else None,
            "package": ((item.get("dependency") or {}).get("package") or {}).get("name")
            if isinstance(item.get("dependency"), dict)
            else None,
            "manifest_path": ((item.get("dependency") or {}).get("manifest_path"))
            if isinstance(item.get("dependency"), dict)
            else None,
            "created_at": item.get("created_at"),
        }
        for item in items
    ]


async def get_code_scanning_alerts(
    full_name: str, *, state: str = "open", limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List code scanning alerts."""
    params = {"state": _state(state) or "open"}
    items = await _client(client).get_list(
        repo_api_path(full_name, "/code-scanning/alerts"), params, limit=max(1, min(100, limit))
    )
    return [
        {
            "number": item.get("number"),
            "state": item.get("state"),
            "rule": ((item.get("rule") or {}).get("id")) if isinstance(item.get("rule"), dict) else None,
            "severity": ((item.get("rule") or {}).get("severity"))
            if isinstance(item.get("rule"), dict)
            else None,
            "created_at": item.get("created_at"),
        }
        for item in items
    ]


async def get_secret_scanning_alerts(
    full_name: str, *, state: str = "open", limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List secret scanning alerts. Secret values are never returned."""
    params = {"state": _state(state) or "open"}
    items = await _client(client).get_list(
        repo_api_path(full_name, "/secret-scanning/alerts"), params, limit=max(1, min(100, limit))
    )
    return [
        {
            "number": item.get("number"),
            "state": item.get("state"),
            "secret_type": item.get("secret_type"),
            "resolution": item.get("resolution"),
            "created_at": item.get("created_at"),
            "html_url": item.get("html_url"),
        }
        for item in items
    ]


async def get_security_settings(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Read GitHub's automation/permission security settings for a repository."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, "/automated-security-fixes")
    )
    if not isinstance(payload, dict):
        return {"enabled": None}
    return {
        "enabled": payload.get("enabled"),
        "paused": payload.get("paused"),
    }


async def set_vulnerability_alerts(
    full_name: str, *, enabled: bool, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Enable or disable Dependabot alerts (write)."""
    await _client(client).request(
        "PUT" if enabled else "DELETE",
        repo_api_path(full_name, "/vulnerability-alerts"),
    )
    return {"dependabot_alerts": bool(enabled)}


async def security_overview(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return a compact security overview; permission failures are reported."""
    overview: dict[str, Any] = {"repo": full_name, "checks": {}}
    checks = {
        "dependabot": lambda: get_vulnerability_alerts(full_name, limit=10, client=client),
        "code_scanning": lambda: get_code_scanning_alerts(full_name, limit=10, client=client),
        "secret_scanning": lambda: get_secret_scanning_alerts(full_name, limit=10, client=client),
    }
    for name, run in checks.items():
        try:
            items = await run()
            overview["checks"][name] = {
                "available": True,
                "count": len(items),
                "items": items[:10],
            }
        except Exception as exc:  # missing scope or feature disabled
            overview["checks"][name] = {
                "available": False,
                "count": 0,
                "reason": type(exc).__name__,
            }
    enabled = sum(1 for item in overview["checks"].values() if item.get("available"))
    overview["available_checks"] = enabled
    overview["total_open"] = sum(int(item.get("count") or 0) for item in overview["checks"].values())
    return overview
