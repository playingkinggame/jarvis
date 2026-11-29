"""GitHub issue endpoints: list, read, create, update, labels and assignees."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path

_STATES = {"open", "closed", "all"}
_DIRECTIONS = {"asc", "desc"}
_UPDATABLE = {
    "title",
    "body",
    "state",
    "state_reason",
    "assignees",
    "labels",
    "milestone",
    "type",
}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _number(value: Any) -> int:
    """Validate an issue number (pull requests share this namespace)."""
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Issue number must be an integer") from exc
    if number < 1:
        raise ValueError("Issue number must be a positive integer")
    return number


def _path(full_name: str, number: Any | None = None, suffix: str = "") -> str:
    base = repo_api_path(full_name, "/issues")
    if number is None:
        return base
    return f"{base}/{_number(number)}{suffix}"


def _brief_issue(issue: dict[str, Any]) -> dict[str, Any]:
    user = issue.get("user") if isinstance(issue.get("user"), dict) else {}
    labels = [
        str(item.get("name"))
        for item in issue.get("labels") or []
        if isinstance(item, dict) and item.get("name")
    ]
    assignees = [
        str(item.get("login"))
        for item in issue.get("assignees") or []
        if isinstance(item, dict) and item.get("login")
    ]
    return {
        "number": issue.get("number"),
        "title": issue.get("title"),
        "state": issue.get("state"),
        "state_reason": issue.get("state_reason"),
        "user": user.get("login"),
        "labels": labels,
        "assignees": assignees,
        "comments": int(issue.get("comments") or 0),
        "is_pull_request": "pull_request" in issue,
        "created_at": issue.get("created_at"),
        "updated_at": issue.get("updated_at"),
        "html_url": issue.get("html_url"),
    }


async def list_issues(
    full_name: str,
    *,
    state: str = "open",
    labels: str | None = None,
    assignee: str | None = None,
    sort: str = "updated",
    direction: str = "desc",
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List issues (pull requests are excluded here)."""
    if state not in _STATES:
        raise ValueError("state must be open, closed or all")
    if direction not in _DIRECTIONS:
        raise ValueError("direction must be asc or desc")
    params: dict[str, Any] = {"state": state, "sort": sort, "direction": direction}
    if labels:
        params["labels"] = labels
    if assignee:
        params["assignee"] = assignee
    items = await _client(client).get_list(
        _path(full_name), params, limit=max(1, min(200, limit))
    )
    return [_brief_issue(item) for item in items if "pull_request" not in item]


async def get_issue(
    full_name: str, number: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one issue."""
    payload = await _client(client).request("GET", _path(full_name, number))
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected issue payload")
    return payload


async def create_issue(
    full_name: str,
    *,
    title: str,
    body: str = "",
    labels: list[str] | None = None,
    assignees: list[str] | None = None,
    milestone: int | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create an issue."""
    cleaned_title = (title or "").strip()
    if not cleaned_title:
        raise ValueError("title is required")
    payload: dict[str, Any] = {"title": cleaned_title[:256], "body": (body or "")[:65536]}
    if labels:
        payload["labels"] = [str(label) for label in labels if str(label).strip()][:20]
    if assignees:
        payload["assignees"] = [str(name) for name in assignees if str(name).strip()][:10]
    if milestone is not None:
        payload["milestone"] = int(milestone)
    result = await _client(client).request("POST", _path(full_name), json=payload)
    if not isinstance(result, dict):
        raise ValueError("GitHub did not return the created issue")
    return result


async def update_issue(
    full_name: str,
    number: Any,
    *,
    client: GitHubClient | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Update an issue's title, body, state, labels, assignees or milestone."""
    unknown = set(fields) - _UPDATABLE
    if unknown:
        raise ValueError(f"Unsupported issue fields: {', '.join(sorted(unknown))}")
    if "state" in fields and fields["state"] not in {"open", "closed"}:
        raise ValueError("state must be open or closed")
    payload = {key: value for key, value in fields.items() if value is not None}
    if not payload:
        raise ValueError("Nothing to update")
    result = await _client(client).request(
        "PATCH", _path(full_name, number), json=payload
    )
    if not isinstance(result, dict):
        raise ValueError("GitHub returned an unexpected issue payload")
    return result


async def close_issue(
    full_name: str,
    number: Any,
    *,
    reason: str = "completed",
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Close an issue as completed or not planned."""
    if reason not in {"completed", "not_planned"}:
        raise ValueError("reason must be completed or not_planned")
    return await update_issue(full_name, number, client=client, state="closed", state_reason=reason)


async def list_issue_comments(
    full_name: str,
    number: Any,
    *,
    limit: int = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List comments on an issue or pull request."""
    items = await _client(client).get_list(
        _path(full_name, number, "/comments"), limit=max(1, min(300, limit))
    )
    return [
        {
            "id": item.get("id"),
            "user": (item.get("user") or {}).get("login") if isinstance(item.get("user"), dict) else None,
            "body": str(item.get("body") or "")[:8000],
            "created_at": item.get("created_at"),
            "html_url": item.get("html_url"),
        }
        for item in items
    ]


async def create_issue_comment(
    full_name: str,
    number: Any,
    *,
    body: str,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Add a comment to an issue or pull request."""
    text = (body or "").strip()
    if not text:
        raise ValueError("body is required")
    result = await _client(client).request(
        "POST", _path(full_name, number, "/comments"), json={"body": text[:65536]}
    )
    return result if isinstance(result, dict) else {}


async def add_labels(
    full_name: str, number: Any, labels: list[str], *, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """Add labels to an issue."""
    names = [str(label).strip() for label in labels or [] if str(label).strip()]
    if not names:
        raise ValueError("At least one label is required")
    result = await _client(client).request(
        "POST", _path(full_name, number, "/labels"), json={"labels": names[:20]}
    )
    return result if isinstance(result, list) else []


async def remove_label(
    full_name: str,
    number: Any,
    label: str,
    *,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """Remove one label from an issue."""
    name = (label or "").strip()
    if not name:
        raise ValueError("label is required")
    from urllib.parse import quote

    result = await _client(client).request(
        "DELETE", _path(full_name, number, f"/labels/{quote(name, safe='')}")
    )
    return result if isinstance(result, list) else []


async def set_assignees(
    full_name: str, number: Any, assignees: list[str], *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Replace the assignees for an issue."""
    names = [str(name).strip() for name in assignees or [] if str(name).strip()][:10]
    result = await _client(client).request(
        "POST", _path(full_name, number, "/assignees"), json={"assignees": names}
    )
    return result if isinstance(result, dict) else {}


async def lock_issue(
    full_name: str,
    number: Any,
    *,
    locked: bool = True,
    reason: str = "resolved",
    client: GitHubClient | None = None,
) -> None:
    """Lock or unlock an issue conversation."""
    if reason not in {"off-topic", "too heated", "resolved", "spam"}:
        raise ValueError("reason must be off-topic, too heated, resolved or spam")
    await _client(client).request(
        "PUT" if locked else "DELETE",
        _path(full_name, number, "/lock"),
        json={"lock_reason": reason} if locked else None,
    )


async def list_labels(
    full_name: str, *, limit: int = 100, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List repository labels."""
    items = await _client(client).get_list(
        repo_api_path(full_name, "/labels"), limit=max(1, min(200, limit))
    )
    return [
        {
            "name": item.get("name"),
            "color": item.get("color"),
            "description": item.get("description"),
        }
        for item in items
    ]


async def list_milestones(
    full_name: str,
    *,
    state: str = "open",
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List milestones."""
    if state not in _STATES:
        raise ValueError("state must be open, closed or all")
    items = await _client(client).get_list(
        repo_api_path(full_name, "/milestones"), {"state": state}, limit=max(1, min(100, limit))
    )
    return [
        {
            "number": item.get("number"),
            "title": item.get("title"),
            "state": item.get("state"),
            "open_issues": item.get("open_issues"),
            "closed_issues": item.get("closed_issues"),
            "due_on": item.get("due_on"),
        }
        for item in items
    ]
