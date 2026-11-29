"""GitHub pull request endpoints: list, read, create, update, merge and close."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import (
    GitHubClient,
    get_client,
    repo_api_path,
)

_STATES = {"open", "closed", "all"}
_SORTS = {"created", "updated", "popularity", "long-running"}
_DIRECTIONS = {"asc", "desc"}
_MERGE_METHODS = {"merge", "squash", "rebase"}
_UPDATABLE = {"title", "body", "state", "base", "maintainer_can_modify"}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _number(value: Any) -> int:
    """Validate a pull request number."""
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Pull request number must be an integer") from exc
    if number < 1:
        raise ValueError("Pull request number must be a positive integer")
    return number


def _path(full_name: str, number: Any | None = None, suffix: str = "") -> str:
    base = repo_api_path(full_name, "/pulls")
    if number is None:
        return base
    return f"{base}/{_number(number)}{suffix}"


async def list_pulls(
    full_name: str,
    *,
    state: str = "open",
    head: str | None = None,
    base: str | None = None,
    sort: str = "created",
    direction: str = "desc",
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List pull requests, optionally filtered by head or base branch."""
    if state not in _STATES:
        raise ValueError("state must be open, closed or all")
    if sort not in _SORTS:
        raise ValueError("sort must be created, updated, popularity or long-running")
    if direction not in _DIRECTIONS:
        raise ValueError("direction must be asc or desc")
    params: dict[str, Any] = {"state": state, "sort": sort, "direction": direction}
    if head:
        params["head"] = head.strip()
    if base:
        params["base"] = base.strip()
    return await _client(client).get_list(
        _path(full_name), params, limit=max(1, min(100, limit))
    )


async def get_pull(
    full_name: str, number: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one pull request."""
    payload = await _client(client).request("GET", _path(full_name, number))
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected pull request payload")
    return payload


async def create_pull(
    full_name: str,
    *,
    title: str,
    head: str,
    base: str,
    body: str = "",
    draft: bool = False,
    maintainer_can_modify: bool = True,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Open a pull request from ``head`` into ``base``."""
    if not (title or "").strip():
        raise ValueError("title is required")
    if not (head or "").strip() or not (base or "").strip():
        raise ValueError("head and base branches are required")
    payload = {
        "title": title.strip()[:256],
        "head": head.strip(),
        "base": base.strip(),
        "body": (body or "")[:65536],
        "draft": bool(draft),
        "maintainer_can_modify": bool(maintainer_can_modify),
    }
    result = await _client(client).request("POST", _path(full_name), json=payload)
    if not isinstance(result, dict):
        raise ValueError("GitHub did not return the created pull request")
    return result


async def update_pull(
    full_name: str,
    number: Any,
    *,
    client: GitHubClient | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Update a pull request's title, body, state or base branch."""
    unknown = set(fields) - _UPDATABLE
    if unknown:
        raise ValueError(f"Unsupported pull request fields: {', '.join(sorted(unknown))}")
    if "state" in fields and fields["state"] not in {"open", "closed"}:
        raise ValueError("state must be open or closed")
    payload = {key: value for key, value in fields.items() if value is not None}
    if not payload:
        raise ValueError("Nothing to update")
    result = await _client(client).request(
        "PATCH", _path(full_name, number), json=payload
    )
    if not isinstance(result, dict):
        raise ValueError("GitHub returned an unexpected pull request payload")
    return result


async def close_pull(
    full_name: str, number: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Close a pull request without merging it."""
    return await update_pull(full_name, number, client=client, state="closed")


async def merge_pull(
    full_name: str,
    number: Any,
    *,
    merge_method: str = "merge",
    commit_title: str | None = None,
    commit_message: str | None = None,
    sha: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Merge a pull request. Only ever called after explicit approval."""
    if merge_method not in _MERGE_METHODS:
        raise ValueError("merge_method must be merge, squash or rebase")
    payload: dict[str, Any] = {"merge_method": merge_method}
    if commit_title:
        payload["commit_title"] = commit_title[:256]
    if commit_message:
        payload["commit_message"] = commit_message[:65536]
    if sha:
        payload["sha"] = sha
    result = await _client(client).request(
        "PUT", _path(full_name, number, "/merge"), json=payload
    )
    if not isinstance(result, dict):
        raise ValueError("GitHub returned an unexpected merge payload")
    return result


async def list_pull_files(
    full_name: str, number: Any, *, limit: int = 100, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List files changed by a pull request (no patch bodies)."""
    items = await _client(client).get_list(
        _path(full_name, number, "/files"), limit=max(1, min(300, limit))
    )
    return [
        {
            "filename": item.get("filename"),
            "status": item.get("status"),
            "additions": int(item.get("additions") or 0),
            "deletions": int(item.get("deletions") or 0),
            "changes": int(item.get("changes") or 0),
        }
        for item in items
    ]


async def list_pull_commits(
    full_name: str, number: Any, *, limit: int = 100, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List commits in a pull request."""
    return await _client(client).get_list(
        _path(full_name, number, "/commits"), limit=max(1, min(250, limit))
    )


async def request_reviewers(
    full_name: str,
    number: Any,
    *,
    reviewers: list[str] | None = None,
    team_reviewers: list[str] | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Request reviews from users and/or teams."""
    people = [str(name).strip() for name in reviewers or [] if str(name).strip()]
    teams = [str(name).strip() for name in team_reviewers or [] if str(name).strip()]
    if not people and not teams:
        raise ValueError("Provide at least one reviewer or team reviewer")
    payload: dict[str, Any] = {}
    if people:
        payload["reviewers"] = people[:15]
    if teams:
        payload["team_reviewers"] = teams[:10]
    result = await _client(client).request(
        "POST", _path(full_name, number, "/requested_reviewers"), json=payload
    )
    return result if isinstance(result, dict) else {}


async def list_requested_reviewers(
    full_name: str, number: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return users and teams currently requested to review."""
    payload = await _client(client).request(
        "GET", _path(full_name, number, "/requested_reviewers")
    )
    if not isinstance(payload, dict):
        return {"users": [], "teams": []}
    return {
        "users": [str(item.get("login")) for item in payload.get("users") or [] if isinstance(item, dict)],
        "teams": [str(item.get("slug")) for item in payload.get("teams") or [] if isinstance(item, dict)],
    }


async def update_pull_branch(
    full_name: str, number: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Merge the base branch into the pull request branch (update branch)."""
    result = await _client(client).request(
        "PUT", _path(full_name, number, "/update-branch"), json={}
    )
    return result if isinstance(result, dict) else {}


async def list_check_runs_for_ref(
    full_name: str, ref: str, *, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """Return check runs for a commit ref (CI status on a pull request)."""
    cleaned = (ref or "").strip()
    if not cleaned:
        raise ValueError("ref is required")
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/commits/{cleaned}/check-runs")
    )
    if not isinstance(payload, dict):
        return []
    return [
        {
            "name": item.get("name"),
            "status": item.get("status"),
            "conclusion": item.get("conclusion"),
        }
        for item in payload.get("check_runs") or []
        if isinstance(item, dict)
    ]
