"""GitHub pull request review endpoints."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path
from backend.github_api.pulls import _number

_EVENTS = {"APPROVE", "REQUEST_CHANGES", "COMMENT"}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _reviews_path(full_name: str, number: Any, suffix: str = "") -> str:
    return repo_api_path(full_name, f"/pulls/{_number(number)}/reviews{suffix}")


def _brief_review(review: dict[str, Any]) -> dict[str, Any]:
    user = review.get("user") if isinstance(review.get("user"), dict) else {}
    return {
        "id": review.get("id"),
        "user": user.get("login"),
        "state": review.get("state"),
        "body": str(review.get("body") or "")[:4000],
        "submitted_at": review.get("submitted_at"),
        "html_url": review.get("html_url"),
    }


async def list_reviews(
    full_name: str,
    number: Any,
    *,
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List reviews on a pull request."""
    items = await _client(client).get_list(
        _reviews_path(full_name, number), limit=max(1, min(100, limit))
    )
    return [_brief_review(item) for item in items]


async def get_review(
    full_name: str, number: Any, review_id: int, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one review."""
    payload = await _client(client).request(
        "GET", _reviews_path(full_name, number, f"/{int(review_id)}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected review payload")
    return _brief_review(payload)


async def create_review(
    full_name: str,
    number: Any,
    *,
    body: str = "",
    event: str = "COMMENT",
    commit_id: str | None = None,
    comments: list[dict[str, Any]] | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Submit a review (approve, request changes or comment).

    ``comments`` entries must contain ``path`` and ``body`` and may contain
    ``line``, ``side`` or ``position``.
    """
    action = (event or "COMMENT").upper()
    if action not in _EVENTS:
        raise ValueError("event must be APPROVE, REQUEST_CHANGES or COMMENT")
    if action == "REQUEST_CHANGES" and not (body or "").strip():
        raise ValueError("A review that requests changes needs a body")
    payload: dict[str, Any] = {"event": action, "body": (body or "")[:65536]}
    if commit_id:
        payload["commit_id"] = commit_id
    if comments:
        cleaned: list[dict[str, Any]] = []
        for item in comments[:50]:
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or "").strip()
            text = str(item.get("body") or "").strip()
            if not path or not text:
                continue
            entry: dict[str, Any] = {"path": path, "body": text[:65000]}
            for key in ("line", "side", "start_line", "start_side", "position"):
                if item.get(key) is not None:
                    entry[key] = item[key]
            cleaned.append(entry)
        if cleaned:
            payload["comments"] = cleaned
    result = await _client(client).request(
        "POST", _reviews_path(full_name, number), json=payload
    )
    if not isinstance(result, dict):
        raise ValueError("GitHub did not return the created review")
    return _brief_review(result)


async def dismiss_review(
    full_name: str,
    number: Any,
    review_id: int,
    *,
    message: str,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Dismiss a review (write permission required)."""
    payload = {"message": (message or "").strip()[:65536], "event": "DISMISS"}
    result = await _client(client).request(
        "PUT", _reviews_path(full_name, number, f"/{int(review_id)}/dismissals"), json=payload
    )
    return result if isinstance(result, dict) else {}


async def list_review_comments(
    full_name: str,
    number: Any,
    *,
    limit: int = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List inline review comments on a pull request."""
    items = await _client(client).get_list(
        _reviews_path(full_name, number, "/comments"), limit=max(1, min(300, limit))
    )
    return [
        {
            "id": item.get("id"),
            "user": (item.get("user") or {}).get("login") if isinstance(item.get("user"), dict) else None,
            "path": item.get("path"),
            "line": item.get("line") or item.get("original_line"),
            "body": str(item.get("body") or "")[:4000],
            "created_at": item.get("created_at"),
        }
        for item in items
    ]


async def reply_to_review_comment(
    full_name: str,
    number: Any,
    comment_id: int,
    *,
    body: str,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Reply to an inline review comment."""
    text = (body or "").strip()
    if not text:
        raise ValueError("body is required")
    result = await _client(client).request(
        "POST",
        _reviews_path(full_name, number, f"/comments/{int(comment_id)}/replies"),
        json={"body": text[:65536]},
    )
    return result if isinstance(result, dict) else {}


async def list_review_requests(
    full_name: str, number: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return review state for the current review requests."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/pulls/{_number(number)}/reviews")
    )
    if not isinstance(payload, list):
        return {"count": 0, "states": {}}
    states: dict[str, int] = {}
    for item in payload:
        if isinstance(item, dict):
            state = str(item.get("state") or "COMMENTED")
            states[state] = states.get(state, 0) + 1
    return {"count": len(payload), "states": states}
