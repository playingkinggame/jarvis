"""GitHub comment endpoints shared by issues, pull requests and commits."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _comment_id(value: Any) -> int:
    try:
        comment_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Comment id must be an integer") from exc
    if comment_id < 1:
        raise ValueError("Comment id must be a positive integer")
    return comment_id


def _brief(comment: dict[str, Any]) -> dict[str, Any]:
    user = comment.get("user") if isinstance(comment.get("user"), dict) else {}
    return {
        "id": comment.get("id"),
        "user": user.get("login"),
        "body": str(comment.get("body") or "")[:8000],
        "created_at": comment.get("created_at"),
        "updated_at": comment.get("updated_at"),
        "html_url": comment.get("html_url"),
    }


async def get_comment(
    full_name: str, comment_id: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one issue or pull request comment by id."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/issues/comments/{_comment_id(comment_id)}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected comment payload")
    return _brief(payload)


async def update_comment(
    full_name: str,
    comment_id: Any,
    *,
    body: str,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Edit a comment's body."""
    text = (body or "").strip()
    if not text:
        raise ValueError("body is required")
    payload = await _client(client).request(
        "PATCH",
        repo_api_path(full_name, f"/issues/comments/{_comment_id(comment_id)}"),
        json={"body": text[:65536]},
    )
    return _brief(payload) if isinstance(payload, dict) else {}


async def delete_comment(
    full_name: str, comment_id: Any, *, client: GitHubClient | None = None
) -> None:
    """Delete a comment (destructive: requires approval)."""
    await _client(client).request(
        "DELETE", repo_api_path(full_name, f"/issues/comments/{_comment_id(comment_id)}")
    )


async def list_comments_for_repo(
    full_name: str,
    *,
    sort: str = "created",
    direction: str = "desc",
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List issue/pull request comments across the repository."""
    if sort not in {"created", "updated"}:
        raise ValueError("sort must be created or updated")
    if direction not in {"asc", "desc"}:
        raise ValueError("direction must be asc or desc")
    items = await _client(client).get_list(
        repo_api_path(full_name, "/issues/comments"),
        {"sort": sort, "direction": direction},
        limit=max(1, min(200, limit)),
    )
    return [_brief(item) for item in items]


async def list_commit_comments(
    full_name: str,
    sha: str,
    *,
    limit: int = 50,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List comments on one commit."""
    cleaned = (sha or "").strip()
    if len(cleaned) < 4:
        raise ValueError("A commit SHA is required")
    items = await _client(client).get_list(
        repo_api_path(full_name, f"/commits/{cleaned}/comments"),
        limit=max(1, min(200, limit)),
    )
    return [_brief(item) for item in items]


async def create_commit_comment(
    full_name: str,
    sha: str,
    *,
    body: str,
    path: str | None = None,
    position: int | None = None,
    line: int | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Comment on a commit, optionally on a specific file or line."""
    cleaned = (sha or "").strip()
    if len(cleaned) < 4:
        raise ValueError("A commit SHA is required")
    text = (body or "").strip()
    if not text:
        raise ValueError("body is required")
    payload: dict[str, Any] = {"body": text[:65536]}
    if path:
        payload["path"] = path
    if position is not None:
        payload["position"] = int(position)
    if line is not None:
        payload["line"] = int(line)
    result = await _client(client).request(
        "POST", repo_api_path(full_name, f"/commits/{cleaned}/comments"), json=payload
    )
    return _brief(result) if isinstance(result, dict) else {}


async def delete_commit_comment(
    full_name: str, comment_id: Any, *, client: GitHubClient | None = None
) -> None:
    """Delete a commit comment (destructive: requires approval)."""
    await _client(client).request(
        "DELETE", repo_api_path(full_name, f"/comments/{_comment_id(comment_id)}")
    )
