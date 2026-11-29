"""GitHub Git Data API: blobs, trees, commits and refs."""

from __future__ import annotations

import base64
import re
from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path

_REF_RE = re.compile(r"^refs/(heads|tags)/[^\s~^:?*\\]+$")


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def validate_ref(ref: str) -> str:
    """Validate a full git ref such as ``refs/heads/main``."""
    cleaned = (ref or "").strip()
    if not _REF_RE.match(cleaned) or ".." in cleaned or "@{" in cleaned:
        raise ValueError("Invalid git ref. Expected refs/heads/<name> or refs/tags/<name>.")
    return cleaned


def _author(author_name: str | None, author_email: str | None) -> dict[str, str] | None:
    if not author_name and not author_email:
        return None
    return {"name": (author_name or "").strip(), "email": (author_email or "").strip()}


async def create_blob(
    full_name: str,
    content: str | bytes,
    *,
    encoding: str = "utf-8",
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a blob and return its SHA."""
    if encoding not in {"utf-8", "base64"}:
        raise ValueError("encoding must be 'utf-8' or 'base64'")
    if encoding == "base64" and isinstance(content, bytes):
        raw = base64.b64encode(content).decode("ascii")
        payload_encoding = "base64"
    elif encoding == "base64":
        raw = content
        payload_encoding = "base64"
    elif isinstance(content, bytes):
        raw = base64.b64encode(content).decode("ascii")
        payload_encoding = "base64"
    else:
        raw = content
        payload_encoding = "utf-8"
    payload = await _client(client).request(
        "POST",
        repo_api_path(full_name, "/git/blobs"),
        json={"content": raw, "encoding": payload_encoding},
    )
    if not isinstance(payload, dict) or not payload.get("sha"):
        raise ValueError("GitHub did not return a blob SHA")
    return payload


async def get_blob(
    full_name: str, sha: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch blob metadata and content."""
    payload = await _client(client).request("GET", repo_api_path(full_name, f"/git/blobs/{sha}"))
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected blob payload")
    return payload


async def get_tree(
    full_name: str,
    tree_sha: str,
    *,
    recursive: bool = True,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Fetch a tree, optionally recursively."""
    params = {"recursive": "1"} if recursive else None
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/git/trees/{tree_sha}"), params=params
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected tree payload")
    return payload


async def create_tree(
    full_name: str,
    items: list[dict[str, Any]],
    *,
    base_tree: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a tree from blob/content entries and return its SHA."""
    if not items:
        raise ValueError("At least one tree item is required")
    cleaned: list[dict[str, Any]] = []
    for item in items:
        path = str(item.get("path") or "").strip().strip("/")
        if not path or ".." in path.split("/") or "\\" in path:
            raise ValueError(f"Invalid tree path: {path!r}")
        entry: dict[str, Any] = {
            "path": path,
            "mode": str(item.get("mode") or "100644"),
            "type": str(item.get("type") or "blob"),
        }
        if "sha" in item:
            entry["sha"] = str(item["sha"])
        elif "content" in item:
            entry["content"] = str(item["content"])
        else:
            raise ValueError(f"Tree item {path} needs a sha or content")
        cleaned.append(entry)

    payload: dict[str, Any] = {"tree": cleaned}
    if base_tree:
        payload["base_tree"] = base_tree
    response = await _client(client).request(
        "POST", repo_api_path(full_name, "/git/trees"), json=payload
    )
    if not isinstance(response, dict) or not response.get("sha"):
        raise ValueError("GitHub did not return a tree SHA")
    return response


async def create_commit(
    full_name: str,
    message: str,
    tree_sha: str,
    parents: list[str],
    *,
    author_name: str | None = None,
    author_email: str | None = None,
    committer_name: str | None = None,
    committer_email: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a commit object."""
    if not message.strip():
        raise ValueError("A commit message is required")
    if not parents:
        raise ValueError("At least one parent commit is required")
    payload: dict[str, Any] = {
        "message": message.strip(),
        "tree": tree_sha,
        "parents": parents,
    }
    author = _author(author_name, author_email)
    committer = _author(committer_name, committer_email)
    if author:
        payload["author"] = author
    if committer:
        payload["committer"] = committer
    response = await _client(client).request(
        "POST", repo_api_path(full_name, "/git/commits"), json=payload
    )
    if not isinstance(response, dict) or not response.get("sha"):
        raise ValueError("GitHub did not return a commit SHA")
    return response


async def get_commit(
    full_name: str,
    sha: str,
    *,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Fetch a commit by SHA or branch name."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/commits/{sha}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected commit payload")
    return payload


async def list_commits(
    full_name: str,
    *,
    sha: str | None = None,
    path: str | None = None,
    since: str | None = None,
    until: str | None = None,
    per_page: int = 50,
    limit: int | None = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List commits with optional path and date filters."""
    params: dict[str, Any] = {}
    if sha:
        params["sha"] = sha
    if path:
        params["path"] = path
    if since:
        params["since"] = since
    if until:
        params["until"] = until
    return await _client(client).get_list(
        repo_api_path(full_name, "/commits"), params, per_page=per_page, limit=limit
    )


async def get_ref(
    full_name: str, ref: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch a single git ref."""
    cleaned = validate_ref(ref)
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/git/ref/{cleaned}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected ref payload")
    return payload


async def create_ref(
    full_name: str, ref: str, sha: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Create a new git ref."""
    cleaned = validate_ref(ref)
    if not sha:
        raise ValueError("A commit SHA is required")
    payload = await _client(client).request(
        "POST",
        repo_api_path(full_name, "/git/refs"),
        json={"ref": cleaned, "sha": sha},
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected ref payload")
    return payload


async def update_ref(
    full_name: str,
    ref: str,
    sha: str,
    *,
    force: bool = False,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Move a ref. Force updates are never used by GitPilot tools."""
    if force:
        raise ValueError("Force-updating refs is disabled in GitPilot AI")
    cleaned = validate_ref(ref)
    payload = await _client(client).request(
        "PATCH",
        repo_api_path(full_name, f"/git/refs/{cleaned}"),
        json={"sha": sha, "force": False},
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected ref payload")
    return payload


async def delete_ref(
    full_name: str, ref: str, *, client: GitHubClient | None = None
) -> None:
    """Delete a git ref (destructive: requires confirmation)."""
    cleaned = validate_ref(ref)
    await _client(client).request("DELETE", repo_api_path(full_name, f"/git/refs/{cleaned}"))
