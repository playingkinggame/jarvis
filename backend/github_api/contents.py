"""GitHub Contents API: read, create, update and delete repository files."""

from __future__ import annotations

import base64
import binascii
import logging
from typing import Any
from urllib.parse import quote

from backend.github_api.client import GitHubClient, GitHubNotFound, get_client, repo_api_path

logger = logging.getLogger(__name__)

MAX_CONTENT_BYTES = 1_000_000
MAX_TEXT_PREVIEW = 200_000


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def normalize_repo_path(path: str, *, allow_empty: bool = False) -> str:
    """Validate a repository-relative path and return it without a leading slash."""
    cleaned = (path or "").strip()
    if "\x00" in cleaned or "\\" in cleaned:
        raise ValueError("Repository paths must not contain backslashes or null bytes")
    cleaned = cleaned.strip("/")
    parts = [part for part in cleaned.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise ValueError("Repository paths must not contain '.' or '..' segments")
    if not parts and not allow_empty:
        raise ValueError("A file path is required")
    return "/".join(parts)


def _content_api_path(full_name: str, path: str, *, allow_empty: bool = False) -> str:
    cleaned = normalize_repo_path(path, allow_empty=allow_empty)
    suffix = "/contents" + (f"/{quote(cleaned, safe='/')}" if cleaned else "")
    return repo_api_path(full_name, suffix)


def _decode(payload: dict[str, Any]) -> str | None:
    """Decode base64 file content, returning None for binary or oversized files."""
    if payload.get("encoding") != "base64":
        return None
    raw = payload.get("content")
    if not isinstance(raw, str) or not raw:
        return ""
    try:
        data = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError):
        return None
    if b"\x00" in data[:4096]:
        return None
    if len(data) > MAX_TEXT_PREVIEW:
        return data[:MAX_TEXT_PREVIEW].decode("utf-8", errors="replace") + "\n… [truncated]"
    return data.decode("utf-8", errors="replace")


async def get_file(
    full_name: str,
    path: str,
    *,
    ref: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Fetch one file's metadata, base64 content and decoded text."""
    params = {"ref": ref} if ref else None
    payload = await _client(client).request(
        "GET", _content_api_path(full_name, path), params=params
    )
    if not isinstance(payload, dict) or payload.get("type") == "dir":
        raise ValueError(f"{path} is not a file")
    payload["text"] = _decode(payload)
    return payload


async def get_file_text(
    full_name: str,
    path: str,
    *,
    ref: str | None = None,
    client: GitHubClient | None = None,
) -> str | None:
    """Fetch a text file, or None when it is binary/oversized."""
    payload = await get_file(full_name, path, ref=ref, client=client)
    text = payload.get("text")
    return str(text) if isinstance(text, str) else None


async def get_file_sha(
    full_name: str,
    path: str,
    *,
    ref: str | None = None,
    client: GitHubClient | None = None,
) -> str | None:
    """Return a file's blob SHA, or None when it does not exist."""
    try:
        payload = await get_file(full_name, path, ref=ref, client=client)
    except GitHubNotFound:
        return None
    sha = payload.get("sha")
    return str(sha) if sha else None


async def list_directory(
    full_name: str,
    path: str = "",
    *,
    ref: str | None = None,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List directory entries (or the repository root)."""
    params = {"ref": ref} if ref else None
    payload = await _client(client).request(
        "GET", _content_api_path(full_name, path, allow_empty=True), params=params
    )
    if isinstance(payload, dict):
        return [payload]
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


async def get_readme(
    full_name: str,
    *,
    ref: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any] | None:
    """Fetch the repository README metadata, or None when missing."""
    try:
        payload = await _client(client).request(
            "GET", repo_api_path(full_name, "/readme"), params={"ref": ref} if ref else None
        )
    except GitHubNotFound:
        return None
    if not isinstance(payload, dict):
        return None
    payload["text"] = _decode(payload)
    return payload


def _author_fields(author_name: str | None, author_email: str | None) -> dict[str, str]:
    fields: dict[str, str] = {}
    if author_name:
        fields["name"] = author_name.strip()
    if author_email:
        fields["email"] = author_email.strip()
    return fields


async def create_or_update_file(
    full_name: str,
    path: str,
    content: str | bytes,
    message: str,
    *,
    branch: str | None = None,
    sha: str | None = None,
    author_name: str | None = None,
    author_email: str | None = None,
    committer_name: str | None = None,
    committer_email: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create or update a single file through the Contents API."""
    cleaned = normalize_repo_path(path)
    data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    if len(data) > MAX_CONTENT_BYTES:
        raise ValueError(
            f"File is {len(data)} bytes; the Contents API limit is {MAX_CONTENT_BYTES} bytes. "
            "Use the Git Data API for larger files."
        )
    if not message.strip():
        raise ValueError("A commit message is required")

    resolved_sha = sha
    if resolved_sha is None:
        resolved_sha = await get_file_sha(full_name, cleaned, ref=branch, client=client)

    payload: dict[str, Any] = {
        "message": message.strip(),
        "content": base64.b64encode(data).decode("ascii"),
    }
    if resolved_sha:
        payload["sha"] = resolved_sha
    if branch:
        payload["branch"] = branch
    author = _author_fields(author_name, author_email)
    if author:
        payload["author"] = author
    committer = _author_fields(committer_name, committer_email)
    if committer:
        payload["committer"] = committer

    response = await _client(client).request(
        "PUT", _content_api_path(full_name, cleaned), json=payload
    )
    if not isinstance(response, dict):
        raise ValueError("GitHub returned an unexpected file update payload")
    return response


async def delete_file(
    full_name: str,
    path: str,
    message: str,
    *,
    sha: str | None = None,
    branch: str | None = None,
    author_name: str | None = None,
    author_email: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Delete a file (destructive: requires confirmation)."""
    cleaned = normalize_repo_path(path)
    resolved_sha = sha or await get_file_sha(full_name, cleaned, ref=branch, client=client)
    if not resolved_sha:
        raise GitHubNotFound(f"File not found: {cleaned}")
    if not message.strip():
        raise ValueError("A commit message is required")

    payload: dict[str, Any] = {"message": message.strip(), "sha": resolved_sha}
    if branch:
        payload["branch"] = branch
    author = _author_fields(author_name, author_email)
    if author:
        payload["author"] = author

    response = await _client(client).request(
        "DELETE", _content_api_path(full_name, cleaned), json=payload
    )
    if not isinstance(response, dict):
        raise ValueError("GitHub returned an unexpected file deletion payload")
    return response
