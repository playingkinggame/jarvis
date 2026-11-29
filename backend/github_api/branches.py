"""GitHub branches, tags, comparisons and merges."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

from backend.github_api import repos as repos_api
from backend.github_api.client import GitHubClient, get_client, repo_api_path
from backend.github_api.git_data import create_ref, delete_ref

_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")
_BAD_BRANCH_CHARS = set(" ~^:?*[\\")


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def validate_branch_name(name: str) -> str:
    """Validate a branch or tag name against git's basic rules."""
    cleaned = (name or "").strip()
    if not cleaned or cleaned.startswith("-") or cleaned.startswith("/"):
        raise ValueError("Invalid branch name")
    if cleaned.endswith("/") or cleaned.endswith(".lock") or cleaned.endswith(".."):
        raise ValueError("Invalid branch name")
    if ".." in cleaned or "@{" in cleaned or any(char in _BAD_BRANCH_CHARS for char in cleaned):
        raise ValueError("Invalid branch name")
    if not _BRANCH_RE.match(cleaned) or "//" in cleaned:
        raise ValueError("Invalid branch name")
    return cleaned


def _branch_path(full_name: str, suffix: str) -> str:
    return repo_api_path(full_name, suffix)


async def list_branches(
    full_name: str,
    *,
    limit: int = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List repository branches."""
    return await _client(client).get_list(
        _branch_path(full_name, "/branches"), limit=limit
    )


async def get_branch(
    full_name: str,
    branch: str,
    *,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Fetch one branch and its head commit."""
    cleaned = validate_branch_name(branch)
    payload = await _client(client).request(
        "GET", _branch_path(full_name, f"/branches/{quote(cleaned, safe='')}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected branch payload")
    return payload


async def create_branch(
    full_name: str,
    branch: str,
    *,
    from_branch: str | None = None,
    sha: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a branch from a commit SHA or another branch."""
    cleaned = validate_branch_name(branch)
    base_sha = sha
    if not base_sha:
        source = validate_branch_name(from_branch or "")
        base = await get_branch(full_name, source, client=client)
        commit = base.get("commit") or {}
        base_sha = str(commit.get("sha") or "")
    if not base_sha:
        raise ValueError("Could not determine the base commit for the new branch")
    return await create_ref(full_name, f"refs/heads/{cleaned}", base_sha, client=client)


async def delete_branch(
    full_name: str,
    branch: str,
    *,
    client: GitHubClient | None = None,
) -> None:
    """Delete a branch (destructive: requires confirmation)."""
    cleaned = validate_branch_name(branch)
    await delete_ref(full_name, f"refs/heads/{cleaned}", client=client)


async def list_tags(
    full_name: str,
    *,
    limit: int = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List repository tags."""
    return await _client(client).get_list(repo_api_path(full_name, "/tags"), limit=limit)


async def _default_commit_sha(full_name: str, client: GitHubClient | None) -> str:
    repo = await repos_api.get_repo(full_name, client=client)
    default_branch = str(repo.get("default_branch") or "main")
    branch = await get_branch(full_name, default_branch, client=client)
    sha = str((branch.get("commit") or {}).get("sha") or "")
    if not sha:
        raise ValueError("Could not determine the repository's head commit")
    return sha


async def create_tag(
    full_name: str,
    tag: str,
    *,
    sha: str | None = None,
    message: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a lightweight tag, or an annotated tag when a message is given."""
    cleaned = validate_branch_name(tag)
    target = sha or await _default_commit_sha(full_name, client)
    if message:
        annotated = await _client(client).request(
            "POST",
            repo_api_path(full_name, "/git/tags"),
            json={"tag": cleaned, "message": message, "object": target, "type": "commit"},
        )
        if not isinstance(annotated, dict) or not annotated.get("sha"):
            raise ValueError("GitHub did not return an annotated tag SHA")
        target = str(annotated["sha"])
    return await create_ref(full_name, f"refs/tags/{cleaned}", target, client=client)


async def delete_tag(
    full_name: str,
    tag: str,
    *,
    client: GitHubClient | None = None,
) -> None:
    """Delete a tag (destructive: requires confirmation)."""
    cleaned = validate_branch_name(tag)
    await delete_ref(full_name, f"refs/tags/{cleaned}", client=client)


async def compare_commits(
    full_name: str,
    base: str,
    head: str,
    *,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Compare two branches or SHAs."""
    base_ref = quote((base or "").strip(), safe="")
    head_ref = quote((head or "").strip(), safe="")
    if not base_ref or not head_ref:
        raise ValueError("Both base and head are required")
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/compare/{base_ref}...{head_ref}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected comparison payload")
    return payload


async def merge_branch(
    full_name: str,
    base: str,
    head: str,
    *,
    message: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Merge ``head`` into ``base`` (destructive: requires confirmation)."""
    base_ref = validate_branch_name(base)
    head_ref = validate_branch_name(head)
    payload = await _client(client).request(
        "POST",
        repo_api_path(full_name, "/merges"),
        json={"base": base_ref, "head": head_ref, "commit_message": message or ""},
    )
    if payload is None:
        return {"merged": False, "message": "Already up to date."}
    return {"merged": True, "result": payload}
