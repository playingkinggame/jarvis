"""GitHub repository endpoints: create, read, update, delete and topics."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from backend.github_api.client import (
    GitHubClient,
    get_client,
    repo_api_path,
    validate_repo,
    validate_repo_name,
)

_UPDATABLE_FIELDS = {
    "name",
    "description",
    "homepage",
    "private",
    "visibility",
    "has_issues",
    "has_wiki",
    "has_projects",
    "has_downloads",
    "is_template",
    "default_branch",
    "archived",
    "allow_squash_merge",
    "allow_merge_commit",
    "allow_rebase_merge",
    "delete_branch_on_merge",
    "web_commit_signoff_required",
}


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


async def list_repos(
    *,
    visibility: str = "all",
    affiliation: str = "owner",
    sort: str = "updated",
    per_page: int = 100,
    limit: int | None = 300,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List the authenticated user's repositories (private included)."""
    if visibility not in {"all", "public", "private"}:
        raise ValueError("visibility must be 'all', 'public' or 'private'")
    if sort not in {"created", "updated", "pushed", "full_name"}:
        raise ValueError("sort must be created, updated, pushed or full_name")
    params = {
        "visibility": visibility,
        "affiliation": affiliation,
        "sort": sort,
        "direction": "desc",
    }
    return await _client(client).get_list("/user/repos", params, per_page=per_page, limit=limit)


async def list_user_repos(
    username: str,
    *,
    per_page: int = 100,
    limit: int | None = 100,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List a user's public repositories."""
    login = quote((username or "").strip(), safe="")
    if not login:
        raise ValueError("username is required")
    return await _client(client).get_list(
        f"/users/{login}/repos", {"type": "owner", "sort": "updated"}, per_page=per_page, limit=limit
    )


async def get_repo(full_name: str, *, client: GitHubClient | None = None) -> dict[str, Any]:
    """Fetch one repository."""
    repo = await _client(client).request("GET", repo_api_path(full_name))
    if not isinstance(repo, dict):
        raise ValueError("GitHub returned an unexpected repository payload")
    return repo


async def repo_exists(full_name: str, *, client: GitHubClient | None = None) -> bool:
    """Return True when the repository exists and is visible to the token."""
    try:
        response = await _client(client).request_raw("GET", repo_api_path(full_name), allow_404=True)
        return response.status_code == 200
    except ValueError:
        return False


async def create_repo(
    name: str,
    *,
    description: str = "",
    private: bool = True,
    homepage: str | None = None,
    topics: list[str] | None = None,
    has_issues: bool = True,
    has_wiki: bool = False,
    has_projects: bool = False,
    auto_init: bool = False,
    gitignore_template: str | None = None,
    license_template: str | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Create a repository for the authenticated user and set its topics."""
    repo_name = validate_repo_name(name)
    payload: dict[str, Any] = {
        "name": repo_name,
        "description": (description or "")[:350],
        "private": bool(private),
        "has_issues": bool(has_issues),
        "has_wiki": bool(has_wiki),
        "has_projects": bool(has_projects),
        "auto_init": bool(auto_init),
    }
    if homepage:
        payload["homepage"] = homepage
    if auto_init and gitignore_template:
        payload["gitignore_template"] = gitignore_template
    if auto_init and license_template:
        payload["license_template"] = license_template

    repo = await _client(client).request("POST", "/user/repos", json=payload)
    if not isinstance(repo, dict) or not repo.get("full_name"):
        raise ValueError("GitHub did not return the created repository")
    if topics:
        await set_topics(repo["full_name"], topics, client=client)
    return repo


async def update_repo(
    full_name: str,
    *,
    client: GitHubClient | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Update repository settings. Unknown fields are rejected."""
    unknown = set(fields) - _UPDATABLE_FIELDS
    if unknown:
        raise ValueError(f"Unsupported repository fields: {', '.join(sorted(unknown))}")
    if "private" in fields and "visibility" in fields:
        fields.pop("private")
    topics = fields.pop("topics", None)
    repo = await _client(client).request(
        "PATCH", repo_api_path(full_name), json={key: value for key, value in fields.items() if value is not None}
    )
    if topics is not None:
        await set_topics(full_name, topics, client=client)
    if not isinstance(repo, dict):
        raise ValueError("GitHub returned an unexpected update payload")
    return repo


async def change_visibility(
    full_name: str,
    *,
    private: bool,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Change repository visibility (destructive: requires confirmation)."""
    return await update_repo(full_name, client=client, visibility="private" if private else "public")


async def delete_repo(full_name: str, *, client: GitHubClient | None = None) -> None:
    """Delete a repository permanently (destructive: requires confirmation)."""
    await _client(client).request("DELETE", repo_api_path(full_name))


async def get_topics(full_name: str, *, client: GitHubClient | None = None) -> list[str]:
    """Return repository topics."""
    payload = await _client(client).request("GET", repo_api_path(full_name, "/topics"))
    if isinstance(payload, dict) and isinstance(payload.get("names"), list):
        return [str(name) for name in payload["names"]]
    return []


def sanitize_topics(topics: list[str], *, limit: int = 20) -> list[str]:
    """Normalize topics to GitHub's lowercase hyphenated format."""
    cleaned: list[str] = []
    for topic in topics or []:
        value = str(topic).strip().lower().replace(" ", "-")
        value = "".join(char for char in value if char.isalnum() or char in "-._")
        value = value.strip("-._")
        if value and value not in cleaned:
            cleaned.append(value[:50])
        if len(cleaned) >= limit:
            break
    return cleaned


async def set_topics(
    full_name: str,
    topics: list[str],
    *,
    client: GitHubClient | None = None,
) -> list[str]:
    """Replace repository topics."""
    names = sanitize_topics(topics)
    payload = await _client(client).request(
        "PUT", repo_api_path(full_name, "/topics"), json={"names": names}
    )
    if isinstance(payload, dict) and isinstance(payload.get("names"), list):
        return [str(name) for name in payload["names"]]
    return names


async def get_languages(full_name: str, *, client: GitHubClient | None = None) -> dict[str, int]:
    """Return language byte counts for a repository."""
    payload = await _client(client).request("GET", repo_api_path(full_name, "/languages"))
    if not isinstance(payload, dict):
        return {}
    return {str(key): int(value) for key, value in payload.items() if isinstance(value, (int, float))}


async def get_authenticated_user(*, client: GitHubClient | None = None) -> dict[str, Any]:
    """Return the authenticated user's profile."""
    payload = await _client(client).request("GET", "/user")
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected user payload")
    return payload


async def get_user(username: str, *, client: GitHubClient | None = None) -> dict[str, Any]:
    """Return a public user profile."""
    login = quote((username or "").strip(), safe="")
    if not login:
        raise ValueError("username is required")
    payload = await _client(client).request("GET", f"/users/{login}")
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected user payload")
    return payload


async def list_orgs(*, client: GitHubClient | None = None) -> list[dict[str, Any]]:
    """List organizations the authenticated user belongs to."""
    return await _client(client).get_list("/user/orgs", limit=100)


async def list_repo_contributors(
    full_name: str, *, limit: int = 30, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List top contributors for a repository."""
    return await _client(client).get_list(
        repo_api_path(full_name, "/contributors"), limit=limit
    )
