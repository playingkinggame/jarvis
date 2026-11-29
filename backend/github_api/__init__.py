"""Typed async GitHub REST API layer.

Modules are imported explicitly by callers (no eager imports here) so a single
missing optional dependency cannot break the whole package.

``client``      shared httpx client, retries, pagination, error mapping
``rate_limit``  header parsing and retry-after helpers
``repos``       repository CRUD, topics, languages, owner lookup
``contents``    read/create/update/delete files, README status
``git_data``    blobs, trees, commits and refs
``branches``    branches, tags, compare and merge
``profile``     full account intelligence snapshot

Later phases add pulls, reviews, issues, comments, Actions, releases,
collaborators, settings, search, webhooks, packages, security and app helpers.
"""

from backend.github_api.client import (
    GitHubAuthError,
    GitHubClient,
    GitHubConflict,
    GitHubError,
    GitHubNotFound,
    GitHubPermissionError,
    GitHubRateLimitError,
    GitHubValidationError,
    close_client,
    get_client,
    repo_web_url,
    validate_repo,
)

__all__ = [
    "GitHubAuthError",
    "GitHubClient",
    "GitHubConflict",
    "GitHubError",
    "GitHubNotFound",
    "GitHubPermissionError",
    "GitHubRateLimitError",
    "GitHubValidationError",
    "close_client",
    "get_client",
    "repo_web_url",
    "validate_repo",
]
