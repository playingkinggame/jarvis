"""Profile intelligence: a complete snapshot of a GitHub account.

The collector fans out across REST endpoints, tolerates missing scopes, and
never returns secret material: SSH/GPG key bodies, tokens and app secrets are
deliberately omitted.  Expensive checks (README, security alerts) are capped so
the call stays within rate limits; every cap is reported in ``warnings``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, TypeVar
from urllib.parse import quote

from backend.github_api import contents as contents_api
from backend.github_api import repos as repos_api
from backend.github_api.client import GitHubClient, GitHubError, GitHubNotFound, get_client

logger = logging.getLogger(__name__)

T = TypeVar("T")

PINNED_QUERY = """
query($login: String!) {
  user(login: $login) {
    pinnedItems(first: 6, types: [REPOSITORY]) {
      nodes {
        ... on Repository {
          nameWithOwner
          description
          url
          stargazerCount
          primaryLanguage { name }
        }
      }
    }
  }
}
"""

_PACKAGE_TYPES = ("container", "npm", "maven", "rubygems", "nuget")


async def _safe(
    label: str,
    awaitable: Awaitable[T],
    default: T,
    warnings: list[str],
) -> T:
    """Await an optional endpoint, recording a short warning on failure."""
    try:
        return await awaitable
    except GitHubError as exc:
        warnings.append(f"{label}: {exc}")
        return default
    except Exception as exc:  # pragma: no cover - defensive around third-party data
        warnings.append(f"{label}: {type(exc).__name__}")
        return default


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _compact_repo(repo: dict[str, Any]) -> dict[str, Any]:
    return {
        "full_name": repo.get("full_name"),
        "name": repo.get("name"),
        "private": bool(repo.get("private")),
        "fork": bool(repo.get("fork")),
        "archived": bool(repo.get("archived")),
        "description": repo.get("description") or "",
        "language": repo.get("language"),
        "topics": list(repo.get("topics") or []),
        "stars": int(repo.get("stargazers_count") or 0),
        "forks": int(repo.get("forks_count") or 0),
        "open_issues": int(repo.get("open_issues_count") or 0),
        "size_kb": int(repo.get("size") or 0),
        "default_branch": repo.get("default_branch") or "main",
        "html_url": repo.get("html_url") or "",
        "pushed_at": repo.get("pushed_at"),
        "created_at": repo.get("created_at"),
        "license": (repo.get("license") or {}).get("spdx_id") if isinstance(repo.get("license"), dict) else None,
    }


async def _languages_for(
    client: GitHubClient,
    full_name: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, int]:
    async with semaphore:
        try:
            return await repos_api.get_languages(full_name, client=client)
        except GitHubError:
            return {}


async def _collect_languages(
    client: GitHubClient,
    repos: list[dict[str, Any]],
    warnings: list[str],
) -> tuple[list[dict[str, Any]], int]:
    """Aggregate language bytes for a capped set of repositories."""
    candidates = [repo for repo in repos if not repo.get("fork") and repo.get("full_name")]
    candidates.sort(key=lambda repo: int(repo.get("size") or 0), reverse=True)
    capped = candidates[:60]
    if len(candidates) > len(capped):
        warnings.append(
            f"languages: sampled the {len(capped)} largest of {len(candidates)} repositories"
        )
    semaphore = asyncio.Semaphore(6)
    results = await asyncio.gather(
        *(_languages_for(client, str(repo["full_name"]), semaphore) for repo in capped)
    )
    totals: dict[str, int] = {}
    for mapping in results:
        for language, count in mapping.items():
            totals[language] = totals.get(language, 0) + int(count)
    if not totals:
        for repo in capped:
            language = repo.get("language")
            if language:
                totals[str(language)] = totals.get(str(language), 0) + 1
    grand_total = sum(totals.values()) or 1
    languages = [
        {"name": name, "bytes": value, "percent": round(value * 100 / grand_total, 1)}
        for name, value in sorted(totals.items(), key=lambda item: item[1], reverse=True)
    ]
    return languages, len(capped)


async def _readme_missing(
    client: GitHubClient,
    repos: list[dict[str, Any]],
    semaphore: asyncio.Semaphore,
) -> bool | None:
    async with semaphore:
        try:
            readme = await contents_api.get_readme(str(repos["full_name"]), client=client)
            return readme is None
        except GitHubError:
            return None


async def _collect_readme_health(
    client: GitHubClient,
    repos: list[dict[str, Any]],
    *,
    limit: int,
    warnings: list[str],
) -> list[str]:
    candidates = [
        repo
        for repo in repos
        if not repo.get("fork") and not repo.get("archived") and repo.get("full_name")
    ][:limit]
    if not candidates:
        return []
    semaphore = asyncio.Semaphore(6)
    statuses = await asyncio.gather(
        *(_readme_missing(client, repo, semaphore) for repo in candidates)
    )
    missing = [
        str(repo["full_name"])
        for repo, missing_readme in zip(candidates, statuses)
        if missing_readme is True
    ]
    if any(status is None for status in statuses):
        warnings.append("readme check: some repositories could not be inspected")
    return missing


async def _alert_count(
    client: GitHubClient,
    path: str,
) -> int | None:
    try:
        return await client.count(path)
    except GitHubNotFound:
        return 0
    except GitHubError:
        return None


async def _collect_security(
    client: GitHubClient,
    repos: list[dict[str, Any]],
    *,
    limit: int,
    warnings: list[str],
) -> dict[str, Any]:
    candidates = [
        repo
        for repo in repos
        if not repo.get("fork") and not repo.get("archived") and repo.get("full_name")
    ][:limit]
    if not candidates:
        return {"repos_checked": 0, "dependabot_open": 0, "code_scanning_open": 0, "secret_scanning_open": 0}

    totals = {"dependabot_open": 0, "code_scanning_open": 0, "secret_scanning_open": 0}
    unavailable = 0
    for repo in candidates:
        full_name = str(repo["full_name"])
        checks = {
            "dependabot_open": f"/repos/{full_name}/dependabot/alerts?state=open",
            "code_scanning_open": f"/repos/{full_name}/code-scanning/alerts?state=open",
            "secret_scanning_open": f"/repos/{full_name}/secret-scanning/alerts?state=open",
        }
        counts = await asyncio.gather(
            *(asyncio.wait_for(_alert_count(client, path), timeout=20) for path in checks.values())
        )
        for key, count in zip(checks, counts):
            if count is None:
                unavailable += 1
            else:
                totals[key] += count
    if unavailable:
        warnings.append(
            "security: some alert endpoints were unavailable; add security_events scope to see them"
        )
    totals["repos_checked"] = len(candidates)
    totals["unavailable_endpoints"] = unavailable
    return totals


async def _pinned_repos(
    client: GitHubClient, login: str, repos: list[dict[str, Any]], warnings: list[str]
) -> tuple[list[dict[str, Any]], str]:
    try:
        data = await client.graphql(PINNED_QUERY, {"login": login})
        nodes = (((data.get("user") or {}).get("pinnedItems") or {}).get("nodes")) or []
        pinned = [
            {
                "full_name": node.get("nameWithOwner"),
                "description": node.get("description") or "",
                "html_url": node.get("url"),
                "stars": int(node.get("stargazerCount") or 0),
                "language": (node.get("primaryLanguage") or {}).get("name"),
            }
            for node in nodes
            if isinstance(node, dict) and node.get("nameWithOwner")
        ]
        if pinned:
            return pinned, "graphql"
    except GitHubError as exc:
        warnings.append(f"pinned repositories: {exc}")
    top = sorted(repos, key=lambda repo: int(repo.get("stargazers_count") or 0), reverse=True)[:6]
    return [
        {
            "full_name": repo.get("full_name"),
            "description": repo.get("description") or "",
            "html_url": repo.get("html_url"),
            "stars": int(repo.get("stargazers_count") or 0),
            "language": repo.get("language"),
        }
        for repo in top
    ], "top-starred"


async def _collect_packages(client: GitHubClient, warnings: list[str]) -> list[dict[str, Any]]:
    packages: list[dict[str, Any]] = []
    for package_type in _PACKAGE_TYPES:
        try:
            items = await client.get_list(
                "/user/packages",
                {"package_type": package_type},
                per_page=50,
                limit=50,
            )
            for item in items:
                packages.append(
                    {
                        "name": item.get("name"),
                        "type": item.get("package_type") or package_type,
                        "visibility": item.get("visibility"),
                    }
                )
        except GitHubError as exc:
            warnings.append(f"packages ({package_type}): {exc}")
    return packages


async def fetch_profile(
    username: str | None = None,
    *,
    client: GitHubClient | None = None,
    include_checks: bool = True,
    readme_check_limit: int = 25,
    security_check_limit: int = 10,
) -> dict[str, Any]:
    """Collect a full profile snapshot for the owner (or a public user).

    Args:
        username: Target login; defaults to the authenticated user.
        client: Optional client (tests inject a mock transport).
        include_checks: Run README and security-alert checks.
        readme_check_limit: Maximum repositories inspected for a README.
        security_check_limit: Maximum repositories inspected for alerts.

    Returns:
        A JSON-serializable profile dictionary.  All failures are recorded in
        ``warnings`` instead of aborting the whole snapshot.
    """
    api = client or get_client()
    auth_user = await repos_api.get_authenticated_user(client=api)
    auth_login = str(auth_user.get("login") or "")
    login = (username or auth_login).strip()
    is_self = login.lower() == auth_login.lower()
    user = auth_user if is_self else await repos_api.get_user(login, client=api)

    warnings: list[str] = []
    login_quoted = quote(login, safe="")

    repo_task = (
        repos_api.list_repos(visibility="all", affiliation="owner", limit=300, client=api)
        if is_self
        else repos_api.list_user_repos(login, limit=100, client=api)
    )
    tasks = [
        _safe("organizations", api.get_list("/user/orgs", limit=100), [], warnings)
        if is_self
        else _safe("organizations", api.get_list(f"/users/{login_quoted}/orgs", limit=100), [], warnings),
        _safe("teams", api.get_list("/user/teams", limit=100), [], warnings) if is_self else asyncio.sleep(0, result=[]),
        _safe(
            "repositories",
            repo_task,
            [],
            warnings,
        ),
        _safe(
            "gists",
            api.get_list(f"/users/{login_quoted}/gists", limit=100),
            [],
            warnings,
        ),
        _safe(
            "activity",
            api.get_list(f"/users/{login_quoted}/events/public", limit=30),
            [],
            warnings,
        ),
        _safe(
            "social accounts",
            api.get_list(f"/users/{login_quoted}/social_accounts", limit=20),
            [],
            warnings,
        ),
        _safe(
            "stars given",
            api.count("/user/starred" if is_self else f"/users/{login_quoted}/starred"),
            0,
            warnings,
        ),
        _safe("ssh keys", api.get_list("/user/keys", limit=50), [], warnings) if is_self else asyncio.sleep(0, result=[]),
        _safe("gpg keys", api.get_list("/user/gpg_keys", limit=50), [], warnings) if is_self else asyncio.sleep(0, result=[]),
        _safe("apps", api.get_list("/user/installations", limit=50), [], warnings) if is_self else asyncio.sleep(0, result=[]),
    ]
    (
        orgs,
        teams,
        raw_repos,
        gists,
        events,
        social,
        stars_given,
        ssh_keys,
        gpg_keys,
        installations,
    ) = await asyncio.gather(*tasks)

    repos = [repo for repo in raw_repos if isinstance(repo, dict)]
    languages, language_repo_count = await _collect_languages(api, repos, warnings)

    topic_counts: dict[str, int] = {}
    for repo in repos:
        for topic in repo.get("topics") or []:
            key = str(topic)
            topic_counts[key] = topic_counts.get(key, 0) + 1

    now = datetime.now(timezone.utc)
    stale_cutoff = now - timedelta(days=180)
    stale: list[dict[str, Any]] = []
    for repo in repos:
        pushed = _parse_iso(repo.get("pushed_at"))
        if pushed and not repo.get("archived") and pushed < stale_cutoff:
            stale.append(
                {
                    "full_name": repo.get("full_name"),
                    "pushed_at": repo.get("pushed_at"),
                    "days_stale": (now - pushed).days,
                }
            )
    stale.sort(key=lambda item: item["days_stale"], reverse=True)

    missing_license = [
        str(repo.get("full_name"))
        for repo in repos
        if not repo.get("fork")
        and not repo.get("archived")
        and not ((repo.get("license") or {}) if isinstance(repo.get("license"), dict) else {})
    ]

    missing_readme: list[str] = []
    security: dict[str, Any] = {}
    if include_checks:
        missing_readme = await _collect_readme_health(
            api, repos, limit=readme_check_limit, warnings=warnings
        )
        security = await _collect_security(
            api, repos, limit=security_check_limit, warnings=warnings
        )

    pinned, pinned_source = await _pinned_repos(api, login, repos, warnings)

    since = (now - timedelta(days=365)).strftime("%Y-%m-%d")
    commits_last_year: int | None = None
    try:
        search = await api.request(
            "GET",
            "/search/commits",
            params={"q": f"author:{login} committer-date:>={since}", "per_page": 1},
        )
        if isinstance(search, dict):
            value = search.get("total_count")
            commits_last_year = int(value) if isinstance(value, (int, float)) else None
    except GitHubError as exc:
        warnings.append(f"commit search: {exc}")

    compact_repos = [_compact_repo(repo) for repo in repos[:100]]
    if len(repos) > len(compact_repos):
        warnings.append(f"repositories: showing {len(compact_repos)} of {len(repos)} in the list")

    recent_activity = [
        {
            "type": event.get("type"),
            "repo": (event.get("repo") or {}).get("name"),
            "created_at": event.get("created_at"),
            "action": (event.get("payload") or {}).get("action")
            if isinstance(event.get("payload"), dict)
            else None,
        }
        for event in events[:25]
        if isinstance(event, dict)
    ]

    activity_counts: dict[str, int] = {}
    for event in recent_activity:
        kind = str(event.get("type") or "Unknown")
        activity_counts[kind] = activity_counts.get(kind, 0) + 1

    most_active = sorted(
        [repo for repo in repos if repo.get("full_name")],
        key=lambda repo: repo.get("pushed_at") or "",
        reverse=True,
    )[:8]

    return {
        "username": login,
        "is_self": is_self,
        "fetched_at": now.isoformat(),
        "name": user.get("name") or login,
        "bio": user.get("bio") or "",
        "company": user.get("company"),
        "location": user.get("location"),
        "blog": user.get("blog"),
        "email": user.get("email"),
        "twitter_username": user.get("twitter_username"),
        "avatar_url": user.get("avatar_url"),
        "html_url": user.get("html_url"),
        "created_at": user.get("created_at"),
        "updated_at": user.get("updated_at"),
        "followers": int(user.get("followers") or 0),
        "following": int(user.get("following") or 0),
        "public_repos": int(user.get("public_repos") or 0),
        "public_gists": int(user.get("public_gists") or 0),
        "private_repos": int(user.get("total_private_repos") or user.get("owned_private_repos") or 0),
        "counts": {
            "repositories": len(repos),
            "private": sum(1 for repo in repos if repo.get("private")),
            "forks": sum(1 for repo in repos if repo.get("fork")),
            "archived": sum(1 for repo in repos if repo.get("archived")),
            "stars_received": sum(int(repo.get("stargazers_count") or 0) for repo in repos),
            "stars_given": int(stars_given or 0),
            "gists": len(gists),
            "organizations": len(orgs),
            "teams": len(teams),
        },
        "languages": languages,
        "language_repos_sampled": language_repo_count,
        "topics": [
            {"name": name, "repos": count}
            for name, count in sorted(topic_counts.items(), key=lambda item: item[1], reverse=True)[:40]
        ],
        "repositories": compact_repos,
        "organizations": [
            {"login": org.get("login"), "description": org.get("description"), "url": org.get("url")}
            for org in orgs
        ],
        "teams": [
            {
                "name": team.get("name"),
                "slug": team.get("slug"),
                "organization": (team.get("organization") or {}).get("login"),
                "permission": team.get("permission"),
            }
            for team in teams
        ],
        "pinned": pinned,
        "pinned_source": pinned_source,
        "gists": [
            {
                "id": gist.get("id"),
                "description": gist.get("description"),
                "files": len(gist.get("files") or {}),
                "public": bool(gist.get("public")),
                "html_url": gist.get("html_url"),
                "updated_at": gist.get("updated_at"),
            }
            for gist in gists[:50]
        ],
        "packages": await _collect_packages(api, warnings) if is_self else [],
        "ssh_keys": [
            {
                "id": key.get("id"),
                "title": key.get("title"),
                "type": key.get("type"),
                "created_at": key.get("created_at"),
            }
            for key in ssh_keys
        ],
        "gpg_keys": [
            {
                "id": key.get("id"),
                "name": key.get("name"),
                "emails": [email.get("email") for email in key.get("emails") or [] if isinstance(email, dict)],
                "created_at": key.get("created_at"),
            }
            for key in gpg_keys
        ],
        "apps": [
            {
                "slug": install.get("app_slug"),
                "app_id": install.get("app_id"),
                "repository_selection": install.get("repository_selection"),
                "created_at": install.get("created_at"),
            }
            for install in installations
        ],
        "personal_access_tokens": [],
        "social_accounts": [
            {"provider": account.get("provider"), "url": account.get("url")}
            for account in social
        ],
        "contributions": {
            "commits_last_year": commits_last_year,
            "public_events_recent": len(recent_activity),
            "activity_by_type": activity_counts,
        },
        "recent_activity": recent_activity,
        "most_active_repos": [_compact_repo(repo) for repo in most_active],
        "stale_repos": stale[:25],
        "repos_without_license": missing_license[:40],
        "repos_without_readme": missing_readme,
        "security": security,
        "warnings": warnings[:15],
    }
