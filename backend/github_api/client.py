"""Shared async GitHub REST client.

One client instance is reused by every GitHub tool.  It owns authentication,
pagination, retries with ``Retry-After`` support, rate-limit tracking and the
mapping of HTTP failures into actionable exceptions that name the missing
scope or permission.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Mapping
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import httpx

from backend.config import GITHUB_REQUEST_TIMEOUT_SECONDS, get_settings
from backend.github_api.rate_limit import (
    RateLimitInfo,
    parse_rate_limit,
    parse_retry_after,
    reset_description,
)
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

BASE_URL = "https://api.github.com"
GRAPHQL_URL = "https://api.github.com/graphql"
USER_AGENT = "GitPilot-AI/0.1"

_RETRY_STATUSES = {429, 502, 503, 504}
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


class GitHubError(RuntimeError):
    """Base class for GitHub API failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        scope: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.scope = scope


class GitHubAuthError(GitHubError):
    """The token is missing, invalid or expired."""


class GitHubPermissionError(GitHubError):
    """The token lacks a scope or fine-grained permission."""


class GitHubNotFound(GitHubError):
    """The resource does not exist or is not visible to this token."""


class GitHubRateLimitError(GitHubError):
    """GitHub's primary or secondary rate limit is exhausted."""


class GitHubValidationError(GitHubError):
    """GitHub rejected the request payload (HTTP 422)."""


class GitHubConflict(GitHubError):
    """The request conflicts with the repository state (HTTP 409)."""


def validate_repo(full_name: str) -> str:
    """Validate and normalize an ``owner/name`` repository identifier."""
    cleaned = (full_name or "").strip().strip("/")
    if not _REPO_RE.match(cleaned) or any(part in {".", ".."} for part in cleaned.split("/")):
        raise ValueError(f"Invalid repository name: {full_name!r}. Expected 'owner/repo'.")
    return cleaned


def validate_repo_name(name: str) -> str:
    """Validate a new repository name (no owner component)."""
    cleaned = (name or "").strip()
    if not _REPO_NAME_RE.match(cleaned) or cleaned in {".", ".."}:
        raise ValueError(
            "Invalid repository name. Use 1-100 letters, digits, dots, hyphens or underscores."
        )
    return cleaned


def repo_api_path(full_name: str, suffix: str = "") -> str:
    """Build a safe ``/repos/{owner}/{repo}`` API path."""
    owner, name = validate_repo(full_name).split("/", 1)
    return f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}{suffix}"


def repo_web_url(full_name: str) -> str:
    """Return the browser URL for a repository."""
    owner, name = validate_repo(full_name).split("/", 1)
    return f"https://github.com/{owner}/{name}"


def _scope_hint(method: str, path: str, response: httpx.Response) -> str:
    """Infer the scope a failed request needed."""
    accepted = response.headers.get("x-accepted-oauth-scopes", "").strip()
    if accepted:
        return accepted
    lowered = path.lower()
    if "/actions/" in lowered or lowered.endswith("/actions"):
        return "workflow"
    if "/packages" in lowered:
        return "read:packages"
    if "/teams" in lowered or "/orgs" in lowered:
        return "read:org"
    if "security" in lowered or "dependabot" in lowered or "secret-scanning" in lowered:
        return "security_events"
    if "/users/" in lowered or "/user" in lowered:
        return "read:user"
    if method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
        return "repo"
    return "repo"


def _error_message(response: httpx.Response) -> str:
    """Extract a compact, safe error message from a GitHub response."""
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "").strip()[:300] or response.reason_phrase
    if isinstance(payload, dict):
        message = str(payload.get("message") or response.reason_phrase)
        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            details: list[str] = []
            for item in errors[:3]:
                if isinstance(item, dict):
                    field = item.get("field") or item.get("resource") or ""
                    code = item.get("code") or item.get("message") or ""
                    details.append(f"{field}: {code}".strip(": "))
                elif isinstance(item, str):
                    details.append(item)
            if details:
                message = f"{message} ({'; '.join(details)})"
        return redact_secrets(message)[:500]
    return response.reason_phrase


class GitHubClient:
    """Async GitHub API client bound to one token."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = GITHUB_REQUEST_TIMEOUT_SECONDS,
        max_retries: int = 2,
    ) -> None:
        settings = get_settings()
        self.token = (token if token is not None else settings.github_token).strip()
        self.base_url = base_url.rstrip("/")
        self._max_retries = max(0, max_retries)
        self.rate_limit = RateLimitInfo()

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": USER_AGENT,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )

    async def __aenter__(self) -> "GitHubClient":
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._http.aclose()

    def _require_token(self) -> None:
        if not self.token:
            raise GitHubAuthError(
                "GITHUB_TOKEN is not configured. Add a token to .env and restart the server."
            )

    def _raise_for_response(self, response: httpx.Response, method: str, path: str) -> None:
        """Map a non-success response to a specific exception."""
        status = response.status_code
        if status < 400:
            return
        message = _error_message(response)
        if status == 401:
            raise GitHubAuthError(
                "GitHub rejected the token (HTTP 401). Check that GITHUB_TOKEN is valid and not expired.",
                status_code=status,
            )
        if status == 403:
            info = parse_rate_limit(response.headers)
            if info.exhausted or "rate limit" in message.lower():
                raise GitHubRateLimitError(
                    f"GitHub rate limit reached ({reset_description(info)}). Try again later.",
                    status_code=status,
                )
            scope = _scope_hint(method, path, response)
            raise GitHubPermissionError(
                f"Missing GitHub permission or scope '{scope}'. {message}",
                status_code=status,
                scope=scope,
            )
        if status == 404:
            raise GitHubNotFound(
                f"Not found: {path}. The resource may not exist, or the token may lack access.",
                status_code=status,
            )
        if status == 409:
            raise GitHubConflict(f"Conflict: {message}", status_code=status)
        if status == 422:
            raise GitHubValidationError(f"GitHub rejected the request: {message}", status_code=status)
        if status == 429:
            info = parse_rate_limit(response.headers)
            delay = parse_retry_after(response.headers.get("retry-after"))
            extra = f" Retry after {int(delay)}s." if delay else f" {reset_description(info)}."
            raise GitHubRateLimitError(
                f"GitHub secondary rate limit reached.{extra}".strip(), status_code=status
            )
        if status >= 500:
            raise GitHubError(
                f"GitHub server error (HTTP {status}). Try again shortly.",
                status_code=status,
            )
        raise GitHubError(f"GitHub request failed (HTTP {status}): {message}", status_code=status)

    async def request_raw(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        allow_404: bool = False,
    ) -> httpx.Response:
        """Execute one request with retries; return the raw response."""
        self._require_token()
        if self.rate_limit.exhausted and (self.rate_limit.seconds_until_reset() or 0) > 0:
            raise GitHubRateLimitError(
                f"GitHub rate limit exhausted ({reset_description(self.rate_limit)}).",
                status_code=403,
            )

        last_transport_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._http.request(
                    method, path, params=params, json=json, headers=headers
                )
            except httpx.TimeoutException as exc:
                last_transport_error = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise GitHubError("GitHub request timed out. Check your connection.") from exc
            except httpx.HTTPError as exc:
                last_transport_error = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise GitHubError("Could not reach GitHub. Check your connection.") from exc

            self.rate_limit = parse_rate_limit(response.headers)
            if response.status_code in _RETRY_STATUSES and attempt < self._max_retries:
                delay = parse_retry_after(response.headers.get("retry-after"))
                if delay is None:
                    delay = 1.0 * (2**attempt)
                await asyncio.sleep(min(delay, 10.0))
                continue

            if allow_404 and response.status_code == 404:
                return response
            self._raise_for_response(response, method, path)
            return response

        raise GitHubError("GitHub request failed after retries.") from last_transport_error

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        allow_404: bool = False,
    ) -> Any:
        """Execute a request and decode JSON (``None`` for empty bodies)."""
        response = await self.request_raw(
            method, path, params=params, json=json, headers=headers, allow_404=allow_404
        )
        if response.status_code == 404 and allow_404:
            return None
        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise GitHubError("GitHub returned a malformed JSON response.") from exc

    @staticmethod
    def _link_url(response: httpx.Response, rel: str) -> str | None:
        """Return a Link URL for a relation across httpx versions."""
        links = getattr(response, "links", {}) or {}
        value = links.get(rel)
        if isinstance(value, dict):
            url = value.get("url")
            return str(url) if url else None
        return str(value) if value else None

    @classmethod
    def _next_url(cls, response: httpx.Response) -> str | None:
        return cls._link_url(response, "next")

    async def paginate(
        self,
        path: str,
        params: Mapping[str, Any] | None = None,
        *,
        per_page: int = 100,
        limit: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield items across pages, following ``Link: rel="next"``."""
        self._require_token()
        url: str | None = path
        query: dict[str, Any] | None = dict(params or {})
        query["per_page"] = max(1, min(100, per_page))
        delivered = 0

        while url:
            response = await self.request_raw("GET", url, params=query)
            try:
                data = response.json()
            except ValueError as exc:
                raise GitHubError("GitHub returned malformed paginated JSON.") from exc
            items = data if isinstance(data, list) else data.get("items") if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise GitHubError("GitHub returned an unexpected paginated payload.")
            for item in items:
                if not isinstance(item, dict):
                    continue
                yield item
                delivered += 1
                if limit is not None and delivered >= limit:
                    return
            url = self._next_url(response)
            query = None

    async def get_list(
        self,
        path: str,
        params: Mapping[str, Any] | None = None,
        *,
        per_page: int = 100,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Collect a paginated list into memory."""
        return [item async for item in self.paginate(path, params, per_page=per_page, limit=limit)]

    async def count(self, path: str, params: Mapping[str, Any] | None = None) -> int:
        """Count collection items using the ``last`` page link."""
        query = dict(params or {})
        query["per_page"] = 1
        response = await self.request_raw("GET", path, params=query)
        last = self._link_url(response, "last")
        if last:
            parsed = urlparse(last)
            page_values = parse_qs(parsed.query).get("page")
            if page_values:
                try:
                    return int(page_values[0])
                except ValueError:
                    pass
        try:
            data = response.json()
        except ValueError:
            return 0
        if isinstance(data, list):
            return len(data)
        return 0

    async def graphql(
        self,
        query: str,
        variables: Mapping[str, Any] | None = None,
        *,
        allow_errors: bool = False,
    ) -> dict[str, Any]:
        """Run a GraphQL query (used for pinned repositories)."""
        self._require_token()
        try:
            response = await self._http.post(
                GRAPHQL_URL, json={"query": query, "variables": dict(variables or {})}
            )
        except httpx.TimeoutException as exc:
            raise GitHubError("GitHub GraphQL request timed out.") from exc
        except httpx.HTTPError as exc:
            raise GitHubError("Could not reach GitHub GraphQL.") from exc

        self.rate_limit = parse_rate_limit(response.headers)
        self._raise_for_response(response, "POST", GRAPHQL_URL)
        try:
            payload = response.json()
        except ValueError as exc:
            raise GitHubError("GitHub GraphQL returned malformed JSON.") from exc
        if not isinstance(payload, dict):
            raise GitHubError("GitHub GraphQL returned an unexpected payload.")
        errors = payload.get("errors")
        if errors and not allow_errors:
            first = errors[0] if isinstance(errors, list) and errors else {}
            message = first.get("message") if isinstance(first, dict) else str(first)
            raise GitHubError(f"GitHub GraphQL error: {message}")
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    async def check_token(self) -> dict[str, Any]:
        """Validate the token and report scopes and rate limit.

        Classic tokens expose ``x-oauth-scopes``; fine-grained tokens usually do
        not, in which case ``scopes`` is ``None`` and permissions must be
        discovered per endpoint.
        """
        response = await self.request_raw("GET", "/")
        info = parse_rate_limit(response.headers)
        return {
            "authenticated": True,
            "scopes": response.headers.get("x-oauth-scopes"),
            "accepted_scopes": response.headers.get("x-accepted-oauth-scopes"),
            "rate_limit": {
                "limit": info.limit,
                "remaining": info.remaining,
                "reset_at": info.reset_at.isoformat() if info.reset_at else None,
                "resource": info.resource,
            },
        }


_client: GitHubClient | None = None


def get_client() -> GitHubClient:
    """Return the process-wide GitHub client, creating it lazily."""
    global _client
    if _client is None:
        _client = GitHubClient()
    return _client


async def close_client() -> None:
    """Close and forget the shared client (used on shutdown and in tests)."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def reset_client() -> None:
    """Alias used by tests to force a fresh client with current settings."""
    await close_client()
