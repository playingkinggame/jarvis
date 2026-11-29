"""GitHub API layer tests using an in-process mock transport (no network)."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from backend.github_api import issues, pulls, releases, search, webhooks
from backend.github_api.client import (
    GitHubClient,
    GitHubNotFound,
    GitHubPermissionError,
    GitHubRateLimitError,
    repo_api_path,
    validate_repo,
    validate_repo_name,
)


def make_client(handler) -> GitHubClient:
    return GitHubClient(
        token="test-token",
        base_url="https://api.github.com",
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )


def test_validate_repo_accepts_owner_name():
    assert validate_repo(" octo/repo ") == "octo/repo"
    assert validate_repo_name("my.repo_name") == "my.repo_name"
    assert repo_api_path("octo/repo", "/pulls") == "/repos/octo/repo/pulls"


@pytest.mark.parametrize("value", ["repo", "a/b/c", "../etc", "owner/..", ""])
def test_validate_repo_rejects_invalid(value):
    with pytest.raises(ValueError):
        validate_repo(value)


def test_pagination_follows_link_header():
    pages = {
        1: ([{"id": 1}, {"id": 2}], '<https://api.github.com/user/repos?page=2>; rel="next"'),
        2: ([{"id": 3}], None),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", "1"))
        items, link = pages[page]
        headers = {"Link": link} if link else {}
        return httpx.Response(200, json=items, headers=headers)

    async def run():
        client = make_client(handler)
        try:
            return await client.get_list("/user/repos", limit=3)
        finally:
            await client.close()

    items = asyncio.run(run())
    assert [item["id"] for item in items] == [1, 2, 3]


def test_not_found_maps_to_exception():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"})

    async def run():
        client = make_client(handler)
        try:
            await client.request("GET", "/repos/octo/missing")
        finally:
            await client.close()

    with pytest.raises(GitHubNotFound):
        asyncio.run(run())


def test_permission_error_reports_scope():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"message": "Resource not accessible"},
            headers={"x-accepted-oauth-scopes": "repo"},
        )

    async def run():
        client = make_client(handler)
        try:
            await client.request("GET", "/repos/octo/repo/pulls")
        finally:
            await client.close()

    with pytest.raises(GitHubPermissionError) as info:
        asyncio.run(run())
    assert info.value.scope == "repo"


def test_rate_limit_maps_to_exception():
    reset = str(int(time.time()) + 300)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"message": "API rate limit exceeded"},
            headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset},
        )

    async def run():
        client = make_client(handler)
        try:
            await client.request("GET", "/user")
        finally:
            await client.close()

    with pytest.raises(GitHubRateLimitError):
        asyncio.run(run())


def test_pulls_create_sends_expected_payload():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content or b"{}")
        return httpx.Response(201, json={"number": 7, "title": "Add docs"})

    async def run():
        client = make_client(handler)
        try:
            return await pulls.create_pull(
                "octo/repo",
                title="Add docs",
                head="feature",
                base="main",
                body="Notes",
                client=client,
            )
        finally:
            await client.close()

    result = asyncio.run(run())
    assert result["number"] == 7
    assert captured["method"] == "POST"
    assert captured["path"] == "/repos/octo/repo/pulls"
    assert captured["body"]["head"] == "feature"
    assert captured["body"]["base"] == "main"


def test_pulls_rejects_invalid_merge_method():
    async def run():
        client = make_client(lambda request: httpx.Response(200, json={}))
        try:
            await pulls.merge_pull("octo/repo", 1, merge_method="fast-forward")
        finally:
            await client.close()

    with pytest.raises(ValueError):
        asyncio.run(run())


def test_issue_list_excludes_pull_requests():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"number": 1, "title": "Bug", "state": "open"},
                {"number": 2, "title": "PR", "state": "open", "pull_request": {"url": "x"}},
            ],
        )

    async def run():
        client = make_client(handler)
        try:
            return await issues.list_issues("octo/repo", client=client)
        finally:
            await client.close()

    items = asyncio.run(run())
    assert [item["number"] for item in items] == [1]


def test_release_brief_shape():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "id": 5,
                    "tag_name": "v1.0.0",
                    "name": "First",
                    "draft": False,
                    "prerelease": False,
                    "author": {"login": "octo"},
                    "assets": [{"name": "app.zip", "size": 10, "download_count": 2}],
                }
            ],
        )

    async def run():
        client = make_client(handler)
        try:
            return await releases.list_releases("octo/repo", client=client)
        finally:
            await client.close()

    items = asyncio.run(run())
    assert items[0]["tag_name"] == "v1.0.0"
    assert items[0]["author"] == "octo"
    assert items[0]["assets"][0]["name"] == "app.zip"


def test_webhook_requires_http_url():
    async def run():
        client = make_client(lambda request: httpx.Response(201, json={}))
        try:
            await webhooks.create_webhook("octo/repo", url="ftp://example.com/hook")
        finally:
            await client.close()

    with pytest.raises(ValueError):
        asyncio.run(run())


def test_search_rejects_empty_query():
    async def run():
        client = make_client(lambda request: httpx.Response(200, json={}))
        try:
            await search.search_repositories("   ")
        finally:
            await client.close()

    with pytest.raises(ValueError):
        asyncio.run(run())
