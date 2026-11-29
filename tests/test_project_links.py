"""Linked-project registry and project agent-tool tests."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from backend.agent.tool_registry import ToolContext, execute_tool, get_tool
from backend.pipeline import project_links


def test_link_roundtrip(tmp_path: Path):
    link = project_links.upsert_link(
        tmp_path,
        owner="acme",
        repo="demo",
        branch="main",
        commit_sha="a" * 40,
        pushed=True,
    )
    try:
        assert link["full_name"] == "acme/demo"
        assert link["html_url"] == "https://github.com/acme/demo"
        assert link["last_commit_sha"] == "a" * 40
        assert link["last_push_at"]

        fetched = project_links.get_link(tmp_path)
        assert fetched is not None and fetched["id"] == link["id"]
        assert any(item["id"] == link["id"] for item in project_links.list_links(limit=100))
        assert "acme/demo" in project_links.linked_repo_names()

        touched = project_links.touch_push(path=tmp_path, commit_sha="b" * 40)
        assert touched is not None
        assert touched["last_commit_sha"] == "b" * 40
        assert touched["last_push_at"]

        latest = project_links.latest_push(tmp_path)
        assert latest is not None
        assert latest["full_name"] == "acme/demo"

        assert "https://github.com/acme/demo.git" not in json.dumps(fetched)
        assert all("token" not in key.lower() for key in fetched)
    finally:
        project_links.delete_link(path=tmp_path)
    assert project_links.get_link(tmp_path) is None


def test_upsert_updates_identity_without_duplicates(tmp_path: Path):
    first = project_links.upsert_link(tmp_path, owner="acme", repo="demo", branch="main")
    try:
        second = project_links.upsert_link(
            tmp_path, owner="acme", repo="renamed", branch="develop", commit_sha="c" * 40
        )
        assert second["id"] == first["id"]
        assert second["repo"] == "renamed"
        assert second["branch"] == "develop"
        matches = [
            item for item in project_links.list_links(limit=200) if item["local_path"] == str(tmp_path)
        ]
        assert len(matches) == 1
    finally:
        project_links.delete_link(path=tmp_path)


def test_link_validation_rejects_bad_repository_names(tmp_path: Path):
    with pytest.raises(project_links.LinkError):
        project_links.upsert_link(tmp_path, owner="acme/evil", repo="demo")
    with pytest.raises(project_links.LinkError):
        project_links.upsert_link(tmp_path, owner="acme", repo="")


@pytest.mark.skipif(os.name != "nt", reason="Windows paths are case-insensitive")
def test_link_lookup_is_case_insensitive_on_windows(tmp_path: Path):
    link = project_links.upsert_link(tmp_path, owner="acme", repo="demo")
    try:
        upper = Path(str(tmp_path).upper())
        assert project_links.get_link(upper)["id"] == link["id"]
    finally:
        project_links.delete_link(path=tmp_path)


def test_delete_by_link_id(tmp_path: Path):
    link = project_links.upsert_link(tmp_path, owner="acme", repo="demo")
    assert project_links.delete_link(link_id=link["id"]) is True
    assert project_links.get_link_by_id(link["id"]) is None


def test_agent_project_tools(tmp_path: Path):
    folder = tmp_path / "agent-project"
    folder.mkdir()
    (folder / "main.py").write_text("print('hi')\n", encoding="utf-8")

    async def run():
        context = ToolContext(dry_run=True)
        attached = await execute_tool("attach_project", {"path": str(folder)}, context)
        assert attached.data["state"] == "new"
        assert attached.data["label"] == "New project"

        status = await execute_tool("project_status", {"path": str(folder)}, context)
        assert status.data["state"] == "new"

        listed = await execute_tool("list_linked_projects", {}, context)
        assert isinstance(listed.data, list)

    asyncio.run(run())

    assert get_tool("attach_project").risk == "read"
    assert get_tool("project_status").risk == "read"
    assert get_tool("publish_project").risk == "write"
    assert get_tool("push_changes").risk == "write"
    assert get_tool("unlink_project").risk == "destructive"


def test_agent_preview_tool_uses_the_update_flow(tmp_path: Path, monkeypatch):
    """A linked folder gets an update plan, not a duplicate-repo preview."""
    import shutil

    if not shutil.which("git"):
        pytest.skip("git is required")

    from backend import config
    from backend.pipeline import gitops

    (tmp_path / "app.py").write_text("print(1)\n", encoding="utf-8")
    gitops.init_repo(tmp_path, "main")
    gitops.stage_all(tmp_path)
    gitops.commit(tmp_path, "init", author_name="Test", author_email="test@example.com")
    gitops.add_remote(tmp_path, "https://github.com/acme/demo.git")
    (tmp_path / "app.py").write_text("print(2)\n", encoding="utf-8")

    monkeypatch.setattr(config.get_settings(), "dry_run", True, raising=False)
    monkeypatch.setattr(config.get_settings(), "github_token", "", raising=False)

    async def run():
        return await execute_tool(
            "preview_publish", {"folder_path": str(tmp_path)}, ToolContext(dry_run=True)
        )

    result = asyncio.run(run())
    assert result.data["kind"] == "update"
    assert result.data["job_id"]
    assert result.data["state"] == "linked_dirty"
