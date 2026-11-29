"""Update/publish flow tests: changed-only plans, blocking, secrets, dry run."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from backend import config
from backend.github_api import repos as repos_api
from backend.pipeline import gitops, project_links
from backend.pipeline.folder_inspect import inspect_project
from backend.pipeline.scanner import scan_project
from backend.pipeline.update_existing import (
    ProjectError,
    approve_project_plan,
    build_project_plan,
    restrict_scan_to_changes,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")

GITHUB_URL = "https://github.com/acme/demo.git"


def git(args: list[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "GitPilot Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "GitPilot Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
        env=env,
    )


def make_repo(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "remote.git"
    bare.mkdir()
    git(["init", "--bare", "-b", "main"], bare)
    work = tmp_path / "project"
    git(["clone", str(bare), str(work)], tmp_path)
    (work / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (work / "README.md").write_text("# Demo\n", encoding="utf-8")
    git(["add", "."], work)
    git(["commit", "-m", "initial"], work)
    git(["push", "-u", "origin", "main"], work)
    git(["remote", "set-url", "origin", GITHUB_URL], work)
    return work, bare


def advance_remote(tmp_path: Path, bare: Path, work: Path) -> str:
    other = tmp_path / "other"
    if other.exists():
        shutil.rmtree(other)
    git(["clone", str(bare), str(other)], tmp_path)
    (other / "remote.txt").write_text("remote change\n", encoding="utf-8")
    git(["add", "."], other)
    git(["commit", "-m", "remote update"], other)
    git(["push", "origin", "main"], other)
    git(["fetch", str(bare), "main:refs/remotes/origin/main"], work)
    return git(["rev-parse", "main"], bare).stdout.strip()


def dirty_repo(tmp_path: Path) -> tuple[Path, Path]:
    work, bare = make_repo(tmp_path)
    (work / "old.txt").write_text("old file\n", encoding="utf-8")
    git(["add", "."], work)
    git(["commit", "-m", "add old file"], work)
    # origin points at the fake github URL, so push to the bare remote directly.
    git(["push", str(bare), "main"], work)
    git(["fetch", str(bare), "main:refs/remotes/origin/main"], work)

    (work / "app.py").write_text("print('hello world')\n", encoding="utf-8")
    (work / "notes.txt").write_text("new notes\n", encoding="utf-8")
    (work / "old.txt").unlink()
    (work / ".env").write_text("API_KEY=super-secret-value\n", encoding="utf-8")
    return work, bare


@pytest.fixture()
def quiet_settings(monkeypatch):
    settings = config.get_settings()
    monkeypatch.setattr(settings, "dry_run", True, raising=False)
    monkeypatch.setattr(settings, "github_token", "", raising=False)
    monkeypatch.setattr(settings, "github_username", "acme", raising=False)
    # Keep metadata generation deterministic and offline in tests.
    monkeypatch.setattr(settings, "groq_api_key", "", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "", raising=False)
    return settings


def test_plan_covers_changed_files_only_and_blocks_secrets(tmp_path: Path, quiet_settings):
    work, _bare = dirty_repo(tmp_path)
    plan = asyncio.run(build_project_plan(work))

    assert plan["kind"] == "update"
    assert plan["state"] == "linked_dirty"
    assert plan["can_publish"] is True
    by_path = {item["path"]: item for item in plan["changed"]}
    assert by_path["app.py"]["status"] == "M"
    assert by_path["notes.txt"]["status"] == "A"
    assert by_path["old.txt"]["status"] == "D"
    assert by_path[".env"]["blocked"] is True
    assert by_path[".env"]["selected"] is False
    assert [item["path"] for item in plan["blocked_files"]] == [".env"]
    assert plan["files_total"] == 4

    serialized = json.dumps(plan)
    assert "super-secret-value" not in serialized
    assert any("hello world" in item["diff"] for item in plan["diff_preview"])
    assert all(".env" not in item["path"] for item in plan["diff_preview"])


def test_selection_limits_the_commit_plan(tmp_path: Path, quiet_settings):
    work, _bare = dirty_repo(tmp_path)
    plan = asyncio.run(build_project_plan(work, files=["notes.txt"]))
    selected = [item["path"] for item in plan["changed"] if item["selected"]]
    assert selected == ["notes.txt"]
    assert plan["commit_plan"]
    assert all(item["files"] == ["notes.txt"] for item in plan["commit_plan"])


def test_restrict_scan_to_changes(tmp_path: Path, quiet_settings):
    work, _bare = dirty_repo(tmp_path)
    info = inspect_project(work)
    full = scan_project(work)
    restricted = restrict_scan_to_changes(full, info["changed"])
    paths = {item.path for item in restricted.files}
    assert "app.py" in paths
    assert "notes.txt" in paths
    assert "old.txt" not in paths
    assert restricted.total_files == len(paths)
    assert restricted.total_bytes == sum(item.size for item in restricted.files)


def test_behind_remote_blocks_push(tmp_path: Path, quiet_settings):
    work, bare = make_repo(tmp_path)
    advance_remote(tmp_path, bare, work)
    plan = asyncio.run(build_project_plan(work))

    assert plan["behind"] == 1
    assert plan["can_publish"] is False
    assert plan["messages"]
    assert any("pull" in message.lower() for message in plan["messages"])
    assert plan["incoming"]

    with pytest.raises(ProjectError):
        asyncio.run(approve_project_plan(plan["job_id"]))


def test_clean_project_has_nothing_to_push(tmp_path: Path, quiet_settings):
    work, _bare = make_repo(tmp_path)
    plan = asyncio.run(build_project_plan(work))
    assert plan["can_publish"] is False
    assert any("Nothing to push" in message for message in plan["messages"])
    with pytest.raises(ProjectError):
        asyncio.run(approve_project_plan(plan["job_id"]))


def test_dry_run_does_not_commit_or_push(tmp_path: Path, quiet_settings):
    work, _bare = dirty_repo(tmp_path)
    plan = asyncio.run(build_project_plan(work))
    head_before = git(["rev-parse", "HEAD"], work).stdout.strip()

    result = asyncio.run(approve_project_plan(plan["job_id"]))
    assert result["dry_run"] is True
    assert result["pushed"] is False
    assert result["commits"] >= 1
    assert git(["rev-parse", "HEAD"], work).stdout.strip() == head_before
    assert git(["diff", "--cached", "--name-only"], work).stdout.strip() == ""

    with pytest.raises(ProjectError):
        asyncio.run(approve_project_plan(plan["job_id"]))


def test_new_project_plan_never_initializes_git(tmp_path: Path, quiet_settings):
    folder = tmp_path / "fresh-project"
    folder.mkdir()
    (folder / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (folder / ".env").write_text("TOKEN=do-not-commit\n", encoding="utf-8")

    plan = asyncio.run(build_project_plan(folder))
    assert plan["kind"] == "new"
    assert plan["state"] == "new"
    assert plan["repo_name"] == "fresh-project"
    assert plan["readme_preview"].startswith("#")
    paths = {item["path"] for item in plan["changed"]}
    assert "main.py" in paths
    assert ".gitignore" in paths
    assert ".env" not in paths
    assert any(item["path"] == ".env" for item in plan["blocked_files"])
    assert not (folder / ".git").exists()

    result = asyncio.run(approve_project_plan(plan["job_id"]))
    assert result["dry_run"] is True
    assert not (folder / ".git").exists()
    assert not (folder / "README.md").exists()


def test_first_publish_commits_and_records_the_link(tmp_path: Path, monkeypatch):
    settings = config.get_settings()
    monkeypatch.setattr(settings, "dry_run", False, raising=False)
    monkeypatch.setattr(settings, "github_token", "ghp_" + "a" * 36, raising=False)
    monkeypatch.setattr(settings, "github_username", "acme", raising=False)
    monkeypatch.setattr(settings, "git_author_name", "Test User", raising=False)
    monkeypatch.setattr(settings, "git_author_email", "test@example.com", raising=False)
    monkeypatch.setattr(settings, "groq_api_key", "", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "", raising=False)

    folder = tmp_path / "linked-project"
    folder.mkdir()
    (folder / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (folder / ".env").write_text("TOKEN=do-not-commit\n", encoding="utf-8")

    async def fake_create_repo(name, **kwargs):
        return {"full_name": f"acme/{name}", "html_url": f"https://github.com/acme/{name}"}

    async def fake_get_user(**kwargs):
        return {"login": "acme"}

    async def fake_update_repo(full_name, **kwargs):
        return {"full_name": full_name}

    pushes: list[tuple[str, str]] = []
    monkeypatch.setattr(repos_api, "create_repo", fake_create_repo)
    monkeypatch.setattr(repos_api, "get_authenticated_user", fake_get_user)
    monkeypatch.setattr(repos_api, "update_repo", fake_update_repo)
    monkeypatch.setattr(repos_api, "get_repo", fake_update_repo)
    monkeypatch.setattr(
        gitops, "push", lambda path, branch, token=None: pushes.append((str(path), branch))
    )

    plan = asyncio.run(build_project_plan(folder))
    try:
        result = asyncio.run(approve_project_plan(plan["job_id"]))
        assert result["pushed"] is True
        assert result["repo_url"] == "https://github.com/acme/linked-project"
        assert result["commits"] >= 1
        assert pushes and pushes[0][1] == "main"
        assert (folder / ".git").exists()

        tracked = git(["ls-files"], folder).stdout.splitlines()
        assert "main.py" in tracked
        assert ".gitignore" in tracked
        assert ".env" not in tracked

        link = project_links.get_link(folder)
        assert link is not None
        assert link["full_name"] == "acme/linked-project"
        assert link["last_commit_sha"] == result["commit_shas"][-1]
        assert link["last_push_at"]
    finally:
        project_links.delete_link(path=folder)


def test_linked_update_commits_selected_files_and_pushes(tmp_path: Path, monkeypatch):
    settings = config.get_settings()
    monkeypatch.setattr(settings, "dry_run", False, raising=False)
    monkeypatch.setattr(settings, "github_token", "ghp_" + "a" * 36, raising=False)
    monkeypatch.setattr(settings, "github_username", "acme", raising=False)
    monkeypatch.setattr(settings, "git_author_name", "Test User", raising=False)
    monkeypatch.setattr(settings, "git_author_email", "test@example.com", raising=False)

    work, _bare = dirty_repo(tmp_path)
    pushes: list[tuple[str, str]] = []
    monkeypatch.setattr(
        gitops, "push", lambda path, branch, token=None: pushes.append((str(path), branch))
    )

    plan = asyncio.run(build_project_plan(work))
    try:
        result = asyncio.run(approve_project_plan(plan["job_id"]))
        assert result["pushed"] is True
        assert pushes
        tracked = git(["ls-files"], work).stdout.splitlines()
        assert "notes.txt" in tracked
        assert "old.txt" not in tracked
        assert ".env" not in tracked

        link = project_links.get_link(work)
        assert link is not None
        assert link["full_name"] == "acme/demo"
        assert link["last_commit_sha"] == result["commit_shas"][-1]
    finally:
        project_links.delete_link(path=work)
