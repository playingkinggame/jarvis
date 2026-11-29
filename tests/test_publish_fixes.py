"""Regression tests for the Windows publish failures.

Covers: git-ignored/tool paths, warning-only stderr, concurrent approvals,
partial failures after repo creation, and explicit existing-repo choices.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from backend import config
from backend.github_api import repos as repos_api
from backend.github_api.client import GitHubError
from backend.pipeline import gitops, project_links
from backend.pipeline.folder_inspect import inspect_project
from backend.pipeline.scanner import iter_project_files, scan_project
from backend.pipeline.update_existing import (
    PartialPublishError,
    ProjectError,
    approve_project_plan,
    build_project_plan,
    delete_empty_repo,
    load_project_plan,
    retry_project_push,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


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
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=check, env=env
    )


def blank_settings(monkeypatch):
    settings = config.get_settings()
    monkeypatch.setattr(settings, "dry_run", True, raising=False)
    monkeypatch.setattr(settings, "github_token", "", raising=False)
    monkeypatch.setattr(settings, "github_username", "acme", raising=False)
    monkeypatch.setattr(settings, "groq_api_key", "", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "", raising=False)
    return settings


def linked_dirty_repo(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "remote.git"
    bare.mkdir()
    git(["init", "--bare", "-b", "main"], bare)
    work = tmp_path / "project"
    git(["clone", str(bare), str(work)], tmp_path)
    (work / "app.py").write_text("print('hello')\n", encoding="utf-8")
    git(["add", "."], work)
    git(["commit", "-m", "initial"], work)
    git(["push", "-u", "origin", "main"], work)
    git(["remote", "set-url", "origin", "https://github.com/acme/demo.git"], work)
    (work / "app.py").write_text("print('hello world')\n", encoding="utf-8")
    (work / "notes.txt").write_text("notes\n", encoding="utf-8")
    return work, bare


def new_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "fresh"
    folder.mkdir()
    (folder / "main.py").write_text("print('hi')\n", encoding="utf-8")
    return folder


def clear_repo_links(full_name: str) -> None:
    """Remove stale registry rows left by an interrupted test run."""
    for link in project_links.list_links(limit=200):
        if link["full_name"].lower() == full_name.lower():
            project_links.delete_link(link_id=link["id"])


# --------------------------------------------------------------------------- #
# 1. Ignored files and tool metadata                                         #
# --------------------------------------------------------------------------- #


def test_git_ignored_and_tool_paths_never_reach_git_add(tmp_path: Path, monkeypatch):
    blank_settings(monkeypatch)
    folder = tmp_path / "repo"
    folder.mkdir()
    git(["init", "-b", "main"], folder)
    (folder / ".gitignore").write_text(".freebuff/\nignored.txt\n", encoding="utf-8")
    (folder / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (folder / "ignored.txt").write_text("ignore me\n", encoding="utf-8")
    (folder / ".freebuff").mkdir()
    (folder / ".freebuff" / ".gitignore").write_text("x\n", encoding="utf-8")
    (folder / "node_modules").mkdir()
    (folder / "node_modules" / "x.js").write_text("x\n", encoding="utf-8")

    scanned = {rel for _path, rel in iter_project_files(folder)}
    assert "app.py" in scanned
    assert "ignored.txt" not in scanned
    assert not any(path.startswith((".freebuff/", "node_modules/")) for path in scanned)

    staged = gitops.stage_files(
        folder, ["app.py", "ignored.txt", ".freebuff/.gitignore"]
    )
    assert staged == ["app.py"]
    index = (git(["ls-files"], folder).stdout or "").splitlines()
    assert "app.py" in index
    assert "ignored.txt" not in index
    assert ".freebuff/.gitignore" not in index


def test_new_plan_lists_skipped_paths_and_still_blocks_secrets(tmp_path: Path, monkeypatch):
    blank_settings(monkeypatch)
    folder = new_folder(tmp_path)
    (folder / ".freebuff").mkdir()
    (folder / ".freebuff" / "state.json").write_text("{}", encoding="utf-8")
    (folder / "node_modules").mkdir()
    (folder / "node_modules" / "pkg.js").write_text("x\n", encoding="utf-8")
    (folder / "cache.db").write_text("binary", encoding="utf-8")
    (folder / ".env").write_text("TOKEN=super-secret-value\n", encoding="utf-8")

    plan = asyncio.run(build_project_plan(folder))
    paths = {item["path"] for item in plan["changed"]}
    skipped = {item["path"] for item in plan["skipped_files"]}
    assert "main.py" in paths
    assert ".env" not in paths
    assert any(item["path"] == ".env" for item in plan["blocked_files"])
    assert not any(path.startswith((".freebuff/", "node_modules/")) for path in paths)
    assert ".freebuff/" in skipped
    assert "node_modules/" in skipped
    assert "cache.db" in skipped
    assert "super-secret-value" not in str(plan)


# --------------------------------------------------------------------------- #
# 2. Warnings are not errors                                                 #
# --------------------------------------------------------------------------- #


def test_warning_stderr_is_success_and_hints_are_stripped(tmp_path: Path, monkeypatch):
    folder = tmp_path / "repo"
    folder.mkdir()
    calls: list[list[str]] = []

    def success(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            "",
            "warning: in the working copy of '.env.example', LF will be replaced by CRLF\n",
        )

    monkeypatch.setattr(gitops.subprocess, "run", success)
    result = gitops.run_git(["add", "--", ".env.example"], folder)
    assert result.returncode == 0
    assert "-c" in calls[0] and "core.safecrlf=false" in calls[0]

    token = "ghp_" + "b" * 36

    def failure(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            1,
            "",
            f"warning: noise\nhint: run git config\nfatal: bad credential {token}\n",
        )

    monkeypatch.setattr(gitops.subprocess, "run", failure)
    with pytest.raises(gitops.GitError) as info:
        gitops.run_git(["push", "origin", "main"], folder)
    message = str(info.value)
    assert "hint:" not in message
    assert token not in message
    assert "bad credential" in message
    assert message.startswith("git push failed:")


def test_gitattributes_is_added_only_when_missing(tmp_path: Path):
    folder = tmp_path / "repo"
    folder.mkdir()
    assert gitops.ensure_gitattributes(folder) is True
    assert (folder / ".gitattributes").read_text(encoding="utf-8") == "* text=auto\n"
    assert gitops.ensure_gitattributes(folder) is False
    (folder / ".gitattributes").write_text("*.py text\n", encoding="utf-8")
    assert gitops.ensure_gitattributes(folder) is False
    assert (folder / ".gitattributes").read_text(encoding="utf-8") == "*.py text\n"


# --------------------------------------------------------------------------- #
# 3. One push per approval                                                   #
# --------------------------------------------------------------------------- #


def test_three_concurrent_approvals_push_once(tmp_path: Path, monkeypatch):
    settings = blank_settings(monkeypatch)
    work, _bare = linked_dirty_repo(tmp_path)
    plan = asyncio.run(build_project_plan(work))
    assert plan["can_publish"] is True

    monkeypatch.setattr(settings, "github_token", "ghp_" + "c" * 36, raising=False)
    monkeypatch.setattr(settings, "dry_run", False, raising=False)
    monkeypatch.setattr(settings, "git_author_name", "Test User", raising=False)
    monkeypatch.setattr(settings, "git_author_email", "test@example.com", raising=False)
    monkeypatch.setattr(gitops, "fetch", lambda path, token=None: None)

    pushes: list[str] = []

    def slow_push(path, branch, token=None):
        time.sleep(0.15)
        pushes.append(branch)

    monkeypatch.setattr(gitops, "push", slow_push)

    async def run_three():
        return await asyncio.gather(
            approve_project_plan(plan["job_id"]),
            approve_project_plan(plan["job_id"]),
            approve_project_plan(plan["job_id"]),
        )

    try:
        results = asyncio.run(run_three())
    finally:
        project_links.delete_link(path=work)

    assert len(pushes) == 1
    assert sum(1 for item in results if item.get("pushed")) == 1
    duplicates = [item for item in results if item.get("duplicate")]
    assert len(duplicates) == 2
    assert all(item["job_id"] == plan["job_id"] for item in results)


# --------------------------------------------------------------------------- #
# 4. Partial failure, retry and delete                                       #
# --------------------------------------------------------------------------- #


def _fake_github(monkeypatch, *, fail_push: bool):
    created: list[str] = []
    deleted: list[str] = []
    pushes: list[str] = []

    async def fake_create_repo(name, **kwargs):
        created.append(name)
        return {"full_name": f"acme/{name}", "html_url": f"https://github.com/acme/{name}"}

    async def fake_get_user(**kwargs):
        return {"login": "acme"}

    async def fake_repo(full_name, **kwargs):
        return {"full_name": full_name, "size": 0, "default_branch": None}

    async def fake_update_repo(full_name, **kwargs):
        return {"full_name": full_name}

    async def fake_delete_repo(full_name, **kwargs):
        deleted.append(full_name)

    def push(path, branch, token=None):
        if fail_push:
            raise gitops.GitError("git push failed: remote rejected the update")
        pushes.append(branch)

    monkeypatch.setattr(repos_api, "create_repo", fake_create_repo)
    monkeypatch.setattr(repos_api, "get_authenticated_user", fake_get_user)
    monkeypatch.setattr(repos_api, "get_repo", fake_repo)
    monkeypatch.setattr(repos_api, "update_repo", fake_update_repo)
    monkeypatch.setattr(repos_api, "delete_repo", fake_delete_repo)
    monkeypatch.setattr(gitops, "push", push)
    return created, deleted, pushes


def test_partial_publish_reports_repo_and_retries_without_creating_again(
    tmp_path: Path, monkeypatch
):
    settings = blank_settings(monkeypatch)
    folder = new_folder(tmp_path)
    plan = asyncio.run(build_project_plan(folder))

    monkeypatch.setattr(settings, "dry_run", False, raising=False)
    monkeypatch.setattr(settings, "github_token", "ghp_" + "d" * 36, raising=False)
    monkeypatch.setattr(settings, "git_author_name", "Test User", raising=False)
    monkeypatch.setattr(settings, "git_author_email", "test@example.com", raising=False)
    created, _deleted, pushes = _fake_github(monkeypatch, fail_push=True)

    try:
        with pytest.raises(PartialPublishError) as info:
            asyncio.run(approve_project_plan(plan["job_id"]))
        error = info.value
        assert error.repo_url == "https://github.com/acme/fresh"
        assert error.can_delete is True
        assert any("created repository" in step for step in error.succeeded)
        assert "push" in error.failed.lower()
        assert created == ["fresh"]
        assert (folder / ".gitattributes").read_text(encoding="utf-8") == "* text=auto\n"
        tracked = git(["ls-files"], folder).stdout.splitlines()
        assert ".gitattributes" in tracked
        stored = load_project_plan(plan["job_id"])
        assert stored["status"] == "partial"

        monkeypatch.setattr(gitops, "push", lambda path, branch, token=None: pushes.append(branch))
        result = asyncio.run(retry_project_push(plan["job_id"]))
        assert result["pushed"] is True
        assert pushes == ["main"]
        assert created == ["fresh"]
        assert load_project_plan(plan["job_id"])["status"] == "published"
        link = project_links.get_link(folder)
        assert link is not None and link["full_name"] == "acme/fresh"
    finally:
        project_links.delete_link(path=folder)


def test_delete_empty_repo_requires_confirmation_and_refuses_non_empty(
    tmp_path: Path, monkeypatch
):
    settings = blank_settings(monkeypatch)
    folder = new_folder(tmp_path)
    plan = asyncio.run(build_project_plan(folder))
    monkeypatch.setattr(settings, "dry_run", False, raising=False)
    monkeypatch.setattr(settings, "github_token", "ghp_" + "e" * 36, raising=False)
    monkeypatch.setattr(settings, "git_author_name", "Test User", raising=False)
    monkeypatch.setattr(settings, "git_author_email", "test@example.com", raising=False)
    _created, deleted, _pushes = _fake_github(monkeypatch, fail_push=True)

    try:
        with pytest.raises(PartialPublishError):
            asyncio.run(approve_project_plan(plan["job_id"]))
        with pytest.raises(ProjectError):
            asyncio.run(delete_empty_repo(plan["job_id"], confirm=False))
        assert deleted == []

        async def non_empty(full_name, **kwargs):
            return {"full_name": full_name, "size": 12, "default_branch": "main"}

        monkeypatch.setattr(repos_api, "get_repo", non_empty)
        with pytest.raises(ProjectError):
            asyncio.run(delete_empty_repo(plan["job_id"], confirm=True))
        assert deleted == []

        async def empty(full_name, **kwargs):
            return {"full_name": full_name, "size": 0, "default_branch": None}

        monkeypatch.setattr(repos_api, "get_repo", empty)
        result = asyncio.run(delete_empty_repo(plan["job_id"], confirm=True))
        assert result["deleted"] is True
        assert deleted == ["acme/fresh"]
        assert load_project_plan(plan["job_id"])["status"] == "deleted"
    finally:
        project_links.delete_link(path=folder)


# --------------------------------------------------------------------------- #
# 5. Existing repo is an explicit choice                                     #
# --------------------------------------------------------------------------- #


def test_existing_repo_choices_are_explicit_and_push_uses_that_repo(
    tmp_path: Path, monkeypatch
):
    settings = blank_settings(monkeypatch)
    folder = new_folder(tmp_path)
    clear_repo_links("acme/FinPilot")

    default_plan = asyncio.run(build_project_plan(folder))
    assert default_plan["repo_choice"] == "new"
    assert default_plan["push_existing"] is None
    assert default_plan["link_only"] is None

    push_plan = asyncio.run(build_project_plan(folder, push_existing="acme/FinPilot"))
    assert push_plan["repo_choice"] == "push"
    assert push_plan["repo"]["owner"] == "acme"
    assert push_plan["repo"]["name"] == "FinPilot"
    assert push_plan["can_publish"] is True

    link_plan = asyncio.run(build_project_plan(folder, link_only="acme/FinPilot"))
    assert link_plan["repo_choice"] == "link"
    assert link_plan["repo"]["name"] == "FinPilot"
    assert link_plan["link_only"] == "acme/FinPilot"

    monkeypatch.setattr(settings, "dry_run", False, raising=False)
    monkeypatch.setattr(settings, "github_token", "ghp_" + "f" * 36, raising=False)
    created, _deleted, pushes = _fake_github(monkeypatch, fail_push=False)
    try:
        pushed = asyncio.run(approve_project_plan(push_plan["job_id"]))
        assert pushed["pushed"] is True
        assert created == []
        assert pushes == ["main"]
        pushed_link = project_links.get_link(folder)
        assert pushed_link is not None and pushed_link["full_name"] == "acme/FinPilot"

        result = asyncio.run(approve_project_plan(link_plan["job_id"]))
        assert result["linked"] is True
        assert result["pushed"] is False
        assert pushes == ["main"]  # link-only adds no push
        assert created == []
        link = project_links.get_link(folder)
        assert link is not None and link["full_name"] == "acme/FinPilot"
    finally:
        project_links.delete_link(path=folder)
        clear_repo_links("acme/FinPilot")
