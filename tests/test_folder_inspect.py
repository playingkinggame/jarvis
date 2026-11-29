"""Inspection tests: every project state using real temp git repositories."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from backend.pipeline.folder_inspect import (
    STATE_DIVERGED,
    STATE_INVALID,
    STATE_LINKED_BEHIND,
    STATE_LINKED_CLEAN,
    STATE_LINKED_DIRTY,
    STATE_NEW,
    inspect_project,
    parse_github_remote,
    parse_porcelain_z,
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
    """Create a working repo with a real bare remote and a fake GitHub origin."""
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
    """Push a commit to the bare remote and update the local tracking ref."""
    other = tmp_path / "other"
    if other.exists():
        shutil.rmtree(other)
    git(["clone", str(bare), str(other)], tmp_path)
    (other / "remote.txt").write_text("remote change\n", encoding="utf-8")
    git(["add", "."], other)
    git(["commit", "-m", "remote update"], other)
    git(["push", "origin", "main"], other)
    # Fetch from the bare path so the new commit object exists locally, while the
    # origin URL stays the (unreachable) github.com URL the inspector expects.
    git(["fetch", str(bare), "main:refs/remotes/origin/main"], work)
    return git(["rev-parse", "main"], bare).stdout.strip()


def test_new_plain_folder(tmp_path: Path):
    folder = tmp_path / "fresh"
    folder.mkdir()
    (folder / "main.py").write_text("print('hi')\n", encoding="utf-8")

    info = inspect_project(folder)
    assert info["state"] == STATE_NEW
    assert info["repo"] is None
    assert info["changed"] == []
    assert info["is_git_repo"] is False
    assert info["file_count"] >= 1
    assert "Python" in info["detected_stack"]


def test_linked_clean(tmp_path: Path):
    work, _bare = make_repo(tmp_path)
    info = inspect_project(work)
    assert info["state"] == STATE_LINKED_CLEAN
    assert info["repo"] == {
        "owner": "acme",
        "name": "demo",
        "branch": "main",
        "url": "https://github.com/acme/demo",
    }
    assert info["changed"] == []
    assert info["ahead"] == 0 and info["behind"] == 0


def test_linked_dirty(tmp_path: Path):
    work, _bare = make_repo(tmp_path)
    (work / "app.py").write_text("print('changed')\n", encoding="utf-8")
    (work / "notes.txt").write_text("new notes\n", encoding="utf-8")
    (work / "README.md").unlink()

    info = inspect_project(work)
    assert info["state"] == STATE_LINKED_DIRTY
    by_path = {item["path"]: item["status"] for item in info["changed"]}
    assert by_path["app.py"] == "M"
    assert by_path["notes.txt"] == "A"
    assert by_path["README.md"] == "D"


def test_linked_behind(tmp_path: Path):
    work, bare = make_repo(tmp_path)
    advance_remote(tmp_path, bare, work)

    info = inspect_project(work)
    assert info["state"] == STATE_LINKED_BEHIND
    assert info["behind"] == 1
    assert info["ahead"] == 0
    assert info["blocked"]
    assert any("Pull" in message or "pull" in message for message in info["blocked"])
    assert len(info["incoming"]) == 1
    assert "remote update" in info["incoming"][0]


def test_diverged(tmp_path: Path):
    work, bare = make_repo(tmp_path)
    advance_remote(tmp_path, bare, work)
    (work / "local.txt").write_text("local\n", encoding="utf-8")
    git(["add", "."], work)
    git(["commit", "-m", "local change"], work)

    info = inspect_project(work)
    assert info["state"] == STATE_DIVERGED
    assert info["ahead"] == 1
    assert info["behind"] == 1
    assert info["blocked"]


def test_invalid_paths(tmp_path: Path):
    missing = inspect_project(tmp_path / "does-not-exist")
    assert missing["state"] == STATE_INVALID
    assert missing["blocked"]

    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    assert inspect_project(file_path)["state"] == STATE_INVALID


def test_inspection_never_returns_the_remote_url(tmp_path: Path):
    work, _bare = make_repo(tmp_path)
    payload = json.dumps(inspect_project(work))
    assert GITHUB_URL not in payload
    assert "github.com/acme/demo" in payload
    assert ".git" not in payload


def test_github_remote_parsing():
    assert parse_github_remote("https://github.com/acme/demo.git") == ("acme", "demo")
    assert parse_github_remote("https://github.com/acme/demo") == ("acme", "demo")
    assert parse_github_remote("git@github.com:acme/demo.git") == ("acme", "demo")
    assert parse_github_remote("ssh://git@github.com/acme/demo.git") == ("acme", "demo")
    assert parse_github_remote("https://gitlab.com/acme/demo.git") is None
    assert parse_github_remote("https://user:ghp_secret@github.com/acme/demo.git") is None
    assert parse_github_remote("") is None


def test_porcelain_parsing_reports_renames_as_add_and_delete():
    raw = (
        "?? new.txt\x00"
        " M app.py\x00"
        "D  removed.txt\x00"
        "R  renamed.py\x00old_name.py\x00"
    )
    changes = parse_porcelain_z(raw)
    by_path = {item["path"]: item["status"] for item in changes}
    assert by_path["new.txt"] == "A"
    assert by_path["app.py"] == "M"
    assert by_path["removed.txt"] == "D"
    assert by_path["renamed.py"] == "A"
    assert by_path["old_name.py"] == "D"
    assert changes == sorted(changes, key=lambda item: item["path"].casefold())
