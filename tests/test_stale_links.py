"""A deleted GitHub repository must not keep a folder "linked" to it.

Reproduces the real chat: publish ``plantsense-ai`` -> delete the repo through
JARVIS -> the folder kept its registry row and its ``origin`` remote, so the next
"publish as a new repo" became "update the old repo (0 files, up to date)".
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.agent import tool_registry as tr
from backend.pipeline import gitops, project_links, stale_links

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([*GIT, "-C", str(folder), *args], capture_output=True, text=True)


def _linked_folder(tmp_path: Path, name: str = "plantsense-ai", repo: str = "playingkinggame/plantsense-ai") -> Path:
    """A folder like the one JARVIS publishes: files, a commit, origin and a registry row."""
    folder = tmp_path / name
    folder.mkdir()
    (folder / "app.py").write_text("print('hi')\n")
    subprocess.run(["git", "init", "-q", "-b", "main", str(folder)], check=True)
    _git(folder, "add", ".")
    _git(folder, "commit", "-qm", "first")
    _git(folder, "remote", "add", "origin", f"https://github.com/{repo}")
    owner, _, repo_name = repo.partition("/")
    project_links.upsert_link(folder, owner=owner, repo=repo_name, branch="main", pushed=True)
    return folder


def _remotes(folder: Path) -> list[str]:
    return _git(folder, "remote").stdout.split()


# ------------------------------------------------------------------ detach
def test_detach_removes_link_and_origin_but_keeps_files_and_history(tmp_path):
    folder = _linked_folder(tmp_path)
    result = stale_links.detach_folder(folder, "playingkinggame/plantsense-ai")

    assert result["link_removed"] and result["remote_removed"]
    assert project_links.get_link(folder) is None
    assert _remotes(folder) == []
    assert (folder / "app.py").read_text() == "print('hi')\n"
    assert (folder / ".git").is_dir(), ".git (and its history) must survive"
    assert _git(folder, "log", "--oneline").stdout.strip(), "commits are untouched"


def test_detach_leaves_a_link_to_a_different_repo_alone(tmp_path):
    folder = _linked_folder(tmp_path)
    result = stale_links.detach_folder(folder, "someone/else")
    assert not result["link_removed"] and not result["remote_removed"]
    assert project_links.get_link(folder) is not None
    assert _remotes(folder) == ["origin"]
    project_links.delete_link(path=folder)


def test_detach_works_when_the_folder_has_no_git_directory(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    project_links.upsert_link(folder, owner="me", repo="plain", pushed=True)
    result = stale_links.detach_folder(folder)
    assert result["link_removed"] and not result["remote_removed"]


# ------------------------------------------------------------------ after deleting through JARVIS
def test_unlink_repo_everywhere_cleans_only_matching_folders_case_insensitively(tmp_path):
    gone = _linked_folder(tmp_path, "gone", "PlayingKingGame/Plantsense-AI")
    keep = _linked_folder(tmp_path, "keep", "playingkinggame/other-repo")

    cleaned = stale_links.unlink_repo_everywhere("playingkinggame/plantsense-ai")

    assert [Path(item["path"]).name for item in cleaned] == ["gone"]
    assert project_links.get_link(gone) is None and _remotes(gone) == []
    assert project_links.get_link(keep) is not None and _remotes(keep) == ["origin"]
    project_links.delete_link(path=keep)


@pytest.mark.asyncio
async def test_delete_repo_tool_unlinks_the_local_folder(tmp_path, monkeypatch):
    folder = _linked_folder(tmp_path)

    async def fake_delete(full_name, **kwargs):
        return None

    monkeypatch.setattr(tr.repos, "delete_repo", fake_delete)
    result = await tr._tool_delete_repo({"repo": "playingkinggame/plantsense-ai"}, tr.ToolContext())

    assert "Deleted repository playingkinggame/plantsense-ai." in result.summary
    assert "unlinked 1 local folder" in result.summary
    assert result.data["unlinked_folders"] == [str(folder)] or len(result.data["unlinked_folders"]) == 1
    assert project_links.get_link(folder) is None and _remotes(folder) == []


@pytest.mark.asyncio
async def test_delete_repo_tool_without_linked_folders_keeps_the_plain_message(monkeypatch):
    async def fake_delete(full_name, **kwargs):
        return None

    monkeypatch.setattr(tr.repos, "delete_repo", fake_delete)
    result = await tr._tool_delete_repo({"repo": "nobody/nothing"}, tr.ToolContext())
    assert result.summary == "Deleted repository nobody/nothing."
    assert result.data["unlinked_folders"] == []


@pytest.mark.asyncio
async def test_unlink_project_tool_also_removes_the_origin_remote(tmp_path):
    folder = _linked_folder(tmp_path)
    result = await tr._tool_unlink_project({"path": str(folder)}, tr.ToolContext())
    assert result.data["link_removed"] and result.data["remote_removed"]
    assert _remotes(folder) == []

    with pytest.raises(tr.ToolError):
        await tr._tool_unlink_project({"path": str(folder)}, tr.ToolContext())


# ------------------------------------------------------------------ repo deleted on github.com
class _FakeClient:
    def __init__(self, status: int | Exception):
        self.status = status

    async def request_raw(self, method, path, allow_404=False, **kwargs):
        if isinstance(self.status, Exception):
            raise self.status
        return SimpleNamespace(status_code=self.status)


def _token(monkeypatch, value: str = "ghp_" + "x" * 30):
    monkeypatch.setattr(stale_links.get_settings(), "github_token", value, raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected", [(200, "exists"), (404, "missing"), (500, "unknown"), (403, "unknown")])
async def test_repo_state_only_says_missing_on_a_clean_404(monkeypatch, status, expected):
    _token(monkeypatch)
    import backend.github_api.client as client_module

    monkeypatch.setattr(client_module, "get_client", lambda: _FakeClient(status))
    assert await stale_links.repo_state("me/repo") == expected


@pytest.mark.asyncio
async def test_repo_state_is_unknown_on_network_errors_and_without_a_token(monkeypatch):
    import backend.github_api.client as client_module

    _token(monkeypatch)
    monkeypatch.setattr(client_module, "get_client", lambda: _FakeClient(RuntimeError("offline")))
    assert await stale_links.repo_state("me/repo") == "unknown"

    _token(monkeypatch, "")
    assert await stale_links.repo_state("me/repo") == "unknown"


@pytest.mark.asyncio
async def test_heal_folder_unlinks_a_repo_deleted_on_github(tmp_path, monkeypatch):
    folder = _linked_folder(tmp_path)

    async def missing(full_name):
        return "missing"

    monkeypatch.setattr(stale_links, "repo_state", missing)
    healed = await stale_links.heal_folder(folder)

    assert healed and healed["repo"] == "playingkinggame/plantsense-ai"
    assert "no longer exists on GitHub" in healed["message"]
    assert project_links.get_link(folder) is None and _remotes(folder) == []
    assert (folder / "app.py").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["exists", "unknown"])
async def test_heal_folder_changes_nothing_unless_github_clearly_says_gone(tmp_path, monkeypatch, state):
    folder = _linked_folder(tmp_path)

    async def answer(full_name):
        return state

    monkeypatch.setattr(stale_links, "repo_state", answer)
    assert await stale_links.heal_folder(folder) is None
    assert project_links.get_link(folder) is not None and _remotes(folder) == ["origin"]
    project_links.delete_link(path=folder)


@pytest.mark.asyncio
async def test_heal_folder_ignores_unlinked_and_missing_folders(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert await stale_links.heal_folder(plain) is None
    assert await stale_links.heal_folder(tmp_path / "does-not-exist") is None


@pytest.mark.asyncio
async def test_heal_folder_uses_the_origin_remote_when_the_registry_row_is_gone(tmp_path, monkeypatch):
    """The .git remote alone is enough to look 'linked', so it must be healed too."""
    folder = _linked_folder(tmp_path)
    project_links.delete_link(path=folder)
    asked: list[str] = []

    async def missing(full_name):
        asked.append(full_name)
        return "missing"

    monkeypatch.setattr(stale_links, "repo_state", missing)
    healed = await stale_links.heal_folder(folder)
    assert asked == ["playingkinggame/plantsense-ai"]
    assert healed and healed["removed"]["remote_removed"] and _remotes(folder) == []


# ------------------------------------------------------------------ tools heal before acting
@pytest.mark.asyncio
async def test_push_changes_explains_a_deleted_repo_instead_of_saying_up_to_date(tmp_path, monkeypatch):
    folder = _linked_folder(tmp_path)

    async def healed(path):
        return {"repo": "x/y", "removed": {}, "message": "x/y no longer exists on GitHub, so I unlinked this folder."}

    monkeypatch.setattr(stale_links, "heal_folder", healed)
    with pytest.raises(tr.ToolError) as info:
        await tr._tool_push_changes({"path": str(folder)}, tr.ToolContext())
    assert "no longer exists" in str(info.value)
    assert "publish this folder as a new repo" in str(info.value)
    project_links.delete_link(path=folder)


@pytest.mark.asyncio
async def test_preview_publish_heals_before_deciding_new_or_update(tmp_path, monkeypatch):
    folder = _linked_folder(tmp_path)

    async def boom(path):
        raise RuntimeError("heal-called-first")

    monkeypatch.setattr(stale_links, "heal_folder", boom)
    with pytest.raises(RuntimeError, match="heal-called-first"):
        await tr._tool_preview_publish({"folder_path": str(folder)}, tr.ToolContext())
    project_links.delete_link(path=folder)


@pytest.mark.asyncio
async def test_project_status_reports_the_unlink_as_a_warning(tmp_path, monkeypatch):
    folder = _linked_folder(tmp_path)

    async def missing(full_name):
        return "missing"

    monkeypatch.setattr(stale_links, "repo_state", missing)
    result = await tr._tool_project_status({"path": str(folder)}, tr.ToolContext())
    assert any("no longer exists on GitHub" in w for w in result.data["warnings"])
    assert result.data["state"] == "new", "after healing, the folder can be published as a new repo"
