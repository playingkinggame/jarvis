"""Folder browser tests: roots, traversal, hidden folders and git badges."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

os.environ["BACKGROUND_JOBS"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402

config.get_settings.cache_clear()

from backend.main import app  # noqa: E402
from backend.routes.fs_browser import is_loopback_host  # noqa: E402


def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def allowed(tmp_path, monkeypatch):
    """Restrict the browser to one temporary root."""
    settings = config.get_settings()
    monkeypatch.setattr(settings, "allowed_roots", [str(tmp_path)], raising=False)
    return tmp_path


def _git_config(folder: Path, url: str) -> None:
    git_dir = folder / ".git"
    git_dir.mkdir(parents=True, exist_ok=True)
    (git_dir / "config").write_text(
        '[core]\n\trepositoryformatversion = 0\n[remote "origin"]\n'
        f"\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n",
        encoding="utf-8",
    )


def test_roots_include_the_configured_root(allowed):
    with client() as api:
        response = api.get("/api/fs/roots")
        assert response.status_code == 200
        body = response.json()
        assert str(allowed) in body["allowed_roots"]
        assert body["home"]
        assert isinstance(body["items"], list)
        assert isinstance(body["native_dialog"], bool)


def test_list_returns_only_folders_with_git_flags(allowed):
    (allowed / "alpha").mkdir()
    _git_config(allowed / "alpha", "https://github.com/acme/demo.git")
    (allowed / "beta").mkdir()
    (allowed / "gamma").mkdir()
    (allowed / "notes.txt").write_text("not a folder", encoding="utf-8")

    with client() as api:
        response = api.get("/api/fs/list", params={"path": str(allowed)})
        assert response.status_code == 200
        body = response.json()
        names = [item["name"] for item in body["items"]]
        assert names == ["alpha", "beta", "gamma"]
        assert "notes.txt" not in names

        alpha = next(item for item in body["items"] if item["name"] == "alpha")
        assert alpha["is_git_repo"] is True
        assert alpha["has_github_origin"] is True
        beta = next(item for item in body["items"] if item["name"] == "beta")
        assert beta["is_git_repo"] is False
        assert beta["has_github_origin"] is False

        # The remote URL is never returned, only the boolean badge.
        assert "acme/demo" not in json.dumps(body["items"])
        assert "https://github.com" not in json.dumps(body["items"])


def test_hidden_folders_are_hidden_by_default(allowed):
    (allowed / ".secret").mkdir()
    (allowed / "visible").mkdir()

    with client() as api:
        hidden = api.get("/api/fs/list", params={"path": str(allowed)}).json()
        assert [item["name"] for item in hidden["items"]] == ["visible"]

        shown = api.get(
            "/api/fs/list", params={"path": str(allowed), "show_hidden": "true"}
        ).json()
        assert {item["name"] for item in shown["items"]} == {".secret", "visible"}


def test_parent_traversal_is_rejected(allowed):
    (allowed / "project").mkdir()
    with client() as api:
        response = api.get("/api/fs/list", params={"path": f"{allowed / 'project'}/.."})
        assert response.status_code == 400
        assert "traversal" in response.json()["detail"].lower()


def test_paths_outside_allowed_roots_are_rejected(allowed, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "elsewhere"
    outside.mkdir()
    with client() as api:
        response = api.get("/api/fs/list", params={"path": str(outside)})
        assert response.status_code == 400
        assert "allowed_roots" in response.json()["detail"].lower()


def test_missing_folder_and_files_are_rejected(allowed):
    (allowed / "file.txt").write_text("x", encoding="utf-8")
    with client() as api:
        missing = api.get("/api/fs/list", params={"path": str(allowed / "nope")})
        assert missing.status_code == 400
        not_folder = api.get("/api/fs/list", params={"path": str(allowed / "file.txt")})
        assert not_folder.status_code == 400


def test_entry_limit_and_truncation(allowed):
    for index in range(5):
        (allowed / f"folder{index}").mkdir()
    with client() as api:
        response = api.get("/api/fs/list", params={"path": str(allowed), "limit": 2})
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 2
        assert body["truncated"] is True


def test_loopback_helper_rejects_remote_hosts():
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    assert is_loopback_host("localhost")
    assert is_loopback_host("testclient")
    assert not is_loopback_host("192.168.1.50")
    assert not is_loopback_host("10.0.0.4")


def test_attach_route_inspects_a_folder(allowed):
    project = allowed / "demo-project"
    project.mkdir()
    (project / "main.py").write_text("print('hello')\n", encoding="utf-8")

    with client() as api:
        response = api.post("/api/projects/attach", json={"path": str(project)})
        assert response.status_code == 200
        body = response.json()
        assert body["state"] == "new"
        assert body["name"] == "demo-project"
        assert body["project_id"].startswith("p_")
        assert body["repo"] is None

        recent = api.get("/api/projects/recent")
        assert recent.status_code == 200
        assert "items" in recent.json()

        status = api.get(f"/api/projects/{body['project_id']}")
        assert status.status_code == 200
        assert status.json()["state"] == "new"


def test_attach_route_rejects_outside_paths(allowed, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside-attach") / "project"
    outside.mkdir()
    with client() as api:
        response = api.post("/api/projects/attach", json={"path": str(outside)})
        assert response.status_code in {400, 403}
        assert "allowed_roots" in response.json()["detail"].lower()
