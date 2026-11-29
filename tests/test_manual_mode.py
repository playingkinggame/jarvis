"""MANUAL publishing preview tests (typed values must win)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.pipeline.manual_mode import create_manual_preview
from backend.schemas import ManualPublishFields


def make_project(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "app.js").write_text("console.log('hi');\n", encoding="utf-8")
    (root / "README.md").write_text("# Existing\n", encoding="utf-8")


def test_manual_preview_uses_typed_values(tmp_path: Path):
    make_project(tmp_path / "proj")
    fields = ManualPublishFields(
        repo_name="my-typed-repo",
        description="Typed by the user",
        visibility="public",
        default_branch="trunk",
        topics=["demo", "Typed Topic"],
        license="mit",
        readme="# Typed README\n",
    )
    bundle = asyncio.run(create_manual_preview(fields, str(tmp_path / "proj"), use_llm=False))
    preview = bundle.preview

    assert preview.mode == "manual"
    assert preview.repo_name == "my-typed-repo"
    assert preview.description == "Typed by the user"
    assert preview.visibility == "public"
    assert preview.default_branch == "trunk"
    assert preview.readme_preview.startswith("# Typed README")
    assert "Typed Topic" in preview.topics or "typed-topic" in preview.topics


def test_manual_preview_rejects_invalid_branch(tmp_path: Path):
    make_project(tmp_path / "proj")
    fields = ManualPublishFields(
        repo_name="repo",
        description="",
        visibility="private",
        default_branch="bad branch name",
    )
    with pytest.raises(ValueError):
        asyncio.run(create_manual_preview(fields, str(tmp_path / "proj"), use_llm=False))


def test_manual_preview_rejects_unknown_license(tmp_path: Path):
    make_project(tmp_path / "proj")
    fields = ManualPublishFields(
        repo_name="repo", description="", visibility="private", default_branch="main", license="nope"
    )
    with pytest.raises(ValueError):
        asyncio.run(create_manual_preview(fields, str(tmp_path / "proj"), use_llm=False))
