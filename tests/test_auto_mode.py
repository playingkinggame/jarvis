"""AUTO publishing preview tests (LLM disabled, no GitHub calls)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from backend.pipeline.auto_mode import create_auto_preview


def make_project(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "main.py").write_text(
        "import fastapi\n\napp = fastapi.FastAPI()\n", encoding="utf-8"
    )
    (root / "README.md").write_text("# Sample tool\n\nDoes sample things.\n", encoding="utf-8")
    (root / "requirements.txt").write_text("fastapi\nhttpx\n", encoding="utf-8")
    (root / ".env").write_text("GITHUB_TOKEN=ghp_" + "e" * 36 + "\n", encoding="utf-8")


def test_auto_preview_blocks_sensitive_files(tmp_path: Path):
    make_project(tmp_path / "sample")
    bundle = asyncio.run(create_auto_preview(str(tmp_path / "sample"), use_llm=False))

    preview = bundle.preview
    assert preview.mode == "auto"
    assert preview.job_id
    assert preview.repo_name
    assert preview.file_count >= 2
    blocked = {item.path for item in preview.sensitive_files}
    assert ".env" in blocked
    assert preview.commit_plan
    assert preview.visibility == "private"


def test_auto_preview_does_not_include_secret_values(tmp_path: Path):
    make_project(tmp_path / "sample")
    bundle = asyncio.run(create_auto_preview(str(tmp_path / "sample"), use_llm=False))
    serialized = bundle.preview.model_dump_json()
    assert "ghp_" + "e" * 36 not in serialized
    assert preview_paths(bundle) is not None


def preview_paths(bundle) -> set[str]:
    return {str(item.path) for item in bundle.preview.sensitive_files}
