"""Local project scanner tests using a temporary directory."""

from __future__ import annotations

from pathlib import Path

from backend.pipeline.scanner import scan_project


def build_project(root: Path) -> None:
    (root / "src").mkdir(parents=True)
    (root / "src" / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (root / "src" / "app.js").write_text("console.log('hi');\n", encoding="utf-8")
    (root / "README.md").write_text("# Demo\n", encoding="utf-8")
    (root / "requirements.txt").write_text("fastapi==0.115.0\nhttpx\n", encoding="utf-8")
    (root / "package.json").write_text('{"name": "demo", "dependencies": {"react": "^18"}}', encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "ignored.js").write_text("x", encoding="utf-8")


def test_scan_counts_files_and_ignores_vendor_dirs(tmp_path: Path):
    build_project(tmp_path)
    scan = scan_project(tmp_path)
    assert scan.total_files >= 5
    paths = [item.path for item in scan.files]
    assert not any("node_modules" in path for path in paths)
    assert "src/main.py" in paths


def test_scan_detects_languages(tmp_path: Path):
    build_project(tmp_path)
    scan = scan_project(tmp_path)
    assert "Python" in scan.languages
    assert "JavaScript" in scan.languages
    assert scan.language_percentages
    assert scan.primary_language


def test_scan_summary_is_json_safe(tmp_path: Path):
    build_project(tmp_path)
    summary = scan_project(tmp_path).summary()
    assert isinstance(summary, dict)
    assert summary.get("name")
    assert "total_files" in summary or "files" in summary
