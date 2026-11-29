"""Local project scanning.

The scanner never sends file contents anywhere.  It produces a structural
summary (languages, frameworks, flags, commands) that is safe to place in an
LLM prompt.  Manifests are parsed locally for dependency names only.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from backend.config import get_settings
from backend.pipeline import gitops

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "env",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".idea",
    ".vscode",
    "coverage",
    "htmlcov",
    "__pypackages__",
}
IGNORED_SUFFIXES = {".pyc", ".pyo", ".log", ".swp", ".tmp"}
IGNORED_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
_ALWAYS_IGNORED = {".git", ".hg", ".svn"}
MAX_SKIPPED = 200

LANGUAGE_BY_SUFFIX = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".vue": "Vue",
    ".svelte": "Svelte",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".sass": "SCSS",
    ".less": "LESS",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".rb": "Ruby",
    ".php": "PHP",
    ".cs": "C#",
    ".fs": "F#",
    ".swift": "Swift",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".m": "Objective-C",
    ".mm": "Objective-C",
    ".scala": "Scala",
    ".clj": "Clojure",
    ".ex": "Elixir",
    ".exs": "Elixir",
    ".erl": "Erlang",
    ".dart": "Dart",
    ".r": "R",
    ".jl": "Julia",
    ".lua": "Lua",
    ".pl": "Perl",
    ".sh": "Shell",
    ".bash": "Shell",
    ".ps1": "PowerShell",
    ".bat": "Batch",
    ".sql": "SQL",
    ".sol": "Solidity",
    ".zig": "Zig",
    ".nim": "Nim",
}

ASSET_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp",
    ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".mp4", ".webm", ".pdf",
}
DOC_SUFFIXES = {".md", ".rst", ".txt", ".adoc"}
CONFIG_SUFFIXES = {".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".lock", ".env"}
CONFIG_NAMES = {
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    ".gitignore",
    ".dockerignore",
    ".editorconfig",
    "makefile",
    "justfile",
    "procfile",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "package.json",
    "tsconfig.json",
    "vite.config.ts",
    "vite.config.js",
    "next.config.js",
    "next.config.mjs",
    "cargo.toml",
    "go.mod",
    "gemfile",
    "pom.xml",
    "build.gradle",
    "composer.json",
}
FRAMEWORK_BY_DEPENDENCY = {
    "react": "React",
    "next": "Next.js",
    "vue": "Vue",
    "svelte": "Svelte",
    "angular": "Angular",
    "express": "Express",
    "fastify": "Fastify",
    "nestjs": "NestJS",
    "@nestjs/core": "NestJS",
    "vite": "Vite",
    "webpack": "Webpack",
    "tailwindcss": "Tailwind CSS",
    "electron": "Electron",
    "axios": "Axios",
    "prisma": "Prisma",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "starlette": "Starlette",
    "sqlalchemy": "SQLAlchemy",
    "pydantic": "Pydantic",
    "streamlit": "Streamlit",
    "pandas": "pandas",
    "numpy": "NumPy",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "pytest": "pytest",
    "celery": "Celery",
    "gin": "Gin",
    "echo": "Echo",
    "fiber": "Fiber",
    "axum": "Axum",
    "actix-web": "Actix Web",
    "rocket": "Rocket",
}
_TEST_PATH_PARTS = {"tests", "test", "__tests__", "spec", "specs"}
_TEST_NAME_RE = re.compile(r"(^test_.*\.py$|.*_test\.py$|.*\.(test|spec)\.(js|jsx|ts|tsx)$)", re.IGNORECASE)


@dataclass(frozen=True)
class ScannedFile:
    """A single publishable project file."""

    path: str
    size: int
    language: str | None


@dataclass
class ProjectScan:
    """Structural description of a project on disk."""

    root: Path
    name: str
    files: list[ScannedFile] = field(default_factory=list)
    total_bytes: int = 0
    total_files: int = 0
    languages: dict[str, int] = field(default_factory=dict)
    language_percentages: dict[str, float] = field(default_factory=dict)
    extensions: dict[str, int] = field(default_factory=dict)
    top_level: list[str] = field(default_factory=list)
    manifests: list[str] = field(default_factory=list)
    frameworks: list[str] = field(default_factory=list)
    entry_points: list[str] = field(default_factory=list)
    run_commands: dict[str, str] = field(default_factory=dict)
    test_files: int = 0
    binary_files: int = 0
    truncated: bool = False
    has_readme: bool = False
    has_license: bool = False
    has_gitignore: bool = False
    has_env_example: bool = False
    has_tests: bool = False
    has_ci: bool = False
    has_docker: bool = False
    has_manifest: bool = False
    #: ``{path, reason}`` rows for ignored/excluded paths shown in the preview.
    skipped_files: list[dict[str, str]] = field(default_factory=list)

    @property
    def primary_language(self) -> str | None:
        """The language with the most bytes, if any."""
        if not self.languages:
            return None
        return max(self.languages.items(), key=lambda item: item[1])[0]

    def summary(self) -> dict[str, Any]:
        """Return a privacy-safe summary suitable for an LLM prompt."""
        return {
            "name": self.name,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "languages": self.language_percentages,
            "primary_language": self.primary_language,
            "frameworks": self.frameworks,
            "top_level": self.top_level,
            "entry_points": self.entry_points,
            "run_commands": self.run_commands,
            "has_readme": self.has_readme,
            "has_license": self.has_license,
            "has_gitignore": self.has_gitignore,
            "has_env_example": self.has_env_example,
            "has_tests": self.has_tests,
            "has_ci": self.has_ci,
            "has_docker": self.has_docker,
            "manifests": self.manifests,
            "test_files": self.test_files,
            "truncated": self.truncated,
        }


def _normalized_patterns() -> list[str]:
    """Return configured exclusions plus the always-ignored VCS folders."""
    patterns = [str(item).strip().replace("\\", "/") for item in get_settings().excluded_paths]
    return [item for item in patterns if item] + sorted(_ALWAYS_IGNORED)


def is_excluded_path(rel: str) -> bool:
    """Return True when a relative path matches the configured exclusion list.

    A name without a slash matches any path component (``node_modules``); a
    glob (``*.db``) matches the relative path or the base name.
    """
    normalized = str(rel or "").replace("\\", "/").strip("/")
    if not normalized:
        return False
    lowered = normalized.casefold()
    parts = [part.casefold() for part in lowered.split("/") if part]
    if not parts:
        return False
    if any(part in _ALWAYS_IGNORED for part in parts):
        return True
    for pattern in _normalized_patterns():
        candidate = pattern.casefold().strip("/")
        if not candidate:
            continue
        if any(char in candidate for char in "*?["):
            if fnmatch.fnmatch(lowered, candidate) or fnmatch.fnmatch(parts[-1], candidate):
                return True
            if "/" in candidate and fnmatch.fnmatch(lowered, f"*/{candidate}"):
                return True
            continue
        if "/" in candidate:
            if lowered == candidate or lowered.startswith(candidate + "/"):
                return True
        elif candidate in parts:
            return True
    return False


def should_ignore(rel_parts: tuple[str, ...], name: str) -> bool:
    """Return True for directories/files excluded from ingest and publishing."""
    rel = "/".join([*rel_parts, name])
    if is_excluded_path(rel):
        return True
    if any(part in IGNORED_DIRS for part in rel_parts):
        return True
    if name in IGNORED_NAMES:
        return True
    return os.path.splitext(name)[1].lower() in IGNORED_SUFFIXES


def _add_skipped(skipped: list[dict[str, str]], seen: set[str], rel: str, reason: str) -> None:
    if rel in seen or len(skipped) >= MAX_SKIPPED:
        return
    seen.add(rel)
    skipped.append({"path": rel, "reason": reason})


def collect_project_files(
    root: Path | str,
    *,
    max_files: int = 5000,
    skipped: list[dict[str, str]] | None = None,
    include_ignored: bool = False,
) -> list[tuple[Path, str]]:
    """Return publishable ``(absolute_path, relative_posix_path)`` rows.

    Inside a git repository the candidate list comes from
    ``git ls-files --cached --others --exclude-standard``.  Other folders use a
    pruned walk with the configurable exclusion list.  ``include_ignored=True``
    is used by the sensitive scanner, which must still see secret files that a
    ``.gitignore`` hides.
    """
    root_path = Path(root).resolve()
    skip_rows = skipped if skipped is not None else []
    skip_seen = {row["path"] for row in skip_rows}
    collected: list[tuple[Path, str]] = []
    known: set[str] | None = None
    if not include_ignored and gitops.is_git_repo(root_path):
        known = set(gitops.list_project_files(root_path))

    for current, dirnames, filenames in os.walk(root_path, topdown=True, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(root_path).as_posix()
        prefix = "" if relative_dir == "." else f"{relative_dir}/"
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            rel = f"{prefix}{name}"
            if is_excluded_path(rel) or (known is None and name in IGNORED_DIRS):
                # VCS metadata is implementation detail, not a skipped project file.
                if name not in _ALWAYS_IGNORED:
                    _add_skipped(skip_rows, skip_seen, rel + "/", "Excluded by GitPilot")
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = f"{prefix}{name}"
            if is_excluded_path(rel):
                if not any(part in _ALWAYS_IGNORED for part in rel.split("/")):
                    _add_skipped(skip_rows, skip_seen, rel, "Excluded by GitPilot")
                continue
            if known is not None:
                if rel not in known:
                    _add_skipped(skip_rows, skip_seen, rel, "Ignored by .gitignore")
                    continue
            elif name in IGNORED_NAMES or os.path.splitext(name)[1].lower() in IGNORED_SUFFIXES:
                _add_skipped(skip_rows, skip_seen, rel, "Excluded by GitPilot")
                continue
            path = current_path / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            collected.append((path, rel))
            if len(collected) >= max_files:
                return collected
    return collected


def iter_project_files(
    root: Path | str,
    *,
    max_files: int = 5000,
    include_ignored: bool = False,
) -> Iterator[tuple[Path, str]]:
    """Yield ``(absolute_path, relative_posix_path)`` for project files."""
    yield from collect_project_files(
        root, max_files=max_files, include_ignored=include_ignored
    )


def read_text_sample(path: Path, max_bytes: int = 256_000) -> str | None:
    """Read a small text sample, returning None for binary or unreadable files."""
    try:
        info = path.stat()
        if info.st_size > max_bytes:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def _parse_package_json(text: str) -> tuple[list[str], dict[str, str]]:
    try:
        payload = json.loads(text)
    except ValueError:
        return [], {}
    if not isinstance(payload, dict):
        return [], {}
    dependencies: list[str] = []
    for key in ("dependencies", "devDependencies", "peerDependencies"):
        value = payload.get(key)
        if isinstance(value, dict):
            dependencies.extend(str(name) for name in value)
    scripts = {
        str(key): str(value)
        for key, value in (payload.get("scripts") or {}).items()
        if isinstance(value, str)
    }
    return dependencies, scripts


def _detect_from_text(text: str, known: dict[str, str], found: set[str]) -> None:
    lowered = text.lower()
    for dependency, framework in known.items():
        if dependency in lowered:
            found.add(framework)


def _detect_frameworks(
    root: Path,
) -> tuple[list[str], dict[str, str], list[str]]:
    found: set[str] = set()
    commands: dict[str, str] = {}
    manifests: list[str] = []

    def read_manifest(name: str) -> str | None:
        path = root / name
        if not path.is_file():
            return None
        manifests.append(name)
        return read_text_sample(path, 128_000)

    package_text = read_manifest("package.json")
    if package_text:
        dependencies, scripts = _parse_package_json(package_text)
        for dependency in dependencies:
            framework = FRAMEWORK_BY_DEPENDENCY.get(dependency.lower())
            if framework:
                found.add(framework)
        for script in ("dev", "start", "build", "test"):
            if script in scripts:
                commands[script] = f"npm run {script}"
        if "react" in {dep.lower() for dep in dependencies}:
            found.add("React")

    for name in ("pyproject.toml", "requirements.txt", "setup.py", "Pipfile"):
        text = read_manifest(name)
        if text:
            _detect_from_text(text, FRAMEWORK_BY_DEPENDENCY, found)

    for name in ("go.mod", "Cargo.toml", "Gemfile", "pom.xml", "build.gradle"):
        text = read_manifest(name)
        if text:
            _detect_from_text(text, FRAMEWORK_BY_DEPENDENCY, found)

    if (root / "manage.py").is_file():
        found.add("Django")
    if (root / "index.html").is_file():
        found.add("HTML")
    if (root / "Dockerfile").is_file() or (root / "docker-compose.yml").is_file():
        found.add("Docker")

    if "dev" not in commands and (root / "main.py").is_file():
        commands["start"] = "python main.py"
    if "test" not in commands and (
        (root / "tests").is_dir() or (root / "pytest.ini").is_file() or (root / "conftest.py").is_file()
    ):
        commands["test"] = "pytest"

    return sorted(found), commands, manifests


def _looks_like_entry_point(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    if name in {
        "main.py",
        "app.py",
        "server.py",
        "manage.py",
        "cli.py",
        "__main__.py",
        "index.js",
        "index.ts",
        "main.js",
        "main.ts",
        "main.tsx",
        "app.js",
        "app.tsx",
    }:
        return True
    return rel in {"src/main.py", "src/index.js", "src/index.ts", "src/main.tsx", "cmd/main.go"}


def scan_project(
    root: Path | str,
    *,
    max_files: int = 5000,
    name: str | None = None,
) -> ProjectScan:
    """Scan a project directory and return structural statistics.

    ``name`` overrides the display name when the folder on disk is a workspace
    copy (for example ``workspace/<id>/source``).
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise ValueError(f"Project folder not found: {root_path}")

    files: list[ScannedFile] = []
    language_bytes: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    top_level: set[str] = set()
    file_names: list[str] = []
    test_files = 0
    binary_files = 0
    total_bytes = 0
    truncated = False
    skipped_files: list[dict[str, str]] = []

    for path, rel in collect_project_files(
        root_path, max_files=max_files, skipped=skipped_files
    ):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        suffix = path.suffix.lower()
        language = LANGUAGE_BY_SUFFIX.get(suffix)
        files.append(ScannedFile(path=rel, size=size, language=language))
        total_bytes += size
        extensions[suffix or "(none)"] += 1
        file_names.append(rel)
        parts = rel.split("/")
        top_level.add(parts[0] if len(parts) > 1 else rel)
        if language:
            language_bytes[language] += size
        if suffix in ASSET_SUFFIXES:
            binary_files += 1
        if _TEST_NAME_RE.match(path.name) or any(part.lower() in _TEST_PATH_PARTS for part in parts[:-1]):
            test_files += 1
        if len(files) >= max_files:
            truncated = True
            break

    frameworks, run_commands, manifests = _detect_frameworks(root_path)
    lowered_names = {name.lower() for name in file_names}
    has_readme = any(name.startswith("readme") for name in lowered_names)
    has_license = any(name.startswith("license") or name.startswith("licence") for name in lowered_names)
    has_ci = any(name.lower().startswith(".github/workflows/") for name in file_names)
    has_docker = "dockerfile" in lowered_names or "docker-compose.yml" in lowered_names
    entry_points = [rel for rel in file_names if _looks_like_entry_point(rel)][:8]

    grand_total = sum(language_bytes.values()) or 1
    language_percentages = {
        name: round(value * 100 / grand_total, 1)
        for name, value in language_bytes.most_common(15)
    }

    return ProjectScan(
        root=root_path,
        name=(name or root_path.name).strip() or root_path.name,
        files=files,
        total_bytes=total_bytes,
        total_files=len(files),
        languages=dict(language_bytes.most_common(15)),
        language_percentages=language_percentages,
        extensions=dict(extensions.most_common(20)),
        top_level=sorted(top_level)[:25],
        manifests=manifests,
        frameworks=frameworks,
        entry_points=entry_points,
        run_commands=run_commands,
        test_files=test_files,
        binary_files=binary_files,
        truncated=truncated,
        has_readme=has_readme,
        has_license=has_license,
        has_gitignore=".gitignore" in lowered_names,
        has_env_example=any(name.startswith(".env.example") for name in lowered_names),
        has_tests=test_files > 0 or any(part in _TEST_PATH_PARTS for rel in file_names for part in rel.split("/")[:-1]),
        has_ci=has_ci,
        has_docker=has_docker,
        has_manifest=bool(manifests),
        skipped_files=skipped_files,
    )
