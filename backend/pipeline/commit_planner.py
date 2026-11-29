"""Plan several logical commits instead of one large dump.

Grouping is deterministic, covers every publishable file exactly once, and
never includes generated or sensitive paths unless the caller supplied them.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from backend.pipeline.scanner import ASSET_SUFFIXES, CONFIG_NAMES, DOC_SUFFIXES
from backend.schemas import CommitPlanItem

MAX_COMMITS = 8
MAX_MESSAGE_CHARS = 200
_TEST_PARTS = {"tests", "test", "__tests__", "spec", "specs"}


def _validate_files(files: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    for rel in files:
        value = (rel or "").replace("\\", "/").strip().lstrip("/")
        if not value or value in {".", ".."} or ".." in value.split("/") or "\x00" in value:
            continue
        if value not in cleaned:
            cleaned.append(value)
    return sorted(cleaned)


def _category(rel: str) -> str:
    parts = rel.split("/")
    name = parts[-1].lower()
    first = parts[0].lower()
    suffix = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if name.startswith(("readme", "license", "licence", "changelog", "contributing")) or first == "docs":
        return "docs"
    if any(part.lower() in _TEST_PARTS for part in parts[:-1]) or name.startswith("test_") or "_test." in name or ".test." in name or ".spec." in name:
        return "tests"
    if first in {".github", ".config", ".devcontainer"} or name.startswith(".") or name in CONFIG_NAMES or suffix in {".yml", ".yaml", ".toml", ".ini", ".cfg", ".lock"}:
        return "config"
    if suffix in ASSET_SUFFIXES:
        return "assets"
    if suffix in DOC_SUFFIXES:
        return "docs"
    return "source"


def _message_for(category: str, project_name: str) -> str:
    readable = project_name.replace("-", " ").replace("_", " ").strip() or "project"
    return {
        "config": "chore: add project configuration and tooling",
        "source": f"feat: add {readable} source",
        "tests": "test: add automated tests",
        "docs": "docs: add project documentation",
        "assets": "chore: add static assets",
    }.get(category, f"feat: add {readable}")


def build_commit_plan(
    files: Iterable[str],
    project_name: str,
    *,
    max_commits: int = MAX_COMMITS,
) -> list[CommitPlanItem]:
    """Group files into ordered logical commits."""
    cleaned = _validate_files(files)
    if not cleaned:
        return []
    if len(cleaned) <= 2:
        return [CommitPlanItem(message=f"feat: add {project_name or 'initial'} project files", files=cleaned)]

    groups: "OrderedDict[str, list[str]]" = OrderedDict()
    for rel in cleaned:
        groups.setdefault(_category(rel), []).append(rel)

    order = ["config", "source", "tests", "assets", "docs"]
    ordered_groups = [(key, groups[key]) for key in order if key in groups]
    ordered_groups.extend((key, value) for key, value in groups.items() if key not in order)

    if len(ordered_groups) > max_commits:
        keep = ordered_groups[: max_commits - 1]
        remainder = [rel for _key, values in ordered_groups[max_commits - 1 :] for rel in values]
        ordered_groups = keep + [("remaining", remainder)]

    plan: list[CommitPlanItem] = []
    for category, paths in ordered_groups:
        if not paths:
            continue
        message = (
            f"chore: add remaining {project_name or 'project'} files"
            if category == "remaining"
            else _message_for(category, project_name)
        )
        plan.append(CommitPlanItem(message=message, files=sorted(paths)))
    return plan


def _clean_message(message: str) -> str:
    cleaned = " ".join((message or "").replace("\r", " ").replace("\n", " ").split())
    return cleaned[:MAX_MESSAGE_CHARS]


def build_plan_from_messages(
    files: Iterable[str],
    messages: Iterable[str],
    *,
    fallback_name: str = "project",
) -> list[CommitPlanItem]:
    """Distribute files across user-provided commit messages."""
    cleaned = _validate_files(files)
    cleaned_messages = [msg for msg in (_clean_message(item) for item in messages) if msg]
    if not cleaned:
        return []
    if not cleaned_messages:
        return build_commit_plan(cleaned, fallback_name)
    cleaned_messages = cleaned_messages[:MAX_COMMITS]

    if len(cleaned_messages) == 1:
        return [CommitPlanItem(message=cleaned_messages[0], files=cleaned)]

    plan: list[CommitPlanItem] = []
    total = len(cleaned)
    index = 0
    for position, message in enumerate(cleaned_messages):
        remaining_messages = len(cleaned_messages) - position
        remaining_files = total - index
        take = max(1, remaining_files // remaining_messages)
        chunk = cleaned[index : index + take]
        index += len(chunk)
        if not chunk:
            continue
        if plan and index < total and position == len(cleaned_messages) - 1:
            chunk = cleaned[index - len(chunk) :]
        plan.append(CommitPlanItem(message=message, files=chunk))
    if index < total:
        plan[-1] = CommitPlanItem(message=plan[-1].message, files=sorted(plan[-1].files + cleaned[index:]))
    return plan
