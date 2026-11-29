"""Inspect a local folder and decide what can happen to it.

One call returns everything the attach flow needs:

* ``new``           — not a GitHub repository yet; a first publish is possible
* ``linked_clean``  — linked to GitHub and nothing local to push
* ``linked_dirty``  — linked with local changes (or unpushed commits)
* ``linked_behind`` — GitHub has newer commits; push must be blocked
* ``diverged``      — both sides have new commits; push must be blocked
* ``invalid``       — the folder is missing, unreadable or not a directory

GitHub is only contacted when a token is configured and ``fetch=True``; the
inspection itself is read-only and never returns a remote URL that could contain
credentials.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.pipeline import gitops, project_links
from backend.pipeline.scanner import scan_project

logger = logging.getLogger(__name__)

STATE_NEW = "new"
STATE_LINKED_CLEAN = "linked_clean"
STATE_LINKED_DIRTY = "linked_dirty"
STATE_LINKED_BEHIND = "linked_behind"
STATE_DIVERGED = "diverged"
STATE_INVALID = "invalid"

SUGGESTION_THRESHOLD = 0.62
MAX_INCOMING = 10
_GITHUB_REMOTE_RE = re.compile(
    r"^(?:"
    r"https?://(?:[^@/\s]+@)?github\.com/"
    r"|git@github\.com:"
    r"|ssh://git@github\.com/"
    r")([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.IGNORECASE,
)


def parse_github_remote(url: str) -> tuple[str, str] | None:
    """Return ``(owner, repo)`` for a GitHub remote, or None.

    Credentials embedded in an https URL are rejected rather than parsed.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        return None
    if "://" in cleaned:
        before_host, _sep, _rest = cleaned.partition("://")
        authority = cleaned.split("://", 1)[1].split("/", 1)[0]
        if "@" in authority and not cleaned.lower().startswith(("ssh://git@", "https://git@")):
            return None
        if "token" in before_host.lower():
            return None
    match = _GITHUB_REMOTE_RE.match(cleaned)
    if not match:
        return None
    owner, repo = match.group(1), match.group(2)
    if not owner or not repo or owner in {".", ".."} or repo in {".", ".."}:
        return None
    return owner, repo


def parse_porcelain_z(raw: str) -> list[dict[str, str]]:
    """Parse ``git status --porcelain=v1 -z`` into ``{path, status}`` rows.

    Renames (and copies) are reported as a new path plus a deleted old path,
    matching the UI's M/A/D badges.
    """
    tokens = (raw or "").split("\x00")
    changes: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if not token or len(token) < 3:
            continue
        code = token[:2]
        path = token[3:]
        if not path:
            continue
        if "R" in code or "C" in code:
            original = tokens[index] if index < len(tokens) else ""
            if original:
                index += 1
            status = "A" if "C" in code else "A"
            entry = (path, status)
            if entry not in seen:
                seen.add(entry)
                changes.append({"path": path, "status": status})
            if original:
                old = (original, "D")
                if old not in seen:
                    seen.add(old)
                    changes.append({"path": original, "status": "D"})
            continue
        if "?" in code:
            status = "A"
        elif "D" in code:
            status = "D"
        elif "A" in code:
            status = "A"
        else:
            status = "M"
        entry = (path, status)
        if entry not in seen:
            seen.add(entry)
            changes.append({"path": path, "status": status})
    changes.sort(key=lambda item: item["path"].casefold())
    return changes


def changed_files(path: Path | str) -> list[dict[str, str]]:
    """Return every modified, added or deleted path in a work tree."""
    root = Path(path).resolve()
    if not gitops.is_git_repo(root):
        return []
    result = gitops.run_git(
        ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        root,
        check=False,
    )
    if result.returncode != 0:
        return []
    return parse_porcelain_z(result.stdout)


def _current_branch(root: Path) -> str:
    result = gitops.run_git(["rev-parse", "--abbrev-ref", "HEAD"], root, check=False)
    branch = (result.stdout or "").strip()
    return branch if branch and branch != "HEAD" else ""


def _origin_remote(root: Path) -> tuple[str, str] | None:
    result = gitops.run_git(["remote", "get-url", "origin"], root, check=False)
    if result.returncode != 0:
        return None
    return parse_github_remote(result.stdout.strip())


def _has_origin(root: Path) -> bool:
    result = gitops.run_git(["remote"], root, check=False)
    return "origin" in (result.stdout or "").split()


def _scan_stats(root: Path) -> dict[str, Any]:
    """Return size, file count and a privacy-safe stack label."""
    try:
        scan = scan_project(root, max_files=5000)
    except (OSError, ValueError):
        return {"size_mb": 0.0, "file_count": 0, "detected_stack": [], "skipped_files": []}
    stack: list[str] = []
    if scan.primary_language:
        stack.append(scan.primary_language)
    for framework in scan.frameworks:
        if framework not in stack and framework != "HTML":
            stack.append(framework)
    return {
        "size_mb": round(scan.total_bytes / (1024 * 1024), 2),
        "file_count": scan.total_files,
        "detected_stack": stack[:6],
        "skipped_files": scan.skipped_files,
    }


def _incoming(root: Path, branch: str) -> list[str]:
    """Return short descriptions of commits on the remote we do not have."""
    try:
        cleaned = gitops.validate_branch_name(branch)
    except gitops.GitError:
        return []
    result = gitops.run_git(
        ["log", "--oneline", "-n", str(MAX_INCOMING), f"HEAD..origin/{cleaned}"],
        root,
        check=False,
    )
    if result.returncode != 0:
        return []
    return [line.strip()[:200] for line in (result.stdout or "").splitlines() if line.strip()]


def _suggest_existing(root: Path, name: str, stack: list[str]) -> dict[str, Any] | None:
    """Fuzzy-match the folder against the local repository index.

    A suggestion is never auto-linked: the UI asks the user to choose
    "Link to existing" or "Create new".
    """
    if not name:
        return None
    try:
        from backend.memory import repo_index

        candidates = repo_index.search_index(name, limit=10)
    except Exception:  # pragma: no cover - suggestions are best effort
        logger.debug("Could not search the repository index", exc_info=True)
        return None
    if not candidates:
        return None

    from backend.pipeline.duplicate_check import score_repo

    best: tuple[float, str, dict[str, Any]] | None = None
    for candidate in candidates:
        repo_name = candidate["repo_full_name"].split("/")[-1]
        repo = {
            "name": repo_name,
            "description": candidate.get("description") or "",
            "topics": candidate.get("topics") or [],
            "language": candidate.get("language") or "",
        }
        score, reason = score_repo(
            proposed_name=name,
            proposed_description=" ".join(stack),
            proposed_topics=[item.lower().replace(" ", "-") for item in stack],
            repo=repo,
        )
        if best is None or score > best[0]:
            best = (score, reason, candidate)
    if best is None or best[0] < SUGGESTION_THRESHOLD:
        return None
    score, reason, candidate = best
    return {
        "full_name": candidate["repo_full_name"],
        "html_url": candidate.get("html_url") or "",
        "similarity": round(score, 3),
        "reason": reason,
        "private": bool(candidate.get("private")),
    }


def _invalid(path: str, reason: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "name": Path(str(path)).name or str(path),
        "state": STATE_INVALID,
        "repo": None,
        "changed": [],
        "ahead": 0,
        "behind": 0,
        "blocked": [reason],
        "size_mb": 0.0,
        "file_count": 0,
        "detected_stack": [],
        "warnings": [],
        "incoming": [],
        "link_id": None,
        "suggestion": None,
        "is_git_repo": False,
        "skipped_files": [],
    }


def inspect_project(path: str | Path, *, fetch: bool = False) -> dict[str, Any]:
    """Inspect one local folder and return its attach/publish status."""
    raw = str(path or "").strip()
    if not raw:
        return _invalid(raw, "No folder path was provided.")
    try:
        root = Path(raw).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        return _invalid(raw, "Folder not found.")
    if not root.is_dir():
        return _invalid(raw, "The selected path is not a folder.")

    settings = get_settings()
    warnings: list[str] = []
    blocked: list[str] = []
    is_git = gitops.is_git_repo(root)
    stats = _scan_stats(root)

    link = None
    try:
        link = project_links.get_link(root)
    except Exception:  # pragma: no cover - a broken registry must not hide a repo
        logger.debug("Could not read the project link registry", exc_info=True)
        warnings.append("Could not read the local link registry.")

    origin = _origin_remote(root) if is_git else None
    branch = _current_branch(root) if is_git else ""
    if is_git and origin is None and _has_origin(root):
        warnings.append(
            "The origin remote is not a github.com repository (or contains credentials). "
            "GitPilot will not push to it; link the folder to a GitHub repository instead."
        )

    owner: str | None = None
    repo_name: str | None = None
    source = ""
    if link and origin and (link["owner"], link["repo"]) != origin:
        warnings.append(
            f"The stored link points to {link['owner']}/{link['repo']} but git origin points to "
            f"{origin[0]}/{origin[1]}; using the git origin. Re-link the folder to fix this."
        )
    if origin:
        owner, repo_name = origin
        source = "git"
    elif link:
        owner, repo_name = link["owner"], link["repo"]
        source = "link"
    if link and source == "link":
        branch = branch or link["branch"] or "main"
    if not branch:
        branch = (link["branch"] if link else "") or "main"

    changed = changed_files(root) if is_git else []
    if is_git and not _has_origin(root) and not link:
        warnings.append("This git repository has no origin remote.")
    if is_git and not _current_branch(root):
        warnings.append("HEAD is detached; check out a branch before pushing.")

    ahead = 0
    behind = 0
    incoming: list[str] = []
    if is_git and owner and repo_name:
        if fetch and settings.github_token:
            try:
                gitops.fetch(root, token=settings.github_token)
            except gitops.GitError as exc:
                warnings.append(f"Could not fetch from GitHub: {str(exc)[:200]}")
        try:
            ahead, behind = gitops.ahead_behind(root, branch)
        except gitops.GitError as exc:
            warnings.append(f"Could not compare with the remote: {str(exc)[:200]}")
        remote_ref = gitops.run_git(
            ["rev-parse", "--verify", f"origin/{branch}"], root, check=False
        )
        if remote_ref.returncode != 0:
            warnings.append("No local tracking ref for this branch yet; GitHub was not contacted.")
        if behind > 0:
            incoming = _incoming(root, branch)
            blocked.append(
                f"GitHub has {behind} new commit(s) on '{branch}'. Pull them before pushing; "
                "GitPilot never force-pushes."
            )
        if ahead > 0 and behind == 0:
            warnings.append(f"{ahead} local commit(s) are not on GitHub yet; the push will include them.")

    if owner and repo_name:
        if behind > 0 and ahead > 0:
            state = STATE_DIVERGED
        elif behind > 0:
            state = STATE_LINKED_BEHIND
        elif changed or ahead > 0:
            state = STATE_LINKED_DIRTY
        else:
            state = STATE_LINKED_CLEAN
    else:
        state = STATE_NEW

    if state == STATE_NEW and link is None and is_git and origin is None:
        warnings.append("No GitHub origin remote; publishing will create a new repository.")
    if state != STATE_NEW and not is_git:
        blocked.append(
            "This folder is linked but is not a git repository, so changes cannot be pushed. "
            "Publish it again to re-create git history."
        )
        state = STATE_LINKED_CLEAN
    if any(item.get("status") == "M" for item in changed) and is_git:
        unmerged = gitops.run_git(["diff", "--name-only", "--diff-filter=U"], root, check=False)
        if (unmerged.stdout or "").strip():
            blocked.append("This repository has unresolved merge conflicts; resolve them first.")

    suggestion = None
    if state == STATE_NEW and not is_git:
        suggestion = _suggest_existing(root, root.name, stats["detected_stack"])
        if suggestion:
            warnings.append(
                f"This looks like the existing repository {suggestion['full_name']}. "
                "Link to it instead of creating a duplicate."
            )

    repo_payload = (
        {
            "owner": owner,
            "name": repo_name,
            "branch": branch,
            "url": f"https://github.com/{owner}/{repo_name}",
        }
        if owner and repo_name
        else None
    )

    return {
        "path": str(root),
        "name": root.name,
        "state": state,
        "repo": repo_payload,
        "changed": changed,
        "ahead": ahead,
        "behind": behind,
        "blocked": blocked,
        "size_mb": stats["size_mb"],
        "file_count": stats["file_count"],
        "detected_stack": stats["detected_stack"],
        "warnings": warnings,
        "incoming": incoming,
        "link_id": link["id"] if link else None,
        "suggestion": suggestion,
        "skipped_files": stats["skipped_files"],
        "is_git_repo": is_git,
        "source": source or "none",
        "remote_known": bool(owner and repo_name),
        "branch": branch,
    }


def state_label(state: str) -> str:
    """Return a short human label for a state (used by tools and the UI)."""
    return {
        STATE_NEW: "New project",
        STATE_LINKED_CLEAN: "Up to date",
        STATE_LINKED_DIRTY: "Changes to push",
        STATE_LINKED_BEHIND: "Behind remote",
        STATE_DIVERGED: "Diverged",
        STATE_INVALID: "Invalid folder",
    }.get(state, state)


def summarize_change_counts(changes: list[dict[str, str]]) -> dict[str, int]:
    """Count M/A/D rows for compact summaries."""
    counts = {"modified": 0, "added": 0, "deleted": 0}
    for item in changes:
        key = {"M": "modified", "A": "added", "D": "deleted"}.get(item.get("status", ""), "")
        if key:
            counts[key] += 1
    return counts


def is_windows() -> bool:
    """Expose the platform check for callers formatting paths."""
    return os.name == "nt"
