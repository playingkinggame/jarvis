"""Keep a local folder's GitHub link honest after the repository is deleted.

Why this exists: publishing writes two pieces of "repo info" next to your files:

* JARVIS's own registry row (folder -> ``owner/repo``), and
* a real ``.git`` folder whose ``origin`` remote points at that repository.

Deleting the repository on GitHub removes neither.  The folder then still looks
"linked", so "publish this folder as a new repo" turned into "update the old
repo" (0 files, "up to date") and every ``Get repo`` ended in a 404.

Two entry points fix that:

* :func:`unlink_repo_everywhere` runs right after JARVIS deletes a repository.
* :func:`heal_folder` runs before publish/push/status and notices a repository
  that was deleted on github.com (or anywhere else).

Safety rules: only the registry row and the ``origin`` remote that points at the
missing repository are removed.  Files, the ``.git`` history and commits are
never touched, so everything is reversible (publish again, or ``git remote add``).
Nothing is changed when GitHub's answer is uncertain (network error, rate limit,
bad token): only a clean HTTP 404 counts as "gone".
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from backend.config import get_settings
from backend.pipeline import gitops, project_links
from backend.pipeline.folder_inspect import parse_github_remote
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

RepoState = Literal["exists", "missing", "unknown"]


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def _origin_full_name(root: Path) -> str | None:
    """``owner/repo`` of the folder's origin remote (None when absent or not GitHub)."""
    try:
        if not gitops.is_git_repo(root):
            return None
        result = gitops.run_git(["remote", "get-url", "origin"], root, check=False)
        if result.returncode != 0:
            return None
        parsed = parse_github_remote(result.stdout.strip())
        return f"{parsed[0]}/{parsed[1]}" if parsed else None
    except Exception:  # noqa: BLE001 - housekeeping must never break a turn
        return None


async def repo_state(full_name: str) -> RepoState:
    """Does the repository exist?  ``missing`` only on a clean 404 with a working token."""
    if not get_settings().github_token:
        return "unknown"
    try:
        from backend.github_api.client import get_client, repo_api_path

        response = await get_client().request_raw("GET", repo_api_path(full_name), allow_404=True)
    except Exception as exc:  # noqa: BLE001 - network, auth, rate limit, bad name: all "unsure"
        logger.info("Could not verify %s on GitHub: %s", full_name, redact_secrets(str(exc))[:160])
        return "unknown"
    if response.status_code == 200:
        return "exists"
    if response.status_code == 404:
        return "missing"
    return "unknown"


def detach_folder(path: str | Path, full_name: str | None = None) -> dict[str, Any]:
    """Remove the registry link and the ``origin`` remote that point at ``full_name``.

    ``full_name=None`` detaches whatever the folder is linked to.  Returns what
    was actually removed.  Files and git history are left alone.
    """
    out: dict[str, Any] = {"path": str(path), "link_removed": False, "remote_removed": False}
    try:
        root = Path(str(path)).expanduser()
        link = project_links.get_link(root)
        if link and (full_name is None or _same(link["full_name"], full_name)):
            out["link_removed"] = bool(project_links.delete_link(path=root))
        origin = _origin_full_name(root) if root.is_dir() else None
        if origin and (full_name is None or _same(origin, full_name)):
            removed = gitops.run_git(["remote", "remove", "origin"], root, check=False)
            out["remote_removed"] = removed.returncode == 0
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not detach %s: %s", path, redact_secrets(str(exc))[:160])
    return out


def unlink_repo_everywhere(full_name: str) -> list[dict[str, Any]]:
    """After a repository was deleted: detach every folder that was linked to it."""
    cleaned: list[dict[str, Any]] = []
    try:
        links = project_links.list_links(limit=200)
    except Exception:  # noqa: BLE001
        return cleaned
    for link in links:
        if _same(link["full_name"], full_name):
            result = detach_folder(link["local_path"], full_name)
            if result["link_removed"] or result["remote_removed"]:
                cleaned.append(result)
    return cleaned


async def heal_folder(path: str | Path) -> dict[str, Any] | None:
    """If this folder's repository no longer exists on GitHub, detach it.

    Returns ``{"repo", "removed", "message"}`` when something was fixed, else
    ``None`` (healthy, never linked, or GitHub could not be asked).
    """
    try:
        root = Path(str(path)).expanduser()
        if not root.is_dir():
            return None
        link = project_links.get_link(root)
        full_name = _origin_full_name(root) or (link["full_name"] if link else None)
        if not full_name:
            return None
    except Exception:  # noqa: BLE001
        return None
    if await repo_state(full_name) != "missing":
        return None
    removed = detach_folder(root, full_name)
    if not (removed["link_removed"] or removed["remote_removed"]):
        return None
    logger.info("Unlinked %s from %s: the repository no longer exists", root, full_name)
    return {
        "repo": full_name,
        "removed": removed,
        "message": (
            f"{full_name} no longer exists on GitHub, so I unlinked this folder from it. "
            "Your files and git history were not touched."
        ),
    }
