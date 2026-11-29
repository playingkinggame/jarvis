"""Server-side folder browser for attaching local projects.

Browsers cannot reveal a real folder path for security reasons, so the "attach
project" flow asks this API instead.  The browser only ever lists directories:
file contents are never read or returned here.

Safety rules:

* loopback clients only;
* every path is resolved and must stay inside ``ALLOWED_ROOTS``;
* ``..`` traversal and null bytes are rejected before touching the disk;
* hidden/system folders are omitted unless ``show_hidden=true``;
* at most ``limit`` entries are returned per request.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import stat as stat_module
from pathlib import Path
from typing import Any, NamedTuple

from fastapi import APIRouter, HTTPException, Query, Request

from backend.config import get_settings
from backend.security import is_within

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/fs", tags=["filesystem"])

MAX_ENTRIES = 500
_HIDDEN_SYSTEM_NAMES = {
    "$recycle.bin",
    "system volume information",
    "config.msi",
    "recovery",
    "$windows.~bt",
    "$windows.~ws",
    # Standard per-user shell folders; Windows does not always set the hidden
    # attribute on the junctions, and they are noise in a project picker.
    "appdata",
    "application data",
    "cookies",
    "favorites",
    "local settings",
    "my documents",
    "nethood",
    "printhood",
    "recent",
    "sendto",
    "start menu",
    "templates",
}
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_TRAVERSAL_RE = re.compile(r"(^|[\\/])\.\.([\\/]|$)")


class FsPathError(ValueError):
    """A folder path is unsafe or unusable."""

    def __init__(self, message: str, *, code: str = "invalid_path") -> None:
        super().__init__(message)
        self.code = code


class FolderEntry(NamedTuple):
    """One child folder shown in the browser."""

    name: str
    path: Path
    is_git_repo: bool
    has_github_origin: bool
    hidden: bool


def allowed_roots() -> list[Path]:
    """Return the configured allowed roots, resolved and de-duplicated."""
    roots: list[Path] = []
    for raw in get_settings().allowed_roots:
        try:
            resolved = Path(raw).expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        if resolved not in roots:
            roots.append(resolved)
    return roots


def is_loopback_host(host: str | None) -> bool:
    """Return True for loopback (and TestClient) peers."""
    value = (host or "").strip().lower()
    if value in _LOOPBACK_HOSTS:
        return True
    return value.startswith("127.") or value == "::1"


def require_loopback(request: Request) -> None:
    """Reject non-loopback peers; this API never leaves the machine."""
    peer = request.client.host if request.client else ""
    if not is_loopback_host(peer):
        raise HTTPException(status_code=403, detail="The folder browser is loopback-only")


def resolve_folder(raw: str | Path | None) -> Path:
    """Validate a folder path and return it resolved.

    Raises:
        FsPathError: for traversal, missing folders, or paths outside roots.
    """
    text = str(raw or "").strip() or str(Path.home())
    if "\x00" in text:
        raise FsPathError("Path contains a null byte")
    if _TRAVERSAL_RE.search(text):
        raise FsPathError("Parent-directory traversal is not allowed", code="traversal")
    try:
        candidate = Path(text).expanduser()
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise FsPathError(f"Folder not found: {text}", code="not_found") from exc
    if not resolved.is_dir():
        raise FsPathError("The selected path is not a folder", code="not_a_folder")
    roots = allowed_roots()
    if not roots:
        raise FsPathError("No ALLOWED_ROOTS are configured", code="outside_roots")
    if not any(is_within(resolved, root) for root in roots):
        raise FsPathError(
            "Folder is outside ALLOWED_ROOTS. Add it to .env to browse it here.",
            code="outside_roots",
        )
    return resolved


def _is_hidden(path: Path) -> bool:
    """Return True for dot-folders and Windows hidden/system folders."""
    if path.name.startswith("."):
        return True
    if path.name.lower() in _HIDDEN_SYSTEM_NAMES:
        return True
    if os.name == "nt":
        try:
            attributes = path.stat().st_file_attributes
        except (AttributeError, OSError):
            return False
        flags = getattr(stat_module, "FILE_ATTRIBUTE_HIDDEN", 0) | getattr(
            stat_module, "FILE_ATTRIBUTE_SYSTEM", 0
        )
        return bool(attributes & flags)
    return False


def _git_dir(folder: Path) -> Path | None:
    """Return the git directory for a work tree, following worktree pointers."""
    marker = folder / ".git"
    try:
        if marker.is_dir():
            return marker
        if marker.is_file():
            text = marker.read_text(encoding="utf-8", errors="replace")[:4096]
            for line in text.splitlines():
                if line.lower().startswith("gitdir:"):
                    target = Path(line.split(":", 1)[1].strip())
                    if not target.is_absolute():
                        target = (folder / target).resolve()
                    if target.is_dir():
                        return target
    except OSError:
        return None
    return None


def _origin_is_github(git_dir: Path) -> bool:
    """Return True when ``remote.origin.url`` points at github.com.

    The URL itself is never returned to the client (it may embed a token).
    """
    config_path = git_dir / "config"
    try:
        if config_path.stat().st_size > 256_000:
            return False
        text = config_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    section = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            section = re.sub(r"\s+", "", stripped.lower())
            continue
        if section == '[remote"origin"]' and stripped.lower().startswith("url"):
            _key, _sep, value = stripped.partition("=")
            return "github.com" in value.lower()
    return False


def _entry(folder: Path) -> FolderEntry:
    git_dir = _git_dir(folder)
    return FolderEntry(
        name=folder.name or str(folder),
        path=folder,
        is_git_repo=git_dir is not None,
        has_github_origin=bool(git_dir and _origin_is_github(git_dir)),
        hidden=_is_hidden(folder),
    )


def list_folders(
    folder: Path,
    *,
    show_hidden: bool = False,
    limit: int = MAX_ENTRIES,
) -> tuple[list[FolderEntry], bool]:
    """List child folders (never files) sorted by name."""
    try:
        children = list(folder.iterdir())
    except PermissionError as exc:
        raise FsPathError("Permission denied for this folder", code="permission") from exc
    except OSError as exc:
        raise FsPathError(f"Could not list this folder: {exc.strerror or exc}", code="unreadable") from exc

    entries: list[FolderEntry] = []
    for child in children:
        try:
            if child.is_symlink():
                # Resolve the link but only keep it when it stays inside a root.
                target = child.resolve(strict=True)
                if not target.is_dir() or not any(is_within(target, root) for root in allowed_roots()):
                    continue
            elif not child.is_dir():
                continue
        except (OSError, RuntimeError):
            continue
        entry = _entry(child)
        if entry.hidden and not show_hidden:
            continue
        entries.append(entry)

    entries.sort(key=lambda item: item.name.casefold())
    truncated = len(entries) > limit
    return entries[:limit], truncated


def _shortcut(name: str, path: Path, kind: str) -> dict[str, Any]:
    return {
        "name": name,
        "path": str(path),
        "kind": kind,
        "exists": path.is_dir(),
    }


def _roots_payload() -> dict[str, Any]:
    """Build the shortcut list shown at the top of the folder browser."""
    home = Path.home()
    items: list[dict[str, Any]] = [_shortcut("Home", home, "home")]
    for label, candidate, kind in (
        ("Desktop", home / "Desktop", "desktop"),
        ("Documents", home / "Documents", "documents"),
        ("Downloads", home / "Downloads", "downloads"),
    ):
        if candidate.is_dir():
            items.append(_shortcut(label, candidate, kind))

    if os.name == "nt":
        import string as _string

        for letter in _string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if drive.exists():
                items.append(_shortcut(f"{letter}:", drive, "drive"))
    else:
        items.append(_shortcut("/", Path("/"), "drive"))

    seen = {str(item["path"]).casefold() for item in items}
    try:
        from backend.pipeline import project_links

        for link in project_links.list_links(limit=8):
            path = link["local_path"]
            if path.casefold() in seen:
                continue
            seen.add(path.casefold())
            items.append(
                {
                    "name": link["name"] or link["repo"],
                    "path": path,
                    "kind": "recent",
                    "exists": Path(path).is_dir(),
                }
            )
    except Exception:  # pragma: no cover - recent projects are a convenience
        logger.debug("Could not load recent projects for the browser", exc_info=True)

    return {
        "items": items,
        "home": str(home),
        "allowed_roots": [str(root) for root in allowed_roots()],
        "native_dialog": _native_dialog_available(),
        "max_entries": MAX_ENTRIES,
    }


@router.get("/roots", summary="Folder browser shortcuts")
def fs_roots(request: Request) -> dict[str, Any]:
    """Return drives, home folders and recent projects."""
    require_loopback(request)
    return _roots_payload()


@router.get("/list", summary="List sub-folders")
def fs_list(
    request: Request,
    path: str | None = Query(default=None, max_length=2000),
    show_hidden: bool = Query(default=False),
    limit: int = Query(default=MAX_ENTRIES, ge=1, le=1000),
) -> dict[str, Any]:
    """List only the sub-folders of ``path`` with git/GitHub badges."""
    require_loopback(request)
    try:
        folder = resolve_folder(path)
        entries, truncated = list_folders(folder, show_hidden=show_hidden, limit=limit)
    except FsPathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = {
        "path": str(folder),
        "name": folder.name or str(folder),
        "parent": str(folder.parent) if folder.parent != folder else None,
        "items": [
            {
                "name": entry.name,
                "path": str(entry.path),
                "is_git_repo": entry.is_git_repo,
                "has_github_origin": entry.has_github_origin,
                "is_hidden": entry.hidden,
            }
            for entry in entries
        ],
        "truncated": truncated,
        "show_hidden": show_hidden,
    }
    if not entries:
        payload["empty_message"] = "No sub-folders here. Use “Select this folder” to attach it."
    return payload


def _native_dialog_available() -> bool:
    """True only when a desktop session can actually show a dialog."""
    if os.name == "nt":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_native_dialog() -> str | None:
    """Show a tkinter folder picker; runs in a worker thread."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:  # pragma: no cover - tkinter is optional
        return None
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(parent=root, title="Select a project folder")
        return selected or None
    except Exception:  # pragma: no cover - no display / tkinter missing
        logger.debug("Native folder dialog unavailable", exc_info=True)
        return None
    finally:
        try:
            if root is not None:
                root.destroy()
        except Exception:  # pragma: no cover
            pass


@router.post("/native-dialog", summary="Open a native folder dialog")
async def fs_native_dialog(request: Request) -> dict[str, Any]:
    """Open the OS folder picker when available; otherwise report why not."""
    require_loopback(request)
    if not _native_dialog_available():
        return {
            "available": False,
            "path": None,
            "reason": "No desktop session is available; use the in-browser folder picker.",
        }
    selected = await asyncio.get_running_loop().run_in_executor(None, _open_native_dialog)
    if not selected:
        return {"available": True, "path": None, "reason": "No folder was selected."}
    try:
        resolved = resolve_folder(selected)
    except FsPathError as exc:
        return {"available": True, "path": None, "reason": str(exc)}
    return {"available": True, "path": str(resolved), "reason": None}
