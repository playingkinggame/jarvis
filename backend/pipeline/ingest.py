"""Normalize every supported source into ``workspace/<id>/source``.

Sources can be a folder path or a previously extracted upload.  Copying skips
VCS metadata, dependency caches and build output, never follows symlinks, and
enforces file/byte limits.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from backend.config import DATA_DIR, LOGS_DIR, UPLOADS_DIR, WORKSPACE_DIR, get_settings
from backend.pipeline.scanner import iter_project_files
from backend.security import ensure_within, safe_join

_SOURCE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_PROTECTED_ROOTS = (DATA_DIR, LOGS_DIR, UPLOADS_DIR)


class IngestError(ValueError):
    """Raised when a source cannot be safely ingested."""


@dataclass(frozen=True)
class IngestedSource:
    """A normalized source directory inside the workspace."""

    source_id: str
    root: Path
    display_name: str
    file_count: int
    total_bytes: int
    ignored_count: int = 0


def _limits() -> tuple[int, int]:
    settings = get_settings()
    return 5000, settings.max_upload_mb * 1024 * 1024


def _measure(root: Path) -> tuple[int, int]:
    count = 0
    total = 0
    for path, _rel in iter_project_files(root, max_files=5000):
        try:
            total += path.stat().st_size
        except OSError:
            continue
        count += 1
    return count, total


def _validate_source_dir(source: Path) -> Path:
    resolved = source.expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise IngestError(f"Folder not found: {source}")
    if resolved == Path(resolved.anchor):
        raise IngestError("Refusing to ingest a drive or filesystem root")
    for protected in _PROTECTED_ROOTS:
        try:
            if resolved == protected.resolve() or protected.resolve() in resolved.parents:
                raise IngestError("Refusing to ingest GitPilot's internal data folders")
        except OSError:
            continue
    if resolved == WORKSPACE_DIR.resolve() or WORKSPACE_DIR.resolve() in resolved.parents:
        raise IngestError("Source is already inside the workspace; use the upload flow instead")
    return resolved


def _copy_project(source: Path, destination: Path) -> tuple[int, int]:
    max_files, max_bytes = _limits()
    destination.mkdir(parents=True, exist_ok=False)
    copied = 0
    total = 0
    for path, rel in iter_project_files(source, max_files=max_files):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if total + size > max_bytes:
            raise IngestError(
                f"Project exceeds the {max_bytes // (1024 * 1024)} MB limit. "
                "Raise MAX_UPLOAD_MB in .env or publish a smaller folder."
            )
        target = safe_join(destination, *rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(path, target)
        except OSError as exc:
            raise IngestError(f"Could not copy {rel}: {exc}") from exc
        copied += 1
        total += size
    if copied == 0:
        raise IngestError("The folder has no publishable files")
    return copied, total


def ingest_folder(folder_path: str | Path) -> IngestedSource:
    """Copy a user folder into an isolated workspace job directory."""
    source = _validate_source_dir(Path(folder_path))
    source_id = uuid4().hex
    job_root = WORKSPACE_DIR / source_id
    destination = job_root / "source"
    try:
        copied, total = _copy_project(source, destination)
    except Exception:
        shutil.rmtree(job_root, ignore_errors=True)
        raise
    return IngestedSource(
        source_id=source_id,
        root=destination,
        display_name=source.name or "project",
        file_count=copied,
        total_bytes=total,
    )


def ingest_upload(upload_id: str) -> IngestedSource:
    """Return an already-extracted upload as an ingest source."""
    cleaned = (upload_id or "").strip()
    if not _SOURCE_ID_RE.match(cleaned):
        raise IngestError("Invalid upload id")
    root = WORKSPACE_DIR / cleaned / "source"
    if not root.is_dir():
        raise IngestError("Upload not found or already cleaned up")
    count, total = _measure(root)
    if count == 0:
        raise IngestError("The uploaded archive contains no publishable files")
    display_name = "uploaded-project"
    name_file = WORKSPACE_DIR / cleaned / "upload_name.txt"
    if name_file.is_file():
        try:
            stored = name_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            stored = ""
        if stored:
            display_name = stored[:80]
    return IngestedSource(
        source_id=cleaned,
        root=root,
        display_name=display_name,
        file_count=count,
        total_bytes=total,
    )


def resolve_local_source(folder_path: str | Path) -> Path:
    """Validate a local folder for read-only inspection (suggestions, scans)."""
    return _validate_source_dir(Path(folder_path))


def ingest_source(folder_path: str | None = None, upload_id: str | None = None) -> IngestedSource:
    """Ingest exactly one folder path or upload id."""
    if bool(folder_path) == bool(upload_id):
        raise IngestError("Provide exactly one of folder_path or upload_id")
    if upload_id:
        return ingest_upload(upload_id)
    return ingest_folder(folder_path or "")


def resolve_source_dir(path: str | Path) -> Path:
    """Validate a stored source path before publishing."""
    try:
        resolved = ensure_within(Path(path), WORKSPACE_DIR)
    except Exception as exc:
        raise IngestError("Stored source path is outside the workspace") from exc
    if not resolved.is_dir():
        raise IngestError("Stored source directory is missing")
    return resolved


def cleanup_job(source_id: str) -> None:
    """Remove a workspace source directory (used after cancellation)."""
    if not _SOURCE_ID_RE.match((source_id or "").strip()):
        raise IngestError("Invalid workspace id")
    target = WORKSPACE_DIR / source_id
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
