"""Safe extraction of uploaded ``.zip`` archives.

Archives are treated as hostile: absolute paths, traversal members, symlinks,
encrypted entries and oversized/decompression-bomb payloads are rejected before
anything is written outside the destination directory.
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from backend.pipeline.scanner import should_ignore
from backend.security import PathSecurityError, safe_join

MAX_MEMBERS = 5000
MAX_COMPRESSION_RATIO = 100


class ZipError(ValueError):
    """Raised when an archive is invalid, unsafe or too large."""


@dataclass(frozen=True)
class ExtractionResult:
    """Counts produced by a successful extraction."""

    file_count: int
    total_bytes: int
    skipped_count: int


def validate_zip_name(filename: str) -> str:
    """Validate that an uploaded filename is a plain ``.zip`` basename."""
    name = PurePosixPath((filename or "").replace("\\", "/")).name
    if not name.lower().endswith(".zip") or name.lower() == ".zip":
        raise ZipError("Only .zip archives are supported")
    return name


def _safe_member(member: zipfile.ZipInfo) -> tuple[str, tuple[str, ...]] | None:
    """Normalize a member path, rejecting traversal and absolute paths."""
    if member.is_dir():
        return None
    raw = member.filename.replace("\\", "/")
    if raw.startswith("/") or "\x00" in raw:
        raise ZipError("Archive contains an absolute or invalid path")
    parts = tuple(part for part in raw.split("/") if part not in {"", "."})
    if not parts or any(part == ".." for part in parts):
        raise ZipError("Archive contains a path traversal entry")
    if any(":" in part for part in parts):
        raise ZipError("Archive contains an unsupported drive path")
    if (member.external_attr >> 16) & 0o170000 == 0o120000:
        raise ZipError("Archive contains a symbolic link")
    if should_ignore(parts[:-1], parts[-1]):
        return None
    return "/".join(parts), parts


def extract_zip(
    zip_path: Path | str,
    destination: Path | str,
    *,
    max_bytes: int,
    max_members: int = MAX_MEMBERS,
) -> ExtractionResult:
    """Extract an archive into ``destination`` with hard safety limits.

    Args:
        zip_path: Path to the uploaded archive.
        destination: Empty directory the archive is extracted into.
        max_bytes: Maximum total extracted size.
        max_members: Maximum number of files.

    Raises:
        ZipError: If the archive is corrupt, encrypted, too large, or unsafe.
    """
    archive_path = Path(zip_path)
    dest = Path(destination)
    if not archive_path.is_file():
        raise ZipError("Uploaded archive was not found")
    dest.mkdir(parents=True, exist_ok=True)

    file_count = 0
    total_bytes = 0
    skipped = 0
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            if len(infos) > max_members:
                raise ZipError(f"Archive has more than {max_members} entries")

            planned: list[tuple[zipfile.ZipInfo, str]] = []
            for info in infos:
                if info.flag_bits & 0x1:
                    raise ZipError("Encrypted archives are not supported")
                safe = _safe_member(info)
                if safe is None:
                    skipped += 1
                    continue
                rel, _parts = safe
                if info.file_size > max_bytes:
                    raise ZipError("Archive contains a file larger than the upload limit")
                if info.compress_size and info.file_size > info.compress_size * MAX_COMPRESSION_RATIO and info.file_size > 20_000_000:
                    raise ZipError("Archive looks like a decompression bomb")
                total_bytes += info.file_size
                if total_bytes > max_bytes:
                    raise ZipError(f"Extracted archive exceeds the {max_bytes // (1024 * 1024)} MB limit")
                planned.append((info, rel))
                file_count += 1

            for info, rel in planned:
                target = safe_join(dest, *rel.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=1024 * 1024)
    except zipfile.BadZipFile as exc:
        raise ZipError("The uploaded file is not a valid zip archive") from exc
    except PathSecurityError as exc:
        raise ZipError("Archive contains an unsafe path") from exc

    return ExtractionResult(file_count=file_count, total_bytes=total_bytes, skipped_count=skipped)
