"""Upload endpoint for zip archives."""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.config import UPLOADS_DIR, WORKSPACE_DIR, ensure_directories, get_settings
from backend.pipeline.zip_handler import ExtractionResult, ZipError, extract_zip, validate_zip_name
from backend.schemas import UploadOut
from backend.security import sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/upload", tags=["upload"])

_CHUNK = 1024 * 1024


def _cleanup(upload_id: str, zip_path: Path | None = None) -> None:
    shutil.rmtree(WORKSPACE_DIR / upload_id, ignore_errors=True)
    if zip_path:
        zip_path.unlink(missing_ok=True)


@router.post("", response_model=UploadOut, summary="Upload a project zip")
async def upload_project(file: UploadFile = File(...)) -> UploadOut:
    """Stream a zip to disk, enforce the size limit, and extract it safely."""
    ensure_directories()
    settings = get_settings()
    original = sanitize_filename(file.filename or "upload.zip")
    try:
        filename = validate_zip_name(original)
    except ZipError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    max_bytes = settings.max_upload_mb * 1024 * 1024
    upload_id = uuid4().hex
    zip_path = UPLOADS_DIR / f"{upload_id}.zip"
    destination = WORKSPACE_DIR / upload_id / "source"
    size = 0

    try:
        with zip_path.open("wb") as sink:
            while chunk := await file.read(_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Archive exceeds the {settings.max_upload_mb} MB upload limit",
                    )
                sink.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded archive is empty")

        try:
            result: ExtractionResult = await asyncio.to_thread(
                extract_zip, zip_path, destination, max_bytes=max_bytes
            )
        except ZipError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if result.file_count == 0:
            raise HTTPException(status_code=400, detail="The archive has no publishable files")
        (WORKSPACE_DIR / upload_id / "upload_name.txt").write_text(
            Path(filename).stem[:80] or "uploaded-project", encoding="utf-8"
        )
    except HTTPException:
        _cleanup(upload_id, zip_path)
        raise
    except Exception:
        logger.exception("Upload failed")
        _cleanup(upload_id, zip_path)
        raise HTTPException(status_code=500, detail="Upload failed") from None
    finally:
        await file.close()
        zip_path.unlink(missing_ok=True)

    return UploadOut(
        upload_id=upload_id,
        filename=filename,
        size_bytes=size,
        file_count=result.file_count,
        ignored_count=result.skipped_count,
    )
