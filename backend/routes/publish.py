"""Publishing endpoints for AUTO and MANUAL modes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.config import get_settings
from backend.db import session_scope
from backend.models import Job
from backend.pipeline.auto_mode import create_auto_preview
from backend.pipeline.ingest import IngestError
from backend.pipeline.manual_mode import create_manual_preview, suggest_field
from backend.pipeline.publisher import PublishError, approve_and_publish
from backend.schemas import (
    AutoPreviewRequest,
    JobOut,
    ManualPreviewRequest,
    PublishApproval,
    PublishPreview,
    PublishResult,
    SuggestRequest,
    SuggestResponse,
)
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/publish", tags=["publish"])


def _validate_source(folder_path: str | None, upload_id: str | None) -> None:
    if bool(folder_path) == bool(upload_id):
        raise HTTPException(
            status_code=400, detail="Provide exactly one of folder_path or upload_id"
        )


async def _auto_publish_if_enabled(preview: PublishPreview) -> PublishPreview:
    if not get_settings().auto_approve:
        return preview
    try:
        result = await approve_and_publish(preview.job_id)
    except PublishError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
    preview.auto_published = result.pushed
    preview.publish_result = result
    return preview


@router.post("/auto", response_model=PublishPreview, summary="Create an AUTO preview")
async def preview_auto(request: AutoPreviewRequest) -> PublishPreview:
    """Scan a source and generate every repository field automatically."""
    _validate_source(request.folder_path, request.upload_id)
    try:
        bundle = await create_auto_preview(request.folder_path, request.upload_id)
    except IngestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("AUTO preview failed")
        raise HTTPException(status_code=500, detail="Could not build the preview") from exc
    return await _auto_publish_if_enabled(bundle.preview)


@router.post("/manual", response_model=PublishPreview, summary="Create a MANUAL preview")
async def preview_manual(request: ManualPreviewRequest) -> PublishPreview:
    """Build a preview using exactly the values the user typed."""
    _validate_source(request.folder_path, request.upload_id)
    try:
        bundle = await create_manual_preview(
            request.fields, request.folder_path, request.upload_id
        )
    except (IngestError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("MANUAL preview failed")
        raise HTTPException(status_code=500, detail="Could not build the preview") from exc
    return await _auto_publish_if_enabled(bundle.preview)


@router.post("/approve", response_model=PublishResult, summary="Approve and publish")
async def approve(request: PublishApproval) -> PublishResult:
    """Push a previewed job after explicit approval."""
    try:
        return await approve_and_publish(
            request.job_id,
            update_existing=request.update_existing,
            create_repo=request.create_repo,
        )
    except PublishError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc


@router.get("/jobs/{job_id}", response_model=JobOut, summary="Inspect a publishing job")
def get_job(job_id: str) -> JobOut:
    """Return one publishing job's current state."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return JobOut.model_validate(job)


@router.post("/suggest", response_model=SuggestResponse, summary="Suggest one field value")
async def suggest(request: SuggestRequest) -> SuggestResponse:
    """Return an AI suggestion without applying it to the form."""
    _validate_source(request.folder_path, request.upload_id)
    try:
        result = await suggest_field(
            request.field, folder_path=request.folder_path, upload_id=request.upload_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Suggestion failed")
        raise HTTPException(status_code=500, detail="Could not generate a suggestion") from exc
    return SuggestResponse(**result)
