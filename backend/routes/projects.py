"""Project attach, preview, publish and unlink endpoints.

These routes back the "+" button next to the chat input.  A project is
addressed by an opaque id derived from its absolute path, so the browser never
has to keep server-side session state between requests.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from backend.config import get_settings
from backend.events import publish_event
from backend.memory import action_log
from backend.pipeline import project_links
from backend.pipeline.folder_inspect import inspect_project, state_label
from backend.pipeline.update_existing import (
    PartialPublishError,
    ProjectError,
    approve_project_plan,
    build_project_plan,
    delete_empty_repo,
    load_project_plan,
    retry_project_push,
)
from backend.routes.fs_browser import FsPathError, require_loopback, resolve_folder
from backend.routes.repos import github_http_error
from backend.schemas import (
    ProjectAttachRequest,
    ProjectDeleteRepoRequest,
    ProjectPreviewRequest,
    ProjectPublishRequest,
    ProjectRetryRequest,
)
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/projects", tags=["projects"])


def encode_project_id(path: str | Path) -> str:
    """Encode an absolute path into a URL-safe opaque id."""
    raw = str(path).encode("utf-8")
    return "p_" + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_project_id(value: str) -> Path:
    """Decode an opaque project id back into a path."""
    cleaned = (value or "").strip()
    if not cleaned.startswith("p_"):
        raise HTTPException(status_code=400, detail="Invalid project id")
    payload = cleaned[2:]
    try:
        padding = "=" * (-len(payload) % 4)
        decoded = base64.urlsafe_b64decode(payload + padding).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid project id") from exc
    return Path(decoded)


def _resolve_project(project_id: str) -> tuple[Path | None, int | None]:
    """Resolve a project id (path hash or numeric link id) to a folder."""
    cleaned = (project_id or "").strip()
    link_id: int | None = None
    if cleaned.isdigit():
        link_id = int(cleaned)
        link = project_links.get_link_by_id(link_id)
        if link is None:
            raise HTTPException(status_code=404, detail="Linked project not found")
        candidate = Path(link["local_path"])
    else:
        candidate = decode_project_id(cleaned)
    try:
        root = resolve_folder(candidate)
    except FsPathError as exc:
        status = 403 if exc.code == "outside_roots" else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    return root, link_id


def _inspect(root: Path) -> dict[str, Any]:
    return inspect_project(root, fetch=True)


def _repo_label(info: dict[str, Any]) -> str | None:
    repo = info.get("repo") or {}
    if repo.get("owner") and repo.get("name"):
        return f"{repo['owner']}/{repo['name']}"
    return None


@router.post("/attach", summary="Attach a local project folder")
async def attach_project(request: Request, body: ProjectAttachRequest) -> dict[str, Any]:
    """Inspect a folder and return its attach status and project id."""
    require_loopback(request)
    try:
        root = resolve_folder(body.path)
    except FsPathError as exc:
        status = 403 if exc.code == "outside_roots" else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    info = await asyncio.to_thread(_inspect, root)
    if info["state"] == "invalid":
        raise HTTPException(status_code=400, detail="; ".join(info.get("blocked") or ["Invalid folder"]))

    repo = _repo_label(info)
    try:
        action_log.log_action(
            "attach_project",
            "read",
            inputs={"path": str(root)},
            result_summary=f"Attached {info['name']} ({state_label(info['state'])})",
            repo=repo,
        )
    except Exception:  # pragma: no cover - logging must not break attaching
        logger.debug("Could not log project attach", exc_info=True)
    publish_event(
        f"Attached project {info['name']} · {state_label(info['state'])}"
        + (f" · {repo}" if repo else ""),
        type="project",
        level="info",
        repo=repo,
    )
    info["project_id"] = encode_project_id(root)
    info["link_id"] = info.get("link_id")
    return info


@router.get("/recent", summary="Recently linked projects")
def recent_projects(
    request: Request, limit: int = Query(default=20, ge=1, le=100)
) -> dict[str, Any]:
    """Return linked folders for the recent-projects menu."""
    require_loopback(request)
    items = project_links.list_links(limit=limit)
    for item in items:
        item["exists"] = Path(item["local_path"]).is_dir()
    return {"items": [item for item in items if item["exists"]], "total": len(items)}


@router.get("/plans/{job_id}", summary="Read a stored project plan")
def get_project_plan(request: Request, job_id: str) -> dict[str, Any]:
    """Return a preview plan so the modal can be restored after a reload."""
    require_loopback(request)
    plan = load_project_plan(job_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="Plan not found")
    return plan


@router.get("/{project_id}", summary="Project status")
async def project_status(request: Request, project_id: str) -> dict[str, Any]:
    """Re-inspect an attached folder."""
    require_loopback(request)
    root, link_id = _resolve_project(project_id)
    assert root is not None
    info = await asyncio.to_thread(_inspect, root)
    info["project_id"] = encode_project_id(root)
    info["link_id"] = link_id if link_id is not None else info.get("link_id")
    return info


@router.post("/{project_id}/preview", summary="Build a publish or push preview")
async def preview_project(
    request: Request, project_id: str, body: ProjectPreviewRequest
) -> dict[str, Any]:
    """Plan a first publish or an update. Nothing is committed here."""
    require_loopback(request)
    root, _link_id = _resolve_project(project_id)
    assert root is not None
    try:
        plan = await build_project_plan(
            root,
            mode=body.mode,
            branch=body.branch,
            commit_message=body.commit_message,
            files=body.files,
            repo_name=body.repo_name,
            description=body.description,
            visibility=body.visibility,
            topics=body.topics,
            license_key=body.license,
            create_pr=body.create_pr,
            link_existing=body.link_existing,
            push_existing=body.push_existing,
            link_only=body.link_only,
        )
    except ProjectError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
    except Exception as exc:  # pragma: no cover - unexpected git/API failure
        logger.exception("Project preview failed")
        mapped = github_http_error(exc)
        raise mapped from exc

    plan["project_id"] = encode_project_id(root)
    return plan


@router.post("/{project_id}/publish", summary="Approve and run a project plan")
async def publish_project(
    request: Request, project_id: str, body: ProjectPublishRequest
) -> dict[str, Any]:
    """Commit and push an approved plan, streaming progress over SSE."""
    require_loopback(request)
    root, _link_id = _resolve_project(project_id)
    assert root is not None

    stored = load_project_plan(body.job_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Plan not found. Preview the project again.")
    planned_path = str(Path((stored.get("plan") or {}).get("path") or ""))
    try:
        same = Path(planned_path).resolve() == root
    except (OSError, RuntimeError):
        same = False
    if not same:
        raise HTTPException(status_code=400, detail="This plan belongs to another project.")

    try:
        result = await approve_project_plan(
            body.job_id,
            files=body.files,
            commit_message=body.commit_message,
            create_pr=body.create_pr,
        )
    except PartialPublishError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "message": redact_secrets(str(exc)),
                "job_id": exc.job_id,
                "repo_url": exc.repo_url,
                "repo_full_name": exc.repo_full_name,
                "succeeded": exc.succeeded,
                "failed": exc.failed,
                "can_delete": exc.can_delete,
                "partial": True,
            },
        ) from exc
    except ProjectError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
    except Exception as exc:  # pragma: no cover - unexpected git/API failure
        logger.exception("Project publish failed")
        mapped = github_http_error(exc)
        raise mapped from exc

    result["project_id"] = encode_project_id(root)
    return result


@router.post("/{project_id}/retry-push", summary="Retry a partial publish")
async def retry_push(
    request: Request, project_id: str, body: ProjectRetryRequest
) -> dict[str, Any]:
    """Push again using the repository that already exists (never creates one)."""
    require_loopback(request)
    root, _link_id = _resolve_project(project_id)
    assert root is not None
    stored = load_project_plan(body.job_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Plan not found.")
    try:
        same = Path(str((stored.get("plan") or {}).get("path") or "")).resolve() == root
    except (OSError, RuntimeError):
        same = False
    if not same:
        raise HTTPException(status_code=400, detail="This plan belongs to another project.")
    try:
        result = await retry_project_push(body.job_id)
    except PartialPublishError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "message": redact_secrets(str(exc)), "job_id": exc.job_id,
                "repo_url": exc.repo_url, "repo_full_name": exc.repo_full_name,
                "succeeded": exc.succeeded, "failed": exc.failed,
                "can_delete": exc.can_delete, "partial": True,
            },
        ) from exc
    except ProjectError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
    result["project_id"] = encode_project_id(root)
    return result


@router.post("/{project_id}/delete-repo", summary="Delete a failed publish's empty repo")
async def delete_repo_route(
    request: Request, project_id: str, body: ProjectDeleteRepoRequest
) -> dict[str, Any]:
    """Delete the empty repository created by a partial publish after confirmation."""
    require_loopback(request)
    root, _link_id = _resolve_project(project_id)
    assert root is not None
    try:
        return await delete_empty_repo(body.job_id, confirm=body.confirm)
    except ProjectError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc


@router.delete("/{project_id}/link", summary="Unlink a folder from GitPilot")
def unlink_project(
    request: Request,
    project_id: str,
    confirm: bool = Query(default=False),
) -> dict[str, Any]:
    """Remove the stored link. Requires ``confirm=true`` because it is destructive."""
    require_loopback(request)
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Pass confirm=true to unlink this folder. The GitHub repository is not deleted.",
        )
    root, link_id = _resolve_project(project_id)
    assert root is not None
    removed = project_links.delete_link(path=root, link_id=link_id)
    if not removed:
        raise HTTPException(status_code=404, detail="This folder is not linked to a repository")
    publish_event(
        f"Unlinked local folder {root.name} (the GitHub repository is untouched)",
        type="project",
        level="warning",
    )
    action_log.log_action(
        "unlink_project",
        "destructive",
        inputs={"path": str(root)},
        result_summary=f"Unlinked {root.name}; the GitHub repository was not deleted.",
    )
    return {"unlinked": True, "path": str(root), "project_id": encode_project_id(root)}


@router.get("/{project_id}/last-push", summary="Last recorded push for a folder")
def last_push(request: Request, project_id: str) -> dict[str, Any]:
    """Return the stored push pointer (useful for 'what changed since last push?')."""
    require_loopback(request)
    root, _link_id = _resolve_project(project_id)
    assert root is not None
    link = project_links.latest_push(root)
    if link is None:
        return {
            "path": str(root),
            "linked": False,
            "message": "This folder has no recorded push. Attach it and preview a publish first.",
        }
    return {"path": str(root), "linked": True, **link}


def _settings_allowed_roots() -> list[str]:
    """Expose allowed roots for diagnostics without leaking secrets."""
    return list(get_settings().allowed_roots)
