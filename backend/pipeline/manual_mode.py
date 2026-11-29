"""MANUAL publishing mode.

Every value the user typed is used verbatim (after validation).  The assistant
can only suggest values through :func:`suggest_field`; it never rewrites a
non-empty manual field.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from backend.config import get_settings
from backend.github_api import repos
from backend.pipeline.auto_mode import (
    PreviewBundle,
    _duplicates,
    _sensitive_entries,
    plan_files_for_preview,
    resolve_owner_and_author,
)
from backend.pipeline.commit_planner import build_commit_plan, build_plan_from_messages
from backend.pipeline.gitops import validate_branch_name
from backend.pipeline.ingest import ingest_source, ingest_upload, resolve_local_source
from backend.pipeline.metadata_generator import (
    LICENSE_CHOICES,
    RepoMetadata,
    generate_metadata,
    sanitize_topics,
)
from backend.pipeline.publisher import persist_preview_job
from backend.pipeline.readme_generator import generate_readme
from backend.pipeline.scanner import scan_project
from backend.pipeline.sensitive import scan_sensitive
from backend.schemas import ManualPublishFields, PublishPreview

logger = logging.getLogger(__name__)

SUGGESTABLE_FIELDS = {"repo_name", "description", "topics", "license", "readme"}


def _validate_manual(fields: ManualPublishFields) -> tuple[str, str, list[str], str | None]:
    repo_name = repos.validate_repo_name(fields.repo_name)
    try:
        branch = validate_branch_name(fields.default_branch)
    except Exception as exc:
        raise ValueError(str(exc)) from exc
    topics = sanitize_topics(fields.topics)
    license_key = (fields.license or "").strip().lower() or None
    if license_key and license_key not in LICENSE_CHOICES:
        raise ValueError(
            "Unsupported license. Choose one of: " + ", ".join(sorted(LICENSE_CHOICES))
        )
    return repo_name, branch, topics, license_key


async def create_manual_preview(
    fields: ManualPublishFields,
    folder_path: str | None = None,
    upload_id: str | None = None,
    *,
    use_llm: bool = False,
) -> PreviewBundle:
    """Build and persist a MANUAL mode preview."""
    settings = get_settings()
    repo_name, branch, topics, license_key = _validate_manual(fields)
    source = await asyncio.to_thread(ingest_source, folder_path, upload_id)
    scan = await asyncio.to_thread(scan_project, source.root, name=source.display_name)
    matches = await asyncio.to_thread(scan_sensitive, source.root)
    blocked = {match.path for match in matches}

    owner, default_name, default_email = await resolve_owner_and_author()
    author_name = (fields.author_name or "").strip() or default_name
    author_email = (fields.author_email or "").strip() or default_email
    duplicates = await _duplicates(repo_name, fields.description, topics)

    repo_metadata = RepoMetadata(
        name=repo_name,
        description=fields.description,
        topics=topics,
        license_key=license_key,
        license_name=LICENSE_CHOICES.get(license_key) if license_key else None,
        default_branch=branch,
    )
    typed_readme = (fields.readme or "").strip()
    readme = (
        fields.readme
        if typed_readme
        else await generate_readme(scan, repo_metadata, use_llm=use_llm)
    )

    files = plan_files_for_preview(scan, blocked, license_key)
    messages = [message for message in (fields.commit_messages or []) if (message or "").strip()]
    plan = (
        build_plan_from_messages(files, messages, fallback_name=repo_name)
        if messages
        else build_commit_plan(files, repo_name)
    )

    job_id = str(uuid4())
    preview = PublishPreview(
        job_id=job_id,
        mode="manual",
        repo_name=repo_name,
        description=fields.description,
        topics=topics,
        visibility=fields.visibility,
        default_branch=branch,
        license=license_key,
        readme_preview=readme,
        commit_plan=plan,
        duplicates=duplicates,
        sensitive_files=_sensitive_entries(matches),
        file_count=scan.total_files,
        total_bytes=scan.total_bytes,
        author_name=author_name,
        author_email=author_email,
        dry_run=settings.dry_run,
        source=source.display_name,
    )
    await asyncio.to_thread(persist_preview_job, preview, source_dir=source.root, owner=owner, origin_path=folder_path)
    return PreviewBundle(job_id=job_id, source=source, preview=preview, scan=scan)


async def suggest_field(
    field: str,
    *,
    folder_path: str | None = None,
    upload_id: str | None = None,
) -> dict[str, str]:
    """Suggest one field value without applying it to any form or job."""
    name = (field or "").strip().lower()
    if name not in SUGGESTABLE_FIELDS:
        raise ValueError("Unsupported field. Use repo_name, description, topics, license or readme.")
    if bool(folder_path) == bool(upload_id):
        raise ValueError("Provide exactly one of folder_path or upload_id")
    if upload_id:
        source = await asyncio.to_thread(ingest_upload, upload_id)
        root: Path = source.root
        display_name = source.display_name
    else:
        root = await asyncio.to_thread(resolve_local_source, folder_path or "")
        display_name = root.name
    scan = await asyncio.to_thread(scan_project, root, name=display_name)
    metadata = await generate_metadata(scan, use_llm=True)

    if name == "repo_name":
        value = metadata.name
    elif name == "description":
        value = metadata.description
    elif name == "topics":
        value = ", ".join(metadata.topics)
    elif name == "license":
        value = metadata.license_key or ""
    else:
        value = await generate_readme(scan, metadata, use_llm=True)
    return {"field": name, "value": value, "provider": metadata.suggested_by}
