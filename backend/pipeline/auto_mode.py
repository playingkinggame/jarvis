"""AUTO publishing mode.

The user supplies only a source.  GitPilot scans it locally, blocks sensitive
files, proposes metadata, README and a commit plan, checks for duplicates, and
persists a preview.  Nothing is pushed until the preview is approved.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from backend.config import get_settings
from backend.github_api import repos
from backend.github_api.client import GitHubError
from backend.pipeline.commit_planner import build_commit_plan
from backend.pipeline.duplicate_check import find_duplicates
from backend.pipeline.ingest import IngestedSource, ingest_source
from backend.pipeline.metadata_generator import RepoMetadata, generate_metadata
from backend.pipeline.publisher import persist_preview_job
from backend.pipeline.readme_generator import generate_readme
from backend.pipeline.scanner import ProjectScan, scan_project
from backend.pipeline.sensitive import SensitiveMatch, scan_sensitive
from backend.schemas import (
    DuplicateWarning,
    PublishPreview,
    SensitiveFileOut,
)

logger = logging.getLogger(__name__)


@dataclass
class PreviewBundle:
    """A persisted preview plus the local scan used to build it."""

    job_id: str
    source: IngestedSource
    preview: PublishPreview
    scan: ProjectScan


async def resolve_owner_and_author() -> tuple[str, str, str]:
    """Return ``(owner, author_name, author_email)`` from settings and GitHub."""
    settings = get_settings()
    owner = settings.github_username
    name = settings.git_author_name or settings.owner_name
    email = settings.git_author_email

    if settings.github_token:
        try:
            user = await repos.get_authenticated_user()
            login = str(user.get("login") or "")
            owner = owner or login
            name = name or str(user.get("name") or "") or login
            email = email or str(user.get("email") or "") or (
                f"{login}@users.noreply.github.com" if login else ""
            )
        except GitHubError as exc:
            logger.warning("Could not read the GitHub profile for author defaults: %s", exc)

    if not name:
        name = owner or "GitPilot User"
    if not email:
        email = f"{owner}@users.noreply.github.com" if owner else "gitpilot@users.noreply.github.com"
    return owner, name, email


async def _duplicates(
    name: str, description: str, topics: list[str]
) -> list[DuplicateWarning]:
    if not get_settings().github_token:
        return []
    try:
        return await find_duplicates(name, description=description, topics=topics)
    except GitHubError as exc:
        logger.warning("Duplicate check unavailable: %s", exc)
        return []


def plan_files_for_preview(
    scan: ProjectScan,
    blocked: set[str],
    license_key: str | None,
) -> list[str]:
    """Return every file the preview expects to commit."""
    files = [item.path for item in scan.files if item.path not in blocked]
    lowered = {item.lower() for item in files}
    for generated in ("README.md", ".gitignore"):
        if generated.lower() not in lowered:
            files.append(generated)
    if license_key and not any(item.lower().startswith(("license", "licence")) for item in files):
        files.append("LICENSE")
    return files


def _sensitive_entries(matches: list[SensitiveMatch]) -> list[SensitiveFileOut]:
    return [SensitiveFileOut(path=match.path, reason=f"{match.reason} ({match.rule})") for match in matches]


async def create_auto_preview(
    folder_path: str | None = None,
    upload_id: str | None = None,
    *,
    use_llm: bool = True,
) -> PreviewBundle:
    """Build and persist an AUTO mode preview."""
    settings = get_settings()
    source = await asyncio.to_thread(ingest_source, folder_path, upload_id)
    scan = await asyncio.to_thread(scan_project, source.root, name=source.display_name)
    matches = await asyncio.to_thread(scan_sensitive, source.root)
    blocked = {match.path for match in matches}

    metadata = await generate_metadata(scan, use_llm=use_llm)
    owner, author_name, author_email = await resolve_owner_and_author()
    duplicates = await _duplicates(metadata.name, metadata.description, metadata.topics)
    readme = await generate_readme(scan, metadata, use_llm=use_llm)

    job_id = str(uuid4())
    preview = PublishPreview(
        job_id=job_id,
        mode="auto",
        repo_name=metadata.name,
        description=metadata.description,
        topics=metadata.topics,
        visibility="private",
        default_branch="main",
        license=metadata.license_key,
        readme_preview=readme,
        commit_plan=build_commit_plan(
            plan_files_for_preview(scan, blocked, metadata.license_key), metadata.name
        ),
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


async def suggest_auto_preview(source_dir: Path) -> tuple[RepoMetadata, list[DuplicateWarning]]:
    """Build metadata suggestions without persisting a job (used by suggest)."""
    scan = await asyncio.to_thread(scan_project, source_dir)
    metadata = await generate_metadata(scan, use_llm=True)
    duplicates = await _duplicates(metadata.name, metadata.description, metadata.topics)
    return metadata, duplicates
