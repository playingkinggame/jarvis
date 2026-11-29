"""Publish an approved preview.

New repositories get a fresh git history built from the approved commit plan.
Existing repositories are cloned, overlaid with the prepared files, checked for
divergence, committed and pushed without force.  In DRY_RUN mode everything is
prepared locally but no repository is created and nothing is pushed.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path
from uuid import uuid4

from backend.config import WORKSPACE_DIR, get_settings
from backend.db import session_scope
from backend.github_api import repos
from backend.github_api.client import (
    GitHubClient,
    GitHubError,
    GitHubValidationError,
    get_client,
    repo_web_url,
    validate_repo_name,
)
from backend.models import Job, from_json, to_json
from backend.pipeline import gitops, publish_guard, sensitive
from backend.pipeline.commit_planner import build_commit_plan
from backend.pipeline.ingest import IngestError, resolve_source_dir
from backend.pipeline.metadata_generator import build_gitignore, get_license_text, merge_gitignore
from backend.pipeline.scanner import iter_project_files
from backend.schemas import PublishPreview, PublishResult
from backend.security import redact_secrets, safe_join

logger = logging.getLogger(__name__)


class PublishError(RuntimeError):
    """Publishing failed with a user-actionable message."""


def persist_preview_job(
    preview: PublishPreview,
    *,
    source_dir: Path,
    owner: str,
    origin_path: str | None = None,
) -> str:
    """Store a previewed job and return its id.

    ``origin_path`` is the folder the owner actually attached.  ``source_dir`` is
    only a private workspace copy of it, so the original path is remembered
    separately: after a successful publish it is linked to the new repository.
    """
    if not preview.job_id:
        preview.job_id = str(uuid4())
    resolved_source = resolve_source_dir(source_dir)
    payload = {
        "owner": owner,
        "source_dir": str(resolved_source),
        "preview": preview.model_dump(mode="json"),
    }
    if origin_path:
        payload["origin_path"] = str(origin_path)
    with session_scope() as session:
        job = Job(
            id=preview.job_id,
            kind="publish",
            mode=preview.mode,
            status="previewed",
            source=preview.source or resolved_source.name,
            repo_full_name=f"{owner}/{preview.repo_name}" if owner else None,
            summary=f"Preview: {preview.repo_name} ({len(preview.commit_plan)} commits)",
            payload_json=to_json(payload),
        )
        session.add(job)
    return preview.job_id


def _load_job(job_id: str) -> dict | None:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return None
        return {
            "id": job.id,
            "status": job.status,
            "mode": job.mode,
            "payload": from_json(job.payload_json, {}),
        }


def _update_job(
    job_id: str,
    status: str,
    *,
    repo_full_name: str | None = None,
    summary: str | None = None,
    error: str | None = None,
) -> None:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return
        job.status = status
        if repo_full_name is not None:
            job.repo_full_name = repo_full_name
        if summary is not None:
            job.summary = summary[:2000]
        job.error = redact_secrets(error)[:2000] if error else None


def _copy_publishable(source: Path, staging: Path, blocked: set[str]) -> int:
    """Copy source files, excluding blocked, sensitive and VCS paths."""
    copied = 0
    for path, rel in iter_project_files(source):
        if rel in blocked or sensitive.is_sensitive_path(rel):
            continue
        target = safe_join(staging, *rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    return copied


def _has_license_file(staging: Path) -> bool:
    try:
        return any(
            child.is_file() and child.name.lower().startswith(("license", "licence"))
            for child in staging.iterdir()
        )
    except OSError:
        return False


def _identity(preview: PublishPreview, owner: str) -> tuple[str, str]:
    settings = get_settings()
    name = (
        (preview.author_name or "").strip()
        or settings.git_author_name
        or settings.owner_name
        or owner
        or "GitPilot User"
    )
    email = (
        (preview.author_email or "").strip()
        or settings.git_author_email
        or (f"{owner}@users.noreply.github.com" if owner else "gitpilot@users.noreply.github.com")
    )
    return name, email


async def _write_prepared_files(
    staging: Path,
    preview: PublishPreview,
    owner: str,
    warnings: list[str],
) -> None:
    readme = (preview.readme_preview or "").strip()
    if readme:
        reason = sensitive.find_secret_in_text(readme)
        if reason:
            raise PublishError(f"The README appears to contain a {reason}. Remove it before publishing.")
        (staging / "README.md").write_text(readme + ("\n" if not readme.endswith("\n") else ""), encoding="utf-8")
    elif not any(child.name.lower().startswith("readme") for child in staging.iterdir() if child.is_file()):
        warnings.append("No README content was supplied.")

    gitignore_path = staging / ".gitignore"
    existing = gitignore_path.read_text(encoding="utf-8", errors="replace") if gitignore_path.is_file() else ""
    gitignore_path.write_text(merge_gitignore(existing, build_gitignore(None)), encoding="utf-8")

    if preview.license and not _has_license_file(staging):
        text, warning = await get_license_text(preview.license, preview.author_name or owner or "the author")
        if text:
            (staging / "LICENSE").write_text(text, encoding="utf-8")
        if warning:
            warnings.append(warning)


async def _commit_plan(
    staging: Path,
    preview: PublishPreview,
    author_name: str,
    author_email: str,
    warnings: list[str],
) -> int:
    plan = preview.commit_plan or build_commit_plan(
        [rel for _path, rel in iter_project_files(staging)], preview.repo_name
    )
    commits = 0
    for item in plan:
        message = (item.message or "").strip()
        if not message:
            continue
        reason = sensitive.find_secret_in_text(message)
        if reason:
            raise PublishError("A commit message appears to contain a secret. Remove it before publishing.")
        files = [
            rel
            for rel in item.files
            if (staging / rel).is_file() and ".." not in rel.split("/") and not rel.startswith("/")
        ]
        if not files:
            continue
        await asyncio.to_thread(gitops.stage_files, staging, files)
        if await asyncio.to_thread(gitops.has_staged_changes, staging):
            await asyncio.to_thread(
                gitops.commit,
                staging,
                message,
                author_name=author_name,
                author_email=author_email,
            )
            commits += 1

    await asyncio.to_thread(gitops.stage_all, staging)
    if await asyncio.to_thread(gitops.has_staged_changes, staging):
        await asyncio.to_thread(
            gitops.commit,
            staging,
            "chore: add remaining project files",
            author_name=author_name,
            author_email=author_email,
        )
        commits += 1
    return commits


async def _publish_preview(
    preview: PublishPreview,
    *,
    source_dir: Path,
    owner: str,
    token: str,
    dry_run: bool,
    update_existing: bool,
    create_repo: bool,
) -> PublishResult:
    repo_name = validate_repo_name(preview.repo_name)
    branch = gitops.validate_branch_name(preview.default_branch)
    full_name = f"{owner}/{repo_name}"
    web_url = repo_web_url(full_name) if owner and owner != "unknown-owner" else ""
    git_url = gitops.repo_url(full_name) if owner and owner != "unknown-owner" else ""
    warnings: list[str] = []

    staging = WORKSPACE_DIR / preview.job_id / "publish"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    client: GitHubClient | None = get_client() if token else None

    if update_existing and token:
        try:
            await asyncio.to_thread(gitops.clone, git_url, staging, token=token, branch=branch)
            await repos.get_repo(full_name, client=client)
        except gitops.GitError as exc:
            raise PublishError(
                f"Could not clone {full_name} branch '{branch}': {exc}. "
                "Check the repository, branch name and token permissions."
            ) from exc
        except GitHubError as exc:
            raise PublishError(f"Cannot update {full_name}: {exc}") from exc
        await asyncio.to_thread(gitops.fetch, staging, token=token)
        _ahead, behind = await asyncio.to_thread(gitops.ahead_behind, staging, branch)
        if behind > 0:
            raise PublishError(
                f"{full_name} has {behind} new commit(s) on '{branch}'. Re-run the preview before publishing."
            )
    else:
        await asyncio.to_thread(gitops.init_repo, staging, branch)
        if update_existing and not token:
            warnings.append("Update simulated without remote history because GITHUB_TOKEN is not configured.")

    blocked = await asyncio.to_thread(sensitive.blocked_rel_paths, source_dir)
    copied = await asyncio.to_thread(_copy_publishable, source_dir, staging, blocked)
    if blocked:
        warnings.append(f"Excluded {len(blocked)} sensitive file(s) from the commit")
    if copied == 0:
        warnings.append("No publishable source files were found")

    await _write_prepared_files(staging, preview, owner, warnings)
    await asyncio.to_thread(gitops.ensure_gitattributes, staging)
    author_name, author_email = _identity(preview, owner)
    commits = await _commit_plan(staging, preview, author_name, author_email, warnings)

    if update_existing and commits == 0:
        return PublishResult(
            job_id=preview.job_id,
            repo_url=web_url,
            branch=branch,
            pushed=False,
            dry_run=dry_run,
            commits=0,
            warning="; ".join(warnings + ["No changes to publish; the repository is already up to date."]),
        )

    if dry_run:
        warnings.append("DRY_RUN: no repository was created and nothing was pushed")
        return PublishResult(
            job_id=preview.job_id,
            repo_url=web_url,
            branch=branch,
            pushed=False,
            dry_run=True,
            commits=commits,
            warning="; ".join(warnings) or None,
        )

    if not token:
        raise PublishError("GITHUB_TOKEN is required to publish. Add it to .env and restart.")

    if update_existing:
        try:
            await repos.get_repo(full_name, client=client)
        except GitHubError as exc:
            raise PublishError(f"Cannot update {full_name}: {exc}") from exc
    elif create_repo:
        try:
            created = await repos.create_repo(
                repo_name,
                description=preview.description,
                private=preview.visibility == "private",
                topics=preview.topics,
                client=client,
            )
        except GitHubValidationError as exc:
            if "already exists" in str(exc).lower():
                raise PublishError(
                    f"A repository named '{repo_name}' already exists on your account. "
                    "Re-run the preview and choose 'update existing' instead."
                ) from exc
            raise PublishError(f"GitHub rejected the repository: {exc}") from exc
        full_name = str(created.get("full_name") or full_name)
        web_url = repo_web_url(full_name)
        git_url = gitops.repo_url(full_name)
    else:
        try:
            await repos.get_repo(full_name, client=client)
        except GitHubError as exc:
            raise PublishError(f"Repository {full_name} is not accessible: {exc}") from exc

    try:
        await asyncio.to_thread(gitops.add_remote, staging, git_url)
        await asyncio.to_thread(gitops.push, staging, branch, token=token)
    except gitops.GitError as exc:
        raise PublishError(
            f"Push failed: {exc}. The repository may have diverged; pull/re-run instead of forcing."
        ) from exc

    try:
        await repos.update_repo(full_name, default_branch=branch, client=client)
    except GitHubError as exc:
        warnings.append(f"Repository created, but the default branch could not be set: {exc}")

    return PublishResult(
        job_id=preview.job_id,
        repo_url=web_url,
        branch=branch,
        pushed=True,
        dry_run=False,
        commits=commits,
        warning="; ".join(warnings) or None,
    )


async def approve_and_publish(
    job_id: str,
    *,
    update_existing: bool = False,
    create_repo: bool = True,
) -> PublishResult:
    """Publish a stored preview after explicit approval.

    Raises:
        PublishError: When the job is missing, already used, or publishing
            fails.  The job is marked ``failed`` with a redacted message.
    """
    settings = get_settings()
    snapshot = _load_job(job_id)
    if snapshot is None:
        raise PublishError("Publishing job not found. Create a preview first.")
    if snapshot["status"] in {"publishing", "published", "simulated"}:
        raise PublishError(f"This job cannot be published again (status: {snapshot['status']}).")

    payload = snapshot.get("payload") or {}
    try:
        preview = PublishPreview.model_validate(payload.get("preview") or {})
    except Exception as exc:
        raise PublishError("The stored preview is invalid. Create a new preview.") from exc
    try:
        source_dir = resolve_source_dir(payload.get("source_dir") or "")
    except IngestError as exc:
        raise PublishError(str(exc)) from exc

    dry_run = settings.dry_run
    token = settings.github_token
    if not dry_run and not token:
        raise PublishError("GITHUB_TOKEN is required to publish. Add it to .env and restart the server.")

    owner = str(payload.get("owner") or settings.github_username or "").strip()
    client = get_client() if token else None
    if not owner and token:
        try:
            owner = str((await repos.get_authenticated_user(client=client)).get("login") or "")
        except GitHubError as exc:
            raise PublishError(f"Could not read your GitHub profile: {exc}") from exc
    if not owner and not dry_run:
        raise PublishError("Set GITHUB_USERNAME in .env so the target account is unambiguous.")
    if not owner:
        owner = "unknown-owner"

    key = publish_guard.project_key(source_dir)
    claimed, active = publish_guard.claim(key, job_id)
    if not claimed:
        raise PublishError(
            f"Publish already running as job {active}; no second push was started."
        )
    _update_job(job_id, "publishing")
    try:
        result = await _publish_preview(
            preview,
            source_dir=source_dir,
            owner=owner,
            token=token,
            dry_run=dry_run,
            update_existing=update_existing,
            create_repo=create_repo,
        )
    except (PublishError, gitops.GitError, GitHubError, ValueError) as exc:
        message = redact_secrets(str(exc))
        _update_job(job_id, "failed", error=message)
        raise PublishError(message) from exc
    finally:
        publish_guard.release(key, job_id)

    if result.dry_run:
        status = "simulated"
    elif result.pushed:
        status = "published"
    else:
        status = "no_changes"
    _update_job(
        job_id,
        status,
        repo_full_name=f"{owner}/{preview.repo_name}" if owner else None,
        summary=f"{result.repo_url or 'local only'} · {result.commits} commit(s)",
    )
    if result.pushed and not result.dry_run:
        origin_path = payload.get("origin_path")
        _link_origin_folder(origin_path, result.repo_url, result.branch)
        problem = await asyncio.to_thread(
            attach_git_to_folder, origin_path, result.repo_url, result.branch, token
        )
        if problem:
            result.warning = "; ".join(part for part in (result.warning, problem) if part)
    return result


def attach_git_to_folder(
    origin_path: str | None, repo_url: str, branch: str, token: str | None
) -> str:
    """Give the owner's own folder a ``.git`` that matches the new repository.

    The publish itself runs from a private copy, so the attached folder used to
    stay without ``.git``.  Here the folder gets ``git init``, the ``origin``
    remote, and ``git reset origin/<branch>``: a *mixed* reset that only points
    git at the published history and never touches a single file.  A folder that
    already has commits is left alone except for its ``origin`` remote.

    Returns an empty string on success, otherwise a short warning.  Never raises.
    """
    if not origin_path or not repo_url:
        return ""
    try:
        folder = Path(origin_path)
        if not folder.is_dir():
            return ""
        owner_repo = repo_url.rstrip("/").split("github.com/", 1)[-1]
        branch_name = gitops.validate_branch_name(branch or "main")
        if not gitops.is_git_repo(folder):
            gitops.init_repo(folder, branch_name)
        gitops.add_remote(folder, gitops.repo_url(owner_repo))
        gitops.fetch(folder, token=token)
        has_commits = gitops.run_git(["rev-parse", "--verify", "HEAD"], folder, check=False).returncode == 0
        if not has_commits:
            gitops.run_git(["symbolic-ref", "HEAD", f"refs/heads/{branch_name}"], folder)
            gitops.run_git(["reset", f"origin/{branch_name}"], folder)
            gitops.run_git(
                ["branch", f"--set-upstream-to=origin/{branch_name}", branch_name], folder, check=False
            )
        return ""
    except Exception as exc:  # never break a finished publish
        logger.warning("Could not set up git in %s: %s", origin_path, redact_secrets(str(exc)))
        return "Published, but could not set up .git in your folder: " + redact_secrets(str(exc))[:160]


def _link_origin_folder(origin_path: str | None, repo_url: str, branch: str) -> None:
    """Remember folder -> repository so the chip shows the repo, not "Not on GitHub yet".

    Best effort: a registry problem must never turn a successful publish into an error.
    """
    if not origin_path or not repo_url:
        return
    try:
        from backend.pipeline import project_links

        owner_repo = repo_url.rstrip("/").split("github.com/", 1)[-1]
        owner_name, _sep, repo_name = owner_repo.partition("/")
        if owner_name and repo_name:
            project_links.upsert_link(
                origin_path, owner=owner_name, repo=repo_name, branch=branch or "main", pushed=True
            )
    except Exception:  # pragma: no cover - never break a finished publish
        logger.warning("Could not link %s to %s", origin_path, repo_url, exc_info=True)
