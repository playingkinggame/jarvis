"""Push local changes to an existing repository, or publish a new project.

Two flows share one preview/approve contract:

``new``     — no GitHub repository yet.  ``git init`` runs in the real folder,
             missing README/LICENSE/.gitignore files are generated (never
             overwritten), logical commits are created, the repository is
             created on GitHub, the branch is pushed and the folder is linked.

``update``  — the folder is already linked.  Only changed files are considered,
             sensitive files and diffs are excluded, the push is blocked when
             GitHub has newer commits, and the token is passed per git command
             (never stored in the remote or a log).

``DRY_RUN=true`` plans everything and reports what would happen without
touching the folder, GitHub or the git index.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.config import get_settings
from backend.db import session_scope
from backend.events import publish_event
from backend.github_api import pulls, repos
from backend.github_api.client import (
    GitHubError,
    GitHubValidationError,
    get_client,
    repo_web_url,
    validate_repo,
)
from backend.memory import action_log
from backend.models import Job, from_json, to_json
from backend.pipeline import gitops, project_links, publish_guard, sensitive
from backend.pipeline.commit_planner import build_commit_plan
from backend.pipeline.folder_inspect import (
    STATE_DIVERGED,
    STATE_INVALID,
    STATE_LINKED_BEHIND,
    STATE_LINKED_CLEAN,
    STATE_NEW,
    inspect_project,
    summarize_change_counts,
)
from backend.pipeline.metadata_generator import (
    LICENSE_CHOICES,
    build_gitignore,
    generate_metadata,
    get_license_text,
    slugify,
    valid_repo_name,
)
from backend.pipeline.readme_generator import generate_readme
from backend.pipeline.scanner import (
    ProjectScan,
    iter_project_files,
    read_text_sample,
    scan_project,
)
from backend.security import redact_secrets, safe_join

logger = logging.getLogger(__name__)

MAX_PLAN_FILES = 2000
MAX_DIFF_CHARS = 1500
MAX_DIFF_FILES = 40
PROJECT_KINDS = {"new_project", "update_project"}


class ProjectError(RuntimeError):
    """A project cannot be previewed, pushed or published."""


class PartialPublishError(ProjectError):
    """A repository exists but a later publish step failed.

    Carries enough context for the UI to show the repository URL, what worked,
    what failed, and the Retry/Delete choices.
    """

    def __init__(
        self,
        message: str,
        *,
        job_id: str,
        repo_url: str,
        repo_full_name: str,
        succeeded: list[str],
        failed: str,
        can_delete: bool,
    ) -> None:
        super().__init__(message)
        self.job_id = job_id
        self.repo_url = repo_url
        self.repo_full_name = repo_full_name
        self.succeeded = succeeded
        self.failed = failed
        self.can_delete = can_delete
        self.partial = True


def _merge_job_payload(job_id: str, updates: dict[str, Any]) -> None:
    """Merge fields into a job payload without touching its stored plan."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return
        payload = from_json(job.payload_json, {})
        payload.update(updates)
        job.payload_json = to_json(payload)
        full_name = updates.get("repo_full_name")
        if full_name:
            job.repo_full_name = str(full_name)


def _record_partial(
    job_id: str,
    *,
    repo_full_name: str,
    repo_url: str,
    succeeded: list[str],
    created: bool,
    failed: str | None = None,
) -> None:
    """Persist progress after repository creation so failures stay recoverable."""
    _merge_job_payload(
        job_id,
        {
            "repo_full_name": repo_full_name,
            "partial": {
                "repo_full_name": repo_full_name,
                "repo_url": repo_url,
                "succeeded": list(succeeded),
                "failed": failed,
                "created": created,
            },
        },
    )


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_job(job_id: str) -> dict[str, Any] | None:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return None
        return {
            "id": job.id,
            "kind": job.kind,
            "mode": job.mode,
            "status": job.status,
            "source": job.source,
            "repo_full_name": job.repo_full_name,
            "summary": job.summary,
            "error": job.error,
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


def _store_plan(plan: dict[str, Any], root: Path) -> None:
    repo = plan.get("repo") or {}
    full_name = (
        f"{repo.get('owner')}/{repo.get('name')}" if repo.get("owner") and repo.get("name") else None
    )
    chosen_repo = (
        plan.get("push_existing")
        or plan.get("link_only")
        or plan.get("link_existing")
    )
    if chosen_repo:
        full_name = str(chosen_repo)
    kind = "new_project" if plan["kind"] == "new" else "update_project"
    with session_scope() as session:
        session.add(
            Job(
                id=plan["job_id"],
                kind=kind,
                mode=plan.get("mode", "auto"),
                status="previewed",
                source=str(root),
                repo_full_name=full_name,
                summary=(
                    f"Preview: {plan['name']} "
                    f"({len([item for item in plan.get('changed', []) if item.get('selected')])} file(s))"
                ),
                payload_json=to_json({"plan": plan, "path": str(root)}),
            )
        )


def _name_taken_by_link(root: Path, full_name: str) -> None:
    """Refuse to link one GitHub repository to two different local folders."""
    owner, _sep, repo = full_name.partition("/")
    for link in project_links.list_links(limit=200):
        if link["owner"].lower() == owner.lower() and link["repo"].lower() == repo.lower():
            if Path(link["local_path"]) != root:
                raise ProjectError(
                    f"{full_name} is already linked to {link['local_path']}. "
                    "Unlink that folder first if you moved the project."
                )


def _blocked_changed_files(root: Path, changed: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return changed files that are sensitive by name or content."""
    blocked: list[dict[str, str]] = []
    for item in changed:
        rel = item.get("path") or ""
        if not rel:
            continue
        reason = sensitive.is_sensitive_path(rel)
        if not reason and item.get("status") != "D":
            try:
                target = safe_join(root, *rel.split("/"))
                text = read_text_sample(target, sensitive.MAX_CONTENT_SCAN_BYTES)
            except Exception:
                text = None
            if text:
                reason = sensitive.find_secret_in_text(text) or ""
        if reason:
            blocked.append({"path": rel, "reason": reason})
    return blocked


def _diff_preview(
    root: Path,
    changed: list[dict[str, str]],
    blocked_paths: set[str],
    warnings: list[str],
) -> list[dict[str, str]]:
    """Collect short diffs for modified files; secrets are skipped entirely."""
    previews: list[dict[str, str]] = []
    for item in changed:
        if len(previews) >= MAX_DIFF_FILES:
            break
        rel = item["path"]
        if item.get("status") != "M" or rel in blocked_paths:
            continue
        result = gitops.run_git(["diff", "HEAD", "--", rel], root, check=False)
        text = (result.stdout or "").strip()
        if not text:
            continue
        if sensitive.find_secret_in_text(text):
            warnings.append(f"Skipped the diff for {rel}: it appears to contain a credential.")
            continue
        previews.append(
            {"path": rel, "status": "M", "diff": text[:MAX_DIFF_CHARS] + ("…" if len(text) > MAX_DIFF_CHARS else "")}
        )
    return previews


def restrict_scan_to_changes(scan: ProjectScan, changes: list[dict[str, str]]) -> ProjectScan:
    """Narrow a project scan to changed files only (deleted files excluded)."""
    keep = {item["path"] for item in changes if item.get("status") != "D"}
    files = [item for item in scan.files if item.path in keep]
    return replace(
        scan,
        files=files,
        total_files=len(files),
        total_bytes=sum(item.size for item in files),
    )


def _select_paths(
    changed: list[dict[str, str]],
    blocked_paths: set[str],
    requested: list[str] | None,
) -> list[str]:
    """Resolve the checkbox selection, never including a blocked path."""
    available = [item["path"] for item in changed if item["path"] not in blocked_paths]
    if not requested:
        return available
    wanted = {str(value).strip().replace("\\", "/") for value in requested if str(value).strip()}
    return [path for path in available if path in wanted]


def _commit_plan(
    selected: list[str],
    name: str,
    *,
    mode: str,
    commit_message: str | None,
) -> list[dict[str, Any]]:
    if not selected:
        return []
    if mode == "manual":
        message = " ".join((commit_message or "").split())[:200] or f"chore: update {name}"
        return [{"message": message, "files": sorted(selected)}]
    return [
        {"message": item.message, "files": list(item.files)}
        for item in build_commit_plan(selected, name)
    ]


def _new_files(scan: ProjectScan, blocked_paths: set[str], *, readme: str, license_key: str | None) -> list[str]:
    files = [item.path for item in scan.files if item.path not in blocked_paths]
    if not scan.has_readme and readme:
        files.append("README.md")
    if not scan.has_gitignore:
        files.append(".gitignore")
    if license_key and not scan.has_license:
        files.append("LICENSE")
    unique: list[str] = []
    for path in files:
        if path not in unique:
            unique.append(path)
    return sorted(unique)[:MAX_PLAN_FILES]


async def build_project_plan(
    path: str | Path,
    *,
    mode: str = "auto",
    branch: str | None = None,
    commit_message: str | None = None,
    files: list[str] | None = None,
    repo_name: str | None = None,
    description: str | None = None,
    visibility: str = "private",
    topics: list[str] | None = None,
    license_key: str | None = None,
    create_pr: bool = False,
    link_existing: str | None = None,
    push_existing: str | None = None,
    link_only: str | None = None,
) -> dict[str, Any]:
    """Inspect a folder and persist a preview plan for it."""
    if push_existing and link_only:
        raise ProjectError("Choose either “push to” or “link to” an existing repository, not both.")
    target_existing = ""
    for candidate in (push_existing, link_only):
        if candidate:
            target_existing = validate_repo(candidate)
    pure_mode = "manual" if mode == "manual" else "auto"
    info = await asyncio.to_thread(inspect_project, path, fetch=True)
    if info["state"] == STATE_INVALID:
        raise ProjectError("; ".join(info["blocked"]) or "The folder is invalid.")
    root = Path(info["path"])
    settings = get_settings()
    warnings: list[str] = list(info.get("warnings") or [])
    plan: dict[str, Any] = {
        "job_id": str(uuid4()),
        "kind": "new" if info["state"] == STATE_NEW else "update",
        "path": str(root),
        "name": info["name"],
        "state": info["state"],
        "mode": pure_mode,
        "branch": branch or info.get("branch") or "main",
        "requested_branch": bool(branch),
        "create_pr": bool(create_pr),
        "link_existing": (link_existing or "").strip() or None,
        "push_existing": (push_existing or "").strip() or None,
        "link_only": (link_only or "").strip() or None,
        "repo_choice": (
            "push" if push_existing else "link" if link_only else "new"
        ),
        "repo": info.get("repo"),
        "changed": [],
        "blocked_files": [],
        "skipped_files": list(info.get("skipped_files") or []),
        "files_total": 0,
        "diff_preview": [],
        "commit_plan": [],
        "warnings": warnings,
        "messages": [],
        "can_publish": False,
        "ahead": info.get("ahead", 0),
        "behind": info.get("behind", 0),
        "incoming": info.get("incoming", []),
        "dry_run": settings.dry_run,
        "repo_name": "",
        "description": "",
        "visibility": visibility if visibility in {"private", "public"} else "private",
        "topics": list(topics or []),
        "license": None,
        "readme_preview": "",
        "has_readme": False,
        "has_gitignore": False,
        "has_license": False,
        "duplicates": [],
        "author_name": "",
        "author_email": "",
        "created_at": _utc_iso(),
    }

    if plan["kind"] == "new":
        scan = await asyncio.to_thread(scan_project, root)
        matches = await asyncio.to_thread(sensitive.scan_sensitive, root)
        blocked_entries = [{"path": match.path, "reason": f"{match.reason} ({match.rule})"} for match in matches]
        blocked_paths = {entry["path"] for entry in blocked_entries}
        metadata = await generate_metadata(scan, use_llm=pure_mode == "auto")
        chosen_name = (repo_name or metadata.name or slugify(root.name)).strip()
        if "/" in chosen_name:
            chosen_name = chosen_name.rsplit("/", 1)[-1]
        if not valid_repo_name(chosen_name):
            raise ProjectError("Choose a repository name with letters, numbers, dots, dashes or underscores.")
        if target_existing:
            owner, _sep, existing_name = target_existing.partition("/")
            chosen_name = existing_name
        final_description = (description if description is not None else metadata.description).strip()[:350]
        final_topics = list(topics) if topics else metadata.topics
        final_license = license_key if license_key is not None else metadata.license_key
        if final_license and final_license.lower() not in LICENSE_CHOICES:
            raise ProjectError(f"Unsupported license: {final_license}")
        readme = ""
        if not scan.has_readme:
            readme = await generate_readme(scan, metadata, use_llm=pure_mode == "auto")
        all_files = _new_files(scan, blocked_paths, readme=readme, license_key=final_license)
        selected = _select_paths(
            [{"path": item, "status": "A"} for item in all_files], blocked_paths, files
        )
        if len(scan.files) > MAX_PLAN_FILES:
            warnings.append(
                f"Only the first {MAX_PLAN_FILES} files are part of this preview; "
                "publish in smaller batches if that is not enough."
            )
        plan.update(
            {
                "repo_name": chosen_name,
                "description": final_description,
                "topics": final_topics,
                "license": final_license.lower() if final_license else None,
                "readme_preview": readme,
                "has_readme": scan.has_readme,
                "has_gitignore": scan.has_gitignore,
                "has_license": scan.has_license,
                "files_total": len(all_files),
                "blocked_files": blocked_entries,
                "skipped_files": scan.skipped_files,
                "changed": [
                    {
                        "path": item,
                        "status": "A",
                        "blocked": False,
                        "selected": item in selected,
                    }
                    for item in all_files
                ],
                "commit_plan": _commit_plan(
                    selected, chosen_name, mode=pure_mode, commit_message=commit_message
                ),
            }
        )
        if target_existing:
            owner, _sep, existing_name = target_existing.partition("/")
            plan["repo"] = {
                "owner": owner,
                "name": existing_name,
                "branch": plan["branch"],
                "url": f"https://github.com/{owner}/{existing_name}",
            }
        if info.get("suggestion"):
            plan["duplicates"] = [info["suggestion"]]
        if settings.github_token:
            try:
                from backend.pipeline.duplicate_check import find_duplicates

                found = await find_duplicates(
                    chosen_name, description=final_description, topics=final_topics
                )
                known = {item["full_name"] for item in plan["duplicates"]}
                for duplicate in found:
                    if duplicate.full_name not in known:
                        plan["duplicates"].append(duplicate.model_dump())
            except Exception:  # pragma: no cover - duplicate checks are advisory
                logger.debug("Duplicate check unavailable", exc_info=True)
        if not settings.github_token:
            warnings.append("GITHUB_TOKEN is not set; the preview works but publishing will stop early.")
        if not selected and not link_only:
            plan["messages"].append("No publishable files were selected.")
        if link_only:
            plan["messages"].append(
                f"Link only: {target_existing} will be recorded without creating a repository or pushing."
            )
        plan["can_publish"] = bool(selected) or bool(link_only)
        if settings.auto_approve:
            warnings.append("AUTO_APPROVE is enabled: an approved plan is pushed immediately.")
    else:
        changed = list(info.get("changed") or [])
        blocked_entries = _blocked_changed_files(root, changed)
        blocked_paths = {entry["path"] for entry in blocked_entries}
        selected = _select_paths(changed, blocked_paths, files)
        plan["diff_preview"] = _diff_preview(root, changed, blocked_paths, warnings)
        plan["blocked_files"] = blocked_entries
        plan["files_total"] = len(changed)
        plan["changed"] = [
            {
                "path": item["path"],
                "status": item["status"],
                "blocked": item["path"] in blocked_paths,
                "selected": item["path"] in selected,
            }
            for item in changed
        ]
        plan["commit_plan"] = _commit_plan(
            selected, info["name"], mode=pure_mode, commit_message=commit_message
        )
        counts = summarize_change_counts(changed)
        if not settings.github_token:
            warnings.append("GITHUB_TOKEN is not set; pushing will stop before contacting GitHub.")
        if info["state"] == STATE_LINKED_CLEAN:
            plan["messages"].append("Nothing to push: this project is up to date with GitHub.")
        elif info["state"] in {STATE_LINKED_BEHIND, STATE_DIVERGED}:
            plan["messages"].append(
                "Push blocked: GitHub has newer commits. Pull first, then attach again. "
                "GitPilot never force-pushes."
            )
        if blocked_entries:
            plan["messages"].append(
                f"{len(blocked_entries)} sensitive file(s) will be excluded from the commit and the model."
            )
        if not selected and info["state"] not in {STATE_LINKED_CLEAN, STATE_LINKED_BEHIND, STATE_DIVERGED}:
            plan["messages"].append("Select at least one file to commit.")
        plan["can_publish"] = bool(
            selected
            and not info.get("blocked")
            and info["state"] not in {STATE_LINKED_BEHIND, STATE_DIVERGED, STATE_LINKED_CLEAN}
        )
        if create_pr and not plan["can_publish"]:
            plan["messages"].append("A pull request needs at least one commit to push.")

    await asyncio.to_thread(_store_plan, plan, root)
    repo_label = plan.get("repo", {}).get("url") if plan.get("repo") else plan.get("repo_name")
    publish_event(
        f"Project preview ready for {repo_label or root.name} "
        f"({sum(1 for item in plan['changed'] if item['selected'])} selected file(s))",
        type="project",
        level="info",
        repo=(
            f"{plan['repo']['owner']}/{plan['repo']['name']}" if plan.get("repo") else None
        ),
        job_id=plan["job_id"],
    )
    action_log.log_action(
        "preview_publish_project",
        "read",
        inputs={"path": str(root), "mode": pure_mode, "files": len(selected)},
        result_summary=(
            f"Preview {plan['kind']} plan for {root.name}: "
            f"{len(selected)} selected, {len(plan['blocked_files'])} blocked, "
            f"state={plan['state']}"
        ),
        repo=(
            f"{plan['repo']['owner']}/{plan['repo']['name']}" if plan.get("repo") else plan.get("repo_name")
        ),
        job_id=plan["job_id"],
    )
    return plan


def _plan_selection(plan: dict[str, Any], requested: list[str] | None) -> list[str]:
    if requested:
        wanted = {str(value).replace("\\", "/") for value in requested}
        return [
            item["path"]
            for item in plan.get("changed", [])
            if item.get("selected") and item["path"] in wanted
        ]
    return [item["path"] for item in plan.get("changed", []) if item.get("selected")]


def _grouped_commits(
    plan: dict[str, Any],
    selected: list[str],
    *,
    commit_message: str | None,
) -> list[dict[str, Any]]:
    selected_set = set(selected)
    if plan.get("mode") == "manual":
        stored = ""
        for item in plan.get("commit_plan") or []:
            stored = str(item.get("message") or "")
            if stored:
                break
        message = " ".join((commit_message or stored).split())[:200]
        return [{"message": message or f"chore: update {plan['name']}", "files": selected}]
    groups: list[dict[str, Any]] = []
    covered: set[str] = set()
    for item in plan.get("commit_plan") or []:
        files = [path for path in item.get("files", []) if path in selected_set and path not in covered]
        if files:
            covered.update(files)
            groups.append({"message": item["message"], "files": files})
    remaining = [path for path in selected if path not in covered]
    if remaining:
        groups.append({"message": f"chore: update {plan['name']}", "files": remaining})
    return groups


def _author() -> tuple[str, str]:
    settings = get_settings()
    name = settings.git_author_name or settings.owner_name or settings.github_username or "GitPilot User"
    email = (
        settings.git_author_email
        or (f"{settings.github_username}@users.noreply.github.com" if settings.github_username else "")
        or "gitpilot@users.noreply.github.com"
    )
    return name, email


def _commit_selected(
    root: Path,
    groups: list[dict[str, Any]],
    selected: list[str],
    *,
    author_name: str,
    author_email: str,
) -> list[str]:
    """Stage exactly the selected paths and create the planned commits."""
    selected_set = set(selected)
    shas: list[str] = []
    for group in groups:
        files = [path for path in group.get("files", []) if path in selected_set]
        if not files:
            continue
        gitops.stage_files(root, files)
        if not gitops.has_staged_changes(root):
            continue
        shas.append(
            gitops.commit(
                root,
                group["message"],
                author_name=author_name,
                author_email=author_email,
            )
        )
    if not shas:
        raise ProjectError("Nothing to commit: the selected files are unchanged.")
    return shas


def _prepare_free_plan(plan: dict[str, Any], groups: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "job_id": plan["job_id"],
        "repo_url": "",
        "branch": plan.get("branch") or "main",
        "pushed": False,
        "dry_run": True,
        "commits": len(groups),
        "commit_shas": [],
        "files": sum(len(group["files"]) for group in groups),
        "warning": "DRY_RUN: no files were written, no commit was created and nothing was pushed.",
        "pr_url": None,
    }


async def _write_new_project_files_async(
    root: Path,
    plan: dict[str, Any],
    selected: list[str],
    *,
    author_name: str,
) -> None:
    """Create selected generated files; never overwrite an existing one."""
    chosen = set(selected)
    readme = plan.get("readme_preview") or ""
    has_readme = plan.get("has_readme") or any(
        child.name.lower().startswith("readme") for child in root.iterdir() if child.is_file()
    )
    if readme and "README.md" in chosen and not has_readme:
        (root / "README.md").write_text(readme, encoding="utf-8")

    gitignore_path = root / ".gitignore"
    if ".gitignore" in chosen and not gitignore_path.exists():
        gitignore_path.write_text(build_gitignore(None), encoding="utf-8")

    if plan.get("license") and "LICENSE" in chosen and not plan.get("has_license"):
        existing = any(
            child.name.lower().startswith(("license", "licence")) for child in root.iterdir() if child.is_file()
        )
        if not existing:
            text, warning = await get_license_text(plan["license"], author_name)
            if text:
                (root / "LICENSE").write_text(text, encoding="utf-8")
            elif warning:
                logger.info("License text unavailable: %s", warning)


async def _create_or_link_repo(
    plan: dict[str, Any],
    root: Path,
) -> tuple[str, str, str, bool]:
    """Return ``(owner, repo_name, full_name, created)`` for a first publish."""
    settings = get_settings()
    link_existing = plan.get("link_existing")
    if link_existing:
        owner, _sep, repo_name = link_existing.partition("/")
        if not owner or not repo_name:
            raise ProjectError("link_existing must be in owner/repo form")
        _name_taken_by_link(root, full_name_label(owner, repo_name))
        try:
            await repos.get_repo(f"{owner}/{repo_name}", client=get_client() if settings.github_token else None)
        except GitHubError as exc:
            raise ProjectError(f"Cannot link {full_name_label(owner, repo_name)}: {exc}") from exc
        return owner, repo_name, full_name_label(owner, repo_name), False

    owner = settings.github_username
    if not owner and settings.github_token:
        try:
            user = await repos.get_authenticated_user()
            owner = str(user.get("login") or "")
        except GitHubError as exc:
            raise ProjectError(f"Could not read your GitHub profile: {exc}") from exc
    if not owner:
        raise ProjectError("Set GITHUB_USERNAME in .env so the target account is unambiguous.")
    repo_name = plan["repo_name"]
    try:
        created = await repos.create_repo(
            repo_name,
            description=plan.get("description") or "",
            private=plan.get("visibility") != "public",
            topics=plan.get("topics") or [],
            client=get_client(),
        )
    except GitHubValidationError as exc:
        if "already exists" in str(exc).lower():
            raise ProjectError(
                f"A repository named '{repo_name}' already exists. Re-preview with “Link to existing” "
                "instead of creating a duplicate."
            ) from exc
        raise ProjectError(f"GitHub rejected the repository: {exc}") from exc
    full_name = str(created.get("full_name") or full_name_label(owner, repo_name))
    owner = full_name.split("/")[0]
    repo_name = full_name.split("/")[1]
    return owner, repo_name, full_name, True


def full_name_label(owner: str, repo: str) -> str:
    return f"{owner}/{repo}"


async def _publish_new(
    plan: dict[str, Any],
    root: Path,
    selected: list[str],
    groups: list[dict[str, Any]],
    *,
    author_name: str,
    author_email: str,
    token: str,
    reuse_existing: str | None = None,
) -> dict[str, Any]:
    branch = gitops.validate_branch_name(plan.get("branch") or "main")
    if not gitops.is_git_repo(root):
        gitops.init_repo(root, branch)
    attributes_added = gitops.ensure_gitattributes(root)
    # An unborn branch has no HEAD yet, so a failed rev-parse is expected here.
    current = gitops.run_git(["rev-parse", "--abbrev-ref", "HEAD"], root, check=False)
    current_name = (current.stdout or "").strip() if current.returncode == 0 else ""
    if current_name and current_name != branch:
        gitops.run_git(["checkout", "-B", branch], root, check=False)
    await _write_new_project_files_async(root, plan, selected, author_name=author_name)
    if attributes_added and ".gitattributes" not in selected:
        selected.append(".gitattributes")
        groups.append({"message": "chore: normalize line endings", "files": [".gitattributes"]})

    # The generated .gitignore is now on disk.  Re-list with git's rules so a
    # file it ignores can never reach `git add` (never use `add -f`).
    allowed = set(await asyncio.to_thread(gitops.list_project_files, root))
    selected = [path for path in selected if path in allowed]
    groups = [
        {**group, "files": [path for path in group.get("files", []) if path in allowed]}
        for group in groups
    ]
    groups = [group for group in groups if group["files"]]
    if not selected:
        raise ProjectError(
            "Every selected file is ignored by .gitignore or the exclusion list. "
            "Uncheck them or select different files."
        )
    shas = await asyncio.to_thread(
        _commit_selected,
        root,
        groups,
        selected,
        author_name=author_name,
        author_email=author_email,
    )
    publish_event(
        f"Created {len(shas)} commit(s) in {root.name}",
        type="project",
        level="success",
        job_id=plan["job_id"],
    )

    if reuse_existing:
        full_name = validate_repo(reuse_existing)
        owner, _sep, repo_name = full_name.partition("/")
        await repos.get_repo(full_name, client=get_client())
        created = False
    else:
        owner, repo_name, full_name, created = await _create_or_link_repo(plan, root)
    repo_url = repo_web_url(full_name)
    succeeded = [
        f"{'created' if created else 'linked'} repository {full_name}",
        f"created {len(shas)} local commit(s)",
    ]
    _record_partial(
        plan["job_id"],
        repo_full_name=full_name,
        repo_url=repo_url,
        succeeded=succeeded,
        created=created,
    )
    git_url = gitops.repo_url(full_name)
    try:
        gitops.add_remote(root, git_url)
    except (gitops.GitError, ValueError) as exc:
        _record_partial(
            plan["job_id"], repo_full_name=full_name, repo_url=repo_url,
            succeeded=succeeded, created=created, failed=f"adding the origin remote: {exc}",
        )
        raise
    succeeded.append("added the origin remote")
    try:
        gitops.push(root, branch, token=token)
    except (gitops.GitError, ValueError) as exc:
        _record_partial(
            plan["job_id"], repo_full_name=full_name, repo_url=repo_url,
            succeeded=succeeded, created=created, failed=f"pushing branch '{branch}': {exc}",
        )
        raise
    succeeded.append(f"pushed branch '{branch}'")
    _record_partial(
        plan["job_id"], repo_full_name=full_name, repo_url=repo_url,
        succeeded=succeeded, created=created,
    )
    try:
        await repos.update_repo(full_name, default_branch=branch, client=get_client())
    except GitHubError as exc:
        logger.info("Could not set the default branch for %s: %s", full_name, exc)

    project_links.upsert_link(
        root,
        owner=owner,
        repo=repo_name,
        branch=branch,
        commit_sha=shas[-1],
        pushed=True,
    )
    return {
        "repo_url": repo_web_url(full_name),
        "branch": branch,
        "commits": len(shas),
        "commit_shas": shas,
        "full_name": full_name,
    }


async def _push_update(
    plan: dict[str, Any],
    root: Path,
    selected: list[str],
    groups: list[dict[str, Any]],
    *,
    author_name: str,
    author_email: str,
    token: str,
    create_pr: bool,
) -> dict[str, Any]:
    repo_info = plan.get("repo") or {}
    owner = str(repo_info.get("owner") or "")
    repo_name = str(repo_info.get("name") or "")
    if not owner or not repo_name:
        link = project_links.get_link(root)
        if not link:
            raise ProjectError("This folder has no GitHub repository. Publish it as a new project first.")
        owner, repo_name = link["owner"], link["repo"]
    full_name = full_name_label(owner, repo_name)

    if not gitops.is_git_repo(root):
        raise ProjectError("This folder is not a git repository, so changes cannot be pushed.")
    if "origin" not in gitops.run_git(["remote"], root, check=False).stdout.split():
        gitops.add_remote(root, gitops.repo_url(full_name))

    branch = gitops.validate_branch_name(plan.get("branch") or "main")
    ahead, behind = gitops.ahead_behind(root, branch)
    if behind > 0:
        raise ProjectError(
            f"GitHub has {behind} new commit(s) on '{branch}'. Pull them first; GitPilot never force-pushes."
        )

    current = gitops.current_branch(root)
    if create_pr:
        pr_branch = f"gitpilot/update-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        pr_branch = gitops.validate_branch_name(pr_branch)
        gitops.run_git(["checkout", "-b", pr_branch], root)
        branch = pr_branch
    elif plan.get("requested_branch") and current != branch:
        gitops.run_git(["checkout", branch], root)
    elif current != branch:
        raise ProjectError(
            f"You are on branch '{current}' but the plan targets '{branch}'. "
            "Switch branches, or choose “create a new branch and open a PR”."
        )

    if gitops.ensure_gitattributes(root) and ".gitattributes" not in selected:
        selected.append(".gitattributes")
        groups.append({"message": "chore: normalize line endings", "files": [".gitattributes"]})
    shas = await asyncio.to_thread(
        _commit_selected,
        root,
        groups,
        selected,
        author_name=author_name,
        author_email=author_email,
    )
    publish_event(
        f"Created {len(shas)} commit(s) in {root.name}",
        type="project",
        level="success",
        repo=full_name,
        job_id=plan["job_id"],
    )
    gitops.push(root, branch, token=token)

    pr_url: str | None = None
    if create_pr:
        base = branch
        try:
            metadata = await repos.get_repo(full_name, client=get_client())
            base = str(metadata.get("default_branch") or "main")
        except GitHubError:
            base = "main"
        try:
            pr = await pulls.create_pull(
                full_name,
                title=f"Update from GitPilot: {plan['name']}",
                head=branch,
                base=base,
                body=(
                    "Pushed by GitPilot AI from the local folder "
                    f"`{root.name}` with {len(shas)} commit(s).\n\n"
                    "Review the changes before merging. No force-push was used."
                ),
                client=get_client(),
            )
            pr_url = str(pr.get("html_url") or "")
        except GitHubError as exc:
            raise ProjectError(
                f"The branch '{branch}' was pushed, but the pull request could not be opened: {exc}"
            ) from exc

    project_links.upsert_link(
        root,
        owner=owner,
        repo=repo_name,
        branch=branch,
        commit_sha=shas[-1],
        pushed=True,
    )
    return {
        "repo_url": repo_web_url(full_name),
        "branch": branch,
        "commits": len(shas),
        "commit_shas": shas,
        "full_name": full_name,
        "pr_url": pr_url,
    }


async def approve_project_plan(
    job_id: str,
    *,
    files: list[str] | None = None,
    commit_message: str | None = None,
    create_pr: bool | None = None,
) -> dict[str, Any]:
    """Approve a stored project preview and run it (or simulate it).

    The per-project guard makes repeated/concurrent approvals idempotent: only
    the first caller runs the push, later callers get the active job id back.
    """
    snapshot = _load_job(job_id)
    if snapshot is None:
        raise ProjectError("Project preview not found. Attach the folder and preview again.")
    payload = snapshot.get("payload") or {}
    plan = payload.get("plan") or {}
    if not plan:
        raise ProjectError("The stored plan is invalid. Preview the folder again.")
    root = Path(payload.get("path") or plan.get("path") or "")
    if not root.is_dir():
        raise ProjectError("The project folder no longer exists.")

    key = publish_guard.project_key(root)
    claimed, active = publish_guard.claim(key, job_id)
    if not claimed:
        existing = _load_job(active) or {}
        existing_payload = existing.get("payload") or {}
        partial = existing_payload.get("partial") or {}
        target = plan.get("repo") or {}
        repo_url = partial.get("repo_url") or (
            repo_web_url(f"{target['owner']}/{target['name']}") if target.get("owner") else ""
        )
        return {
            "job_id": active,
            "repo_url": repo_url,
            "branch": plan.get("branch") or "main",
            "pushed": False,
            "dry_run": bool(existing_payload.get("plan", {}).get("dry_run", plan.get("dry_run", True))),
            "commits": 0,
            "commit_shas": [],
            "files": 0,
            "pr_url": None,
            "duplicate": True,
            "status": existing.get("status"),
            "warning": f"Publish already running as job {active}; no second push was started.",
        }

    try:
        if snapshot["status"] != "previewed":
            raise ProjectError(f"This plan cannot run again (status: {snapshot['status']}).")

        settings = get_settings()
        info = await asyncio.to_thread(inspect_project, root, fetch=True)
        if info["state"] == STATE_INVALID:
            raise ProjectError("; ".join(info["blocked"]) or "The folder is invalid.")
        if info["state"] in {STATE_LINKED_BEHIND, STATE_DIVERGED} or info.get("behind", 0) > 0:
            raise ProjectError(
                "Push blocked: GitHub has newer commits. Pull first; GitPilot never force-pushes."
            )

        # Explicit "Link to existing" choice: record the link only.
        link_only = str(plan.get("link_only") or "").strip()
        if link_only:
            target = validate_repo(link_only)
            owner, _sep, repo_name = target.partition("/")
            repo_url = repo_web_url(target)
            if settings.dry_run:
                warning = f"DRY_RUN: would link this folder to {target}; nothing was written."
                _update_job(job_id, "simulated", summary=warning)
                return {
                    "job_id": job_id, "repo_url": repo_url, "branch": plan.get("branch") or "main",
                    "pushed": False, "dry_run": True, "commits": 0, "commit_shas": [],
                    "files": 0, "linked": False, "warning": warning,
                }
            if not settings.github_token:
                raise ProjectError("GITHUB_TOKEN is required to link an existing repository.")
            _name_taken_by_link(root, target)
            await repos.get_repo(target, client=get_client())
            head = gitops.run_git(["rev-parse", "HEAD"], root, check=False)
            commit_sha = (head.stdout or "").strip() if head.returncode == 0 else ""
            project_links.upsert_link(
                root, owner=owner, repo=repo_name, branch=plan.get("branch") or "main",
                commit_sha=commit_sha, pushed=False,
            )
            summary = f"Linked local folder {root.name} to {target} (nothing was pushed)."
            _update_job(job_id, "linked", repo_full_name=target, summary=summary)
            publish_event(summary, type="project", level="success", repo=target, job_id=job_id)
            action_log.log_action(
                "link_project", "write", inputs={"path": str(root)},
                result_summary=summary, repo=target, job_id=job_id,
            )
            return {
                "job_id": job_id, "repo_url": repo_url, "branch": plan.get("branch") or "main",
                "pushed": False, "dry_run": False, "commits": 0, "commit_shas": [],
                "files": 0, "linked": True, "warning": summary,
            }

        selected = _plan_selection(plan, files)
        if not selected:
            raise ProjectError("Select at least one file to commit.")
        blocked_paths = {entry["path"] for entry in plan.get("blocked_files") or []}
        if blocked_paths & set(selected):
            raise ProjectError("A sensitive file was selected. It can never be committed.")

        use_pr = bool(plan.get("create_pr") if create_pr is None else create_pr)
        groups = _grouped_commits(plan, selected, commit_message=commit_message)
        if not groups:
            raise ProjectError("Nothing to commit.")

        explicit_target = bool(plan.get("push_existing") or plan.get("link_existing"))
        if plan["kind"] == "new" and info["state"] != STATE_NEW and not explicit_target:
            raise ProjectError(
                "This folder is now linked to GitHub. Attach it again to push changes instead of creating a duplicate."
            )
        if settings.dry_run:
            result = _prepare_free_plan(plan, groups)
            link = plan.get("repo") or {}
            result["repo_url"] = (
                repo_web_url(f"{link['owner']}/{link['name']}") if link.get("owner") else ""
            )
            _update_job(job_id, "simulated", summary=result["warning"])
            publish_event(
                f"DRY_RUN: {result['commits']} commit(s) planned for {root.name}; nothing was pushed.",
                type="project", level="warning", job_id=job_id,
            )
            action_log.log_action(
                "publish_project" if plan["kind"] == "new" else "push_changes",
                "write", inputs={"path": str(root), "files": len(selected), "dry_run": True},
                result_summary=result["warning"],
                repo=link.get("name") and f"{link.get('owner')}/{link.get('name')}", job_id=job_id,
            )
            return result

        token = settings.github_token
        if not token:
            raise ProjectError("GITHUB_TOKEN is required. Add it to .env and restart the server.")

        _update_job(job_id, "publishing")
        publish_event(
            f"Starting approved project push for {root.name}",
            type="project", level="info", job_id=job_id,
        )
        author_name, author_email = _author()
        action_name = "publish_project" if plan["kind"] == "new" else "push_changes"
        try:
            if plan["kind"] == "new":
                outcome = await _publish_new(
                    plan, root, selected, groups,
                    author_name=author_name, author_email=author_email, token=token,
                    reuse_existing=plan.get("push_existing"),
                )
            else:
                outcome = await _push_update(
                    plan, root, selected, groups,
                    author_name=author_name, author_email=author_email, token=token,
                    create_pr=use_pr,
                )
        except (ProjectError, gitops.GitError, GitHubError, ValueError) as exc:
            message = redact_secrets(str(exc))
            current = _load_job(job_id) or {}
            partial = (current.get("payload") or {}).get("partial") or {}
            failed = str(partial.get("failed") or message)
            if partial.get("repo_full_name"):
                repo_url = str(partial.get("repo_url") or "")
                summary = (
                    f"{repo_url} exists, but {failed}. "
                    f"{message} Use Retry push (same repository) or delete the empty repository."
                )
                _update_job(job_id, "partial", error=summary)
                publish_event(summary, type="project", level="error", job_id=job_id)
                action_log.log_action(
                    action_name, "write", inputs={"path": str(root), "files": len(selected)},
                    result_summary=f"Partial: {summary}", repo=partial.get("repo_full_name"),
                    job_id=job_id, success=False, error=summary,
                )
                raise PartialPublishError(
                    summary,
                    job_id=job_id,
                    repo_url=repo_url,
                    repo_full_name=str(partial.get("repo_full_name")),
                    succeeded=list(partial.get("succeeded") or []),
                    failed=failed,
                    can_delete=bool(partial.get("created")),
                ) from exc
            _update_job(job_id, "failed", error=message)
            publish_event(message, type="project", level="error", job_id=job_id)
            action_log.log_action(
                action_name, "write", inputs={"path": str(root), "files": len(selected)},
                result_summary=f"Failed: {message}", repo=outcome_repo(plan),
                job_id=job_id, success=False, error=message,
            )
            raise ProjectError(message) from exc

        _merge_job_payload(job_id, {"partial": None})
        result = {
            "job_id": job_id,
            "repo_url": outcome["repo_url"],
            "branch": outcome["branch"],
            "pushed": True,
            "dry_run": False,
            "commits": outcome["commits"],
            "commit_shas": outcome["commit_shas"],
            "files": len(selected),
            "warning": None,
            "pr_url": outcome.get("pr_url"),
            "full_name": outcome.get("full_name"),
        }
        summary = (
            f"Pushed {result['commits']} commit(s) to {outcome['full_name']} ({outcome['branch']})"
            + (f" · PR {outcome['pr_url']}" if outcome.get("pr_url") else "")
        )
        _update_job(
            job_id, "published",
            repo_full_name=outcome.get("full_name"), summary=summary,
        )
        publish_event(
            summary, type="project", level="success",
            repo=outcome.get("full_name"), job_id=job_id,
        )
        action_log.log_action(
            action_name, "write",
            inputs={"path": str(root), "files": len(selected), "branch": outcome["branch"]},
            result_summary=(
                f"{summary} · files={len(selected)} · commits={','.join(sha[:8] for sha in outcome['commit_shas'])}"
            ),
            repo=outcome.get("full_name"), job_id=job_id,
        )
        return result
    finally:
        publish_guard.release(key, job_id)


async def retry_project_push(job_id: str) -> dict[str, Any]:
    """Retry the push for a partial publish using the existing repository."""
    snapshot = _load_job(job_id)
    if snapshot is None:
        raise ProjectError("Publish job not found.")
    payload = snapshot.get("payload") or {}
    plan = payload.get("plan") or {}
    partial = payload.get("partial") or {}
    full_name = str(partial.get("repo_full_name") or "")
    if not full_name:
        raise ProjectError("This job has no created repository to retry.")
    root = Path(payload.get("path") or plan.get("path") or "")
    if not root.is_dir():
        raise ProjectError("The project folder no longer exists.")

    key = publish_guard.project_key(root)
    claimed, active = publish_guard.claim(key, job_id)
    if not claimed:
        return {
            "job_id": active, "repo_url": partial.get("repo_url") or "",
            "pushed": False, "dry_run": False, "commits": 0, "commit_shas": [],
            "duplicate": True, "warning": f"Publish already running as job {active}.",
        }
    try:
        settings = get_settings()
        if settings.dry_run:
            raise ProjectError("DRY_RUN is on; retrying would push nothing. Turn it off first.")
        token = settings.github_token
        if not token:
            raise ProjectError("GITHUB_TOKEN is required to retry the push.")
        if not gitops.is_git_repo(root):
            raise ProjectError("This folder is no longer a git repository.")
        branch = gitops.validate_branch_name(plan.get("branch") or "main")
        head = gitops.run_git(["rev-parse", "HEAD"], root, check=False)
        if head.returncode != 0:
            raise ProjectError("There is no local commit to push. Preview and approve again.")
        _update_job(job_id, "publishing")
        publish_event(
            f"Retrying push to {full_name} (existing repository)",
            type="project", level="info", job_id=job_id,
        )
        gitops.add_remote(root, gitops.repo_url(full_name))
        gitops.push(root, branch, token=token)
        try:
            await repos.update_repo(full_name, default_branch=branch, client=get_client())
        except GitHubError:
            pass
        owner, _sep, repo_name = full_name.partition("/")
        sha = (head.stdout or "").strip()
        project_links.upsert_link(
            root, owner=owner, repo=repo_name, branch=branch,
            commit_sha=sha, pushed=True,
        )
        _merge_job_payload(job_id, {"partial": None})
        summary = f"Retry succeeded: pushed {branch} to {full_name}."
        _update_job(job_id, "published", repo_full_name=full_name, summary=summary)
        publish_event(summary, type="project", level="success", repo=full_name, job_id=job_id)
        action_log.log_action(
            "retry_project_push", "write", inputs={"path": str(root), "branch": branch},
            result_summary=summary, repo=full_name, job_id=job_id,
        )
        return {
            "job_id": job_id, "repo_url": repo_web_url(full_name), "branch": branch,
            "pushed": True, "dry_run": False, "commits": 0, "commit_shas": [sha],
            "files": 0, "warning": None,
        }
    except (ProjectError, gitops.GitError, GitHubError, ValueError) as exc:
        message = redact_secrets(str(exc))
        _update_job(job_id, "partial", error=message)
        action_log.log_action(
            "retry_project_push", "write", inputs={"path": str(root)},
            result_summary=f"Retry failed: {message}", repo=full_name or None,
            job_id=job_id, success=False, error=message,
        )
        raise ProjectError(message) from exc
    finally:
        publish_guard.release(key, job_id)


async def delete_empty_repo(job_id: str, *, confirm: bool) -> dict[str, Any]:
    """Delete the repository created by a failed publish when it is empty."""
    if not confirm:
        raise ProjectError("Pass confirm=true to delete the repository created by this publish.")
    snapshot = _load_job(job_id)
    if snapshot is None:
        raise ProjectError("Publish job not found.")
    payload = snapshot.get("payload") or {}
    partial = payload.get("partial") or {}
    full_name = str(partial.get("repo_full_name") or "")
    if not full_name or not partial.get("created"):
        raise ProjectError("Only a repository created by this publish can be deleted here.")
    settings = get_settings()
    if not settings.github_token:
        raise ProjectError("GITHUB_TOKEN is required to delete the repository.")
    repo = await repos.get_repo(full_name, client=get_client())
    size = repo.get("size")
    if size is None or int(size) > 0:
        raise ProjectError(
            f"{full_name} is not empty, so GitPilot will not delete it. Retry the push instead."
        )
    await repos.delete_repo(full_name, client=get_client())
    summary = f"Deleted empty repository {full_name} after a failed publish."
    _update_job(job_id, "deleted", repo_full_name=full_name, summary=summary)
    publish_event(summary, type="project", level="warning", repo=full_name, job_id=job_id)
    action_log.log_action(
        "delete_empty_repo", "destructive", inputs={"repo": full_name},
        result_summary=summary, repo=full_name, job_id=job_id,
    )
    return {"deleted": True, "job_id": job_id, "repo_full_name": full_name, "repo_url": repo_web_url(full_name)}


def outcome_repo(plan: dict[str, Any]) -> str | None:
    """Best repository label for an action log row."""
    repo = plan.get("repo") or {}
    if repo.get("owner") and repo.get("name"):
        return f"{repo['owner']}/{repo['name']}"
    if plan.get("link_existing"):
        return plan["link_existing"]
    if plan.get("repo_name"):
        return plan["repo_name"]
    return None


def load_project_plan(job_id: str) -> dict[str, Any] | None:
    """Return a stored plan plus job state for the preview modal."""
    snapshot = _load_job(job_id)
    if snapshot is None:
        return None
    plan = (snapshot.get("payload") or {}).get("plan") or {}
    return {
        "job_id": snapshot["id"],
        "status": snapshot["status"],
        "kind": snapshot["kind"],
        "error": snapshot["error"],
        "plan": plan,
    }


def plan_file_summary(plan: dict[str, Any]) -> dict[str, int]:
    """Count selected, blocked and total files for a compact summary."""
    changed = plan.get("changed") or []
    return {
        "total": len(changed),
        "selected": sum(1 for item in changed if item.get("selected")),
        "blocked": len(plan.get("blocked_files") or []),
    }


def list_untracked(root: Path, limit: int = MAX_PLAN_FILES) -> list[str]:
    """Return untracked publishable files (used by diagnostics and tests)."""
    return [rel for _path, rel in iter_project_files(root, max_files=limit)]
