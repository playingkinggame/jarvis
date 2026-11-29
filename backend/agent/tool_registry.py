"""Agent tool registry.

Each entry carries a name, description, JSON schema, handler and a risk level:

``read``         safe to run without approval
``write``        changes remote or local state; simulated under DRY_RUN
``destructive``  also requires an explicit UI confirmation

Handlers raise :class:`ToolError` for actionable failures; the loop turns any
exception into a tool message so the model can explain it.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from backend.agent.intent import select_tool_names
from backend.config import get_settings
from backend.github_api import (
    actions as actions_api,
    branches,
    collaborators as collaborators_api,
    contents,
    git_data,
    issues as issues_api,
    pulls as pulls_api,
    releases as releases_api,
    repos,
    reviews as reviews_api,
    search as search_api,
    security_features,
    webhooks as webhooks_api,
)
from backend.github_api.client import get_client, validate_repo
from backend.github_api.profile import fetch_profile
from backend.memory import action_log, recall, repo_index, summarizer
from backend.memory import shared as shared_memory
from backend.memory import store as memory_store
from backend.pipeline import project_links, stale_links
from backend.pipeline.auto_mode import create_auto_preview
from backend.pipeline.folder_inspect import inspect_project, state_label, summarize_change_counts
from backend.pipeline.ingest import IngestError, resolve_local_source
from backend.pipeline.manual_mode import suggest_field
from backend.pipeline.publisher import PublishError, approve_and_publish
from backend.pipeline.update_existing import (
    ProjectError,
    approve_project_plan,
    build_project_plan,
)
from backend.pipeline.scanner import scan_project as scan_local_project
from backend.pipeline.sensitive import (
    find_secret_in_text,
    is_sensitive_path,
    safe_scan_summary,
    scan_sensitive,
)
from backend.llm.tool_schemas import to_openai_tools
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

Risk = Literal["read", "write", "destructive"]


class ToolError(RuntimeError):
    """An actionable tool failure shown to the model."""


@dataclass(frozen=True)
class ToolContext:
    """Per-turn context available to every handler."""

    session_id: str = ""
    dry_run: bool = False
    #: Set only by the confirmation-token resume path.  Destructive handlers
    #: refuse to run without it, even if the LLM asks again in plain text.
    confirmed: bool = False


@dataclass
class ToolResult:
    """A successful tool outcome."""

    summary: str
    data: Any = None
    repo: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]
    risk: Risk = "read"


TOOLS: dict[str, ToolSpec] = {}


def register_tool(
    *,
    name: str,
    description: str,
    properties: dict[str, Any],
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]],
    risk: Risk = "read",
    required: list[str] | None = None,
) -> None:
    """Register one tool, rejecting duplicate names."""
    if name in TOOLS:
        raise ValueError(f"Tool already registered: {name}")
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    # Keep declarations compact: one line and bounded tokens per tool.
    one_line = " ".join(description.split())
    if len(one_line) > 180:
        one_line = one_line[:177].rstrip() + "..."
    TOOLS[name] = ToolSpec(
        name=name,
        description=one_line,
        parameters=parameters,
        handler=handler,
        risk=risk,
    )


def get_tool(name: str) -> ToolSpec | None:
    """Look up a tool by name."""
    return TOOLS.get(name)


def all_tools() -> list[ToolSpec]:
    """Return every registered tool in registration order."""
    return list(TOOLS.values())


#: Write tools that pause for approval unless AUTO_APPROVE is enabled.  They
#: stay at risk ``write`` (not ``destructive``) because nothing is deleted.
APPROVAL_REQUIRED_WRITES = {"publish_project", "push_changes"}

#: Relevant tools are grouped by area in ``backend.agent.intent``.  Keeping
#: this list near 12 avoids the 64-tool Groq requests that trigger 429s.

def tool_schemas(
    intent: str | None = None,
    text: str = "",
    *,
    recent_tools: tuple[str, ...] | list[str] = (),
    pending_tool: str | None = None,
    previous_tools: tuple[str, ...] | list[str] = (),
) -> list[dict[str, Any]]:
    """Return OpenAI-style schemas, narrowed for one intent/message."""
    specs = all_tools()
    if intent:
        allowed = set(
            select_tool_names(
                intent,
                text,
                recent_tools=recent_tools,
                pending_tool=pending_tool,
                previous_tools=previous_tools,
            )
        )
        subset = [spec for spec in specs if spec.name in allowed]
        if subset:
            return to_openai_tools(subset)
    return to_openai_tools(specs)


def tool_schema_by_name(name: str) -> dict[str, Any] | None:
    """Return the OpenAI-style schema of one registered tool, or ``None``."""
    spec = get_tool(name)
    if spec is None:
        return None
    converted = to_openai_tools([spec])
    return converted[0] if converted else None


def needs_confirmation(name: str) -> bool:
    """Return True when a tool must pause for explicit user approval."""
    spec = get_tool(name)
    if spec is None:
        return False
    if spec.risk == "destructive":
        return True
    return name in APPROVAL_REQUIRED_WRITES and not get_settings().auto_approve


async def execute_tool(
    name: str, arguments: dict[str, Any], context: ToolContext
) -> ToolResult:
    """Execute a tool by name."""
    spec = get_tool(name)
    if spec is None:
        raise ToolError(f"Unknown tool: {name}")
    if not isinstance(arguments, dict):
        raise ToolError("Tool arguments must be an object")
    return await spec.handler(arguments, context)


def _required_str(arguments: dict[str, Any], key: str) -> str:
    value = str(arguments.get(key) or "").strip()
    if not value:
        raise ToolError(f"'{key}' is required")
    return value


def _optional_str(arguments: dict[str, Any], key: str, default: str = "") -> str:
    value = arguments.get(key)
    return str(value).strip() if value is not None else default


def _optional_bool(arguments: dict[str, Any], key: str, default: bool = False) -> bool:
    value = arguments.get(key)
    return bool(value) if isinstance(value, bool) else default


def _optional_int(arguments: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(arguments.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _repo_arg(arguments: dict[str, Any], key: str = "repo") -> str:
    return validate_repo(_required_str(arguments, key))


def _string_list(arguments: dict[str, Any], key: str) -> list[str]:
    value = arguments.get(key)
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _guard_read_path(path: str) -> None:
    reason = is_sensitive_path(path)
    if reason:
        raise ToolError(
            f"Blocked: '{path}' is a {reason}. Sensitive files are never sent to the model."
        )


def _guard_write_path(path: str) -> None:
    reason = is_sensitive_path(path)
    if reason:
        raise ToolError(f"Refusing to write '{path}': it looks like a {reason}.")
    if find_secret_in_text(path):
        raise ToolError("Refusing to write a path that looks like a credential.")


def _guard_content(content: str) -> None:
    reason = find_secret_in_text(content)
    if reason:
        raise ToolError(f"Refusing to commit content containing a {reason}.")


def _brief_repo(repo: dict[str, Any]) -> dict[str, Any]:
    return {
        "full_name": repo.get("full_name"),
        "description": repo.get("description") or "",
        "private": bool(repo.get("private")),
        "language": repo.get("language"),
        "topics": list(repo.get("topics") or [])[:12],
        "stars": int(repo.get("stargazers_count") or 0),
        "forks": int(repo.get("forks_count") or 0),
        "open_issues": int(repo.get("open_issues_count") or 0),
        "default_branch": repo.get("default_branch") or "main",
        "html_url": repo.get("html_url") or "",
        "pushed_at": repo.get("pushed_at"),
        "archived": bool(repo.get("archived")),
    }


def _brief_commit(commit: dict[str, Any]) -> dict[str, Any]:
    payload = commit.get("commit") if isinstance(commit.get("commit"), dict) else {}
    author = payload.get("author") if isinstance(payload.get("author"), dict) else {}
    return {
        "sha": commit.get("sha"),
        "message": str(payload.get("message") or "").splitlines()[0][:200],
        "author": author.get("name"),
        "date": author.get("date"),
        "html_url": commit.get("html_url"),
    }


# ---------------------------------------------------------------------------
# Repositories
# ---------------------------------------------------------------------------


async def _tool_list_repos(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    visibility = _optional_str(args, "visibility", "all")
    if visibility not in {"all", "public", "private"}:
        raise ToolError("visibility must be all, public or private")
    limit = _optional_int(args, "limit", 30, 1, 100)
    items = await repos.list_repos(visibility=visibility, limit=limit)
    data = [_brief_repo(item) for item in items]
    return ToolResult(summary=f"Found {len(data)} repositories.", data=data)


async def _tool_get_repo(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    repo = await repos.get_repo(full_name)
    data = _brief_repo(repo)
    data["license"] = (repo.get("license") or {}).get("spdx_id") if isinstance(repo.get("license"), dict) else None
    data["homepage"] = repo.get("homepage")
    data["size_kb"] = repo.get("size")
    return ToolResult(summary=f"Repository {full_name}.", data=data, repo=full_name)


async def _tool_create_repo(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    name = _required_str(args, "name")
    repo = await repos.create_repo(
        name,
        description=_optional_str(args, "description"),
        private=_optional_bool(args, "private", True),
        topics=_string_list(args, "topics"),
        client=get_client(),
    )
    full_name = str(repo.get("full_name") or "")
    return ToolResult(
        summary=f"Created repository {full_name}.",
        data={"full_name": full_name, "html_url": repo.get("html_url"), "private": repo.get("private")},
        repo=full_name,
    )


async def _tool_update_repo(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    fields: dict[str, Any] = {}
    for key in ("description", "homepage"):
        if key in args and args[key] is not None:
            fields[key] = str(args[key])
    topics = _string_list(args, "topics") or None
    if not fields and topics is None:
        raise ToolError("Provide description, homepage or topics to update")
    repo = await repos.update_repo(full_name, topics=topics, **fields) if topics is not None else await repos.update_repo(full_name, **fields)
    return ToolResult(
        summary=f"Updated repository settings for {full_name}.",
        data=_brief_repo(repo),
        repo=full_name,
    )


async def _tool_change_visibility(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    private = _optional_bool(args, "private", True)
    repo = await repos.change_visibility(full_name, private=private)
    return ToolResult(
        summary=f"Changed {full_name} visibility to {'private' if private else 'public'}.",
        data={"full_name": full_name, "private": repo.get("private"), "html_url": repo.get("html_url")},
        repo=full_name,
    )


async def _tool_delete_repo(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    await repos.delete_repo(full_name)
    # The repository is gone, so every local folder still linked to it (registry row
    # and ``origin`` remote) is stale: clear both so the folder can be published again.
    cleaned = await asyncio.to_thread(stale_links.unlink_repo_everywhere, full_name)
    summary = f"Deleted repository {full_name}."
    if cleaned:
        names = ", ".join(sorted({item["path"] for item in cleaned}))
        summary += f" Also unlinked {len(cleaned)} local folder(s) from it ({names}); your files were not touched."
    return ToolResult(
        summary=summary,
        data={"deleted": full_name, "unlinked_folders": [item["path"] for item in cleaned]},
        repo=full_name,
    )


# ---------------------------------------------------------------------------
# Branches, tags, comparisons
# ---------------------------------------------------------------------------


async def _tool_list_branches(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await branches.list_branches(full_name, limit=_optional_int(args, "limit", 50, 1, 100))
    data = [
        {
            "name": item.get("name"),
            "sha": (item.get("commit") or {}).get("sha"),
            "protected": bool(item.get("protected")),
        }
        for item in items
    ]
    return ToolResult(summary=f"{len(data)} branches in {full_name}.", data=data, repo=full_name)


async def _tool_get_branch(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    name = _required_str(args, "branch")
    item = await branches.get_branch(full_name, name)
    data = {
        "name": item.get("name"),
        "sha": (item.get("commit") or {}).get("sha"),
        "protected": bool(item.get("protected")),
    }
    return ToolResult(summary=f"Branch {name} at {data['sha']}.", data=data, repo=full_name)


async def _tool_create_branch(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    name = _required_str(args, "branch")
    from_branch = _optional_str(args, "from_branch")
    if not from_branch:
        repo = await repos.get_repo(full_name)
        from_branch = str(repo.get("default_branch") or "main")
    result = await branches.create_branch(full_name, name, from_branch=from_branch)
    return ToolResult(
        summary=f"Created branch {name} from {from_branch}.",
        data=result,
        repo=full_name,
    )


async def _tool_delete_branch(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    name = _required_str(args, "branch")
    await branches.delete_branch(full_name, name)
    return ToolResult(summary=f"Deleted branch {name} in {full_name}.", data={"branch": name}, repo=full_name)


async def _tool_list_tags(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await branches.list_tags(full_name, limit=_optional_int(args, "limit", 50, 1, 100))
    data = [
        {"name": item.get("name"), "sha": (item.get("commit") or {}).get("sha")}
        for item in items
    ]
    return ToolResult(summary=f"{len(data)} tags in {full_name}.", data=data, repo=full_name)


async def _tool_create_tag(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    tag = _required_str(args, "tag")
    result = await branches.create_tag(
        full_name,
        tag,
        sha=_optional_str(args, "sha") or None,
        message=_optional_str(args, "message") or None,
    )
    return ToolResult(summary=f"Created tag {tag}.", data=result, repo=full_name)


async def _tool_delete_tag(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    tag = _required_str(args, "tag")
    await branches.delete_tag(full_name, tag)
    return ToolResult(summary=f"Deleted tag {tag}.", data={"tag": tag}, repo=full_name)


async def _tool_compare_branches(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    base = _required_str(args, "base")
    head = _required_str(args, "head")
    payload = await branches.compare_commits(full_name, base, head)
    files = [
        str(item.get("filename"))
        for item in payload.get("files") or []
        if isinstance(item, dict) and not is_sensitive_path(str(item.get("filename") or ""))
    ][:60]
    commits = [_brief_commit(item) for item in (payload.get("commits") or [])[-20:] if isinstance(item, dict)]
    data = {
        "status": payload.get("status"),
        "ahead_by": payload.get("ahead_by"),
        "behind_by": payload.get("behind_by"),
        "total_commits": payload.get("total_commits"),
        "files": files,
        "commits": commits,
    }
    return ToolResult(summary=f"Compared {base}...{head}: {data['status']}.", data=data, repo=full_name)


async def _tool_merge_branch(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    base = _required_str(args, "base")
    head = _required_str(args, "head")
    result = await branches.merge_branch(
        full_name, base, head, message=_optional_str(args, "message") or None
    )
    return ToolResult(
        summary=f"Merged {head} into {base}." if result.get("merged") else f"{base} was already up to date.",
        data=result,
        repo=full_name,
    )


# ---------------------------------------------------------------------------
# Files and commits
# ---------------------------------------------------------------------------


async def _tool_get_file(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    path = _required_str(args, "path")
    _guard_read_path(path)
    payload = await contents.get_file(full_name, path, ref=_optional_str(args, "ref") or None)
    text = payload.get("text")
    rendered = text[:12_000] if isinstance(text, str) else None
    data = {
        "path": payload.get("path") or path,
        "sha": payload.get("sha"),
        "size": payload.get("size"),
        "text": rendered,
        "truncated": bool(isinstance(text, str) and len(text) > len(rendered or "")),
    }
    summary = f"Read {path}." if rendered is not None else f"{path} is binary or too large to display."
    return ToolResult(summary=summary, data=data, repo=full_name)


async def _tool_list_directory(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    path = _optional_str(args, "path")
    if path:
        _guard_read_path(path)
    entries = await contents.list_directory(full_name, path, ref=_optional_str(args, "ref") or None)
    data = [
        {
            "name": item.get("name"),
            "path": item.get("path"),
            "type": item.get("type"),
            "size": item.get("size"),
        }
        for item in entries
        if not is_sensitive_path(str(item.get("path") or item.get("name") or ""))
    ]
    return ToolResult(summary=f"{len(data)} entries in {path or '/'}.", data=data, repo=full_name)


async def _tool_get_commit(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    sha = _required_str(args, "sha")
    payload = await git_data.get_commit(full_name, sha)
    commit = payload.get("commit") if isinstance(payload.get("commit"), dict) else {}
    data = {
        "sha": payload.get("sha"),
        "message": str(commit.get("message") or "")[:4000],
        "author": (commit.get("author") or {}).get("name") if isinstance(commit.get("author"), dict) else None,
        "date": (commit.get("author") or {}).get("date") if isinstance(commit.get("author"), dict) else None,
        "stats": payload.get("stats"),
        "files": [
            str(item.get("filename"))
            for item in payload.get("files") or []
            if isinstance(item, dict) and not is_sensitive_path(str(item.get("filename") or ""))
        ][:60],
    }
    return ToolResult(summary=f"Commit {sha[:8]}: {data['message'].splitlines()[0][:120]}", data=data, repo=full_name)


async def _tool_list_commits(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await git_data.list_commits(
        full_name,
        sha=_optional_str(args, "sha") or None,
        path=_optional_str(args, "path") or None,
        limit=_optional_int(args, "limit", 20, 1, 100),
    )
    data = [_brief_commit(item) for item in items]
    return ToolResult(summary=f"{len(data)} commits in {full_name}.", data=data, repo=full_name)


async def _tool_get_tree(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    tree_sha = _required_str(args, "tree_sha")
    payload = await git_data.get_tree(full_name, tree_sha, recursive=True)
    entries = [
        {"path": item.get("path"), "type": item.get("type"), "size": item.get("size")}
        for item in payload.get("tree") or []
        if isinstance(item, dict) and not is_sensitive_path(str(item.get("path") or ""))
    ][:500]
    return ToolResult(
        summary=f"{len(entries)} tree entries.",
        data={"sha": payload.get("sha"), "truncated": bool(payload.get("truncated")), "entries": entries},
        repo=full_name,
    )


async def _tool_create_file(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    path = _required_str(args, "path")
    _guard_write_path(path)
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("'content' is required")
    _guard_content(content)
    message = _required_str(args, "message")
    _guard_content(message)
    settings = get_settings()
    result = await contents.create_or_update_file(
        full_name,
        path,
        content,
        message,
        branch=_optional_str(args, "branch") or None,
        sha=_optional_str(args, "sha") or None,
        author_name=settings.git_author_name or settings.owner_name or None,
        author_email=settings.git_author_email or None,
    )
    commit = result.get("commit") or {}
    return ToolResult(
        summary=f"Wrote {path} to {full_name}.",
        data={"path": path, "sha": (result.get("content") or {}).get("sha"), "commit": commit.get("sha")},
        repo=full_name,
    )


async def _tool_delete_file(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    path = _required_str(args, "path")
    message = _required_str(args, "message")
    _guard_content(message)
    result = await contents.delete_file(
        full_name,
        path,
        message,
        sha=_optional_str(args, "sha") or None,
        branch=_optional_str(args, "branch") or None,
    )
    commit = result.get("commit") or {}
    return ToolResult(
        summary=f"Deleted {path} from {full_name}.",
        data={"path": path, "commit": commit.get("sha")},
        repo=full_name,
    )


async def _tool_create_blob(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("'content' is required")
    _guard_content(content)
    result = await git_data.create_blob(full_name, content)
    return ToolResult(summary="Created a blob.", data={"sha": result.get("sha")}, repo=full_name)


async def _tool_create_tree(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = args.get("items")
    if not isinstance(items, list) or not items:
        raise ToolError("items must be a non-empty array")
    for item in items:
        if not isinstance(item, dict):
            raise ToolError("Each tree item must be an object")
        item_path = str(item.get("path") or "").strip()
        if not item_path:
            raise ToolError("Each tree item needs a path")
        _guard_write_path(item_path)
        if isinstance(item.get("content"), str):
            _guard_content(item["content"])
    result = await git_data.create_tree(full_name, items)
    return ToolResult(summary="Created a tree.", data={"sha": result.get("sha")}, repo=full_name)


async def _tool_create_commit(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    message = _required_str(args, "message")
    _guard_content(message)
    tree_sha = _required_str(args, "tree_sha")
    parents = _string_list(args, "parents")
    if not parents:
        raise ToolError("parents must contain at least one commit SHA")
    settings = get_settings()
    result = await git_data.create_commit(
        full_name,
        message,
        tree_sha,
        parents,
        author_name=settings.git_author_name or None,
        author_email=settings.git_author_email or None,
    )
    return ToolResult(summary="Created a commit object.", data={"sha": result.get("sha")}, repo=full_name)


async def _tool_languages(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    languages = await repos.get_languages(full_name)
    total = sum(languages.values()) or 1
    data = [
        {"name": name, "bytes": value, "percent": round(value * 100 / total, 1)}
        for name, value in sorted(languages.items(), key=lambda item: item[1], reverse=True)
    ]
    return ToolResult(summary=f"{len(data)} languages in {full_name}.", data=data, repo=full_name)


# ---------------------------------------------------------------------------
# Profile and account
# ---------------------------------------------------------------------------


async def _tool_get_profile(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    profile = await fetch_profile(
        username=_optional_str(args, "username") or None,
        include_checks=_optional_bool(args, "include_checks", False),
    )
    data = {
        "username": profile.get("username"),
        "name": profile.get("name"),
        "bio": profile.get("bio"),
        "company": profile.get("company"),
        "location": profile.get("location"),
        "blog": profile.get("blog"),
        "email": profile.get("email"),
        "followers": profile.get("followers"),
        "following": profile.get("following"),
        "counts": profile.get("counts"),
        "languages": (profile.get("languages") or [])[:10],
        "topics": (profile.get("topics") or [])[:10],
        "pinned": profile.get("pinned"),
        "gists": (profile.get("gists") or [])[:5],
        "organizations": profile.get("organizations"),
        "teams": profile.get("teams"),
        "contributions": profile.get("contributions"),
        "recent_activity": (profile.get("recent_activity") or [])[:8],
        "most_active_repos": (profile.get("most_active_repos") or [])[:5],
        "stale_repos": (profile.get("stale_repos") or [])[:5],
        "repos_without_license": len(profile.get("repos_without_license") or []),
        "repos_without_readme": len(profile.get("repos_without_readme") or []),
        "security": profile.get("security"),
        "warnings": profile.get("warnings"),
    }
    if _optional_bool(args, "include_repos", True):
        data["repositories"] = (profile.get("repositories") or [])[:40]
    return ToolResult(
        summary=f"Profile for {data['username']}: {data['counts'] or {}}",
        data=data,
    )


async def _tool_github_status(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    status = await get_client().check_token()
    return ToolResult(summary="GitHub token is valid.", data=status)


# ---------------------------------------------------------------------------
# Local scanning and publishing
# ---------------------------------------------------------------------------


async def _tool_scan_project(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    folder = _required_str(args, "folder_path")
    try:
        root = await asyncio.to_thread(resolve_local_source, folder)
    except IngestError as exc:
        raise ToolError(str(exc)) from exc
    scan = await asyncio.to_thread(scan_local_project, root)
    matches = await asyncio.to_thread(scan_sensitive, root)
    data = {
        "scan": safe_scan_summary(scan.summary()),
        "sensitive_files": [{"path": m.path, "reason": m.reason} for m in matches[:50]],
        "sensitive_count": len(matches),
    }
    return ToolResult(summary=f"Scanned {scan.total_files} files in {scan.name}.", data=data)


async def _tool_sensitive_files(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    folder = _required_str(args, "folder_path")
    try:
        root = await asyncio.to_thread(resolve_local_source, folder)
    except IngestError as exc:
        raise ToolError(str(exc)) from exc
    matches = await asyncio.to_thread(scan_sensitive, root)
    data = [{"path": match.path, "reason": match.reason} for match in matches]
    return ToolResult(summary=f"{len(data)} sensitive files found.", data=data)


async def _tool_preview_publish(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    folder = _optional_str(args, "folder_path") or None
    upload_id = _optional_str(args, "upload_id") or None
    if bool(folder) == bool(upload_id):
        raise ToolError("Provide exactly one of folder_path or upload_id")
    healed_note = ""
    if folder:
        # A repository deleted on GitHub must not turn "publish as new" into "update the old repo".
        healed = await stale_links.heal_folder(folder)
        healed_note = (" " + healed["message"]) if healed else ""
        info = await asyncio.to_thread(inspect_project, folder, fetch=False)
        if info["state"] == "invalid":
            raise ToolError("; ".join(info.get("blocked") or ["Invalid folder"]))
        if info["state"] != "new":
            try:
                plan = await build_project_plan(
                    folder,
                    mode=_optional_str(args, "mode", "auto") or "auto",
                    branch=_optional_str(args, "branch") or None,
                    commit_message=_optional_str(args, "commit_message") or None,
                    create_pr=_optional_bool(args, "create_pr", False),
                    link_existing=_optional_str(args, "link_existing") or None,
                )
            except ProjectError as exc:
                raise ToolError(str(exc)) from exc
            repo = plan.get("repo") or {}
            data = {
                "job_id": plan["job_id"],
                "kind": plan["kind"],
                "state": plan["state"],
                "mode": plan["mode"],
                "can_publish": plan["can_publish"],
                "files": plan_file_counts(plan),
                "blocked_files": [item["path"] for item in plan.get("blocked_files") or []][:30],
                "commit_messages": [item["message"] for item in plan.get("commit_plan") or []],
                "warnings": plan.get("warnings"),
                "messages": plan.get("messages"),
                "behind": plan.get("behind"),
                "incoming": plan.get("incoming"),
                "dry_run": plan.get("dry_run"),
            }
            return ToolResult(
                summary=(
                    f"Update preview {plan['job_id']} for {plan['name']} "
                    f"({plan_file_counts(plan)['selected']} file(s)). Nothing has been pushed."
                    + healed_note
                ),
                data=data,
                repo=(
                    f"{repo.get('owner')}/{repo.get('name')}"
                    if repo.get("owner") and repo.get("name")
                    else None
                ),
            )
    try:
        bundle = await create_auto_preview(folder_path=folder, upload_id=upload_id)
    except (IngestError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    preview = bundle.preview
    data = {
        "job_id": preview.job_id,
        "mode": preview.mode,
        "repo_name": preview.repo_name,
        "description": preview.description,
        "topics": preview.topics,
        "visibility": preview.visibility,
        "default_branch": preview.default_branch,
        "license": preview.license,
        "file_count": preview.file_count,
        "sensitive_files": [item.path for item in preview.sensitive_files[:30]],
        "duplicates": [item.model_dump() for item in preview.duplicates],
        "commit_messages": [item.message for item in preview.commit_plan],
        "dry_run": preview.dry_run,
        "author": f"{preview.author_name} <{preview.author_email}>",
    }
    return ToolResult(
        summary=(
            f"Preview {preview.job_id} ready for {preview.repo_name}. "
            "Nothing has been pushed; approval is required." + healed_note
        ),
        data=data,
    )


async def _tool_suggest_field(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    field = _required_str(args, "field")
    folder = _optional_str(args, "folder_path") or None
    upload_id = _optional_str(args, "upload_id") or None
    try:
        result = await suggest_field(field, folder_path=folder, upload_id=upload_id)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(summary=f"Suggested {field}.", data=result)


def plan_file_counts(plan: dict[str, Any]) -> dict[str, int]:
    """Count selected/blocked files in a project plan."""
    changed = plan.get("changed") or []
    return {
        "total": len(changed),
        "selected": sum(1 for item in changed if item.get("selected")),
        "blocked": len(plan.get("blocked_files") or []),
    }


async def _tool_attach_project(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    path = _required_str(args, "path")
    healed = await stale_links.heal_folder(path)
    info = await asyncio.to_thread(inspect_project, path, fetch=True)
    if healed:
        info.setdefault("warnings", []).append(healed["message"])
    if info["state"] == "invalid":
        raise ToolError("; ".join(info.get("blocked") or ["Invalid folder"]))
    repo = info.get("repo") or {}
    full_name = f"{repo.get('owner')}/{repo.get('name')}" if repo else None
    counts = summarize_change_counts(info.get("changed") or [])
    data = {
        "path": info["path"],
        "name": info["name"],
        "state": info["state"],
        "label": state_label(info["state"]),
        "repo": repo,
        "changes": counts,
        "ahead": info["ahead"],
        "behind": info["behind"],
        "blocked": info["blocked"],
        "warnings": info["warnings"],
        "suggestion": info["suggestion"],
        "link_id": info["link_id"],
        "file_count": info["file_count"],
        "detected_stack": info["detected_stack"],
    }
    return ToolResult(
        summary=(
            f"Attached {info['name']} · {state_label(info['state'])}"
            + (f" · {full_name}" if full_name else "")
            + (f" · {counts['modified']}M/{counts['added']}A/{counts['deleted']}D" if any(counts.values()) else "")
        ),
        data=data,
        repo=full_name,
    )


async def _tool_project_status(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    path = _required_str(args, "path")
    healed = await stale_links.heal_folder(path)
    info = await asyncio.to_thread(inspect_project, path, fetch=True)
    if healed:
        info.setdefault("warnings", []).append(healed["message"])
    if info["state"] == "invalid":
        raise ToolError("; ".join(info.get("blocked") or ["Invalid folder"]))
    repo = info.get("repo") or {}
    full_name = f"{repo.get('owner')}/{repo.get('name')}" if repo else None
    counts = summarize_change_counts(info.get("changed") or [])
    return ToolResult(
        summary=(
            f"{info['name']}: {state_label(info['state'])}"
            + (f", {counts['modified']} modified / {counts['added']} added / {counts['deleted']} deleted" if any(counts.values()) else "")
            + (f", {info['behind']} behind" if info["behind"] else "")
        ),
        data={
            "path": info["path"],
            "state": info["state"],
            "repo": repo,
            "changed": (info.get("changed") or [])[:200],
            "changes": counts,
            "ahead": info["ahead"],
            "behind": info["behind"],
            "blocked": info["blocked"],
            "warnings": info["warnings"],
            "incoming": info["incoming"],
            "link_id": info["link_id"],
        },
        repo=full_name,
    )


async def _tool_publish_project(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    job_id = _required_str(args, "job_id")
    try:
        result = await approve_project_plan(
            job_id,
            files=_string_list(args, "files") or None,
            commit_message=_optional_str(args, "commit_message") or None,
            create_pr=_optional_bool(args, "create_pr", False),
        )
    except ProjectError as exc:
        raise ToolError(str(exc)) from exc
    summary = (
        f"Pushed {result['commits']} commit(s) to {result.get('full_name') or result['repo_url']} "
        f"({result['branch']})."
        if result.get("pushed")
        else f"DRY_RUN: {result['commits']} commit(s) prepared; nothing pushed."
    )
    return ToolResult(summary=summary, data=result, repo=result.get("full_name"))


async def _tool_push_changes(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    path = _required_str(args, "path")
    message = _optional_str(args, "message") or None
    healed = await stale_links.heal_folder(path)
    if healed:
        raise ToolError(healed["message"] + " Say 'publish this folder as a new repo' to publish it again.")
    try:
        plan = await build_project_plan(
            path,
            mode="manual" if message else "auto",
            commit_message=message,
            files=_string_list(args, "files") or None,
            create_pr=_optional_bool(args, "create_pr", False),
        )
        if not plan["can_publish"]:
            detail = "; ".join([*(plan.get("messages") or []), *(plan.get("blocked") or [])]) or "Nothing to push."
            raise ToolError(detail)
        result = await approve_project_plan(
            plan["job_id"],
            files=_string_list(args, "files") or None,
            commit_message=message,
            create_pr=_optional_bool(args, "create_pr", False),
        )
    except ProjectError as exc:
        raise ToolError(str(exc)) from exc
    repo = plan.get("repo") or {}
    full_name = (
        f"{repo.get('owner')}/{repo.get('name')}" if repo.get("owner") and repo.get("name") else None
    )
    summary = (
        f"Pushed {result['commits']} commit(s) to {result.get('full_name') or full_name or path} "
        f"({result['branch']})."
        if result.get("pushed")
        else f"DRY_RUN: {result['commits']} commit(s) prepared; nothing pushed."
    )
    if result.get("pr_url"):
        summary += f" Pull request: {result['pr_url']}"
    return ToolResult(summary=summary, data=result, repo=result.get("full_name") or full_name)


async def _tool_unlink_project(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    path = _required_str(args, "path")
    # Remove the registry row AND the origin remote: with only the row gone, the folder
    # would still be recognised as linked through its .git remote.
    removed = await asyncio.to_thread(stale_links.detach_folder, path)
    if not (removed["link_removed"] or removed["remote_removed"]):
        raise ToolError("This folder is not linked to a GitHub repository.")
    return ToolResult(
        summary=f"Unlinked {path}. The GitHub repository, your files and your git history were not touched.",
        data={"unlinked": True, "path": path, **{k: removed[k] for k in ("link_removed", "remote_removed")}},
    )


async def _tool_list_linked_projects(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    items = await asyncio.to_thread(
        project_links.list_links, limit=_optional_int(args, "limit", 30, 1, 200)
    )
    data = [
        {
            "id": item["id"],
            "name": item["name"],
            "path": item["local_path"],
            "repo": item["full_name"],
            "branch": item["branch"],
            "last_push_at": item["last_push_at"],
            "last_commit_sha": item["last_commit_sha"],
        }
        for item in items
    ]
    return ToolResult(summary=f"{len(data)} linked project(s).", data=data)


async def _tool_publish_job(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    job_id = _required_str(args, "job_id")
    try:
        result = await approve_and_publish(
            job_id,
            update_existing=_optional_bool(args, "update_existing", False),
            create_repo=_optional_bool(args, "create_repo", True),
        )
    except PublishError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(
        summary=(
            f"Published {result.repo_url} ({result.commits} commits)."
            if result.pushed
            else (f"DRY_RUN: {result.commits} commits prepared, nothing pushed." if result.dry_run else "Nothing pushed.")
        ),
        data=result.model_dump(mode="json"),
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_REPO_PROP = {"type": "string", "description": "Repository in owner/repo form"}
_REPO_REQUIRED = ["repo"]

register_tool(
    name="list_repos",
    description="List the owner's repositories (private included), most recently updated first.",
    properties={
        "visibility": {"type": "string", "enum": ["all", "public", "private"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    handler=_tool_list_repos,
    risk="read",
)
register_tool(
    name="get_repo",
    description="Fetch one repository's metadata, topics, license and settings.",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_get_repo,
)
register_tool(
    name="create_repo",
    description="Create a new repository on the owner's account. Defaults to private.",
    properties={
        "name": {"type": "string"},
        "description": {"type": "string"},
        "private": {"type": "boolean"},
        "topics": {"type": "array", "items": {"type": "string"}},
    },
    required=["name"],
    handler=_tool_create_repo,
    risk="write",
)
register_tool(
    name="update_repo",
    description="Update a repository's description, homepage or topics (never visibility).",
    properties={
        "repo": _REPO_PROP,
        "description": {"type": "string"},
        "homepage": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
    },
    required=_REPO_REQUIRED,
    handler=_tool_update_repo,
    risk="write",
)
register_tool(
    name="change_repo_visibility",
    description="Make a repository public or private. Destructive: requires explicit approval.",
    properties={"repo": _REPO_PROP, "private": {"type": "boolean"}},
    required=["repo", "private"],
    handler=_tool_change_visibility,
    risk="destructive",
)
register_tool(
    name="delete_repo",
    description="Permanently delete a repository. Destructive: requires explicit approval.",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_delete_repo,
    risk="destructive",
)
register_tool(
    name="list_branches",
    description="List repository branches with their head commit SHAs.",
    properties={"repo": _REPO_PROP, "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
    required=_REPO_REQUIRED,
    handler=_tool_list_branches,
)
register_tool(
    name="get_branch",
    description="Fetch one branch and its head commit.",
    properties={"repo": _REPO_PROP, "branch": {"type": "string"}},
    required=["repo", "branch"],
    handler=_tool_get_branch,
)
register_tool(
    name="create_branch",
    description="Create a branch from another branch (default: the repository default branch).",
    properties={
        "repo": _REPO_PROP,
        "branch": {"type": "string"},
        "from_branch": {"type": "string"},
    },
    required=["repo", "branch"],
    handler=_tool_create_branch,
    risk="write",
)
register_tool(
    name="delete_branch",
    description="Delete a branch. Destructive: requires explicit approval.",
    properties={"repo": _REPO_PROP, "branch": {"type": "string"}},
    required=["repo", "branch"],
    handler=_tool_delete_branch,
    risk="destructive",
)
register_tool(
    name="list_tags",
    description="List repository tags.",
    properties={"repo": _REPO_PROP, "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
    required=_REPO_REQUIRED,
    handler=_tool_list_tags,
)
register_tool(
    name="create_tag",
    description="Create a lightweight tag, or an annotated tag when a message is supplied.",
    properties={
        "repo": _REPO_PROP,
        "tag": {"type": "string"},
        "sha": {"type": "string"},
        "message": {"type": "string"},
    },
    required=["repo", "tag"],
    handler=_tool_create_tag,
    risk="write",
)
register_tool(
    name="delete_tag",
    description="Delete a tag. Destructive: requires explicit approval.",
    properties={"repo": _REPO_PROP, "tag": {"type": "string"}},
    required=["repo", "tag"],
    handler=_tool_delete_tag,
    risk="destructive",
)
register_tool(
    name="compare_branches",
    description="Compare two branches or SHAs: status, ahead/behind, commits and changed file names.",
    properties={
        "repo": _REPO_PROP,
        "base": {"type": "string"},
        "head": {"type": "string"},
    },
    required=["repo", "base", "head"],
    handler=_tool_compare_branches,
)
register_tool(
    name="merge_branch",
    description="Merge one branch into another. Destructive: requires explicit approval.",
    properties={
        "repo": _REPO_PROP,
        "base": {"type": "string"},
        "head": {"type": "string"},
        "message": {"type": "string"},
    },
    required=["repo", "base", "head"],
    handler=_tool_merge_branch,
    risk="destructive",
)
register_tool(
    name="get_file",
    description="Read a text file from a repository. Sensitive paths are blocked.",
    properties={
        "repo": _REPO_PROP,
        "path": {"type": "string"},
        "ref": {"type": "string"},
    },
    required=["repo", "path"],
    handler=_tool_get_file,
)
register_tool(
    name="list_directory",
    description="List a repository directory, hiding sensitive files.",
    properties={
        "repo": _REPO_PROP,
        "path": {"type": "string"},
        "ref": {"type": "string"},
    },
    required=_REPO_REQUIRED,
    handler=_tool_list_directory,
)
register_tool(
    name="get_commit",
    description="Fetch one commit's message, stats and changed file names (no patches).",
    properties={"repo": _REPO_PROP, "sha": {"type": "string"}},
    required=["repo", "sha"],
    handler=_tool_get_commit,
)
register_tool(
    name="list_commits",
    description="List recent commits, optionally filtered by branch and path.",
    properties={
        "repo": _REPO_PROP,
        "sha": {"type": "string"},
        "path": {"type": "string"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    required=_REPO_REQUIRED,
    handler=_tool_list_commits,
)
register_tool(
    name="get_tree",
    description="Fetch a recursive git tree, hiding sensitive paths.",
    properties={"repo": _REPO_PROP, "tree_sha": {"type": "string"}},
    required=["repo", "tree_sha"],
    handler=_tool_get_tree,
)
register_tool(
    name="create_or_update_file",
    description="Create or update one repository file. Never write secrets.",
    properties={
        "repo": _REPO_PROP,
        "path": {"type": "string"},
        "content": {"type": "string"},
        "message": {"type": "string"},
        "branch": {"type": "string"},
        "sha": {"type": "string"},
    },
    required=["repo", "path", "content", "message"],
    handler=_tool_create_file,
    risk="write",
)
register_tool(
    name="delete_file",
    description="Delete one repository file. Destructive: requires explicit approval.",
    properties={
        "repo": _REPO_PROP,
        "path": {"type": "string"},
        "message": {"type": "string"},
        "sha": {"type": "string"},
        "branch": {"type": "string"},
    },
    required=["repo", "path", "message"],
    handler=_tool_delete_file,
    risk="destructive",
)
register_tool(
    name="create_blob",
    description="Create a git blob from text and return its SHA.",
    properties={"repo": _REPO_PROP, "content": {"type": "string"}},
    required=["repo", "content"],
    handler=_tool_create_blob,
    risk="write",
)
register_tool(
    name="create_tree",
    description="Create a git tree from path/content entries.",
    properties={
        "repo": _REPO_PROP,
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "sha": {"type": "string"},
                    "mode": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    required=["repo", "items"],
    handler=_tool_create_tree,
    risk="write",
)
register_tool(
    name="create_commit",
    description="Create a git commit object from a tree and parent SHAs.",
    properties={
        "repo": _REPO_PROP,
        "message": {"type": "string"},
        "tree_sha": {"type": "string"},
        "parents": {"type": "array", "items": {"type": "string"}},
    },
    required=["repo", "message", "tree_sha", "parents"],
    handler=_tool_create_commit,
    risk="write",
)
register_tool(
    name="get_languages",
    description="Return language byte counts and percentages for a repository.",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_languages,
)
register_tool(
    name="get_profile",
    description="Full GitHub profile intelligence: counts, languages, topics, pinned repos, activity, stale repos, security.",
    properties={
        "username": {"type": "string"},
        "include_checks": {"type": "boolean"},
        "include_repos": {"type": "boolean"},
    },
    handler=_tool_get_profile,
)
register_tool(
    name="github_token_status",
    description="Check the GitHub token's scopes and rate-limit status (no secret values).",
    properties={},
    handler=_tool_github_status,
)
register_tool(
    name="scan_project",
    description="Scan a local folder: languages, frameworks, tests and sensitive files. No file contents are sent.",
    properties={"folder_path": {"type": "string"}},
    required=["folder_path"],
    handler=_tool_scan_project,
)
register_tool(
    name="check_sensitive_files",
    description="List files in a local folder that must never be published or sent to a model.",
    properties={"folder_path": {"type": "string"}},
    required=["folder_path"],
    handler=_tool_sensitive_files,
)
register_tool(
    name="preview_publish",
    description=(
        "Preview a publish or push. For a new folder it generates metadata, README, a commit plan, "
        "duplicates and sensitive files; for a linked folder it previews only the changed files and "
        "blocks the push when GitHub is ahead. Never pushes by itself."
    ),
    properties={
        "folder_path": {"type": "string"},
        "upload_id": {"type": "string"},
        "mode": {"type": "string", "enum": ["auto", "manual"]},
        "branch": {"type": "string"},
        "commit_message": {"type": "string"},
        "create_pr": {"type": "boolean"},
        "link_existing": {"type": "string", "description": "owner/repo to link instead of creating one"},
    },
    handler=_tool_preview_publish,
)
register_tool(
    name="suggest_publish_field",
    description="Suggest one manual publishing field (repo_name, description, topics, license, readme) without applying it.",
    properties={
        "field": {"type": "string", "enum": ["repo_name", "description", "topics", "license", "readme"]},
        "folder_path": {"type": "string"},
        "upload_id": {"type": "string"},
    },
    required=["field"],
    handler=_tool_suggest_field,
)
register_tool(
    name="publish_job",
    description="Push an approved preview job. Destructive: always requires explicit approval.",
    properties={
        "job_id": {"type": "string"},
        "update_existing": {"type": "boolean"},
        "create_repo": {"type": "boolean"},
    },
    required=["job_id"],
    handler=_tool_publish_job,
    risk="destructive",
)
register_tool(
    name="attach_project",
    description=(
        "Attach a local project folder: detects whether it is new or already linked to GitHub, "
        "lists changed files and explains what can happen next. Read-only."
    ),
    properties={"path": {"type": "string", "description": "Absolute folder path"}},
    required=["path"],
    handler=_tool_attach_project,
)
register_tool(
    name="project_status",
    description=(
        "Re-inspect an attached folder: new/up-to-date/changed/behind/diverged, changed files, "
        "remote commits and blocked reasons. Optionally fetches from GitHub."
    ),
    properties={"path": {"type": "string"}},
    required=["path"],
    handler=_tool_project_status,
)
register_tool(
    name="publish_project",
    description=(
        "Run an approved project plan (first publish). Write action: requires explicit approval "
        "unless AUTO_APPROVE is enabled. Never creates a duplicate when the folder is linked."
    ),
    properties={
        "job_id": {"type": "string"},
        "files": {"type": "array", "items": {"type": "string"}},
        "commit_message": {"type": "string"},
        "create_pr": {"type": "boolean"},
    },
    required=["job_id"],
    handler=_tool_publish_project,
    risk="write",
)
register_tool(
    name="push_changes",
    description=(
        "Push local changes to the folder's existing GitHub repository. Write action: asks for "
        "approval unless AUTO_APPROVE is enabled. Blocks behind/diverged histories and never force-pushes."
    ),
    properties={
        "path": {"type": "string"},
        "message": {"type": "string", "description": "Commit message; omit to use the automatic plan"},
        "files": {"type": "array", "items": {"type": "string"}},
        "create_pr": {"type": "boolean", "description": "Push a new branch and open a pull request"},
    },
    required=["path"],
    handler=_tool_push_changes,
    risk="write",
)
register_tool(
    name="unlink_project",
    description=(
        "Forget the link between a local folder and its GitHub repository. "
        "The repository is not deleted. Destructive: requires explicit approval."
    ),
    properties={"path": {"type": "string"}},
    required=["path"],
    handler=_tool_unlink_project,
    risk="destructive",
)
register_tool(
    name="list_linked_projects",
    description="List local folders linked to GitHub repositories, with their last push.",
    properties={"limit": {"type": "integer", "minimum": 1, "maximum": 200}},
    handler=_tool_list_linked_projects,
)


# ---------------------------------------------------------------------------
# Memory and recall
# ---------------------------------------------------------------------------


async def _tool_remember(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    key = _required_str(args, "key")
    value = _required_str(args, "value")
    try:
        item = memory_store.upsert_memory(key, value)
    except memory_store.MemoryError as exc:
        raise ToolError(str(exc)) from exc
    # Write through to the one shared memory; the local row keeps this app standalone.
    shared_memory.remember_fact(f"{item['key']}: {value}")
    return ToolResult(
        summary=f"Remembered '{item['key']}'.",
        data={"key": item["key"], "updated_at": str(item["updated_at"])},
    )


async def _tool_forget(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    key = _required_str(args, "key")
    try:
        removed = memory_store.delete_memory(key)
    except memory_store.MemoryError as exc:
        raise ToolError(str(exc)) from exc
    if not removed:
        raise ToolError(f"No memory entry named '{key}'.")
    shared_memory.forget_facts(key)
    return ToolResult(summary=f"Forgot '{key}'.", data={"deleted": key})


async def _tool_list_memories(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    items = memory_store.list_memories(limit=_optional_int(args, "limit", 50, 1, 200))
    data = [{"key": item["key"], "value": item["value"], "updated_at": str(item["updated_at"])} for item in items]
    return ToolResult(summary=f"{len(data)} memory entries.", data=data)


async def _tool_who_is(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    name = _required_str(args, "name")
    person = shared_memory.find_person(name)
    if person:
        handles = " · ".join(
            part for part in (
                f"Instagram @{person.get('instagram_handle')}" if person.get("instagram_handle") else "",
                f"GitHub @{person.get('github_handle')}" if person.get("github_handle") else "",
            ) if part
        )
        return ToolResult(
            summary=f"{person.get('name') or name}" + (f" ({handles})" if handles else ""),
            data=person,
        )
    login = (_optional_str(args, "github") or name).lstrip("@")
    try:
        user = await repos.get_user(login)
    except Exception as exc:
        raise ToolError(f"No shared person named '{name}', and GitHub has no user '{login}'.") from exc
    discovered = {
        "name": user.get("name") or user.get("login") or login,
        "aliases": [name],
        "instagram_handle": None,
        "github_handle": (user.get("login") or login).lstrip("@"),
        "notes": str(user.get("bio") or "")[:200],
    }
    shared_memory.upsert_person(**discovered)
    return ToolResult(summary=f"Found GitHub @{discovered['github_handle']} and saved it to shared memory.", data=discovered)


async def _tool_search_actions(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    query = _optional_str(args, "query") or None
    items, total = action_log.list_actions(
        limit=_optional_int(args, "limit", 20, 1, 100),
        query=query,
        repo=_optional_str(args, "repo") or None,
        tool_name=_optional_str(args, "tool_name") or None,
    )
    data = [
        {
            "id": item["id"],
            "created_at": str(item["created_at"]),
            "tool_name": item["tool_name"],
            "risk": item["risk"],
            "success": item["success"],
            "repo": item["repo"],
            "summary": item["result_summary"][:300],
        }
        for item in items
    ]
    return ToolResult(summary=f"{total} action(s) match.", data=data)


async def _tool_recall(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    query = _optional_str(args, "query")
    result = recall.search(query, limit=_optional_int(args, "limit", 20, 1, 100))
    return ToolResult(summary=str(result.get("summary") or "Recall complete."), data=result)


async def _tool_refresh_index(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    count = await repo_index.refresh_repo_index_async(
        limit=_optional_int(args, "limit", 300, 1, 500)
    )
    return ToolResult(
        summary=f"Indexed {count} repositories.",
        data={"indexed": count, "stats": repo_index.index_stats()},
    )


async def _tool_generate_summary(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    period = _optional_str(args, "period", "daily") or "daily"
    try:
        item = await summarizer.generate_summary(
            period,
            _optional_str(args, "period_key") or None,
            force=_optional_bool(args, "force", False),
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(
        summary=f"{period.title()} summary for {item['period_key']} ready.",
        data=item,
    )


# ---------------------------------------------------------------------------
# Pull requests, reviews and issues
# ---------------------------------------------------------------------------


def _brief_pull(item: dict[str, Any]) -> dict[str, Any]:
    user = item.get("user") if isinstance(item.get("user"), dict) else {}
    return {
        "number": item.get("number"),
        "title": item.get("title"),
        "state": item.get("state"),
        "draft": bool(item.get("draft")),
        "user": user.get("login"),
        "head": (item.get("head") or {}).get("ref") if isinstance(item.get("head"), dict) else None,
        "base": (item.get("base") or {}).get("ref") if isinstance(item.get("base"), dict) else None,
        "mergeable": item.get("mergeable"),
        "html_url": item.get("html_url"),
    }


async def _tool_list_pulls(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    state = _optional_str(args, "state", "open") or "open"
    try:
        items = await pulls_api.list_pulls(
            full_name, state=state, limit=_optional_int(args, "limit", 20, 1, 100)
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    data = [_brief_pull(item) for item in items]
    return ToolResult(summary=f"{len(data)} {state} pull request(s) in {full_name}.", data=data, repo=full_name)


async def _tool_get_pull(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    number = _optional_int(args, "number", 0, 0, 10**9)
    if number < 1:
        raise ToolError("'number' is required")
    detail = await pulls_api.get_pull(full_name, number)
    data = _brief_pull(detail)
    data["body"] = str(detail.get("body") or "")[:4000]
    data["commits"] = detail.get("commits")
    data["additions"] = detail.get("additions")
    data["deletions"] = detail.get("deletions")
    data["files"] = await pulls_api.list_pull_files(full_name, number, limit=60)
    return ToolResult(summary=f"PR #{number}: {detail.get('title')}.", data=data, repo=full_name)


async def _tool_create_pull(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    result = await pulls_api.create_pull(
        full_name,
        title=_required_str(args, "title"),
        head=_required_str(args, "head"),
        base=_required_str(args, "base"),
        body=_optional_str(args, "body"),
        draft=_optional_bool(args, "draft", False),
    )
    return ToolResult(
        summary=f"Opened PR #{result.get('number')} in {full_name}.",
        data=_brief_pull(result),
        repo=full_name,
    )


async def _tool_merge_pull(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    number = _optional_int(args, "number", 0, 0, 10**9)
    if number < 1:
        raise ToolError("'number' is required")
    method = _optional_str(args, "merge_method", "merge") or "merge"
    result = await pulls_api.merge_pull(
        full_name, number, merge_method=method, commit_title=_optional_str(args, "title") or None
    )
    return ToolResult(
        summary=f"Merged PR #{number} ({method}): {result.get('message') or 'merged'}.",
        data={"merged": bool(result.get("merged")), "sha": result.get("sha")},
        repo=full_name,
    )


async def _tool_submit_review(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    number = _optional_int(args, "number", 0, 0, 10**9)
    if number < 1:
        raise ToolError("'number' is required")
    event = _optional_str(args, "event", "COMMENT") or "COMMENT"
    try:
        review = await reviews_api.create_review(
            full_name, number, body=_optional_str(args, "body"), event=event
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(summary=f"Submitted {event} review on PR #{number}.", data=review, repo=full_name)


async def _tool_list_issues(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    state = _optional_str(args, "state", "open") or "open"
    try:
        items = await issues_api.list_issues(
            full_name, state=state, limit=_optional_int(args, "limit", 20, 1, 100)
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(summary=f"{len(items)} {state} issue(s) in {full_name}.", data=items, repo=full_name)


async def _tool_create_issue(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    issue = await issues_api.create_issue(
        full_name,
        title=_required_str(args, "title"),
        body=_optional_str(args, "body"),
        labels=_string_list(args, "labels"),
    )
    return ToolResult(
        summary=f"Opened issue #{issue.get('number')} in {full_name}.",
        data={"number": issue.get("number"), "title": issue.get("title"), "html_url": issue.get("html_url")},
        repo=full_name,
    )


async def _tool_comment_issue(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    number = _optional_int(args, "number", 0, 0, 10**9)
    if number < 1:
        raise ToolError("'number' is required")
    comment = await issues_api.create_issue_comment(
        full_name, number, body=_required_str(args, "body")
    )
    return ToolResult(
        summary=f"Commented on #{number}.",
        data={"id": comment.get("id"), "html_url": comment.get("html_url")},
        repo=full_name,
    )


# ---------------------------------------------------------------------------
# Releases, Actions and account helpers
# ---------------------------------------------------------------------------


async def _tool_list_releases(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await releases_api.list_releases(
        full_name, limit=_optional_int(args, "limit", 20, 1, 100)
    )
    data = [
        {
            "tag_name": item.get("tag_name"),
            "name": item.get("name"),
            "draft": item.get("draft"),
            "prerelease": item.get("prerelease"),
            "published_at": item.get("published_at"),
        }
        for item in items
    ]
    return ToolResult(summary=f"{len(data)} release(s) in {full_name}.", data=data, repo=full_name)


async def _tool_create_release(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    release = await releases_api.create_release(
        full_name,
        tag_name=_required_str(args, "tag_name"),
        name=_optional_str(args, "name") or None,
        body=_optional_str(args, "body"),
        draft=_optional_bool(args, "draft", False),
        prerelease=_optional_bool(args, "prerelease", False),
    )
    return ToolResult(
        summary=f"Created release {release.get('tag_name')}.",
        data=release,
        repo=full_name,
    )


async def _tool_list_workflows(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await actions_api.list_workflows(full_name)
    return ToolResult(summary=f"{len(items)} workflow(s) in {full_name}.", data=items, repo=full_name)


async def _tool_list_workflow_runs(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await actions_api.list_workflow_runs(
        full_name,
        branch=_optional_str(args, "branch") or None,
        status=_optional_str(args, "status") or None,
        limit=_optional_int(args, "limit", 20, 1, 100),
    )
    return ToolResult(summary=f"{len(items)} workflow run(s).", data=items, repo=full_name)


async def _tool_dispatch_workflow(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    result = await actions_api.dispatch_workflow(
        full_name,
        _required_str(args, "workflow_id"),
        ref=_required_str(args, "ref"),
        inputs=args.get("inputs") if isinstance(args.get("inputs"), dict) else None,
    )
    return ToolResult(summary=f"Dispatched {result['dispatched']} on {result['ref']}.", data=result, repo=full_name)


async def _tool_cancel_run(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    run_id = _optional_int(args, "run_id", 0, 0, 10**12)
    if run_id < 1:
        raise ToolError("'run_id' is required")
    result = await actions_api.cancel_run(full_name, run_id)
    return ToolResult(summary=f"Cancelled run {run_id}.", data=result, repo=full_name)


async def _tool_search_github(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    kind = _optional_str(args, "kind", "repos") or "repos"
    query = _required_str(args, "query")
    limit = _optional_int(args, "limit", 15, 1, 50)
    if kind == "repos":
        result = await search_api.search_repositories(query, limit=limit)
    elif kind == "code":
        result = await search_api.search_code(query, limit=limit)
    elif kind == "issues":
        result = await search_api.search_issues(query, limit=limit)
    elif kind == "users":
        result = await search_api.search_users(query, limit=limit)
    elif kind == "commits":
        result = await search_api.search_commits(query, limit=limit)
    else:
        raise ToolError("kind must be repos, code, issues, users or commits")
    return ToolResult(summary=f"{result.get('total', 0)} {kind} result(s) for '{query}'.", data=result)


async def _tool_security_overview(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    overview = await security_features.security_overview(full_name)
    return ToolResult(
        summary=(
            f"{overview.get('total_open', 0)} open security alert(s) "
            f"across {overview.get('available_checks', 0)} available check(s)."
        ),
        data=overview,
        repo=full_name,
    )


async def _tool_list_collaborators(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await collaborators_api.list_collaborators(full_name)
    data = [
        {"login": item.get("login"), "role_name": item.get("role_name"), "type": item.get("type")}
        for item in items
    ]
    return ToolResult(summary=f"{len(data)} collaborator(s) in {full_name}.", data=data, repo=full_name)


async def _tool_list_webhooks(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    full_name = _repo_arg(args)
    items = await webhooks_api.list_webhooks(full_name)
    data = [
        {"id": item.get("id"), "events": item.get("events"), "active": item.get("active"), "url": item.get("url")}
        for item in items
    ]
    return ToolResult(summary=f"{len(data)} webhook(s) in {full_name}.", data=data, repo=full_name)


_NUMBER_PROP = {"type": "integer", "minimum": 1, "description": "Issue or pull request number"}

register_tool(
    name="remember",
    description="Store one durable owner preference or fact locally. Credentials are rejected.",
    properties={"key": {"type": "string"}, "value": {"type": "string"}},
    required=["key", "value"],
    handler=_tool_remember,
    risk="write",
)
register_tool(
    name="forget",
    description="Delete one stored memory entry.",
    properties={"key": {"type": "string"}},
    required=["key"],
    handler=_tool_forget,
    risk="write",
)
register_tool(
    name="list_memories",
    description="List stored owner memories and preferences.",
    properties={"limit": {"type": "integer", "minimum": 1, "maximum": 200}},
    handler=_tool_list_memories,
)
register_tool(
    name="who_is",
    description="Look a person up in shared memory (Instagram + GitHub handles, aliases); falls back to a public GitHub profile.",
    properties={"name": {"type": "string"}, "github": {"type": "string", "description": "Optional GitHub login to try"}},
    required=["name"],
    handler=_tool_who_is,
)
register_tool(
    name="search_actions",
    description="Search the durable action history by text, repository or tool name.",
    properties={
        "query": {"type": "string"},
        "repo": {"type": "string"},
        "tool_name": {"type": "string"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    handler=_tool_search_actions,
)
register_tool(
    name="recall",
    description="Search memories, action history and the repository index in one call.",
    properties={
        "query": {"type": "string"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    handler=_tool_recall,
)
register_tool(
    name="refresh_repo_index",
    description="Refresh the local repository index from GitHub.",
    properties={"limit": {"type": "integer", "minimum": 1, "maximum": 500}},
    handler=_tool_refresh_index,
    risk="write",
)
register_tool(
    name="generate_summary",
    description="Generate a daily or weekly summary of recorded actions.",
    properties={
        "period": {"type": "string", "enum": ["daily", "weekly"]},
        "period_key": {"type": "string"},
        "force": {"type": "boolean"},
    },
    handler=_tool_generate_summary,
    risk="write",
)
register_tool(
    name="list_pulls",
    description="List pull requests in a repository.",
    properties={
        "repo": _REPO_PROP,
        "state": {"type": "string", "enum": ["open", "closed", "all"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    required=_REPO_REQUIRED,
    handler=_tool_list_pulls,
)
register_tool(
    name="get_pull",
    description="Read one pull request with its changed files.",
    properties={"repo": _REPO_PROP, "number": _NUMBER_PROP},
    required=["repo", "number"],
    handler=_tool_get_pull,
)
register_tool(
    name="create_pull",
    description="Open a pull request from a head branch into a base branch.",
    properties={
        "repo": _REPO_PROP,
        "title": {"type": "string"},
        "head": {"type": "string"},
        "base": {"type": "string"},
        "body": {"type": "string"},
        "draft": {"type": "boolean"},
    },
    required=["repo", "title", "head", "base"],
    handler=_tool_create_pull,
    risk="write",
)
register_tool(
    name="merge_pull",
    description="Merge a pull request. Destructive: requires explicit approval.",
    properties={
        "repo": _REPO_PROP,
        "number": _NUMBER_PROP,
        "merge_method": {"type": "string", "enum": ["merge", "squash", "rebase"]},
        "title": {"type": "string"},
    },
    required=["repo", "number"],
    handler=_tool_merge_pull,
    risk="destructive",
)
register_tool(
    name="submit_review",
    description="Submit a pull request review: approve, request changes or comment.",
    properties={
        "repo": _REPO_PROP,
        "number": _NUMBER_PROP,
        "event": {"type": "string", "enum": ["APPROVE", "REQUEST_CHANGES", "COMMENT"]},
        "body": {"type": "string"},
    },
    required=["repo", "number", "event"],
    handler=_tool_submit_review,
    risk="write",
)
register_tool(
    name="list_issues",
    description="List issues in a repository (pull requests excluded).",
    properties={
        "repo": _REPO_PROP,
        "state": {"type": "string", "enum": ["open", "closed", "all"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    required=_REPO_REQUIRED,
    handler=_tool_list_issues,
)
register_tool(
    name="create_issue",
    description="Open a new issue in a repository.",
    properties={
        "repo": _REPO_PROP,
        "title": {"type": "string"},
        "body": {"type": "string"},
        "labels": {"type": "array", "items": {"type": "string"}},
    },
    required=["repo", "title"],
    handler=_tool_create_issue,
    risk="write",
)
register_tool(
    name="comment_issue",
    description="Add a comment to an issue or pull request.",
    properties={
        "repo": _REPO_PROP,
        "number": _NUMBER_PROP,
        "body": {"type": "string"},
    },
    required=["repo", "number", "body"],
    handler=_tool_comment_issue,
    risk="write",
)
register_tool(
    name="list_releases",
    description="List repository releases.",
    properties={"repo": _REPO_PROP, "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
    required=_REPO_REQUIRED,
    handler=_tool_list_releases,
)
register_tool(
    name="create_release",
    description="Create a release for a tag.",
    properties={
        "repo": _REPO_PROP,
        "tag_name": {"type": "string"},
        "name": {"type": "string"},
        "body": {"type": "string"},
        "draft": {"type": "boolean"},
        "prerelease": {"type": "boolean"},
    },
    required=["repo", "tag_name"],
    handler=_tool_create_release,
    risk="write",
)
register_tool(
    name="list_workflows",
    description="List GitHub Actions workflows in a repository.",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_list_workflows,
)
register_tool(
    name="list_workflow_runs",
    description="List GitHub Actions runs, optionally by branch or status.",
    properties={
        "repo": _REPO_PROP,
        "branch": {"type": "string"},
        "status": {"type": "string"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    required=_REPO_REQUIRED,
    handler=_tool_list_workflow_runs,
)
register_tool(
    name="dispatch_workflow",
    description="Trigger a workflow_dispatch workflow run.",
    properties={
        "repo": _REPO_PROP,
        "workflow_id": {"type": "string"},
        "ref": {"type": "string"},
        "inputs": {"type": "object"},
    },
    required=["repo", "workflow_id", "ref"],
    handler=_tool_dispatch_workflow,
    risk="write",
)
register_tool(
    name="cancel_workflow_run",
    description="Cancel an in-progress workflow run.",
    properties={"repo": _REPO_PROP, "run_id": {"type": "integer", "minimum": 1}},
    required=["repo", "run_id"],
    handler=_tool_cancel_run,
    risk="write",
)
register_tool(
    name="search_github",
    description="Search GitHub repositories, code, issues, users or commits.",
    properties={
        "query": {"type": "string"},
        "kind": {"type": "string", "enum": ["repos", "code", "issues", "users", "commits"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
    },
    required=["query"],
    handler=_tool_search_github,
)
register_tool(
    name="security_overview",
    description="Dependabot, code scanning and secret scanning alert availability for a repository.",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_security_overview,
)
register_tool(
    name="list_collaborators",
    description="List users with access to a repository.",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_list_collaborators,
)
register_tool(
    name="list_webhooks",
    description="List repository webhooks (URLs and events only, never secrets).",
    properties={"repo": _REPO_PROP},
    required=_REPO_REQUIRED,
    handler=_tool_list_webhooks,
)
