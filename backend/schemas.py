"""Pydantic v2 request and response contracts for the HTTP API.

These models cover the configuration, GitHub, publishing and chat endpoints
implemented in Phases 1-4. Later-phase models are included where the frontend
will need them, so the API can grow without breaking existing clients.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RiskLevel = Literal["read", "write", "destructive"]


class HealthResponse(BaseModel):
    """Minimal liveness payload."""

    status: Literal["ok"] = "ok"


class ProviderStatus(BaseModel):
    """Availability of one configured LLM provider."""

    name: str
    model: str
    configured: bool
    active: bool = False


class StatusResponse(BaseModel):
    """Everything the Settings page needs to render provider status."""

    app: str
    version: str
    uptime_seconds: float
    dry_run: bool
    auto_approve: bool
    github_configured: bool
    github_username: str | None = None
    providers: list[ProviderStatus]
    active_provider: str | None = None
    last_fallback_reason: str | None = None
    db_ok: bool
    action_count: int = 0
    max_agent_tool_calls: int
    max_upload_mb: int


class ApiError(BaseModel):
    """Consistent error envelope for failed requests."""

    detail: str
    code: str = "error"
    scope: str | None = None


class LLMMessage(BaseModel):
    """One chat message in the OpenAI wire format."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    """A user turn plus the conversation so far."""

    messages: list[LLMMessage] = Field(min_length=1)
    session_id: str | None = None
    #: Local folder attached with the "+" button; read-only chat context.
    project_path: str | None = Field(default=None, max_length=2000)


class ToolCallOut(BaseModel):
    """A tool invocation returned by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ActionLogOut(BaseModel):
    """One historical action shown in the Memory page."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime | None = None
    tool_name: str
    risk: RiskLevel = "read"
    inputs: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""
    repo: str | None = None
    provider: str | None = None
    success: bool = True
    error: str | None = None
    duration_ms: int | None = None
    job_id: str | None = None


class ActionLogPage(BaseModel):
    """Paginated action history."""

    items: list[ActionLogOut]
    total: int
    limit: int
    offset: int


class PendingConfirmation(BaseModel):
    """A destructive tool call waiting for explicit approval."""

    id: str
    tool_name: str
    risk: RiskLevel = "destructive"
    summary: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    expires_at: datetime | None = None


class ChatResponse(BaseModel):
    """Assistant reply, executed tool calls and any pending approval."""

    session_id: str
    reply: str
    provider: str | None = None
    model: str | None = None
    tool_calls: list[ToolCallOut] = Field(default_factory=list)
    actions: list[ActionLogOut] = Field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None


class ConfirmationRequest(BaseModel):
    """Approve or reject a pending destructive action."""

    approve: bool
    #: Required to approve delete_repo; must match the pending repository name.
    repo_name: str | None = Field(default=None, max_length=240)


class JobOut(BaseModel):
    """Publishing job state."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    mode: str
    status: str
    source: str | None = None
    repo_full_name: str | None = None
    summary: str = ""
    error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class CommitPlanItem(BaseModel):
    """A logical commit proposed before pushing."""

    message: str
    files: list[str] = Field(default_factory=list)


class SensitiveFileOut(BaseModel):
    """A file blocked from the LLM and from publishing."""

    path: str
    reason: str


class DuplicateWarning(BaseModel):
    """Similar existing repositories that may collide with a new one."""

    full_name: str
    html_url: str
    similarity: float
    reason: str


class PublishPreview(BaseModel):
    """Preview card data rendered before any push happens."""

    job_id: str
    mode: Literal["auto", "manual"]
    repo_name: str
    description: str = ""
    topics: list[str] = Field(default_factory=list)
    visibility: Literal["private", "public"] = "private"
    default_branch: str = "main"
    license: str | None = None
    readme_preview: str = ""
    commit_plan: list[CommitPlanItem] = Field(default_factory=list)
    duplicates: list[DuplicateWarning] = Field(default_factory=list)
    sensitive_files: list[SensitiveFileOut] = Field(default_factory=list)
    file_count: int = 0
    total_bytes: int = 0
    author_name: str | None = None
    author_email: str | None = None
    dry_run: bool = True
    source: str | None = None
    auto_published: bool = False
    publish_result: "PublishResult | None" = None


class ManualPublishFields(BaseModel):
    """Values the user typed in Manual mode; the AI never overrides them."""

    repo_name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=350)
    visibility: Literal["private", "public"] = "private"
    default_branch: str = Field(default="main", max_length=120)
    topics: list[str] = Field(default_factory=list, max_length=20)
    license: str | None = None
    readme: str | None = None
    commit_messages: list[str] | None = None
    author_name: str | None = None
    author_email: str | None = None


class SourceRequest(BaseModel):
    """A local folder path or a previously uploaded archive."""

    folder_path: str | None = None
    upload_id: str | None = None


class AutoPreviewRequest(SourceRequest):
    """Create an AUTO mode preview from a source."""


class ManualPreviewRequest(SourceRequest):
    """Create a MANUAL mode preview from a source plus explicit fields."""

    fields: ManualPublishFields


class PublishApproval(BaseModel):
    """Approve the preview for a job and push it."""

    job_id: str
    update_existing: bool = False
    create_repo: bool = True


class PublishResult(BaseModel):
    """Outcome of an approved publish."""

    job_id: str
    repo_url: str
    branch: str
    pushed: bool
    dry_run: bool
    commits: int = 0
    warning: str | None = None


class UploadOut(BaseModel):
    """Metadata for an ingested upload."""

    upload_id: str
    filename: str
    size_bytes: int
    file_count: int
    ignored_count: int = 0


class SuggestRequest(BaseModel):
    """Ask the assistant to suggest one manual field."""

    field: Literal["repo_name", "description", "topics", "license", "readme"]
    folder_path: str | None = None
    upload_id: str | None = None


class ProjectAttachRequest(BaseModel):
    """Attach one local folder by absolute path."""

    path: str = Field(min_length=1, max_length=2000)


class ProjectPreviewRequest(BaseModel):
    """Plan a first publish or an update for an attached folder."""

    mode: Literal["auto", "manual"] = "auto"
    branch: str | None = Field(default=None, max_length=120)
    commit_message: str | None = Field(default=None, max_length=2000)
    files: list[str] | None = Field(default=None, max_length=2000)
    repo_name: str | None = Field(default=None, max_length=100)
    description: str | None = Field(default=None, max_length=350)
    visibility: Literal["private", "public"] = "private"
    topics: list[str] = Field(default_factory=list, max_length=20)
    license: str | None = Field(default=None, max_length=40)
    create_pr: bool = False
    link_existing: str | None = Field(default=None, max_length=240)
    push_existing: str | None = Field(default=None, max_length=240)
    link_only: str | None = Field(default=None, max_length=240)


class ProjectPublishRequest(BaseModel):
    """Approve a stored project plan and run it."""

    job_id: str = Field(min_length=1, max_length=64)
    files: list[str] | None = Field(default=None, max_length=2000)
    commit_message: str | None = Field(default=None, max_length=2000)
    create_pr: bool = False


class ProjectRetryRequest(BaseModel):
    """Retry the push for a partially published job."""

    job_id: str = Field(min_length=1, max_length=64)


class ProjectDeleteRepoRequest(BaseModel):
    """Delete the empty repository created by a failed publish."""

    job_id: str = Field(min_length=1, max_length=64)
    confirm: bool = False


class SuggestResponse(BaseModel):
    """A single suggested value; never applied automatically."""

    field: str
    value: str
    provider: str | None = None


class RepoSummary(BaseModel):
    """Compact repository row for the Repos page."""

    full_name: str
    name: str
    description: str | None = None
    private: bool = False
    language: str | None = None
    stars: int = 0
    forks: int = 0
    open_issues: int = 0
    default_branch: str = "main"
    html_url: str
    updated_at: datetime | None = None


class RepoListOut(BaseModel):
    """Searchable repository list page."""

    items: list[RepoSummary]
    total: int
    page: int
    per_page: int


class RepoIndexItem(BaseModel):
    """One row of the local repository index used for duplicate questions."""

    repo_full_name: str
    description: str = ""
    language: str | None = None
    topics: list[str] = Field(default_factory=list)
    stars: int = 0
    private: bool = False
    html_url: str = ""
    pushed_at: datetime | None = None


class ProfileOut(BaseModel):
    """Cached GitHub profile intelligence payload."""

    username: str
    fetched_at: datetime | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class MemoryItemIn(BaseModel):
    """Create or update a user memory entry."""

    key: str = Field(min_length=1, max_length=120)
    value: str = Field(max_length=8000)


class MemoryItemOut(BaseModel):
    """A user memory entry."""

    model_config = ConfigDict(from_attributes=True)

    key: str
    value: str
    updated_at: datetime | None = None


class DailySummaryOut(BaseModel):
    """A stored daily or weekly summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    period: str
    period_key: str
    summary: str
    created_at: datetime | None = None


class SettingsOut(BaseModel):
    """Current runtime settings (no secret values)."""

    dry_run: bool
    auto_approve: bool
    max_agent_tool_calls: int
    max_upload_mb: int
    owner_name: str
    owner_bio: str
    github_username: str
    providers: list[ProviderStatus]
    active_provider: str | None = None


class SettingsUpdate(BaseModel):
    """Runtime behaviour toggles updated from the sidebar."""

    dry_run: bool | None = None
    auto_approve: bool | None = None
    owner_name: str | None = Field(default=None, max_length=120)
    owner_bio: str | None = Field(default=None, max_length=1000)


class ActivityEvent(BaseModel):
    """One Server-Sent Event on the Activity page."""

    id: str
    type: str
    level: Literal["info", "success", "warning", "error"] = "info"
    message: str
    repo: str | None = None
    job_id: str | None = None
    created_at: datetime


PublishPreview.model_rebuild()
