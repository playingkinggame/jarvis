"""Environment-backed configuration for GitPilot-AI.

Values are read from the process environment, with ``.env`` loaded when it
exists.  Nothing sensitive has a default; an empty value simply means the
corresponding integration is not configured yet.

The server always binds to loopback by default.  Model names deliberately fall
back to the documented defaults when the variables are empty so a fresh
checkout behaves predictably.
"""

from __future__ import annotations

import os
import re
import string
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend import __version__

#: Repository root (the folder containing ``main.py``).
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
WORKSPACE_DIR = ROOT_DIR / "workspace"
UPLOADS_DIR = ROOT_DIR / "uploads"
LOGS_DIR = ROOT_DIR / "logs"
STATIC_DIR = ROOT_DIR / "static"
DB_PATH = DATA_DIR / "gitpilot.db"
ENV_PATH = ROOT_DIR / ".env"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_NVIDIA_MODEL = "openai/gpt-oss-20b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite"

#: Paths never scanned or staged by the publish pipeline.  A pattern without a
#: slash matches any path component; ``*`` patterns match the relative path or
#: the base name.  Override with the comma/semicolon separated EXCLUDED_PATHS.
DEFAULT_EXCLUDED_PATHS = [
    ".freebuff",
    ".claude",
    ".cursor",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
    "data",
    "logs",
    "uploads",
    "workspace",
    "*.db",
]

#: Network timeouts (seconds) used by the LLM and GitHub layers.
LLM_REQUEST_TIMEOUT_SECONDS = 60.0
#: Per-provider budgets for ONE attempt.  An overloaded Gemini used to hold a
#: turn for 70s+; a healthy call finishes in 1-3s, so anything slower than
#: this is treated as a failure and the next model answers instead.
GROQ_REQUEST_TIMEOUT_SECONDS = 25.0
GEMINI_REQUEST_TIMEOUT_SECONDS = 20.0
NVIDIA_REQUEST_TIMEOUT_SECONDS = 25.0
GEMINI_CONNECT_TIMEOUT_SECONDS = 5.0
GITHUB_REQUEST_TIMEOUT_SECONDS = 30.0

_TRUTHY = {"1", "true", "yes", "on", "y"}
_FALSY = {"0", "false", "no", "off", "n", ""}

load_dotenv(ENV_PATH, override=False)


def _env_str(name: str, default: str = "") -> str:
    """Return a stripped environment value or ``default``."""
    return (os.getenv(name) or default).strip()


def _env_optional_str(name: str, default: str = "") -> str:
    """Like ``_env_str`` but an explicitly empty variable stays empty (disabled)."""
    raw = os.getenv(name)
    return default if raw is None else raw.strip()


def _looks_like_placeholder(value: str) -> bool:
    """Detect placeholder credentials shipped in ``.env.example``.

    Copying the example file is encouraged, so placeholder values must behave
    exactly like an unset key instead of producing confusing 401s.
    """
    stripped = value.strip()
    lowered = stripped.lower()
    # Dashboards (LiveKit, Meta, GitHub...) hide a secret behind bullets or
    # asterisks after creation; copying that display gives a "key" made only of
    # mask characters, which is never valid.
    masked = bool(stripped) and all(ch in "\u2022\u25cf\u00b7*x\u2217\u2219\u25cb. -_" for ch in lowered) and any(
        ch in "\u2022\u25cf\u00b7*\u2217\u2219\u25cb" for ch in lowered
    )
    return (
        masked
        or lowered.startswith(("your_", "replace_", "changeme", "change_me"))
        or lowered.endswith("_here")
        or lowered == "generate_a_long_random_string"
    )


def masked_secret(name: str) -> bool:
    """True when ``name`` is set in the environment but only holds mask characters."""
    value = _env_str(name)
    return bool(value) and _looks_like_placeholder(value) and not value.lower().startswith(
        ("your_", "replace_", "changeme", "change_me")
    ) and not value.lower().endswith("_here")


def _env_secret(name: str) -> str:
    """Return a credential value, treating placeholders as unset."""
    value = _env_str(name)
    if not value or _looks_like_placeholder(value):
        return ""
    return value


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment value, ignoring unrecognised input."""
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


def _default_allowed_roots() -> list[str]:
    """Return the folders the server-side browser may show by default.

    The user's home directory is always allowed; on Windows every mounted drive
    is added so projects on another disk can be attached.  On POSIX the
    filesystem root plays the role of a drive.
    """
    roots: list[str] = [str(Path.home())]
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = f"{letter}:\\"
            if Path(drive).exists():
                roots.append(drive)
    else:
        roots.append("/")
    unique: list[str] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _env_paths(name: str) -> list[str]:
    """Parse a path-list environment value, falling back to the defaults."""
    raw = _env_str(name)
    if not raw:
        return _default_allowed_roots()
    values = [part.strip() for part in re.split(r"[;,\n]", raw) if part.strip()]
    return values or _default_allowed_roots()


def _env_patterns(name: str, default: list[str]) -> list[str]:
    """Parse a comma/semicolon separated exclusion list."""
    raw = _env_str(name)
    if not raw:
        return list(default)
    values = [part.strip().replace("\\", "/") for part in re.split(r"[;,\n]", raw)]
    return [value for value in values if value] or list(default)


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Parse and clamp an integer environment value."""
    raw = _env_str(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


class Settings(BaseModel):
    """Runtime settings for a single GitPilot-AI process."""

    model_config = ConfigDict(extra="ignore")

    app_name: str = "GitPilot AI"
    version: str = __version__
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    public_base_url: str = "http://127.0.0.1:8000"

    # LLM providers.
    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    #: Second Gemini model tried when the primary Gemini model is overloaded.
    #: Set GEMINI_FALLBACK_MODEL to an empty value to disable it.
    gemini_fallback_model: str = DEFAULT_GEMINI_FALLBACK_MODEL
    #: NVIDIA NIM (free, OpenAI-compatible, ~10k requests/day per model): the third chat provider.
    #: Create a key at https://build.nvidia.com.  Empty key = not used.
    nvidia_api_key: str = ""
    nvidia_model: str = DEFAULT_NVIDIA_MODEL
    #: Local Ollama: the last-resort chat provider.  Empty model = not used (set OLLAMA_MODEL=qwen3:4b).
    #: Text only: screenshots for the desktop pointer always go to Gemini.
    ollama_model: str = ""
    ollama_host: str = DEFAULT_OLLAMA_HOST
    #: Context window asked of Ollama (its own default of 4096 would cut JARVIS's long prompt).
    ollama_num_ctx: int = Field(default=8192, ge=2048, le=131072)
    #: A cold local model has to load into VRAM first, so give it longer than a cloud call.
    ollama_timeout_seconds: float = Field(default=90.0, ge=10.0, le=600.0)
    #: Preferred provider for a fresh turn: ``groq`` (default) or ``gemini``.
    llm_primary: str = "groq"
    #: Groq's tokens-per-minute budget; the router skips Groq before a request
    #: that would exceed ~85% of it and finishes the turn on Gemini.
    groq_tpm_limit: int = Field(default=8000, ge=100, le=2_000_000)
    #: Use Gemini's documented dummy signature instead of flattening unsigned
    #: tool calls.  Off by default: Google calls it a last resort.
    gemini_use_dummy_signature: bool = False
    #: LiveKit voice: URL + key pair from LiveKit Cloud (Settings > API keys).
    livekit_url: str = ""
    livekit_api_key: str = ""
    livekit_api_secret: str = ""
    #: LiveKit Inference models, "provider/model" (optionally "provider/model:voice").
    voice_stt: str = "deepgram/nova-3"
    voice_tts: str = "cartesia/sonic-3"
    #: Spoken once when voice turns on (empty = silent start).
    voice_greeting: str = "JARVIS online."
    #: Start the voice worker together with `python main.py` (when keys are set).
    voice_autostart: bool = True
    #: Gemini 3.x "thinking" depth.  ``low`` is much faster for tool routing;
    #: set GEMINI_THINKING_LEVEL to medium/high (or empty to leave the default).
    gemini_thinking_level: str = "low"
    #: gpt-oss reasoning effort on Groq (low/medium/high, empty = model default).
    #: ``low`` cuts latency and the completion tokens that count toward TPM.
    groq_reasoning_effort: str = "low"
    #: How long a Gemini model that just failed (503/timeout) is skipped.
    model_cooldown_seconds: int = Field(default=45, ge=5, le=600)

    # Creative studio: poster backgrounds and optional watermark label.
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    pollinations_token: str = ""
    ai_label_default: bool = False

    # Realtime knowledge providers (each key only enables its own provider).
    tavily_api_key: str = ""
    serpapi_api_key: str = ""
    finnhub_api_key: str = ""
    alphavantage_api_key: str = ""
    default_location: str = ""
    timezone: str = "Asia/Kolkata"

    # GitHub identity.
    github_token: str = ""
    github_username: str = ""
    owner_name: str = ""
    owner_bio: str = ""
    git_author_name: str = ""
    git_author_email: str = ""

    # Behaviour switches.
    dry_run: bool = True
    auto_approve: bool = False
    max_agent_tool_calls: int = Field(default=12, ge=1, le=50)
    max_upload_mb: int = Field(default=100, ge=1, le=500)
    background_jobs: bool = True
    webhook_secret: str = ""
    #: Folders the folder browser and project attach flow may access.
    allowed_roots: list[str] = Field(default_factory=_default_allowed_roots)
    #: Tool/editor/cache paths never scanned or staged by the publish pipeline.
    excluded_paths: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_PATHS))

    @field_validator("public_base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        """Require an absolute http(s) origin and drop a trailing slash."""
        cleaned = (value or "").strip().rstrip("/")
        if not cleaned:
            return "http://127.0.0.1:8000"
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("PUBLIC_BASE_URL must be an absolute http(s) URL")
        return cleaned

    @property
    def database_url(self) -> str:
        """SQLAlchemy URL for the local SQLite database.

        ``GITPILOT_DB_PATH`` lets tests (and CI) use an isolated database
        without depending on a pre-existing ``data/gitpilot.db``.
        """
        path = Path(os.getenv("GITPILOT_DB_PATH") or DB_PATH).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite+pysqlite:///{path.as_posix()}"

    @property
    def github_configured(self) -> bool:
        """Whether a GitHub token is available."""
        return bool(self.github_token)

    @property
    def cloudflare_ready(self) -> bool:
        """Whether Cloudflare Workers AI can be called."""
        return bool(self.cloudflare_account_id and self.cloudflare_api_token)

    @property
    def image_providers(self) -> list[str]:
        """Image backends that can serve a request, in fallback order."""
        return [name for name, ready in (("cloudflare", self.cloudflare_ready), ("pollinations", True)) if ready]

    @property
    def search_providers(self) -> list[str]:
        """Web-search backends that have credentials, in fallback order."""
        return [name for name, key in (("tavily", self.tavily_api_key), ("serpapi", self.serpapi_api_key)) if key]

    @property
    def stock_providers(self) -> list[str]:
        """Quote backends that can serve a request; Yahoo needs no key."""
        return [name for name, key in (("finnhub", self.finnhub_api_key),
                                       ("alphavantage", self.alphavantage_api_key), ("yahoo", True)) if key]


    def provider_ready(self, provider: str) -> bool:
        """Return True when the named LLM provider has an API key (Ollama: a model name)."""
        if provider == "groq":
            return bool(self.groq_api_key)
        if provider == "nvidia":
            return bool(self.nvidia_api_key)
        if provider == "ollama":
            return bool(self.ollama_model)
        return bool(self.gemini_api_key)

    @property
    def llm_configured(self) -> bool:
        """True when at least one chat provider (Groq, NVIDIA, Gemini or local Ollama) is usable."""
        return any(self.provider_ready(name) for name in ("groq", "nvidia", "gemini", "ollama"))

    @property
    def owner_label(self) -> str:
        """Best available human label for the account owner."""
        return self.owner_name or self.github_username or "the owner"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process from the environment and ``.env``."""
    return Settings(
        groq_api_key=_env_secret("GROQ_API_KEY"),
        groq_model=_env_str("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL,
        gemini_api_key=_env_secret("GEMINI_API_KEY"),
        gemini_model=_env_str("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL,
        gemini_fallback_model=_env_optional_str(
            "GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK_MODEL
        ),
        nvidia_api_key=_env_secret("NVIDIA_API_KEY"),
        nvidia_model=_env_str("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL) or DEFAULT_NVIDIA_MODEL,
        ollama_model=_env_optional_str("OLLAMA_MODEL", ""),
        ollama_host=(_env_str("OLLAMA_HOST", DEFAULT_OLLAMA_HOST) or DEFAULT_OLLAMA_HOST).rstrip("/"),
        ollama_num_ctx=_env_int("OLLAMA_NUM_CTX", 8192, 2048, 131072),
        ollama_timeout_seconds=float(_env_int("OLLAMA_TIMEOUT_SECONDS", 90, 10, 600)),
        llm_primary=(_env_str("LLM_PRIMARY", "groq") or "groq").lower(),
        groq_tpm_limit=_env_int("GROQ_TPM_LIMIT", 8000, 100, 2_000_000),
        gemini_use_dummy_signature=_env_bool("GEMINI_USE_DUMMY_SIGNATURE", False),
        livekit_url=_env_secret("LIVEKIT_URL"),
        livekit_api_key=_env_secret("LIVEKIT_API_KEY"),
        livekit_api_secret=_env_secret("LIVEKIT_API_SECRET"),
        voice_stt=_env_optional_str("VOICE_STT", "deepgram/nova-3") or "deepgram/nova-3",
        voice_tts=_env_optional_str("VOICE_TTS", "cartesia/sonic-3") or "cartesia/sonic-3",
        voice_greeting=_env_optional_str("VOICE_GREETING", "JARVIS online."),
        voice_autostart=_env_bool("VOICE_AUTOSTART", True),
        gemini_thinking_level=(_env_optional_str("GEMINI_THINKING_LEVEL", "low") or "").strip().lower(),
        groq_reasoning_effort=(_env_optional_str("GROQ_REASONING_EFFORT", "low") or "").strip().lower(),
        model_cooldown_seconds=_env_int("MODEL_COOLDOWN_SECONDS", 45, 5, 600),
        cloudflare_account_id=_env_secret("CLOUDFLARE_ACCOUNT_ID"),
        cloudflare_api_token=_env_secret("CLOUDFLARE_API_TOKEN"),
        pollinations_token=_env_secret("POLLINATIONS_TOKEN"),
        ai_label_default=_env_bool("AI_LABEL_DEFAULT", False),
        tavily_api_key=_env_secret("TAVILY_API_KEY"),
        serpapi_api_key=_env_secret("SERPAPI_API_KEY"),
        finnhub_api_key=_env_secret("FINNHUB_API_KEY"),
        alphavantage_api_key=_env_secret("ALPHAVANTAGE_API_KEY"),
        default_location=_env_str("DEFAULT_LOCATION"),
        timezone=_env_str("TIMEZONE", "Asia/Kolkata") or "Asia/Kolkata",
        github_token=_env_secret("GITHUB_TOKEN"),
        github_username=_env_str("GITHUB_USERNAME"),
        owner_name=_env_str("OWNER_NAME"),
        owner_bio=_env_str("OWNER_BIO"),
        git_author_name=_env_str("GIT_AUTHOR_NAME"),
        git_author_email=_env_str("GIT_AUTHOR_EMAIL"),
        dry_run=_env_bool("DRY_RUN", True),
        auto_approve=_env_bool("AUTO_APPROVE", False),
        max_agent_tool_calls=_env_int("MAX_AGENT_TOOL_CALLS", 12, 1, 50),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", 100, 1, 500),
        background_jobs=_env_bool("BACKGROUND_JOBS", True),
        webhook_secret=_env_secret("WEBHOOK_SECRET"),
        allowed_roots=_env_paths("ALLOWED_ROOTS"),
        excluded_paths=_env_patterns("EXCLUDED_PATHS", DEFAULT_EXCLUDED_PATHS),
        public_base_url=_env_str("PUBLIC_BASE_URL", "http://127.0.0.1:8000")
        or "http://127.0.0.1:8000",
    )


def ensure_directories() -> None:
    """Create the writable runtime folders if they are missing."""
    for directory in (DATA_DIR, WORKSPACE_DIR, UPLOADS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
