"""Security helpers shared by every layer.

This module owns three non-negotiable rules:

* secrets never leave the process in logs, errors or memory rows;
* user-supplied paths never escape an allowed root;
* file names copied from uploads are reduced to safe basenames.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path, PurePath
from typing import Any

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    (
        re.compile(r"(?i)\b(bearer)(\s+)[A-Za-z0-9._\-+/=]{8,}"),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)\b(token|api[_-]?key|secret|password|passwd|authorization)"
            r"(\s*[=:]\s*)([^\s,;&\"']{4,})"
        ),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
)


def _known_secret_values() -> tuple[str, ...]:
    """Return configured secret values (never logged themselves)."""
    try:
        from backend.config import get_settings

        settings = get_settings()
    except Exception:  # pragma: no cover - configuration must never break logging
        return ()
    candidates = (
        settings.github_token,
        settings.groq_api_key,
        settings.gemini_api_key,
        getattr(settings, "nvidia_api_key", ""),
        settings.webhook_secret,
    )
    return tuple(value for value in candidates if value and len(value) >= 8)


def redact_secrets(text: str) -> str:
    """Remove recognisable credentials from a string."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    for secret in _known_secret_values():
        cleaned = cleaned.replace(secret, REDACTED)
    return cleaned


def redact_value(value: Any) -> Any:
    """Recursively redact strings inside dicts, lists and tuples."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {key: redact_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    return value


def mask_token(token: str) -> str:
    """Show a short, non-reversible hint about a configured token."""
    cleaned = (token or "").strip()
    if not cleaned:
        return "not configured"
    if len(cleaned) <= 8:
        return "configured"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class RedactionFilter(logging.Filter):
    """Logging filter that redacts credentials before records are written."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact_secrets(record.getMessage())
            record.args = ()
        except Exception:  # pragma: no cover - never drop a log record here
            return True
        return True


class PathSecurityError(ValueError):
    """Raised when a path would escape the directory it belongs to."""


def safe_join(base: Path | str, *parts: str) -> Path:
    """Join ``parts`` onto ``base`` and reject traversal outside it.

    Raises:
        PathSecurityError: if the resolved path is outside ``base`` or a part
            contains a null byte.
    """
    base_path = Path(base).resolve()
    for part in parts:
        if "\x00" in part:
            raise PathSecurityError("Path contains a null byte")
    candidate = base_path.joinpath(*parts).resolve()
    if candidate != base_path and base_path not in candidate.parents:
        raise PathSecurityError("Path escapes the allowed directory")
    return candidate


def is_within(path: Path | str, base: Path | str) -> bool:
    """Return True when ``path`` resolves inside ``base``."""
    try:
        resolved = Path(path).resolve()
        base_resolved = Path(base).resolve()
    except OSError:
        return False
    return resolved == base_resolved or base_resolved in resolved.parents


def ensure_within(path: Path | str, base: Path | str) -> Path:
    """Validate an existing path against a root and return it resolved."""
    resolved = Path(path).resolve()
    if not is_within(resolved, base):
        raise PathSecurityError("Path is outside the allowed directory")
    return resolved


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Reduce an archive member or upload name to a safe filename."""
    candidate = PurePath((name or "").replace("\\", "/")).name
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._-")
    if not candidate:
        candidate = "file"
    return candidate[:max_length]
