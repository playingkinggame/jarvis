"""Detect files and content that must never reach an LLM or a commit.

Matches carry only a path, a rule name and a human-readable reason.  The secret
value itself is never stored, logged or returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from backend.pipeline.scanner import iter_project_files, read_text_sample

MAX_CONTENT_SCAN_BYTES = 512_000

_NAME_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)^\.env$"), "environment file"),
    (re.compile(r"(?i)^\.env\.(?!example$|sample$|template$).+"), "environment file"),
    (re.compile(r"(?i)^(id_rsa|id_dsa|id_ecdsa|id_ed25519)(\.pub)?$"), "SSH private key"),
    (re.compile(r"(?i)\.(pem|key|p12|pfx|pkcs12|ppk|jks|keystore)$"), "private key or certificate"),
    (re.compile(r"(?i)^(credentials|secrets?|tokens?)([-_.].*)?\.json$"), "credential JSON file"),
    (re.compile(r"(?i)^service[-_]?account.*\.json$"), "service account key"),
    (re.compile(r"(?i)^client[-_]?secret.*\.json$"), "OAuth client secret"),
    (re.compile(r"(?i)^(\.npmrc|\.pypirc|\.netrc|_netrc|\.git-credentials|\.htpasswd)$"), "credential file"),
    (re.compile(r"(?i)\.(db|sqlite|sqlite3|db-wal|db-shm|kdbx)$"), "database file"),
    (re.compile(r"(?i)^(memory|contacts?|inbox|messages?|chats?)([-_.].*)?\.json$"), "personal data file"),
    (re.compile(r"(?i)\.log$"), "log file"),
)

_SENSITIVE_DIR_NAMES = {"uploads", "workspace", "logs"}

_CONTENT_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
        "private_key",
        "private key block",
    ),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "aws_access_key", "AWS access key"),
    (re.compile(r"\bASIA[0-9A-Z]{16}\b"), "aws_temp_key", "AWS temporary access key"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "github_token", "GitHub token"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "github_pat", "GitHub fine-grained token"),
    (re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"), "groq_key", "Groq API key"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"), "google_key", "Google API key"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"), "openai_key", "API secret key"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "slack_token", "Slack token"),
    (re.compile(r"\bsk_live_[A-Za-z0-9]{16,}\b"), "stripe_key", "Stripe live key"),
    (
        re.compile(
            r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|"
            r"client[_-]?secret)\b\s*[:=]\s*['\"][^'\"]{8,}['\"]"
        ),
        "credential_assignment",
        "hard-coded credential",
    ),
    (
        re.compile(
            r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b"
            r"\s*[:=]\s*[A-Za-z0-9+/_\-]{24,}"
        ),
        "credential_assignment",
        "hard-coded credential",
    ),
)


@dataclass(frozen=True)
class SensitiveMatch:
    """A blocked file and the rule that blocked it."""

    path: str
    rule: str
    reason: str


def is_sensitive_filename(name: str) -> str | None:
    """Return the reason a filename is sensitive, or None when it is safe."""
    basename = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not basename:
        return None
    if basename.lower() in {".env.example", ".env.sample", ".env.template"}:
        return None
    for pattern, reason in _NAME_RULES:
        if pattern.search(basename):
            return reason
    return None


def is_sensitive_path(rel_path: str) -> str | None:
    """Return a reason when any segment of a relative path is sensitive."""
    parts = [part for part in (rel_path or "").replace("\\", "/").split("/") if part]
    if any(part.lower() in _SENSITIVE_DIR_NAMES for part in parts[:-1]):
        return "runtime data directory"
    name = parts[-1] if parts else ""
    return is_sensitive_filename(name)


def _scan_content(text: str) -> tuple[str, str] | None:
    for pattern, rule, reason in _CONTENT_RULES:
        if pattern.search(text):
            return rule, reason
    return None


def scan_sensitive(
    root: Path | str,
    *,
    max_files: int = 5000,
    max_matches: int = 500,
) -> list[SensitiveMatch]:
    """Scan a project for sensitive names and hard-coded secrets.

    Returns at most ``max_matches`` entries, one per file.
    """
    root_path = Path(root).resolve()
    matches: list[SensitiveMatch] = []
    # Include git-ignored files: a secret hidden by .gitignore must still be
    # reported as blocked in the preview.
    for path, rel in iter_project_files(root_path, max_files=max_files, include_ignored=True):
        reason = is_sensitive_path(rel)
        if reason:
            matches.append(SensitiveMatch(path=rel, rule="filename", reason=reason))
        elif path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2", ".pdf"}:
            text = read_text_sample(path, MAX_CONTENT_SCAN_BYTES)
            if text:
                found = _scan_content(text)
                if found:
                    rule, content_reason = found
                    matches.append(SensitiveMatch(path=rel, rule=rule, reason=content_reason))
        if len(matches) >= max_matches:
            break
    return matches


def blocked_rel_paths(root: Path | str, *, max_files: int = 5000) -> set[str]:
    """Return relative paths that must not be committed or sent to a model."""
    return {match.path for match in scan_sensitive(root, max_files=max_files)}


def find_secret_in_text(text: str) -> str | None:
    """Return a reason when text contains a recognisable credential."""
    found = _scan_content(text or "")
    return found[1] if found else None


def safe_scan_summary(summary: dict) -> dict:
    """Return a scan summary with sensitive top-level names removed."""
    cleaned = dict(summary)
    top_level = cleaned.get("top_level")
    if isinstance(top_level, list):
        cleaned["top_level"] = [
            str(name) for name in top_level if not is_sensitive_path(str(name))
        ]
    entry_points = cleaned.get("entry_points")
    if isinstance(entry_points, list):
        cleaned["entry_points"] = [
            str(name) for name in entry_points if not is_sensitive_path(str(name))
        ]
    return cleaned
