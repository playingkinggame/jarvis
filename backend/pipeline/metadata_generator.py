"""Generate repository metadata safely.

Deterministic rules are the source of truth; the LLM can refine a name,
description, topics and license choice, but only from a privacy-safe scan
summary.  Invalid or unavailable LLM output silently falls back to the rules.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

from backend.config import get_settings
from backend.llm import LLMError
from backend.llm.router import complete
from backend.pipeline.scanner import ProjectScan
from backend.pipeline.sensitive import safe_scan_summary

logger = logging.getLogger(__name__)

LICENSE_CHOICES = {
    "mit": "MIT License",
    "apache-2.0": "Apache License 2.0",
    "gpl-3.0": "GNU General Public License v3.0",
    "bsd-3-clause": "BSD 3-Clause License",
    "unlicense": "The Unlicense",
}
DEFAULT_LICENSE = "mit"
MAX_TOPICS = 20

_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")

MIT_TEXT = """MIT License

Copyright (c) {year} {owner}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

_LICENSE_CACHE: dict[str, str] = {}

_METADATA_SYSTEM = """You name and describe software repositories.
Given a privacy-safe project summary, return STRICT JSON with keys:
name (kebab-case repository name, max 40 chars),
description (one sentence, max 160 chars),
topics (array of up to 12 lowercase hyphenated topics),
license (one of mit, apache-2.0, gpl-3.0, bsd-3-clause, unlicense, or null).
Never invent features that the summary does not support. Return JSON only."""


def slugify(value: str, *, fallback: str = "my-project") -> str:
    """Convert arbitrary text into a clean kebab-case repository name."""
    ascii_text = unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", ascii_text).strip("-").lower()
    cleaned = re.sub(r"-{2,}", "-", cleaned)[:80].strip("-._")
    if not cleaned or cleaned in {".", ".."} or not _NAME_RE.match(cleaned):
        return fallback
    return cleaned


def valid_repo_name(name: str) -> bool:
    """Return True for a repository name GitHub will accept."""
    return bool(_NAME_RE.match((name or "").strip())) and name not in {".", ".."}


def _default_topics(scan: ProjectScan) -> list[str]:
    topics: list[str] = []
    if scan.primary_language:
        topics.append(scan.primary_language.lower().replace(" ", "-"))
    for framework in scan.frameworks[:6]:
        topics.append(framework.lower().replace(" ", "-").replace(".", ""))
    if scan.has_tests:
        topics.append("tests")
    if scan.has_ci:
        topics.append("ci")
    if scan.has_docker:
        topics.append("docker")
    if scan.entry_points:
        topics.append("cli")
    cleaned: list[str] = []
    for topic in topics:
        value = re.sub(r"[^a-z0-9-]+", "-", topic.lower()).strip("-")
        if value and value not in cleaned:
            cleaned.append(value)
    return cleaned[:MAX_TOPICS]


def sanitize_topics(topics: list[str]) -> list[str]:
    """Normalize topics to GitHub's lowercase hyphenated format."""
    cleaned: list[str] = []
    for topic in topics or []:
        value = re.sub(r"[^a-z0-9-]+", "-", str(topic).lower().replace(" ", "-")).strip("-")
        if value and value not in cleaned:
            cleaned.append(value[:50])
        if len(cleaned) >= MAX_TOPICS:
            break
    return cleaned


def _default_description(scan: ProjectScan, repo_name: str) -> str:
    readable = repo_name.replace("-", " ").replace("_", " ").strip().title() or scan.name
    stack = list(scan.frameworks[:3]) or ([scan.primary_language] if scan.primary_language else [])
    if stack:
        return f"{readable} built with {', '.join(str(item) for item in stack)}."[:350]
    return f"{readable} — a {scan.primary_language or 'software'} project."[:350]


@dataclass(frozen=True)
class RepoMetadata:
    """Repository settings generated for a new repository."""

    name: str
    description: str
    topics: list[str]
    visibility: str = "private"
    default_branch: str = "main"
    license_key: str | None = DEFAULT_LICENSE
    license_name: str | None = LICENSE_CHOICES[DEFAULT_LICENSE]
    suggested_by: str = "rules"


def _extract_json(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(cleaned[start : end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


async def generate_metadata(scan: ProjectScan, *, use_llm: bool = True) -> RepoMetadata:
    """Generate repository metadata, using the LLM only as a refinement."""
    settings = get_settings()
    repo_name = slugify(scan.name)
    license_key = None if scan.has_license else DEFAULT_LICENSE
    base = RepoMetadata(
        name=repo_name,
        description=_default_description(scan, repo_name),
        topics=_default_topics(scan),
        license_key=license_key,
        license_name=LICENSE_CHOICES.get(license_key) if license_key else None,
        suggested_by="rules",
    )
    if not use_llm or not (settings.groq_api_key or settings.gemini_api_key):
        return base

    try:
        result = await complete(
            [
                {"role": "system", "content": _METADATA_SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(safe_scan_summary(scan.summary()), ensure_ascii=False),
                },
            ],
            temperature=0.4,
        )
    except LLMError as exc:
        logger.warning("Metadata suggestion skipped: %s", exc)
        return base

    payload = _extract_json(result.content)
    if not payload:
        logger.info("Metadata suggestion was not valid JSON; using rules")
        return base

    suggested_name = slugify(str(payload.get("name") or repo_name), fallback=repo_name)
    description = str(payload.get("description") or base.description).strip()[:350]
    topics_payload = payload.get("topics")
    topics = sanitize_topics(topics_payload) if isinstance(topics_payload, list) else base.topics
    suggested_license = payload.get("license")
    final_license = license_key
    if license_key and isinstance(suggested_license, str) and suggested_license.lower() in LICENSE_CHOICES:
        final_license = suggested_license.lower()

    return RepoMetadata(
        name=suggested_name if valid_repo_name(suggested_name) else repo_name,
        description=description or base.description,
        topics=topics or base.topics,
        license_key=final_license,
        license_name=LICENSE_CHOICES.get(final_license) if final_license else None,
        suggested_by=result.provider or "llm",
    )


def build_gitignore(scan: ProjectScan | None = None) -> str:
    """Return a defensive .gitignore covering secrets, data and common caches."""
    lines = [
        "# Secrets and local configuration",
        ".env",
        ".env.*",
        "!.env.example",
        "*.pem",
        "*.key",
        "*.p12",
        "*.pfx",
        "credentials*.json",
        "secrets*.json",
        "*.kdbx",
        "",
        "# Runtime data",
        "*.db",
        "*.sqlite",
        "*.sqlite3",
        "*.db-wal",
        "*.db-shm",
        "uploads/",
        "workspace/",
        "logs/",
        "*.log",
        "",
        "# Python",
        "__pycache__/",
        "*.py[cod]",
        ".venv/",
        "venv/",
        ".pytest_cache/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".coverage",
        "htmlcov/",
        "",
        "# Node",
        "node_modules/",
        "dist/",
        "build/",
        ".next/",
        ".nuxt/",
        ".turbo/",
        "",
        "# OS and editors",
        ".DS_Store",
        "Thumbs.db",
        ".idea/",
        ".vscode/",
    ]
    if scan:
        if scan.manifests and any(name == "go.mod" for name in scan.manifests):
            lines.extend(["", "# Go", "*.exe", "*.test"])
        if scan.manifests and any(name == "Cargo.toml" for name in scan.manifests):
            lines.extend(["", "# Rust", "target/"])
    return "\n".join(lines).rstrip() + "\n"


def merge_gitignore(existing: str, generated: str) -> str:
    """Append missing generated rules to an existing .gitignore."""
    existing_lines = existing.splitlines()
    seen = {line.strip() for line in existing_lines}
    additions = [line for line in generated.splitlines() if line.strip() and line.strip() not in seen]
    if not additions:
        return existing if existing.endswith("\n") or not existing else existing + "\n"
    prefix = existing.rstrip() + "\n\n" if existing.strip() else ""
    return prefix + "\n".join(additions) + "\n"


async def get_license_text(
    license_key: str | None,
    owner: str,
    *,
    year: int | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(text, warning)`` for a license key.

    MIT has a built-in template.  Other licenses are fetched from GitHub's
    public license API; on failure a warning is returned and no license file is
    written rather than inventing terms.
    """
    if not license_key:
        return None, None
    key = license_key.strip().lower()
    if key not in LICENSE_CHOICES:
        return None, f"Unsupported license: {license_key}"
    current_year = year or date.today().year
    owner_name = (owner or "the author").strip()[:120]
    if key == "mit":
        return MIT_TEXT.format(year=current_year, owner=owner_name), None
    if key in _LICENSE_CACHE:
        template = _LICENSE_CACHE[key]
    else:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(
                    f"https://api.github.com/licenses/{key}",
                    headers={"Accept": "application/vnd.github+json", "User-Agent": "GitPilot-AI/0.1"},
                )
            if response.status_code != 200:
                return None, f"Could not fetch the {LICENSE_CHOICES[key]} template (HTTP {response.status_code})"
            payload = response.json()
            template = payload.get("body") if isinstance(payload, dict) else None
            if not isinstance(template, str) or not template.strip():
                return None, f"The {LICENSE_CHOICES[key]} template was empty"
            _LICENSE_CACHE[key] = template
        except (httpx.HTTPError, ValueError) as exc:
            return None, f"Could not fetch the {LICENSE_CHOICES[key]} template: {type(exc).__name__}"
    text = template.replace("[year]", str(current_year)).replace("[fullname]", owner_name)
    return text, None
