"""README generation.

Only a privacy-safe structural summary (never file contents) is sent to the
model.  The deterministic template is always available and is used whenever the
LLM is unconfigured, fails, or returns something clearly unusable.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from backend.config import get_settings
from backend.llm import LLMError
from backend.llm.router import complete
from backend.pipeline.metadata_generator import RepoMetadata
from backend.pipeline.scanner import ProjectScan
from backend.pipeline.sensitive import is_sensitive_path, safe_scan_summary

logger = logging.getLogger(__name__)

_MAX_README_CHARS = 20_000

_README_SYSTEM = """You write concise, accurate README files for the owner's own software projects.
Use only facts from the supplied JSON summary. Do not invent features, badges, links,
screenshots, benchmarks or installation commands that the summary does not support.
Return GitHub-flavoured Markdown only, starting with a single "# Title" heading.
Include: short description, features/tech stack, getting started, configuration when
relevant, project structure, testing when relevant, and license. No secrets, no HTML."""


def _has_llm() -> bool:
    settings = get_settings()
    return bool(settings.groq_api_key or settings.gemini_api_key)


def _install_section(scan: ProjectScan) -> list[str]:
    manifests = set(scan.manifests)
    commands = scan.run_commands
    lines: list[str] = ["## Getting started", ""]
    if "package.json" in manifests:
        lines.extend(
            [
                "```bash",
                "npm install",
                f"npm run {next(iter([name for name in ('dev', 'start') if name in commands]), 'start')}",
                "```",
                "",
            ]
        )
    elif manifests & {"requirements.txt", "pyproject.toml", "Pipfile", "setup.py"}:
        lines.extend(
            [
                "```bash",
                "python -m venv .venv",
                "# Windows",
                ".venv\\Scripts\\activate",
                "# macOS / Linux",
                "source .venv/bin/activate",
                "pip install -r requirements.txt",
                "```",
                "",
            ]
        )
        if "start" in commands:
            lines.extend(["Run it:", "", "```bash", commands["start"], "```", ""])
    elif "go.mod" in manifests:
        lines.extend(["```bash", "go run .", "```", ""])
    elif "Cargo.toml" in manifests:
        lines.extend(["```bash", "cargo run", "```", ""])
    elif commands:
        for name, command in commands.items():
            lines.extend([f"- **{name}**: `{command}`"])
        lines.append("")
    else:
        lines.extend(["Clone the repository and open the project in your editor.", ""])
    return lines


def template_readme(scan: ProjectScan, metadata: RepoMetadata) -> str:
    """Build a deterministic README without any model call."""
    title = (metadata.name or scan.name).replace("-", " ").replace("_", " ").strip().title()
    lines: list[str] = [f"# {title}", "", metadata.description.strip() or "A software project.", ""]

    stack_notes: list[str] = []
    if scan.language_percentages:
        languages = ", ".join(
            f"{name} ({percent:g}%)" for name, percent in list(scan.language_percentages.items())[:5]
        )
        stack_notes.append(f"**Languages:** {languages}")
    if scan.frameworks:
        stack_notes.append(f"**Built with:** {', '.join(scan.frameworks[:8])}")
    if scan.has_tests:
        stack_notes.append("**Tests:** included")
    if scan.has_ci:
        stack_notes.append("**CI:** GitHub Actions")
    if scan.has_docker:
        stack_notes.append("**Containerised:** Docker")
    if metadata.topics:
        stack_notes.append("**Topics:** " + ", ".join(f"`{topic}`" for topic in metadata.topics[:10]))
    if stack_notes:
        lines.extend(["## Overview", ""] + [f"- {note}" for note in stack_notes] + [""])

    safe_top_level = [name for name in scan.top_level if not is_sensitive_path(name)]
    if safe_top_level:
        lines.extend(["## Project structure", "", "```text"])
        lines.extend(safe_top_level[:15])
        lines.extend(["```", ""])

    lines.extend(_install_section(scan))

    if scan.has_env_example:
        lines.extend(
            [
                "## Configuration",
                "",
                "Copy `.env.example` to `.env` and fill in your own values. "
                "Never commit `.env` or any credentials.",
                "",
            ]
        )

    if scan.has_tests or "test" in scan.run_commands:
        lines.extend(["## Testing", ""])
        command = scan.run_commands.get("test")
        if command:
            lines.extend(["```bash", command, "```"])
        else:
            lines.append("Run the test suite with your project's configured test command.")
        lines.append("")

    if metadata.license_name:
        lines.extend(["## License", "", f"{metadata.license_name}. See `LICENSE`.", ""])
    elif scan.has_license:
        lines.extend(["## License", "", "See the existing `LICENSE` file.", ""])

    if scan.entry_points:
        lines.extend(["## Entry points", ""] + [f"- `{entry}`" for entry in scan.entry_points] + [""])
    return "\n".join(lines).strip() + "\n"


def _clean_llm_readme(text: str, title: str) -> str | None:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    if not cleaned.startswith("#"):
        cleaned = f"# {title}\n\n{cleaned}"
    if len(cleaned) < 200 or len(cleaned) > _MAX_README_CHARS:
        return None
    if "```" in cleaned and cleaned.count("```") % 2 != 0:
        cleaned += "\n```"
    return cleaned.strip() + "\n"


async def generate_readme(
    scan: ProjectScan,
    metadata: RepoMetadata,
    *,
    use_llm: bool = True,
) -> str:
    """Generate a README, falling back to the deterministic template."""
    template = template_readme(scan, metadata)
    if not use_llm or not _has_llm():
        return template

    payload: dict[str, Any] = {
        "scan": safe_scan_summary(scan.summary()),
        "repository": {
            "name": metadata.name,
            "description": metadata.description,
            "topics": metadata.topics,
            "license": metadata.license_name,
        },
    }
    try:
        result = await complete(
            [
                {"role": "system", "content": _README_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.3,
        )
    except LLMError as exc:
        logger.warning("README generation fell back to the template: %s", exc)
        return template

    cleaned = _clean_llm_readme(result.content, metadata.name.replace("-", " ").title())
    if not cleaned:
        logger.info("README generation returned unusable text; using the template")
        return template
    return cleaned
