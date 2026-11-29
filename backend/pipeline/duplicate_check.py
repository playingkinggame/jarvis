"""Detect likely duplicate repositories before creating a new one."""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher

from backend.github_api import repos as repos_api
from backend.github_api.client import GitHubClient
from backend.schemas import DuplicateWarning

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "of", "to", "in", "on", "my",
    "project", "app", "application", "using", "built", "this", "that",
}
_THRESHOLD = 0.55


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def _tokens(value: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (value or "").lower())
    return {word for word in words if len(word) > 2 and word not in _STOPWORDS}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def score_repo(
    *,
    proposed_name: str,
    proposed_description: str,
    proposed_topics: list[str],
    repo: dict,
) -> tuple[float, str]:
    """Return a similarity score and short reason for one existing repo."""
    existing_name = str(repo.get("name") or "")
    if existing_name.lower() == (proposed_name or "").lower():
        return 1.0, "exact name match"

    name_score = SequenceMatcher(None, _normalize_name(proposed_name), _normalize_name(existing_name)).ratio()
    proposed_text = " ".join([proposed_description, *proposed_topics])
    existing_text = " ".join(
        [
            str(repo.get("description") or ""),
            " ".join(str(topic) for topic in repo.get("topics") or []),
            str(repo.get("language") or ""),
        ]
    )
    description_score = _jaccard(_tokens(proposed_text), _tokens(existing_text))
    combined = max(name_score, name_score * 0.6 + description_score * 0.4)
    if description_score >= 0.75:
        combined = max(combined, 0.7)
        return round(combined, 3), "similar description and topics"
    return round(combined, 3), "similar name"


async def find_duplicates(
    proposed_name: str,
    *,
    description: str = "",
    topics: list[str] | None = None,
    client: GitHubClient | None = None,
    repo_limit: int = 300,
) -> list[DuplicateWarning]:
    """Return existing repositories that look like the proposed one.

    Requires a configured token; authentication errors bubble up so the caller
    can present a clear warning instead of silently pretending none exist.
    """
    existing = await repos_api.list_repos(
        visibility="all", affiliation="owner", limit=repo_limit, client=client
    )
    ranked: list[tuple[float, str, dict]] = []
    for repo in existing:
        score, reason = score_repo(
            proposed_name=proposed_name,
            proposed_description=description,
            proposed_topics=list(topics or []),
            repo=repo,
        )
        if score >= _THRESHOLD:
            ranked.append((score, reason, repo))
    ranked.sort(key=lambda item: item[0], reverse=True)

    warnings: list[DuplicateWarning] = []
    for score, reason, repo in ranked[:5]:
        warnings.append(
            DuplicateWarning(
                full_name=str(repo.get("full_name") or ""),
                html_url=str(repo.get("html_url") or ""),
                similarity=score,
                reason=reason,
            )
        )
    return warnings


def suggest_unique_name(proposed_name: str, existing_names: list[str]) -> str:
    """Append a numeric suffix until the name is unused."""
    taken = {name.lower() for name in existing_names}
    base = (proposed_name or "project").strip("-")[:90] or "project"
    if base.lower() not in taken:
        return base
    for index in range(2, 100):
        candidate = f"{base}-{index}"
        if candidate.lower() not in taken:
            return candidate
    return f"{base}-{len(taken) + 1}"
