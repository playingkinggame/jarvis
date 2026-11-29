"""Cheap intent hints for plain-language requests.

This is deliberately not another model call: keyword scoring routes the turn to
the most relevant tools and adds a short hint to the system prompt.  The LLM
still decides which tool to call, so unusual phrasing is not blocked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "projects",
        (
            "attach", "project folder", "push my changes", "push changes", "push this",
            "what changed", "since last push", "changed since", "linked project",
            "recent project", "is this project on github", "on github yet", "detach",
            "unlink", "my changes", "local folder", "this folder",
        ),
        "The user is working with a local project attached via the folder browser. Use "
        "attach_project or project_status for fresh facts, preview_publish to plan, and "
        "push_changes/publish_project only after approval. Never create a duplicate repository "
        "when the folder is already linked, and never force-push.",
    ),
    (
        "publish",
        (
            "push", "publish", "upload", "repo for this", "create repo", "new repo",
            "make a repository", "commit", "ship", "folder", ".zip",
        ),
        "The user wants to publish local work. Scan first, then create a preview with "
        "preview_publish. Never push without an approved publish_job; report the preview "
        "job id, duplicates, sensitive files and dry-run state.",
    ),
    (
        "memory",
        (
            "what did you", "yesterday", "last week", "last push", "history",
            "remember", "already done", "explain what you", "failed this week",
            "who is", "who's", "handle", "nickname",
        ),
        "The user asks about past work. Use recorded history tools when available and "
        "cite real timestamps and links. Never invent an action that is not in the log.",
    ),
    (
        "profile",
        (
            "my profile", "followers", "following", "my account", "bio", "pinned",
            "gists", "ssh keys", "gpg", "my languages", "my stars", "my orgs",
            "my teams",
        ),
        "Use get_profile for account-level facts and list_repos for repository rows. "
        "Only state counts and links returned by the tools.",
    ),
    (
        "repos",
        (
            "which repo", "my repo", "my repos", "repositories", "do i have", "react",
            "fastapi", "login code", "stale repo", "duplicate", "delete repo",
            "delete repository", "change visibility", "make public", "make private",
            "visibility", "visible", "public", "private",
        ),
        "Search the owner's repository list/profile data before answering. For code "
        "questions, use file and directory tools on the specific repository.",
    ),
    (
        "branches",
        ("branch", "tag", "compare", "merge", "diff between"),
        "Use branch, tag and comparison tools. Merges are destructive and need approval.",
    ),
    (
        "files",
        ("read file", "show file", "directory", "commit history", "last commit", "tree"),
        "Use repository file and commit tools. Sensitive paths (.env, keys, databases) are "
        "blocked; never try to bypass that.",
    ),
)

#: A Groq request with 64 tools is large and triggers rate limits.  These
#: search + memory tools are useful on every turn and are always included.
ALWAYS_TOOL_NAMES: tuple[str, ...] = (
    "search_github",
    "recall",
    "search_actions",
    "remember",
    "list_memories",
    "who_is",
)

#: Relevant tools grouped by area.  Each list is intentionally small; the
#: selector adds the always-on group and caps the result at 12 tools.
_AREA_TOOL_NAMES: dict[str, tuple[str, ...]] = {
    "projects": (
        "attach_project",
        "project_status",
        "preview_publish",
        "publish_project",
        "push_changes",
        "scan_project",
        "check_sensitive_files",
    ),
    "publish": (
        "preview_publish",
        "publish_project",
        "push_changes",
        "publish_job",
        "scan_project",
        "check_sensitive_files",
        "suggest_publish_field",
    ),
    "memory": (
        "refresh_repo_index",
        "generate_summary",
        "list_linked_projects",
        "project_status",
    ),
    "profile": (
        "get_profile",
        "list_repos",
        "get_languages",
        "github_token_status",
        "list_linked_projects",
    ),
    "repos": (
        "list_repos",
        "get_repo",
        "list_branches",
        "list_pulls",
        "list_issues",
        "change_repo_visibility",
        "delete_repo",
    ),
    "branches": (
        "list_branches",
        "get_branch",
        "create_branch",
        "compare_branches",
        "merge_branch",
        "delete_branch",
        "merge_pull",
    ),
    "files": (
        "get_file",
        "list_directory",
        "list_commits",
        "get_commit",
        "get_tree",
        "create_or_update_file",
        "delete_file",
    ),
}

#: Ordinary chat still gets a compact, cross-area toolbox.
_GENERAL_TOOL_NAMES: tuple[str, ...] = (
    "list_repos",
    "get_repo",
    "get_profile",
    "scan_project",
    "preview_publish",
    "project_status",
    "github_token_status",
)

_MAX_TOOLS = 12

_GENERAL_NOTE = (
    "Use the available GitHub, scanning and publishing tools when they can answer the "
    "request; otherwise explain what you can do."
)


@dataclass(frozen=True)
class Intent:
    """A lightweight classification of the user's latest message."""

    kind: str
    confidence: float
    note: str


_WORD_RE = re.compile(r"[a-z0-9_]+")

#: Minimum difflib ratio for a typo such as ``visbiliet`` to count as ``visibility``.
_FUZZY_RATIO = 0.8


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _word_matches(token: str, word: str) -> bool:
    """Exact match, or a close typo for words long enough to be unambiguous."""
    if token == word:
        return True
    if len(word) < 5 or len(token) < 4:
        return False
    return SequenceMatcher(None, token, word).ratio() >= _FUZZY_RATIO


def _keyword_matches(keyword: str, lowered: str, tokens: list[str]) -> bool:
    """Match a keyword or phrase as a substring, or as adjacent fuzzy words."""
    if keyword in lowered:
        return True
    parts = _WORD_RE.findall(keyword)
    if not parts or len(tokens) < len(parts):
        return False
    for start in range(len(tokens) - len(parts) + 1):
        window = tokens[start : start + len(parts)]
        if all(_word_matches(token, part) for token, part in zip(window, parts)):
            return True
    return False


#: Tools that must be offered whenever the message mentions certain words, even
#: with typos ("visbiliet") or no area keywords at all.  Each entry is
#: ``(tool names, groups)``; every group needs one of its alternative words.
_TOOL_HINTS: tuple[tuple[tuple[str, ...], tuple[tuple[str, ...], ...]], ...] = (
    (
        ("change_repo_visibility", "get_repo"),
        (("public", "private", "visibility", "visible", "visibilty", "publicly", "privately"),),
    ),
    (
        ("delete_repo", "get_repo"),
        (("delete", "remove", "destroy", "erase"), ("repo", "repos", "repository", "repositories")),
    ),
    (
        ("delete_branch", "list_branches"),
        (("delete", "remove"), ("branch", "branches")),
    ),
    (
        ("merge_pull", "merge_branch", "list_pulls"),
        (("merge", "merged"),),
    ),
)


def hinted_tool_names(text: str) -> list[str]:
    """Return tools implied by keywords in ``text`` (typo tolerant)."""
    tokens = _tokens(text)
    if not tokens:
        return []
    names: list[str] = []
    for tools, groups in _TOOL_HINTS:
        if all(any(_word_matches(token, word) for token in tokens for word in group) for group in groups):
            for name in tools:
                if name not in names:
                    names.append(name)
    return names


def detect_intent(text: str) -> Intent:
    """Classify a message into a coarse intent with a prompt hint."""
    lowered = (text or "").lower()
    tokens = _tokens(lowered)
    best_kind = "general"
    best_score = 0
    best_note = _GENERAL_NOTE
    for kind, keywords, note in _RULES:
        score = sum(1 for keyword in keywords if _keyword_matches(keyword, lowered, tokens))
        if score > best_score:
            best_kind, best_score, best_note = kind, score, note
    confidence = min(1.0, best_score / 3) if best_score else 0.2
    return Intent(kind=best_kind, confidence=confidence, note=best_note)


_SHORT_REPLIES = frozenset(
    {
        "y",
        "yes",
        "yeah",
        "yep",
        "sure",
        "ok",
        "okay",
        "do it",
        "go ahead",
        "proceed",
        "n",
        "no",
        "nope",
        "cancel",
    }
)


def is_short_reply(text: str) -> bool:
    """Return True for confirmations such as ``yes``, ``no`` or ``do it``.

    A short reply has no useful intent words; reusing the previous turn's tool
    set avoids dropping a tool that the history still references.
    """
    normalized = " ".join((text or "").strip().lower().strip(" .,!?:;").split())
    return normalized in _SHORT_REPLIES


def select_tool_names(
    intent: str | None,
    text: str = "",
    *,
    recent_tools: tuple[str, ...] | list[str] = (),
    pending_tool: str | None = None,
    previous_tools: tuple[str, ...] | list[str] = (),
) -> list[str]:
    """Return the small, area-scoped tool set for one message.

    Search and memory tools are always present.  The area comes from the
    detected intent, with a keyword fallback so direct callers can select tools
    without running ``detect_intent`` first.  Tools referenced by recent
    history, a pending confirmation or the previous turn are mandatory: Groq
    rejects a request whose history mentions a tool missing from this list.
    """
    kind = (intent or "").strip().lower()
    if not kind or kind not in _AREA_TOOL_NAMES and kind != "general":
        kind = detect_intent(text).kind if text else "general"

    if is_short_reply(text) and previous_tools:
        base = list(previous_tools)
    else:
        # Keyword-implied tools come first so the 12-tool cap never drops them.
        base = hinted_tool_names(text)
        base.extend(ALWAYS_TOOL_NAMES)
        base.extend(_AREA_TOOL_NAMES.get(kind, _GENERAL_TOOL_NAMES))

    names: list[str] = []
    for name in [*base, *recent_tools, pending_tool or ""]:
        if name and name not in names:
            names.append(name)
    return names[:_MAX_TOOLS] if not (recent_tools or pending_tool) else names
