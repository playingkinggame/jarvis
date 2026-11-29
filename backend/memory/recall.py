"""Cross-source recall for the assistant and Memory page."""

from __future__ import annotations

from typing import Any

from backend.memory import action_log, repo_index, store
from backend.pipeline import project_links


def _linked_projects(query: str, limit: int) -> list[dict[str, Any]]:
    """Match linked local folders by name, path or repository."""
    needle = (query or "").strip().lower()
    matches: list[dict[str, Any]] = []
    for link in project_links.list_links(limit=200):
        haystack = " ".join(
            [link["name"], link["local_path"], link["full_name"], link["branch"]]
        ).lower()
        if needle and needle not in haystack:
            continue
        matches.append(link)
        if len(matches) >= limit:
            break
    return matches


def search(query: str, *, limit: int = 20) -> dict[str, Any]:
    """Search memories, action history, indexed repositories and project links."""
    cleaned = (query or "").strip()
    limit = max(1, min(100, limit))
    actions, total = action_log.list_actions(limit=limit, query=cleaned or None)
    memories = [
        item
        for item in store.list_memories(limit=200)
        if not cleaned
        or cleaned.lower() in item["key"].lower()
        or cleaned.lower() in item["value"].lower()
    ][:limit]
    repositories = repo_index.search_index(cleaned, limit=limit)
    linked = _linked_projects(cleaned, limit)
    return {
        "query": cleaned,
        "actions": actions,
        "action_total": total,
        "memories": memories,
        "repositories": repositories,
        "linked_projects": linked,
        "summary": _summary(cleaned, actions, memories, repositories, linked),
    }


def _summary(
    query: str,
    actions: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    repositories: list[dict[str, Any]],
    linked: list[dict[str, Any]],
) -> str:
    parts = [
        f"{len(actions)} action(s)",
        f"{len(memories)} memory entr{'y' if len(memories) == 1 else 'ies'}",
        f"{len(repositories)} indexed repo(s)",
        f"{len(linked)} linked project(s)",
    ]
    prefix = f"Found {', '.join(parts)}"
    return f"{prefix} for '{query}'." if query else f"{prefix}."


def build_context(query: str = "", *, limit: int = 12) -> str:
    """Build a compact text block for the assistant system prompt."""
    results = search(query, limit=limit)
    lines: list[str] = []
    if results["memories"]:
        lines.append("Owner memory:")
        for item in results["memories"][:limit]:
            lines.append(f"- {item['key']}: {item['value'][:500]}")
    if results["actions"]:
        lines.append("Matching actions:")
        for item in results["actions"][:limit]:
            outcome = "ok" if item["success"] else "failed"
            lines.append(
                f"- {item['tool_name']} ({outcome}, {item['created_at']}): "
                f"{item['result_summary'][:300]}"
            )
    if results["repositories"]:
        lines.append("Indexed repositories:")
        for item in results["repositories"][:limit]:
            lines.append(
                f"- {item['repo_full_name']}: {item['description'][:240]} "
                f"[{item['language'] or 'unknown'}]"
            )
    if results.get("linked_projects"):
        lines.append("Linked local projects:")
        for item in results["linked_projects"][:limit]:
            lines.append(
                f"- {item['name']} ({item['local_path']}) -> {item['full_name']} "
                f"[{item['branch']}], last push {item['last_push_at'] or 'never'}"
            )
    return "\n".join(lines)[:12000]
