"""Agent tool registry tests (no network calls)."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from backend.agent.tool_registry import (
    TOOLS,
    ToolContext,
    ToolError,
    all_tools,
    execute_tool,
    get_tool,
    tool_schemas,
)


def test_registry_has_unique_named_tools():
    names = [spec.name for spec in all_tools()]
    assert len(names) == len(set(names)) == len(TOOLS)
    assert len(names) >= 50


def test_every_tool_has_description_and_schema():
    for spec in all_tools():
        assert spec.description.strip()
        assert spec.parameters.get("type") == "object"
        assert spec.risk in {"read", "write", "destructive"}
        assert callable(spec.handler)


def test_tool_schemas_are_openai_compatible():
    schemas = tool_schemas()
    assert len(schemas) == len(TOOLS)
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["name"]
        assert isinstance(schema["function"]["parameters"], dict)


def test_destructive_tools_are_marked():
    for name in ("delete_repo", "merge_pull", "publish_job", "delete_branch"):
        spec = get_tool(name)
        assert spec is not None and spec.risk == "destructive"


def test_unknown_tool_raises():
    with pytest.raises(ToolError):
        asyncio.run(execute_tool("not_a_tool", {}, ToolContext()))


def test_non_dict_arguments_raise():
    with pytest.raises(ToolError):
        asyncio.run(execute_tool("list_repos", ["bad"], ToolContext()))


def test_memory_tools_roundtrip():
    key = f"agent test {uuid.uuid4().hex[:8]}"

    async def run():
        context = ToolContext(dry_run=True)
        saved = await execute_tool("remember", {"key": key, "value": "prefers squash merges"}, context)
        assert "Remembered" in saved.summary
        listed = await execute_tool("list_memories", {"limit": 200}, context)
        assert any(item["key"] == key for item in listed.data)
        forgotten = await execute_tool("forget", {"key": key}, context)
        assert forgotten.data["deleted"] == key

    asyncio.run(run())


def test_remember_rejects_secret_value():
    async def run():
        return await execute_tool(
            "remember", {"key": "bad", "value": "ghp_" + "d" * 36}, ToolContext()
        )

    with pytest.raises(ToolError):
        asyncio.run(run())
