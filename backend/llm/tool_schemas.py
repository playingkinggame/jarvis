"""Convert the internal tool registry into provider-specific tool schemas.

OpenAI/Groq expect ``{"type": "function", "function": {...}}`` entries; Gemini
expects ``functionDeclarations`` with a reduced JSON-Schema dialect.  This
module accepts registry entries (objects or dicts) so it stays decoupled from
``backend.agent.tool_registry``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_DEFAULT_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}

#: Gemini rejects several JSON-Schema keywords, so only this subset is kept.
_GEMINI_KEYS = frozenset(
    {
        "type",
        "description",
        "properties",
        "required",
        "items",
        "enum",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "nullable",
    }
)

_GEMINI_TYPES = {
    "string": "string",
    "number": "number",
    "integer": "integer",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
    "float": "number",
    "double": "number",
    "int": "integer",
    "bool": "boolean",
}

_DROP_KEYS = frozenset(
    {
        "$defs",
        "definitions",
        "$ref",
        "$schema",
        "$id",
        "additionalProperties",
        "default",
        "title",
        "examples",
    }
)


def _as_view(spec: Any) -> tuple[str, str, dict[str, Any]]:
    """Return ``(name, description, parameters)`` from a registry entry."""
    if isinstance(spec, Mapping):
        function = spec.get("function") if isinstance(spec.get("function"), Mapping) else None
        source: Mapping[str, Any] = function if function is not None else spec
        name = str(source.get("name") or "").strip()
        description = str(source.get("description") or "").strip()
        parameters = source.get("parameters") or source.get("input_schema") or {}
    else:
        name = str(getattr(spec, "name", "") or "").strip()
        description = str(getattr(spec, "description", "") or "").strip()
        parameters = (
            getattr(spec, "parameters", None)
            or getattr(spec, "input_schema", None)
            or {}
        )
    if not name:
        raise ValueError("Tool spec is missing a name")
    if not isinstance(parameters, Mapping):
        parameters = {}
    return name, description, dict(parameters)


def _parameters_or_default(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Ensure the parameters value is a usable object schema."""
    if not parameters:
        return dict(_DEFAULT_PARAMETERS)
    result = dict(parameters)
    result.setdefault("type", "object")
    if result["type"] == "object" and "properties" not in result:
        result["properties"] = {}
    return result


def build_openai_tool(spec: Any) -> dict[str, Any]:
    """Build one OpenAI chat-completions tool entry."""
    name, description, parameters = _as_view(spec)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _parameters_or_default(parameters),
        },
    }


def to_openai_tools(specs: Iterable[Any]) -> list[dict[str, Any]]:
    """Convert a registry iterable into OpenAI-style tool schemas."""
    return [build_openai_tool(spec) for spec in specs]


def _resolve_ref(ref: str, root: Mapping[str, Any], seen: frozenset[str]) -> Mapping[str, Any] | None:
    """Resolve a local ``#/...`` JSON pointer, avoiding recursive loops."""
    if not ref.startswith("#/") or ref in seen:
        return None
    node: Any = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, Mapping) else None


def _is_null_schema(schema: Any) -> bool:
    """Return True for an explicit JSON-Schema ``null`` variant."""
    if not isinstance(schema, Mapping):
        return False
    if schema.get("type") == "null":
        return True
    any_of = schema.get("anyOf")
    return isinstance(any_of, list) and len(any_of) == 1 and _is_null_schema(any_of[0])


def _non_null_variants(value: Any) -> list[Mapping[str, Any]]:
    """Return non-null subschemas from ``anyOf``/``oneOf`` constructs."""
    variants = value if isinstance(value, list) else []
    return [item for item in variants if isinstance(item, Mapping) and not _is_null_schema(item)]


def _normalise_type(value: Any) -> str | None:
    """Return one Gemini-supported type name from a scalar or type list."""
    if isinstance(value, (list, tuple)):
        choices = [str(item).lower() for item in value if str(item).lower() != "null"]
        value = choices[0] if choices else "string"
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "null":
        return "string"
    return _GEMINI_TYPES.get(text)


def _clean_gemini_schema(
    value: Any,
    *,
    root: Mapping[str, Any],
    seen: frozenset[str] = frozenset(),
) -> Any:
    """Recursively keep only keywords Gemini's schema parser accepts."""
    if isinstance(value, list):
        return [_clean_gemini_schema(item, root=root, seen=seen) for item in value]
    if not isinstance(value, Mapping):
        return value

    # Flatten nullable unions before filtering, otherwise the whole property
    # would disappear after ``anyOf`` is removed.
    if "$ref" in value:
        ref = str(value["$ref"])
        resolved = _resolve_ref(ref, root, seen)
        if resolved is not None:
            merged = dict(resolved)
            merged.update({key: item for key, item in value.items() if key != "$ref"})
            return _clean_gemini_schema(merged, root=root, seen=seen | {ref})
        value = {key: item for key, item in value.items() if key != "$ref"}

    variants: list[Mapping[str, Any]] = []
    for key in ("anyOf", "oneOf"):
        if isinstance(value.get(key), list):
            variants = _non_null_variants(value[key])
            break
    if variants:
        base = _clean_gemini_schema(variants[0], root=root, seen=seen)
        if isinstance(base, dict):
            for key, item in value.items():
                if key not in {"anyOf", "oneOf"}:
                    cleaned = _clean_gemini_schema(item, root=root, seen=seen)
                    if key in _GEMINI_KEYS:
                        base[key] = cleaned
            return base

    cleaned: dict[str, Any] = {}
    for key, item in value.items():
        if key in {"anyOf", "oneOf"} or key in _DROP_KEYS or key not in _GEMINI_KEYS:
            continue
        if key == "type":
            normalised = _normalise_type(item)
            if normalised:
                cleaned[key] = normalised
            continue
        if key == "properties" and isinstance(item, Mapping):
            properties: dict[str, Any] = {}
            for name, schema in item.items():
                child = _clean_gemini_schema(schema, root=root, seen=seen)
                properties[str(name)] = child if isinstance(child, dict) and child else {"type": "string"}
            cleaned[key] = properties
            continue
        if key == "required" and isinstance(item, (list, tuple)):
            cleaned[key] = [str(name) for name in item]
            continue
        if key == "enum" and isinstance(item, (list, tuple)):
            values = [entry for entry in item if entry is not None]
            if values:
                cleaned[key] = values
            continue
        cleaned[key] = _clean_gemini_schema(item, root=root, seen=seen)

    # A property left with only a description is invalid for Gemini.
    if not cleaned.get("type") and not cleaned.get("properties"):
        if isinstance(value, Mapping) and any(key in value for key in ("type", "properties", "items")):
            cleaned.setdefault("type", "string")
    # Nested objects (for example a free-form ``inputs`` map) still need a
    # properties object after ``additionalProperties`` is removed.
    if cleaned.get("type") == "object" and not isinstance(cleaned.get("properties"), dict):
        cleaned["properties"] = {}
    # Gemini rejects an array without items.
    if cleaned.get("type") == "array" and not isinstance(cleaned.get("items"), dict):
        cleaned["items"] = {"type": "string"}
    if isinstance(cleaned.get("required"), list):
        properties = cleaned.get("properties")
        names = properties if isinstance(properties, dict) else {}
        cleaned["required"] = [name for name in cleaned["required"] if name in names]
        if not cleaned["required"]:
            cleaned.pop("required")
    return cleaned


_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]")


def gemini_name(name: str) -> str:
    """Return a function name Gemini accepts (``[A-Za-z_][A-Za-z0-9_.-]{0,63}``)."""
    cleaned = _NAME_RE.sub("_", str(name or "").strip())[:64]
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = "tool_" + cleaned
    return cleaned[:64]


def sanitize_gemini_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return a Gemini-compatible parameter schema."""
    root = dict(schema)
    cleaned = _clean_gemini_schema(root, root=root)
    if not isinstance(cleaned, dict) or not cleaned:
        return dict(_DEFAULT_PARAMETERS)
    cleaned.setdefault("type", "object")
    if cleaned.get("type") == "object":
        properties = cleaned.get("properties")
        if not isinstance(properties, dict):
            properties = {}
        cleaned["properties"] = properties
        required = cleaned.get("required")
        if isinstance(required, list):
            cleaned["required"] = [name for name in required if name in properties]
            if not cleaned["required"]:
                cleaned.pop("required")
    return cleaned


def build_gemini_declaration(spec: Any) -> dict[str, Any]:
    """Build one Gemini ``functionDeclarations`` entry."""
    name, description, parameters = _as_view(spec)
    declaration: dict[str, Any] = {"name": gemini_name(name), "description": description}
    cleaned = sanitize_gemini_schema(_parameters_or_default(parameters))
    # A tool with no arguments omits ``parameters`` entirely.
    if cleaned.get("properties") or cleaned.get("required"):
        declaration["parameters"] = cleaned
    return declaration


def to_gemini_tools(specs: Iterable[Any]) -> list[dict[str, Any]]:
    """Convert a registry iterable into Gemini ``tools`` blocks."""
    declarations = [build_gemini_declaration(spec) for spec in specs]
    if not declarations:
        return []
    return [{"functionDeclarations": declarations}]
