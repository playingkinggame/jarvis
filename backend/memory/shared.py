"""Hook registry for the one memory shared by the hub and its apps.

``backend`` must never import ``hub``: the GitHub app also runs on its own.
The hub installs its callbacks at startup (``hub/app.py``); until then every
helper here is a safe no-op, so each app keeps working standalone.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from backend.security import redact_secrets

logger = logging.getLogger(__name__)

ContextHook = Callable[[], str]
FactHook = Callable[[str], Any]
ForgetHook = Callable[[str], int]
PersonHook = Callable[[str], dict[str, Any] | None]
UpsertPersonHook = Callable[..., Any]


def _no_context() -> str:
    return ""


def _no_fact(_text: str) -> None:
    return None


def _no_forget(_query: str) -> int:
    return 0


def _no_person(_name: str) -> dict[str, Any] | None:
    return None


def _no_upsert(**_fields: Any) -> None:
    return None


_shared_context: ContextHook = _no_context
_remember_fact: FactHook = _no_fact
_forget_facts: ForgetHook = _no_forget
_find_person: PersonHook = _no_person
_upsert_person: UpsertPersonHook = _no_upsert


def register(
    *,
    shared_context: ContextHook | None = None,
    remember_fact: FactHook | None = None,
    forget_facts: ForgetHook | None = None,
    find_person: PersonHook | None = None,
    upsert_person: UpsertPersonHook | None = None,
) -> None:
    """Install the hub's callbacks. Every argument is optional and idempotent."""
    global _shared_context, _remember_fact, _forget_facts, _find_person, _upsert_person
    if shared_context is not None:
        _shared_context = shared_context
    if remember_fact is not None:
        _remember_fact = remember_fact
    if forget_facts is not None:
        _forget_facts = forget_facts
    if find_person is not None:
        _find_person = find_person
    if upsert_person is not None:
        _upsert_person = upsert_person


def reset() -> None:
    """Remove the hub callbacks (tests, or a standalone app)."""
    global _shared_context, _remember_fact, _forget_facts, _find_person, _upsert_person
    _shared_context = _no_context
    _remember_fact = _no_fact
    _forget_facts = _no_forget
    _find_person = _no_person
    _upsert_person = _no_upsert


def is_registered() -> bool:
    """True when a hub has installed its callbacks in this process."""
    return _shared_context is not _no_context


def shared_context() -> str:
    """Return a short, redacted memory block for a system prompt."""
    try:
        block = (_shared_context() or "").strip()
    except Exception:  # pragma: no cover - memory must never break a turn
        logger.debug("Shared memory context failed", exc_info=True)
        return ""
    return redact_secrets(block)


def remember_fact(text: str) -> Any:
    """Mirror one fact into the shared memory (no-op without the hub)."""
    cleaned = redact_secrets(str(text or "").strip())
    if not cleaned:
        return None
    try:
        return _remember_fact(cleaned)
    except Exception:  # pragma: no cover - the local copy stays authoritative
        logger.debug("Shared remember_fact failed", exc_info=True)
        return None


def forget_facts(query: str) -> int:
    """Delete shared facts matching ``query``; returns how many were removed."""
    cleaned = str(query or "").strip()
    if not cleaned:
        return 0
    try:
        return int(_forget_facts(cleaned) or 0)
    except Exception:  # pragma: no cover
        logger.debug("Shared forget_facts failed", exc_info=True)
        return 0


def find_person(name: str) -> dict[str, Any] | None:
    """Find a person in the shared people table (name, alias or handle)."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return None
    try:
        person = _find_person(cleaned)
    except Exception:  # pragma: no cover
        logger.debug("Shared find_person failed", exc_info=True)
        return None
    return person if isinstance(person, dict) else None


def upsert_person(**fields: Any) -> Any:
    """Create or update a shared person; no-op without the hub."""
    if not str(fields.get("name") or "").strip():
        return None
    try:
        return _upsert_person(**fields)
    except Exception:  # pragma: no cover
        logger.debug("Shared upsert_person failed", exc_info=True)
        return None
