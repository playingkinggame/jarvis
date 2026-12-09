"""Test isolation: temporary database, empty credentials, no shared clients.

The suite must pass in a clean CI checkout with no ``.env``, no ``data/``
database and no API keys.  The database is therefore created under a temporary
folder for the whole session, and every test gets empty GitHub/LLM credentials
plus a fresh process-wide GitHub client.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Set before importing backend.config: backend.db reads this when it creates
# the engine during test collection.
_TEST_ROOT = Path(tempfile.mkdtemp(prefix="gitpilot-test-db-"))
os.environ["GITPILOT_DB_PATH"] = str(_TEST_ROOT / "gitpilot.db")
os.environ["JARVIS_DB_PATH"] = str(_TEST_ROOT / "jarvis.db")        # hub memory
os.environ["INSTA_DATA_DIR"] = str(_TEST_ROOT / "instagram")          # Instagram json files + uploads

from backend import config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def initialize_test_environment():
    """Create runtime folders and schema, then remove the temp database."""
    config.ensure_directories()
    from backend.db import engine, init_db

    init_db()
    yield
    engine.dispose()
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)


@pytest.fixture(autouse=True)
def isolate_external_clients(monkeypatch):
    """Force offline settings and reset the shared GitHub client per test."""
    settings = config.get_settings()
    for attribute in ("github_token", "groq_api_key", "gemini_api_key", "nvidia_api_key", "ollama_model"):
        monkeypatch.setattr(settings, attribute, "", raising=False)

    # The suite never needs the network: inspect_project may request a fetch
    # when a test sets a fake token, so make that a no-op.
    from backend.pipeline import gitops

    monkeypatch.setattr(gitops, "fetch", lambda *args, **kwargs: None)

    from backend.github_api import client as github_client

    previous = github_client._client
    github_client._client = None
    if previous is not None:
        try:
            asyncio.run(previous.close())
        except Exception:
            # A client created on another loop cannot be closed here; dropping
            # the reference is enough for test isolation.
            pass

    yield

    current = github_client._client
    github_client._client = None
    if current is not None:
        try:
            asyncio.run(current.close())
        except Exception:
            pass
