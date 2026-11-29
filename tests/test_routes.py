"""HTTP route tests using FastAPI's TestClient (background jobs disabled)."""

from __future__ import annotations

import os
import uuid

os.environ["BACKGROUND_JOBS"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402

config.get_settings.cache_clear()

from backend.main import app  # noqa: E402


def client() -> TestClient:
    return TestClient(app)


def test_health_and_status():
    with client() as api:
        health = api.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        status = api.get("/api/status")
        assert status.status_code == 200
        body = status.json()
        assert body["app"]
        assert isinstance(body["providers"], list)
        assert "github_token" not in str(body)


def test_security_headers_are_present():
    with client() as api:
        response = api.get("/api/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "SAMEORIGIN"
        assert response.headers["cache-control"] == "no-store"


def test_memory_crud_over_http():
    key = f"route test {uuid.uuid4().hex[:8]}"
    with client() as api:
        created = api.put("/api/memory", json={"key": key, "value": "hello"})
        assert created.status_code == 200
        assert created.json()["key"] == key

        listed = api.get("/api/memory")
        assert listed.status_code == 200
        assert any(item["key"] == key for item in listed.json())

        deleted = api.delete(f"/api/memory/{key}")
        assert deleted.status_code == 200
        assert api.delete(f"/api/memory/{key}").status_code == 404


def test_memory_rejects_secret_value():
    with client() as api:
        response = api.put("/api/memory", json={"key": "leak", "value": "ghp_" + "f" * 36})
        assert response.status_code == 400


def test_actions_and_index_stats():
    with client() as api:
        actions = api.get("/api/actions?limit=5")
        assert actions.status_code == 200
        assert {"items", "total", "limit", "offset"} <= set(actions.json())

        stats = api.get("/api/actions/stats")
        assert stats.status_code == 200
        assert "by_risk" in stats.json()

        index = api.get("/api/repos/index/stats")
        assert index.status_code == 200
        assert "total" in index.json()


def test_recent_events_and_webhook_receiver():
    with client() as api:
        recent = api.get("/api/events/recent")
        assert recent.status_code == 200

        delivery = api.post(
            "/api/webhook/github",
            json={"action": "opened", "repository": {"full_name": "octo/demo"}},
            headers={"x-github-event": "issues", "x-github-delivery": "test-1"},
        )
        assert delivery.status_code == 200
        assert delivery.json()["repo"] == "octo/demo"


def test_settings_roundtrip():
    with client() as api:
        settings = api.get("/api/settings")
        assert settings.status_code == 200
        body = settings.json()
        original = body["dry_run"]

        updated = api.patch("/api/settings", json={"dry_run": original})
        assert updated.status_code == 200
        assert updated.json()["dry_run"] == original


def test_repository_list_without_token_uses_index():
    with client() as api:
        response = api.get("/api/repos")
        assert response.status_code == 200
        assert "items" in response.json()


def test_index_clear_requires_confirmation():
    with client() as api:
        response = api.delete("/api/repos/index")
        assert response.status_code == 400


def test_static_ui_is_served():
    with client() as api:
        page = api.get("/")
        assert page.status_code == 200
        assert "GitPilot" in page.text
