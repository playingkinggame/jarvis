"""JARVIS hub: routing, mounting, direct + supervisor chat, memory, approvals."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import agent as github_agent
from backend.agent.confirmations import ConfirmationNotFound
from backend.llm import LLMResult, ToolCall
from hub import chat as hub_chat
from hub import memory, plugins
from hub.app import app


@pytest.fixture()
def client():
    with TestClient(app) as c:      # runs the lifespan of both mounted apps
        yield c


def _step(plugin, tool, ok=True, media=()):
    return {"plugin": plugin, "tool": tool, "title": tool, "ok": ok, "lines": [], "error": None, "note": None, "url": None, "media": list(media)}


@pytest.fixture()
def fake_apps(monkeypatch):
    calls = []

    async def gh(msgs, sid, project_path=None):
        calls.append(("github", msgs[-1]["content"], sid, project_path))
        return {"plugin": "github", "reply": "You have 3 repos.", "provider": "fake", "steps": [_step("github", "list_repos")], "pending": None, "suggestions": []}

    async def ig(msgs, sid, project_path=None):
        calls.append(("instagram", msgs[-1]["content"], sid, project_path))
        return {"plugin": "instagram", "reply": "Posted.", "provider": "fake", "steps": [_step("instagram", "publish_instagram", media=["/insta/media/a.jpg"])],
                "pending": None, "suggestions": ["Check insights"]}

    monkeypatch.setitem(plugins.RUNNERS, "github", gh)
    monkeypatch.setitem(plugins.RUNNERS, "instagram", ig)
    return calls


@pytest.mark.parametrize("text,last,expected", [
    ("show my github repos", None, ["github"]),
    ("send a DM to sooraj saying hi", None, ["instagram"]),
    ("post this photo on insta and open an issue about it", None, ["instagram", "github"]),
    ("hello how are you", None, []),
    ("yes", "github", ["github"]),
    ("[Attached: a.jpg (image)] post this", None, ["instagram"]),
    ("push D:\\project to github", None, ["github"]),
])
def test_routing(text, last, expected):
    assert plugins.route(text, last) == expected


@pytest.mark.parametrize("text", [
    "make a poster about World Soil Day",
    "design a flyer image for Diwali",
    "weather in Chennai tomorrow?",
    "TCS share price?",
    "latest news on ISRO",
])
def test_creative_and_live_questions_go_to_the_supervisor(text):
    assert plugins.route(text) == []


def test_route_keeps_photo_posts_off_github_when_a_project_is_attached():
    assert plugins.route("push my changes", None, True) == ["github"]
    assert plugins.route("post this photo", None, True) == ["instagram"]
    assert plugins.route("upload this folder", None, True) == ["github"]
    assert plugins.route("publish this folder as a new repo", None, True) == ["github"]
    assert plugins.route("what is the weather like", None, True) == []


def test_project_path_reaches_the_github_agent(client, monkeypatch, tmp_path):
    seen = {}

    async def fake_run_agent(messages, session_id=None, project_path=None):
        seen["project_path"] = project_path
        return SimpleNamespace(reply="Pushed.", provider="fake", tool_calls=[], pending=None)

    monkeypatch.setattr(github_agent, "run_agent", fake_run_agent)
    folder = tmp_path / "demo"
    folder.mkdir()
    r = client.post("/api/hub/chat", json={"messages": [{"role": "user", "content": "push my changes"}], "project_path": str(folder)})
    assert r.status_code == 200 and r.json()["plugin"] == "github"
    assert seen["project_path"] == str(folder)


def test_supervisor_forwards_project_path_when_it_calls_github(client, monkeypatch, tmp_path):
    seen = {}

    async def fake_complete(messages, tools=None, **kw):
        if not any(m["role"] == "tool" for m in messages):
            return LLMResult(content="", provider="fake", model="m", tool_calls=[ToolCall("1", "ask_github", {"request": "push my changes"})])
        return LLMResult(content="Pushed.", provider="fake", model="m", tool_calls=[])

    async def fake_run_agent(messages, session_id=None, project_path=None):
        seen["project_path"] = project_path
        return SimpleNamespace(reply="Pushed.", provider="fake", tool_calls=[], pending=None)

    monkeypatch.setattr(hub_chat, "complete", fake_complete)
    monkeypatch.setattr(github_agent, "run_agent", fake_run_agent)
    folder = tmp_path / "demo2"
    folder.mkdir()
    r = client.post("/api/hub/chat", json={"messages": [{"role": "user", "content": "post a photo and push my changes"}], "project_path": str(folder)}).json()
    assert r["mode"] == "supervisor"
    assert seen["project_path"] == str(folder)


def test_both_apps_are_mounted_with_working_assets(client):
    assert client.get("/").status_code == 200
    gh = client.get("/github/")
    assert gh.status_code == 200 and gh.headers["x-frame-options"] == "SAMEORIGIN"
    assert client.get("/github/css/style.css").status_code == 200
    assert client.get("/github/js/app.js").status_code == 200
    assert client.get("/github/api/health").status_code == 200
    assert client.get("/insta/").status_code == 200
    assert "providers" in client.get("/insta/api/status").json()


def test_instagram_media_urls_include_the_mount_prefix():
    from instagram import app as ig
    assert ig.features.G["MEDIA_PATH"] == "/insta/media"


def test_single_app_request_goes_straight_to_that_app(client, fake_apps):
    r = client.post("/api/hub/chat", json={"messages": [{"role": "user", "content": "show my github repos"}]}).json()
    assert r["mode"] == "direct" and r["plugin"] == "github" and r["reply"] == "You have 3 repos."
    assert [c[0] for c in fake_apps] == ["github"]


def test_multi_app_request_uses_supervisor_and_forwards_attachments(client, fake_apps, monkeypatch):
    async def fake_complete(messages, tools=None, **kw):
        if not any(m["role"] == "tool" for m in messages):
            return LLMResult(content="", provider="fake", model="m", tool_calls=[
                ToolCall("1", "ask_instagram", {"request": "post this photo"}), ToolCall("2", "ask_github", {"request": "open an issue"}),
                ToolCall("3", "remember", {"fact": "Owner posts weekly"})])
        return LLMResult(content="Done on both.\nSuggestions: Check insights | Plan next post", provider="fake", model="m", tool_calls=[])

    monkeypatch.setattr(hub_chat, "complete", fake_complete)
    text = "post this photo on insta and open a github issue\n[Attached: a.jpg (image)]"
    r = client.post("/api/hub/chat", json={"messages": [{"role": "user", "content": text}]}).json()
    assert r["mode"] == "supervisor" and r["reply"] == "Done on both."
    assert [s["plugin"] for s in r["steps"]] == ["instagram", "github"]
    assert r["suggestions"] == ["Check insights", "Plan next post"]
    assert "[Attached: a.jpg (image)]" in next(c for c in fake_apps if c[0] == "instagram")[1]
    assert any("posts weekly" in f["text"] for f in client.get("/api/hub/memory").json())


def test_history_is_saved_and_can_be_cleared(client, fake_apps):
    client.delete("/api/hub/history")
    client.post("/api/hub/chat", json={"messages": [{"role": "user", "content": "show my github repos"}]})
    rows = client.get("/api/hub/history").json()
    assert [r["role"] for r in rows] == ["user", "assistant"] and rows[1]["plugin"] == "github"
    client.delete("/api/hub/history")
    assert client.get("/api/hub/history").json() == []


def test_chat_requires_a_final_user_message(client):
    r = client.post("/api/hub/chat", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert r.status_code == 400


def test_chat_without_llm_keys_returns_503_not_a_crash(client):
    r = client.post("/api/hub/chat", json={"messages": [{"role": "user", "content": "explain what a python decorator is"}]})
    assert r.status_code == 503


def test_confirm_maps_missing_confirmation_to_404(client, monkeypatch):
    async def boom(*a, **k):
        raise ConfirmationNotFound("gone")
    monkeypatch.setattr(plugins, "confirm_github", boom)
    r = client.post("/api/hub/confirm", json={"session_id": "s", "id": "c", "approve": True})
    assert r.status_code == 404


def test_status_lists_every_app_and_marks_future_ones_as_soon(client):
    apps = {a["id"]: a for a in client.get("/api/hub/status").json()["apps"]}
    assert {"instagram", "github"} <= set(apps) and apps["linkedin"].get("soon") and apps["x"].get("soon")


def test_memory_facts_dedupe_and_forget():
    a, b = memory.add_fact("Likes short captions"), memory.add_fact("likes short captions")
    assert a == b and memory.forget("short captions") == 1


def test_tunnel_guard_blocks_everything_except_the_public_endpoints(client):
    ngrok = {"host": "abc123.ngrok-free.app"}
    assert client.post("/api/hub/chat", headers=ngrok, json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 403
    assert client.get("/insta/api/status", headers=ngrok).status_code == 403
    assert client.get("/github/api/status", headers=ngrok).status_code == 403
    assert client.get("/", headers=ngrok).status_code == 403
    # a tunnel that rewrites the Host header still gives itself away with forwarding headers
    assert client.get("/api/hub/status", headers={"x-forwarded-for": "203.0.113.9"}).status_code == 403
    # the three things that must be public still get through to their apps (404 = reached the app, file doesn't exist)
    assert client.get("/insta/media/missing.jpg", headers=ngrok).status_code == 404
    assert client.get("/insta/webhook", headers=ngrok).status_code in (403, 422)   # app-level token check, not the guard
    assert client.get("/api/hub/status").status_code == 200   # local use is unaffected


def test_tunnel_guard_blocks_the_folder_browser_and_project_endpoints(client):
    ngrok = {"host": "abc123.ngrok-free.app"}
    assert client.get("/github/api/fs/roots", headers=ngrok).status_code == 403
    assert client.get("/github/api/fs/list", headers=ngrok).status_code == 403
    assert client.post("/github/api/fs/native-dialog", headers=ngrok).status_code == 403
    assert client.get("/github/api/projects/recent", headers=ngrok).status_code == 403
    assert client.post("/github/api/projects/attach", headers=ngrok, json={"path": "C:\\"}).status_code == 403
    assert client.post("/github/api/upload", headers=ngrok, files={"file": ("p.zip", b"PK\x03\x04", "application/zip")}).status_code == 403
    assert client.get("/github/api/fs/roots").status_code == 200   # still reachable on this computer


@pytest.mark.asyncio
async def test_approving_a_multi_variant_poster_publishes_one_image(tmp_path, monkeypatch):
    """The approved card must hand the Instagram app a single file with kind "post"."""
    import io

    from PIL import Image

    from backend.creative import poster
    from backend.creative.image_providers import GeneratedImage
    from instagram import app as ig

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (20, 40, 60)).save(buffer, "PNG")
    art = buffer.getvalue()

    async def fake_brief(topic, style="", language="English"):
        return poster.normalize_brief({
            "headline": "Diwali safety first", "subline": "Keep diyas away from curtains.",
            "call_to_action": "Share this tip", "image_prompt": "Warm diyas on a doorstep",
            "palette": ["#FF9933", "#2B1A44"], "caption": "Celebrate safely.",
            "hashtags": ["#Diwali"],
        })

    async def fake_generate(*a, **k):
        return GeneratedImage(data=art, provider="fake", content_type="image/png")

    seen: dict = {}

    async def fake_publish(args):
        seen.update(args)
        return {"ok": True, "dry_run": True}

    monkeypatch.setattr(poster, "build_brief", fake_brief)
    monkeypatch.setattr(poster.image_providers, "generate", fake_generate)
    monkeypatch.setitem(ig.features.HANDLERS, "publish_instagram", fake_publish)
    poster.clear()
    try:
        draft = await poster.create_poster("Diwali safety tips", session_id="hub-multi", out_dir=tmp_path, variants=2)
        assert draft["ok"] and len(draft["files"]) == 2
        ready = await plugins.poster_approval("hub-multi")
        assert ready and ready["pending"]["id"]
        await plugins.confirm("hub-multi", ready["pending"]["id"], True, None)
        assert seen["kind"] == "post"
        assert seen["files"] == [draft["files"][0]]
        assert seen["caption"] == draft["caption"]
    finally:
        poster.clear()
