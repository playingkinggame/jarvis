"""Pointer mode ("show me how"): guide matching, payload shape, chat + tool paths, API."""
from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from hub import chat as hub_chat
from hub import pointer
from hub.app import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    "question, guide",
    [
        ("how do I attach a folder?", "attach_folder"),
        ("how do I attach a photo", "attach_media"),
        ("how do I upload a zip", "attach_zip"),
        ("where is the microphone button", "voice"),
        ("how do I turn on voice", "voice"),
        ("how do I mute", "mute"),
        ("how do I start a new chat", "new_chat"),
        ("how do I hide the sidebar", "sidebar"),
        ("how do I see what you remember", "activity"),
        ("how do I make you forget something", "forget"),
        ("where are my reminders", "reminders"),
        ("how do I add a reminder", "add_reminder"),
        ("how do I open instagram", "open_instagram"),
        ("how do I open github", "open_github"),
    ],
)
def test_questions_match_guides(question, guide):
    assert pointer.match(question) == guide


@pytest.mark.parametrize(
    "text",
    [
        "how do I publish my folder to github",      # work inside an app, not a button of JARVIS
        "how do I post a photo on instagram",
        "attach this to my post",                    # not a how/where question
        "what did you do today",
        "how do I export this as MP4?",              # another program: JARVIS cannot point at it
    ],
)
def test_other_requests_are_left_alone(text):
    assert pointer.match(text) is None


def test_every_guide_builds_with_known_targets():
    assert set(pointer.GUIDE_IDS) == {g["id"] for g in pointer.catalog()}
    for gid in pointer.GUIDE_IDS:
        built = pointer.build(gid)
        assert built and built["steps"] and built["title"]
        for step in built["steps"]:
            assert step["target"] in pointer.TARGETS
            assert step["selector"] == pointer.TARGETS[step["target"]][0]
            assert step["advance"] in ("click", "input", "next")
            assert step["say"].strip()
        assert pointer.intro(gid)


def test_every_selector_exists_in_the_page():
    """A guide must never ring something that is not there: every selector's id/data attribute is in index.html."""
    from pathlib import Path

    html = (Path(pointer.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    for key, (selector, _label) in pointer.TARGETS.items():
        for ident in re.findall(r"#([A-Za-z][\w-]*)", selector):
            assert f'id="{ident}"' in html, f"{key}: #{ident} missing from index.html"
        for attr, value in re.findall(r"\[(data-[a-z]+)='([^']+)'\]", selector):
            if key.startswith("nav_instagram") or key.startswith("nav_github"):
                continue   # app buttons are created from /api/hub/status at runtime
            assert f'{attr}="{value}"' in html, f"{key}: {attr}={value} missing from index.html"


def test_sidebar_targets_are_marked():
    built = pointer.build("activity")
    assert built["steps"][0]["sidebar"] is True and built["steps"][1]["sidebar"] is False


def test_unknown_guide():
    assert pointer.build("nope") is None and pointer.intro("nope") == ""


@pytest.mark.asyncio
async def test_chat_answers_with_a_pointer_and_no_model():
    res = await hub_chat.hub_chat([{"role": "user", "content": "how do I attach a folder?"}], "p1")
    assert res["mode"] == "pointer" and res["provider"] is None
    assert [s["target"] for s in res["pointer"]["steps"]] == ["attach", "attach_folder", "folder_select"]


@pytest.mark.asyncio
async def test_show_me_how_tool():
    acc = {"steps": [], "suggestions": [], "pending": None, "commitments": [], "pointer": None}
    out = await hub_chat._hub_tool("show_me_how", {"guide": "voice"}, "s", "x", acc)
    assert out["ok"] and acc["pointer"]["id"] == "voice"
    bad = await hub_chat._hub_tool("show_me_how", {"guide": "export_mp4"}, "s", "x", acc)
    assert bad["ok"] is False and "voice" in bad["available"]


def test_how_questions_select_the_pointer_tool():
    names = {t["function"]["name"] for t in hub_chat._tools_for("where is the thing I click to do that")}
    assert "show_me_how" in names


def test_api(client):
    guides = client.get("/api/hub/pointer/guides").json()
    assert {g["id"] for g in guides} == set(pointer.GUIDE_IDS)
    assert client.get("/api/hub/pointer/guides/voice").json()["steps"][0]["target"] == "mic"
    assert client.get("/api/hub/pointer/guides/nope").status_code == 404
