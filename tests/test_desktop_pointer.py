"""Desktop pointer: answer parsing, geometry, the step loop, input waiting, Gemini calls, hub wiring."""
from __future__ import annotations

import base64
import json
import os
import subprocess

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from desktop_pointer import core, status as dp_status
from desktop_pointer.core import Shot, Step, VisionError
from desktop_pointer.inputs import PollingInputs
from desktop_pointer.screen import encode
from desktop_pointer.vision import GeminiVision, build_payload
from desktop_pointer.winapi import VK_ESCAPE, VK_RETURN, VK_RIGHT
from hub import chat as hub_chat
from hub import desktop
from hub.app import app

SHOT = Shot(b"jpeg-bytes", 1920, 1080)
BLACK = Shot(b"black", 1920, 1080, blank=True)


@pytest.fixture(autouse=True)
def _own_consent_file(tmp_path, monkeypatch):
    """Never read or write the real data/desktop-pointer-consent.json."""
    monkeypatch.setattr(desktop, "CONSENT_PATH", tmp_path / "consent.json")


# ------------------------------------------------------------------ parsing
def test_parse_box_thousandths_and_fractions():
    assert core.parse_box([100, 200, 300, 400]) == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert core.parse_box([0.1, 0.2, 0.3, 0.4]) == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert core.parse_box([300, 400, 100, 200]) == pytest.approx((0.1, 0.2, 0.3, 0.4))   # swapped corners
    assert core.parse_box([-50, 0, 2000, 1000]) == pytest.approx((0.0, 0.0, 1.0, 1.0))   # clamped


@pytest.mark.parametrize("bad", [None, [], [1, 2, 3], "x", [1, 2, 3, "a"], [5, 5, 5, 5], [0, 0, 0, 100], [float("nan")] * 4])
def test_parse_box_rejects_junk(bad):
    assert core.parse_box(bad) is None


def test_parse_step_point():
    step = core.parse_step('{"state":"point","say":"Click the plus button.","action":"click","box_2d":[10,900,40,940]}')
    assert step.state == "point" and step.action == "click" and step.box == pytest.approx((0.01, 0.9, 0.04, 0.94))


def test_parse_step_fenced_and_listed():
    text = '```json\n[{"state":"done","say":"All set."}]\n```'
    assert core.parse_step(text) == Step("done", "All set.", "click", None)


def test_point_without_a_box_becomes_cannot():
    step = core.parse_step('{"state":"point","say":"Click Export."}')
    assert step.state == "cannot" and step.box is None


def test_box_without_state_is_still_a_point():
    assert core.parse_step('{"say":"Click it.","box_2d":[1,2,30,40]}').state == "point"


def test_say_is_shortened_and_unknown_action_defaults_to_click():
    long = " ".join(["word"] * 60)
    step = core.parse_step(json.dumps({"state": "point", "say": long, "action": "teleport", "box_2d": [1, 2, 30, 40]}))
    assert len(step.say.split()) <= core.MAX_SAY_WORDS and step.action == "click"


@pytest.mark.parametrize("junk", ["", "not json", "[]", "42", '{"state":"banana"}'])
def test_parse_step_rejects_junk(junk):
    with pytest.raises(VisionError):
        core.parse_step(junk)


# ------------------------------------------------------------------ geometry
def test_to_pixels_pads_and_stays_on_screen():
    assert core.to_pixels((0.5, 0.5, 0.52, 0.52), 1000, 1000, pad=6, min_size=22) == (493, 493, 527, 527)   # 20px box grows to the 22px minimum, then +6px each side
    x1, y1, x2, y2 = core.to_pixels((0.0, 0.0, 0.01, 0.01), 1000, 1000)
    assert (x1, y1) == (0, 0) and x2 > 0 and y2 > 0
    x1, y1, x2, y2 = core.to_pixels((0.99, 0.99, 1.0, 1.0), 1000, 1000)
    assert x2 <= 999 and y2 <= 999


def test_tiny_box_grows_to_a_clickable_ring():
    x1, y1, x2, y2 = core.to_pixels((0.5, 0.5, 0.5005, 0.5005), 2000, 2000, pad=0, min_size=22)
    assert x2 - x1 >= 22 and y2 - y1 >= 22


def test_box_too_big():
    assert core.box_too_big((0.0, 0.0, 1.0, 1.0)) and not core.box_too_big((0.1, 0.1, 0.15, 0.2))


@pytest.mark.parametrize("rect", [(900, 20, 960, 60), (20, 650, 300, 710), (1100, 300, 1270, 340), (5, 5, 40, 30), (400, 100, 800, 700)])
def test_caption_always_on_screen(rect):
    left, top = core.place_caption(rect, 360, 100, 1280, 720)
    assert 0 <= left and left + 360 <= 1280 and 0 <= top and top + 100 <= 720


def test_caption_goes_below_then_flips_above():
    assert core.place_caption((900, 20, 960, 60), 360, 100, 1280, 720)[1] > 60
    assert core.place_caption((20, 650, 300, 710), 360, 100, 1280, 720)[1] < 650


def test_inside_has_a_margin():
    assert core.inside((100, 100, 200, 200), 205, 150) and not core.inside((100, 100, 200, 200), 260, 150)


# ------------------------------------------------------------------ the loop (all fakes)
class FakeScreen:
    def __init__(self):
        self.captures = 0

    def capture(self):
        self.captures += 1
        return SHOT


class FakeVision:
    def __init__(self, *steps):
        self.steps, self.calls = list(steps), []

    def next_step(self, task, history, shot, hint=""):
        self.calls.append((task, list(history), hint))
        item = self.steps.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeOverlay:
    def __init__(self):
        self.events = []

    def show(self, rect, say, label):
        self.events.append(("show", rect, say, label))

    def message(self, text):
        self.events.append(("message", text))

    def hide(self):
        self.events.append(("hide",))


class FakeInputs:
    def __init__(self, *outcomes):
        self.outcomes, self.waits = list(outcomes), []

    def wait(self, rect, action, timeout):
        self.waits.append((rect, action, timeout))
        return self.outcomes.pop(0)


class FakeSpeaker:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)


def point(say, box=(0.1, 0.1, 0.15, 0.2), action="click"):
    return Step("point", say, action, box)


def guide(vision, inputs, **kw):
    parts = dict(screen=FakeScreen(), overlay=FakeOverlay(), speaker=FakeSpeaker(), status=None)
    parts.update(kw)
    outcome = core.run_guide("new tab in chrome", vision=vision, inputs=inputs, sleep=lambda s: None, **parts)
    return outcome, parts


def test_happy_path_three_steps_and_history_grows():
    vision = FakeVision(point("Click the plus."), point("Click New tab.", (0.3, 0.3, 0.35, 0.4)), Step("done", "Your new tab is open."))
    outcome, parts = guide(vision, FakeInputs("hit", "hit"))
    assert outcome == "done"
    assert [c[1] for c in vision.calls] == [[], ["Click the plus."], ["Click the plus.", "Click New tab."]]
    assert parts["speaker"].said == ["Click the plus.", "Click New tab.", "Your new tab is open."]
    assert parts["screen"].captures == 3
    shows = [e for e in parts["overlay"].events if e[0] == "show"]
    assert [e[3] for e in shows] == ["Step 1", "Step 2"]


def test_ring_is_hidden_before_every_screenshot():
    parts_events = []

    class Probe(FakeScreen):
        def capture(self):
            parts_events.append(overlay.events[-1])
            return super().capture()

    overlay = FakeOverlay()
    guide(FakeVision(point("a"), Step("done", "ok")), FakeInputs("hit"), screen=Probe(), overlay=overlay)
    assert all(e == ("hide",) for e in parts_events)


def test_rect_is_scaled_to_real_screen_pixels():
    vision = FakeVision(point("Click it.", (0.5, 0.5, 0.52, 0.52)), Step("done", "ok"))
    _, parts = guide(vision, FakeInputs("hit"))
    shown = next(e for e in parts["overlay"].events if e[0] == "show")
    assert shown[1] == core.to_pixels((0.5, 0.5, 0.52, 0.52), 1920, 1080)


def test_esc_stops_and_clears_the_ring():
    outcome, parts = guide(FakeVision(point("a")), FakeInputs("esc"))
    assert outcome == "stopped" and parts["overlay"].events[-1] == ("hide",)


def test_timeout_ends_politely():
    outcome, parts = guide(FakeVision(point("a")), FakeInputs("timeout"))
    assert outcome == "timeout" and "Still there" in parts["overlay"].events[-1][1]


def test_cannot_is_spoken_and_nothing_is_drawn():
    outcome, parts = guide(FakeVision(Step("cannot", "Open Chrome first.")), FakeInputs())
    assert outcome == "cannot" and parts["speaker"].said == ["Open Chrome first."]
    assert not [e for e in parts["overlay"].events if e[0] == "show"]


def test_vision_error_is_shown_not_raised():
    outcome, parts = guide(FakeVision(VisionError("Gemini is busy right now. Try again in a moment.")), FakeInputs())
    assert outcome == "error" and "busy" in parts["overlay"].events[-1][1]


def test_screen_capture_failure_is_handled():
    class Broken:
        def capture(self):
            raise OSError("no display")

    outcome, _ = guide(FakeVision(), FakeInputs(), screen=Broken())
    assert outcome == "error"


def test_whole_window_box_is_asked_again_with_a_hint():
    vision = FakeVision(point("a", (0.0, 0.0, 1.0, 1.0)), point("Click the plus.", (0.1, 0.1, 0.15, 0.2)), Step("done", "ok"))
    outcome, _ = guide(vision, FakeInputs("hit"))
    assert outcome == "done" and "too much" in vision.calls[1][2]


def test_still_too_big_after_the_retry_gives_up_gracefully():
    big = point("a", (0.0, 0.0, 1.0, 1.0))
    outcome, parts = guide(FakeVision(big, big), FakeInputs())
    assert outcome == "cannot" and not [e for e in parts["overlay"].events if e[0] == "show"]


def test_same_ring_over_and_over_is_stopped():
    same = point("Click the plus.")
    outcome, parts = guide(FakeVision(same, same, same, same), FakeInputs("hit", "hit", "hit"))
    assert outcome == "cannot" and "doesn't seem to change" in parts["overlay"].events[-1][1]


def test_max_steps():
    steps = [point(f"Click {i}.", (0.1 + i * 0.05, 0.1, 0.12 + i * 0.05, 0.2)) for i in range(5)]
    outcome, _ = guide(FakeVision(*steps), FakeInputs("hit", "hit", "hit"), max_steps=3)
    assert outcome == "max_steps"


def test_status_reports_progress():
    seen = []
    guide(FakeVision(point("Click it."), Step("done", "ok")), FakeInputs("hit"),
          status=lambda state, step=0, say="", message="": seen.append((state, step, say)))
    assert [s[0] for s in seen] == ["looking", "pointing", "looking", "done"]
    assert seen[1] == ("pointing", 1, "Click it.")


# ------------------------------------------------------------------ waiting for the person
class FakeDevice:
    """A scripted mouse and keyboard.  Each ``frame`` is (left_down, (x, y), keys) for one poll."""

    def __init__(self, frames, initial=(False, (0, 0), frozenset())):
        self.frames, self.now = list(frames), initial

    def _step(self):
        if self.frames:
            self.now = self.frames.pop(0)

    def left_down(self):
        return self.now[0]

    def cursor(self):
        return self.now[1]

    def keys_down(self):
        return set(self.now[2])


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def waiter(frames, initial=(False, (0, 0), frozenset()), **kw):
    device, clock = FakeDevice(frames, initial), Clock()
    real_sleep = clock.sleep
    clock.sleep = lambda s: (real_sleep(s), device._step())[0]
    return PollingInputs(device, clock=clock, sleep=clock.sleep, **kw)


RECT = (100, 100, 200, 160)
INSIDE, OUTSIDE = (150, 130), (600, 600)


def test_click_inside_ring_is_a_hit():
    w = waiter([(False, INSIDE, frozenset()), (True, INSIDE, frozenset())])
    assert w.wait(RECT, "click", 5) == "hit"


def test_click_elsewhere_is_ignored_until_timeout():
    w = waiter([(True, OUTSIDE, frozenset()), (False, OUTSIDE, frozenset())] * 3)
    assert w.wait(RECT, "click", 1) == "timeout"


def test_a_button_already_held_does_not_count():
    w = waiter([(True, INSIDE, frozenset())] * 5, initial=(True, INSIDE, frozenset()))
    assert w.wait(RECT, "click", 0.2) == "timeout"


def test_esc_stops():
    w = waiter([(False, INSIDE, frozenset({VK_ESCAPE}))])
    assert w.wait(RECT, "click", 5) == "esc"


def test_esc_already_held_is_ignored():
    w = waiter([(False, INSIDE, frozenset({VK_ESCAPE}))] * 5, initial=(False, INSIDE, frozenset({VK_ESCAPE})))
    assert w.wait(RECT, "click", 0.2) == "timeout"


def test_info_step_advances_on_enter_or_right_arrow():
    assert waiter([(False, OUTSIDE, frozenset({VK_RETURN}))]).wait(RECT, "info", 5) == "next"
    assert waiter([(False, OUTSIDE, frozenset({VK_RIGHT}))]).wait(RECT, "info", 5) == "next"


def test_type_step_waits_for_typing_to_pause():
    frames = [(False, INSIDE, frozenset({0x41})), (False, INSIDE, frozenset())] + [(False, INSIDE, frozenset())] * 400
    assert waiter(frames, idle_after_typing=0.5).wait(RECT, "type", 30) == "hit"


def test_type_step_is_not_finished_by_the_click_alone():
    frames = [(False, INSIDE, frozenset()), (True, INSIDE, frozenset())] + [(False, INSIDE, frozenset())] * 20
    assert waiter(frames).wait(RECT, "type", 0.3) == "timeout"


def test_type_step_enter_finishes_and_modifiers_are_not_typing():
    assert waiter([(False, INSIDE, frozenset({VK_RETURN}))]).wait(RECT, "type", 5) == "next"
    frames = [(False, INSIDE, frozenset({0x10}))] + [(False, INSIDE, frozenset({0x10}))] * 10
    assert waiter(frames, idle_after_typing=0.05).wait(RECT, "type", 0.3) == "timeout"


# ------------------------------------------------------------------ Gemini
def vision_with(handler, models=("gemini-main", "gemini-lite")):
    sleeps = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiVision("KEY123", list(models), client=client, sleep=sleeps.append), sleeps


def gemini_ok(text):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})


POINT_JSON = '{"state":"point","say":"Click the plus.","action":"click","box_2d":[10,900,40,940]}'


def test_request_has_image_schema_key_header_and_goal():
    seen = {}

    def handler(request):
        seen["url"], seen["headers"], seen["body"] = str(request.url), request.headers, json.loads(request.content)
        return gemini_ok(POINT_JSON)

    v, _ = vision_with(handler)
    step = v.next_step("new tab in chrome", ["Opened it."], SHOT)
    body = seen["body"]
    assert step.state == "point" and step.box == pytest.approx((0.01, 0.9, 0.04, 0.94))
    assert seen["url"].endswith("/models/gemini-main:generateContent")
    assert seen["headers"]["x-goog-api-key"] == "KEY123" and "KEY123" not in seen["url"]
    part = body["contents"][0]["parts"][1]["inline_data"]
    assert part["mime_type"] == "image/jpeg" and base64.b64decode(part["data"]) == SHOT.jpeg
    assert "new tab in chrome" in body["systemInstruction"]["parts"][0]["text"]
    assert "1. Opened it." in body["contents"][0]["parts"][0]["text"]
    cfg = body["generationConfig"]
    assert cfg["responseMimeType"] == "application/json" and cfg["responseSchema"]["required"] == ["state", "say"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "low"}


def test_overloaded_model_is_retried_then_the_fallback_answers():
    urls = []

    def handler(request):
        urls.append(str(request.url).split("/models/")[1].split(":")[0])
        return httpx.Response(503, json={"error": {"message": "high demand"}}) if "main" in urls[-1] else gemini_ok(POINT_JSON)

    v, sleeps = vision_with(handler)
    assert v.next_step("t", [], SHOT).state == "point"
    assert urls == ["gemini-main", "gemini-main", "gemini-lite"] and sleeps == [1.2]


def test_everything_busy_gives_a_clear_error():
    v, _ = vision_with(lambda r: httpx.Response(503, json={}))
    with pytest.raises(VisionError, match="busy"):
        v.next_step("t", [], SHOT)


def test_bad_key_fails_at_once():
    calls = []
    v, _ = vision_with(lambda r: (calls.append(1), httpx.Response(403, json={"error": {"message": "denied"}}))[1])
    with pytest.raises(VisionError, match="API key"):
        v.next_step("t", [], SHOT)
    assert len(calls) == 1


def test_thinking_level_is_dropped_when_the_model_rejects_it():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content)["generationConfig"])
        if "thinkingConfig" in bodies[-1]:
            return httpx.Response(400, json={"error": {"message": "Thinking level is not supported"}})
        return gemini_ok(POINT_JSON)

    v, _ = vision_with(handler)
    assert v.next_step("t", [], SHOT).state == "point" and "thinkingConfig" not in bodies[-1]


def test_unparseable_answer_gets_one_retry():
    answers = iter(["nonsense", POINT_JSON])
    v, _ = vision_with(lambda r: gemini_ok(next(answers)))
    assert v.next_step("t", [], SHOT).state == "point"


def test_blocked_prompt_and_missing_key():
    v, _ = vision_with(lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(VisionError, match="declined"):
        v.next_step("t", [], SHOT)
    with pytest.raises(VisionError, match="GEMINI_API_KEY"):
        GeminiVision("", ["m"])


def test_payload_task_with_braces_is_safe():
    payload = build_payload("make {a} {b} list", [], SHOT)
    assert "make {a} {b} list" in payload["systemInstruction"]["parts"][0]["text"]


# ------------------------------------------------------------------ screenshot + status
def test_encode_shrinks_but_keeps_the_real_size():
    shot = encode(Image.new("RGB", (3840, 2160), "white"), max_side=1568)
    assert (shot.width, shot.height) == (3840, 2160)
    from io import BytesIO

    assert max(Image.open(BytesIO(shot.jpeg)).size) == 1568 and shot.jpeg[:2] == b"\xff\xd8"


def test_status_file_roundtrip(tmp_path):
    path = tmp_path / "s.json"
    writer = dp_status.StatusFile(path, "new tab")
    writer("pointing", step=2, say="Click it.")
    data = dp_status.read(path)
    assert data["state"] == "pointing" and data["step"] == 2 and data["say"] == "Click it." and data["task"] == "new tab"
    assert dp_status.read(tmp_path / "missing.json") is None


# ------------------------------------------------------------------ the hub decides when to use it
@pytest.mark.parametrize(
    "text, kind",
    [
        ("How to create a new tab in Chrome?", "app"),
        ("how do I export as mp4 in premiere pro", "app"),
        ("Jarvis, how do I bold text in Word?", "app"),
        ("where is the share button in Google Docs", "app"),
        ("show me how to turn on dark mode on my screen", "screen"),
        ("where do I click to save this", "screen"),
        ("how do I do this right here", "screen"),
        ("how do I attach a folder?", None),
        ("how do I export as MP4?", None),
        ("how do I say a word in French", None),
        ("what is the weather in Chennai", None),
        ("I opened chrome", None),
    ],
)
def test_classify(text, kind):
    assert desktop.classify(text) == kind


def test_clean_task_drops_the_name():
    assert desktop.clean_task("Jarvis, how do I open a new tab in Chrome?") == "how do I open a new tab in Chrome?"


@pytest.fixture()
def fake_available(monkeypatch):
    monkeypatch.setattr(desktop, "availability", lambda: (True, ""))


@pytest.mark.asyncio
async def test_chat_offers_the_screen_pointer_without_a_model(fake_available):
    res = await hub_chat.hub_chat([{"role": "user", "content": "How to create a new tab in Chrome?"}], "dp1")
    assert res["mode"] == "desktop_pointer" and res["provider"] is None
    assert res["desktop_pointer"] == {"task": "How to create a new tab in Chrome?"} and "Allow" in res["reply"]


@pytest.mark.asyncio
async def test_jarvis_own_buttons_still_use_the_free_in_page_ring(fake_available):
    res = await hub_chat.hub_chat([{"role": "user", "content": "how do I attach a folder on my screen?"}], "dp2")
    assert res["mode"] == "pointer"


@pytest.mark.asyncio
async def test_missing_key_is_explained_and_other_os_falls_through(monkeypatch):
    monkeypatch.setattr(desktop, "availability", lambda: (False, "Pointing at other programs needs GEMINI_API_KEY in your .env file."))
    res = await hub_chat.hub_chat([{"role": "user", "content": "how do I open a new tab in Chrome?"}], "dp3")
    assert res["mode"] == "desktop_pointer" and "GEMINI_API_KEY" in res["reply"] and "desktop_pointer" not in res


# ------------------------------------------------------------------ API
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop, "STATUS_PATH", tmp_path / "status.json")
    monkeypatch.setattr(desktop, "LOG_PATH", tmp_path / "dp.log")
    monkeypatch.setattr(desktop, "_proc", None)
    with TestClient(app) as c:
        yield c
    desktop.stop()


class FakeProc:
    pid = 4321

    def __init__(self):
        self.alive, self.terminated = True, False

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.terminated, self.alive = True, False

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.alive = False


UI = {"X-Jarvis-UI": "1"}


def test_start_needs_the_jarvis_header_and_consent(client, fake_available):
    body = {"task": "new tab in chrome", "consent": True}
    assert client.post("/api/hub/desktop-pointer/start", json=body).status_code == 403          # a random web page
    assert client.post("/api/hub/desktop-pointer/start", json={**body, "consent": False}, headers=UI).status_code == 400
    assert client.post("/api/hub/desktop-pointer/stop").status_code == 403


def test_start_status_stop(client, fake_available, monkeypatch):
    launched = {}

    def fake_popen(cmd, **kw):
        launched["cmd"], launched["kw"] = cmd, kw
        return FakeProc()

    monkeypatch.setattr(desktop.subprocess, "Popen", fake_popen)
    r = client.post("/api/hub/desktop-pointer/start", json={"task": "Jarvis, how do I open a new tab in Chrome?", "consent": True}, headers=UI)
    assert r.status_code == 200 and r.json()["running"] is True and r.json()["state"] == "starting"
    assert launched["cmd"][1:4] == ["-m", "desktop_pointer", "how do I open a new tab in Chrome?"]
    assert launched["cmd"][-2] == "--status-file" and launched["kw"]["stdin"] == subprocess.DEVNULL
    assert client.get("/api/hub/desktop-pointer/status").json()["running"] is True
    stopped = client.post("/api/hub/desktop-pointer/stop", headers=UI).json()
    assert stopped["running"] is False and stopped["state"] == "stopped"


def test_start_while_running_replaces_the_old_guide(client, fake_available, monkeypatch):
    procs = []
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **kw: procs.append(FakeProc()) or procs[-1])
    for task in ("first task here", "second task here"):
        assert client.post("/api/hub/desktop-pointer/start", json={"task": task, "consent": True}, headers=UI).status_code == 200
    assert procs[0].terminated and not procs[1].terminated


def test_dead_process_never_looks_active(client, fake_available, monkeypatch):
    proc = FakeProc()
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **kw: proc)
    client.post("/api/hub/desktop-pointer/start", json={"task": "new tab in chrome", "consent": True}, headers=UI)
    proc.alive = False
    state = client.get("/api/hub/desktop-pointer/status").json()
    assert state["running"] is False and state["state"] == "stopped"


def test_unavailable_gives_503(client, monkeypatch):
    monkeypatch.setattr(desktop, "availability", lambda: (False, "Pointing at other programs works on Windows for now."))
    r = client.post("/api/hub/desktop-pointer/start", json={"task": "new tab in chrome", "consent": True}, headers=UI)
    assert r.status_code == 503 and "Windows" in r.json()["detail"]


# ------------------------------------------------------------------ the real window (opt-in: it opens one)
@pytest.mark.skipif(os.environ.get("JARVIS_GUI_TESTS") != "1", reason="set JARVIS_GUI_TESTS=1 to open a real Tk window")
def test_overlay_draws_ring_and_caption():
    import threading
    import time

    from desktop_pointer.overlay import TkOverlay

    ov = TkOverlay(800, 600, windows=False)
    found = {}

    def work():
        ov.show((300, 200, 380, 240), "Click the plus button.", "Step 1")
        time.sleep(0.4)
        found["items"] = len(ov.canvas.find_all())
        ov.hide()
        time.sleep(0.2)
        found["after_hide"] = len(ov.canvas.find_all())

    ov.run(work)
    assert found["items"] >= 5 and found["after_hide"] == 0


# ------------------------------------------------------------------ the black-screen fix
def test_overlay_styles_go_on_the_top_level_window_only(monkeypatch):
    """Regression: WS_EX_LAYERED on Tk's inner window as well left the overlay painting black over everything."""
    from desktop_pointer import winapi

    CHILD, ROOT = 111, 222
    log = {"set_style": [], "key": []}
    styles = {CHILD: 0, ROOT: 0}

    class FakeUser32:
        def GetAncestor(self, hwnd, flag):
            return ROOT

        def GetWindowLongW(self, hwnd, idx):
            return styles[hwnd]

        def SetWindowLongW(self, hwnd, idx, value):
            log["set_style"].append(hwnd)
            styles[hwnd] = value
            return 0

        def SetLayeredWindowAttributes(self, hwnd, key, alpha, flags):
            log["key"].append((hwnd, key, flags))
            self.key = key
            return 1

        def SetWindowDisplayAffinity(self, hwnd, mode):
            log["affinity"] = (hwnd, mode)
            return 1

        def GetLayeredWindowAttributes(self, hwnd, key, alpha, flags):
            key._obj.value, flags._obj.value = self.key, 1
            return 1

    monkeypatch.setattr(winapi, "IS_WINDOWS", True)
    monkeypatch.setattr(winapi, "_user32", lambda: FakeUser32())
    assert winapi.make_overlay(CHILD, (1, 2, 3)) is True
    assert log["set_style"] == [ROOT] and styles[CHILD] == 0                # the inner window is left alone
    assert styles[ROOT] & 0x80000 and styles[ROOT] & 0x20                    # layered + click-through
    assert log["key"] == [(ROOT, 0x030201, 1)]                               # colour key (1,2,3) set explicitly
    assert log["affinity"] == (ROOT, 0x11)                                   # never photographed by the guide itself


def test_overlay_reports_when_windows_did_not_take_the_style(monkeypatch):
    from desktop_pointer import winapi

    class Refusing:
        def GetAncestor(self, *a):
            return 5

        def GetWindowLongW(self, *a):
            return 0

        def SetWindowLongW(self, *a):
            return 0

        def SetLayeredWindowAttributes(self, *a):
            return 0

        def SetWindowDisplayAffinity(self, *a):
            return 0

        def GetLayeredWindowAttributes(self, hwnd, key, alpha, flags):
            return 0

    monkeypatch.setattr(winapi, "IS_WINDOWS", True)
    monkeypatch.setattr(winapi, "_user32", lambda: Refusing())
    assert winapi.make_overlay(9, (1, 2, 3)) is False


def test_black_and_normal_screenshots_are_told_apart():
    from desktop_pointer.screen import is_blank

    assert is_blank(Image.new("RGB", (400, 300), (1, 2, 3)))
    desktop_like = Image.new("RGB", (400, 300), (30, 60, 90))
    for x in range(0, 400, 20):
        for y in range(0, 300, 20):
            desktop_like.putpixel((x, y), (255, 255, 255))
    assert not is_blank(desktop_like)
    assert encode(Image.new("RGB", (400, 300), (0, 0, 0))).blank is True


class ParkableOverlay(FakeOverlay):
    def suspend(self):
        self.events.append(("suspend",))

    def resume(self):
        self.events.append(("resume",))


class SequenceScreen:
    def __init__(self, *shots):
        self.shots, self.captures = list(shots), 0

    def capture(self):
        self.captures += 1
        return self.shots.pop(0)


def test_black_screenshot_is_retaken_with_the_overlay_parked():
    overlay, screen = ParkableOverlay(), SequenceScreen(BLACK, SHOT)
    vision = FakeVision(Step("done", "ok"))
    outcome, _ = guide(vision, FakeInputs(), screen=screen, overlay=overlay)
    assert outcome == "done" and screen.captures == 2
    names = [e[0] for e in overlay.events]
    assert names.index("suspend") < names.index("resume")
    assert vision.calls                                                      # the model saw the real screen


def test_still_black_after_the_retry_says_so_and_never_asks_the_model():
    overlay, screen = ParkableOverlay(), SequenceScreen(BLACK, BLACK)
    vision = FakeVision()
    outcome, _ = guide(vision, FakeInputs(), screen=screen, overlay=overlay)
    assert outcome == "error" and not vision.calls
    assert "black" in overlay.events[-1][1] and ("resume",) in overlay.events   # window restored either way


# ------------------------------------------------------------------ "Always allow" survives windows, tabs and voice
def test_always_allow_is_saved_on_the_computer_and_can_be_withdrawn():
    assert desktop.always_allowed() is False
    assert desktop.set_always_allowed(True) is True and desktop.always_allowed() is True
    assert desktop.set_always_allowed(False) is False and desktop.always_allowed() is False


def test_garbage_consent_file_means_ask():
    desktop.CONSENT_PATH.write_text("{nope", encoding="utf-8")
    assert desktop.always_allowed() is False
    desktop.CONSENT_PATH.write_text(json.dumps({"always": "yes"}), encoding="utf-8")
    assert desktop.always_allowed() is False


@pytest.mark.asyncio
async def test_always_allow_starts_at_once_with_no_question(fake_available, monkeypatch):
    desktop.set_always_allowed(True)
    started = []
    monkeypatch.setattr(desktop, "start", lambda task: started.append(task) or {})
    res = await hub_chat.hub_chat([{"role": "user", "content": "Jarvis, how do I open a new tab in Chrome?"}], "dp4", voice=True)
    assert started == ["how do I open a new tab in Chrome?"]
    assert res["desktop_pointer"] == {"task": "how do I open a new tab in Chrome?", "started": True}
    assert "Allow" not in res["reply"] and "?" not in res["reply"]           # nothing to answer, nothing to click


@pytest.mark.asyncio
async def test_always_allow_but_start_fails_says_why(fake_available, monkeypatch):
    desktop.set_always_allowed(True)

    def boom(task):
        raise RuntimeError("Could not start the screen pointer.")

    monkeypatch.setattr(desktop, "start", boom)
    res = await hub_chat.hub_chat([{"role": "user", "content": "how do I open a new tab in Chrome?"}], "dp5")
    assert res["reply"] == "Could not start the screen pointer." and "desktop_pointer" not in res


@pytest.mark.asyncio
async def test_without_always_allow_it_still_asks_first(fake_available, monkeypatch):
    monkeypatch.setattr(desktop, "start", lambda task: pytest.fail("must not start without permission"))
    res = await hub_chat.hub_chat([{"role": "user", "content": "how do I open a new tab in Chrome?"}], "dp6")
    assert "Allow" in res["reply"] and res["desktop_pointer"] == {"task": "how do I open a new tab in Chrome?"}


def test_consent_endpoint_needs_the_jarvis_header_and_roundtrips(client):
    assert client.post("/api/hub/desktop-pointer/consent", json={"always": True}).status_code == 403   # a random web page
    assert client.get("/api/hub/desktop-pointer/consent").json() == {"always": False}
    assert client.post("/api/hub/desktop-pointer/consent", json={"always": True}, headers=UI).json() == {"always": True}
    assert client.get("/api/hub/desktop-pointer/consent").json() == {"always": True}
    assert client.post("/api/hub/desktop-pointer/consent", json={"always": False}, headers=UI).json() == {"always": False}


def test_start_with_always_allow_does_not_need_the_consent_flag(client, fake_available, monkeypatch):
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **kw: FakeProc())
    body = {"task": "new tab in chrome", "consent": False}
    assert client.post("/api/hub/desktop-pointer/start", json=body, headers=UI).status_code == 400
    desktop.set_always_allowed(True)
    assert client.post("/api/hub/desktop-pointer/start", json=body, headers=UI).status_code == 200
