"""Pointer mode ("show me how").

Ask "how do I attach a folder?" and JARVIS draws a ring on the exact button in its
own window, says the step, waits for you to click it, then shows the next one.

This module is the single source of truth for what can be pointed at:

* ``TARGETS``  every on-screen control, with the CSS selector the browser rings.
* ``GUIDES``   ordered steps built from those targets (what to say, how to advance).
* ``match``    maps a plain-English question to a guide with no model call.

The browser (hub/static/index.html) only draws and waits; it holds no copy of
the selectors, so adding a guide here is all it takes.

Scope: JARVIS can point at its own window (and the app tabs inside it).  A browser
page cannot see or draw over other programs, so "how do I export an MP4 in my video
editor?" is answered in words instead.
"""
from __future__ import annotations

import re

#: key -> (CSS selector, short label).  Labels are what JARVIS says when it names a control.
TARGETS: dict[str, tuple[str, str]] = {
    "input":          ("#in", "the message box"),
    "send":           ("#go", "the send button"),
    "attach":         ("#att", "the plus button"),
    "attach_media":   ("#attach-menu [data-act='media']", "Attach images, video, audio or PDF"),
    "attach_folder":  ("#attach-menu [data-act='folder']", "Attach project folder"),
    "attach_zip":     ("#attach-menu [data-act='zip']", "Upload project zip"),
    "folder_native":  ("#fnative", "Open native folder dialog"),
    "folder_select":  ("#fselect", "Select this folder"),
    "project_chip":   ("#projchip", "the project chip"),
    "mic":            ("#mic", "the microphone button"),
    "voice_bar":      ("#voicebar", "the voice bar"),
    "voice_mute":     ("#vmute", "Mute"),
    "voice_end":      ("#vend", "End voice"),
    "new_chat":       ("#newchat", "New chat"),
    "sidebar_toggle": ("#sbtoggle", "the sidebar button"),
    "nav_home":       (".nav[data-v='home']", "Chat with JARVIS"),
    "nav_activity":   (".nav[data-v='activity']", "Activity and memory"),
    "nav_reminders":  (".nav[data-v='reminders']", "Reminders"),
    "nav_instagram":  (".nav[data-app='instagram']", "Instagram"),
    "nav_github":     (".nav[data-app='github']", "GitHub"),
    "facts":          ("#facts", "the memory list"),
    "people":         ("#people", "the people list"),
    "timeline":       ("#timeline", "the activity timeline"),
    "rem_text":       ("#rem-text", "the reminder box"),
    "rem_when":       ("#rem-when", "the time box"),
    "rem_add":        ("#rem-add", "Add reminder"),
    "rem_list":       ("#rem-list", "your reminders"),
}

#: Controls that live in the sidebar: when it is collapsed JARVIS first points at its toggle.
SIDEBAR_TARGETS = {"nav_home", "nav_activity", "nav_reminders", "nav_instagram", "nav_github"}

# advance: "click" (the person clicks the ringed control), "input" (they type in it),
#          "next" (informational: a Next button in the caption).
GUIDES: dict[str, dict] = {
    "attach_media": {
        "title": "Attach a photo, video, audio or PDF",
        "words": [r"\battach\b.*\b(photo|image|picture|video|audio|pdf|file|media)s?\b", r"\bupload\b.*\b(photo|image|picture|video|audio|pdf|file)s?\b",
                  r"\b(add|send|share)\b.*\b(photo|picture|image)\b.*\b(chat|jarvis)\b"],
        "steps": [
            {"target": "attach", "say": "Click the plus button next to the message box.", "advance": "click"},
            {"target": "attach_media", "say": "Choose Attach images, video, audio or PDF, then pick your files in the window that opens.", "advance": "click"},
        ],
    },
    "attach_folder": {
        "title": "Attach a project folder",
        "words": [r"\battach\b.*\b(folder|project|directory|repo)\b", r"\b(add|open|select|choose|link|connect|pick)\b.*\b(project|folder|directory)\b",
                  r"\bupload\b.*\b(folder|project|directory)\b"],
        "steps": [
            {"target": "attach", "say": "Click the plus button next to the message box.", "advance": "click"},
            {"target": "attach_folder", "say": "Choose Attach project folder.", "advance": "click"},
            {"target": "folder_select", "say": "Browse to your project, or open the native folder dialog, then press Select this folder.", "advance": "click", "wait": 60},
        ],
    },
    "attach_zip": {
        "title": "Upload a project zip",
        "words": [r"\b(zip|archive)\b"],
        "steps": [
            {"target": "attach", "say": "Click the plus button next to the message box.", "advance": "click"},
            {"target": "attach_zip", "say": "Choose Upload project zip and pick your zip file.", "advance": "click"},
        ],
    },
    "voice": {
        "title": "Talk to JARVIS",
        "words": [r"\b(talk|speak|voice|mic|microphone|say)\b.*\b(jarvis|you|it|to)\b", r"\b(turn on|start|enable|use)\b.*\b(voice|mic|microphone)\b",
                  r"\bmic(rophone)?\b", r"\bvoice (mode|chat|assistant)\b"],
        "steps": [
            {"target": "mic", "say": "Click the microphone button, or press Control and Space. Allow the microphone if your browser asks.", "advance": "click"},
            {"target": "voice_bar", "say": "When this bar says Listening, just talk. Use Mute to pause the mic and End voice to stop.", "advance": "next", "wait": 20},
        ],
    },
    "mute": {
        "title": "Mute or end voice",
        "words": [r"\b(mute|unmute)\b", r"\b(stop|end|turn off|disable|quit)\b.*\b(voice|mic|microphone|listening)\b"],
        "steps": [
            {"target": "voice_bar", "say": "This is the voice bar. It shows while voice is on.", "advance": "next", "wait": 5},
            {"target": "voice_mute", "say": "Mute pauses your microphone.", "advance": "next", "wait": 5},
            {"target": "voice_end", "say": "End voice turns voice off completely.", "advance": "click", "wait": 5},
        ],
    },
    "new_chat": {
        "title": "Start a new chat",
        "words": [r"\bnew (chat|conversation)\b", r"\b(clear|reset|wipe|delete)\b.*\b(chat|conversation|history)\b", r"\bstart over\b"],
        "steps": [
            {"target": "new_chat", "say": "Click New chat in the top right. It clears this conversation and starts a fresh one.", "advance": "click"},
        ],
    },
    "sidebar": {
        "title": "Show or hide the sidebar",
        "words": [r"\bsidebar\b", r"\b(hide|show|collapse|expand|open|close)\b.*\b(menu|panel|navigation)\b"],
        "steps": [
            {"target": "sidebar_toggle", "say": "Click this arrow to hide or show the sidebar. Control and B does the same.", "advance": "click"},
        ],
    },
    "activity": {
        "title": "See what JARVIS did and remembers",
        "words": [r"\b(activity|history|log)\b", r"\b(what|see|show|view|check)\b.*\b(you|jarvis)\b.*\b(did|done|remember|know)\b", r"\bmemory\b"],
        "steps": [
            {"target": "nav_activity", "say": "Click Activity and memory in the sidebar.", "advance": "click"},
            {"target": "timeline", "say": "On the left is everything JARVIS did across your apps.", "advance": "next", "wait": 5},
            {"target": "facts", "say": "On the right is what JARVIS remembers. Press the cross next to a fact to forget it.", "advance": "next", "wait": 5},
        ],
    },
    "forget": {
        "title": "Make JARVIS forget something",
        "words": [r"\b(forget|delete|remove|erase)\b.*\b(fact|memory|remember|person|someone|contact)\b", r"\bforget\b"],
        "steps": [
            {"target": "nav_activity", "say": "Open Activity and memory.", "advance": "click"},
            {"target": "facts", "say": "Press the cross next to anything you want JARVIS to forget. People are in the list below it.", "advance": "next", "wait": 5},
        ],
    },
    "reminders": {
        "title": "See your reminders",
        "words": [r"\b(reminders?|commitments?|promises)\b.*\b(see|show|view|find|where|list|check|open)\b", r"\b(see|show|view|find|where|list|check|open)\b.*\b(reminders?|commitments?)\b"],
        "steps": [
            {"target": "nav_reminders", "say": "Click Reminders in the sidebar.", "advance": "click"},
            {"target": "rem_list", "say": "Everything you promised is here, with a live countdown. Mark it done, snooze it or delete it.", "advance": "next", "wait": 5},
        ],
    },
    "add_reminder": {
        "title": "Add a reminder by hand",
        "words": [r"\b(add|set|create|make|schedule|new)\b.*\b(reminder|alarm|commitment)\b", r"\bremind\b.*\bhow\b|\bhow\b.*\bremind"],
        "steps": [
            {"target": "nav_reminders", "say": "Open Reminders in the sidebar. You can also just tell me: remind me in ten minutes to stretch.", "advance": "click"},
            {"target": "rem_text", "say": "Type what you want to be reminded about.", "advance": "input", "wait": 5},
            {"target": "rem_when", "say": "Pick the day and time, down to the second if you like.", "advance": "next", "wait": 5},
            {"target": "rem_add", "say": "Press Add reminder.", "advance": "click", "wait": 5},
        ],
    },
    "open_instagram": {
        "title": "Open the Instagram app",
        "words": [r"\b(open|go to|switch to|use|find|where)\b.*\binsta(gram)?\b", r"\binsta(gram)?\b.*\b(app|page|tab|screen|dashboard)\b"],
        "steps": [
            {"target": "nav_instagram", "say": "Click Instagram in the sidebar to open its full screen inside JARVIS.", "advance": "click"},
        ],
    },
    "open_github": {
        "title": "Open the GitHub app",
        "words": [r"\b(open|go to|switch to|use|find|where)\b.*\bgit ?hub\b", r"\bgit ?hub\b.*\b(app|page|tab|screen|dashboard)\b"],
        "steps": [
            {"target": "nav_github", "say": "Click GitHub in the sidebar to open its full screen inside JARVIS.", "advance": "click"},
        ],
    },
    "send": {
        "title": "Send JARVIS a message",
        "words": [r"\b(send|type|write|ask|chat|message)\b.*\b(jarvis|message|command|request)\b", r"\bhow\b.*\b(use|start|begin)\b.*\bjarvis\b"],
        "steps": [
            {"target": "input", "say": "Type what you want in the message box, in plain words.", "advance": "input"},
            {"target": "send", "say": "Press the send button, or hit Enter.", "advance": "click"},
        ],
    },
}

_HOW = re.compile(
    r"\b(how\s+(?:do|can|could|would|should|to)\b|how\s+i\b|show\s+me\s+how|walk\s+me\s+through|guide\s+me|teach\s+me|"
    r"where\s+(?:is|are|do|can|did)\b|where'?s\b|help\s+me\s+(?:find|use|attach|open|turn)|point\s+(?:at|to|me)|which\s+button|"
    r"i\s+(?:can'?t|cannot|don'?t\s+know\s+how\s+to)\s+(?:find|attach|open|turn|use))",
    re.I,
)
#: Questions about doing something INSIDE an app's own work (publishing, posting...) are not about JARVIS's buttons.
_APP_WORK = re.compile(
    r"\b(publish|push|commit|merge|branch|pull request|workflow|dm|direct message|caption|hashtag|story|reel|schedule a post|post (?:a|an|the|my) )\b",
    re.I,
)
_COMPILED = {gid: [re.compile(p, re.I) for p in g["words"]] for gid, g in GUIDES.items()}
GUIDE_IDS = tuple(GUIDES)


def asks_how(text: str) -> bool:
    return bool(_HOW.search(text or ""))


def match(text: str) -> str | None:
    """The guide id a "how do I..." question is about, or None.

    Needs a how/where phrasing AND a specific pattern hit, so ordinary requests like
    "attach this to my post" or "how do I publish to GitHub" still reach the apps.
    """
    t = " ".join(str(text or "").split())
    if not t or not asks_how(t):
        return None
    best, best_score = None, 0
    for gid, patterns in _COMPILED.items():
        score = sum(1 for p in patterns if p.search(t))
        if score > best_score:
            best, best_score = gid, score
    if not best:
        return None
    # "how do I attach a folder" must beat "how do I publish a folder to github"
    if _APP_WORK.search(t) and best in ("attach_folder", "send", "open_github", "open_instagram"):
        return None
    return best


def build(guide_id: str) -> dict | None:
    """The payload the browser plays: title plus steps with selectors resolved."""
    guide = GUIDES.get(guide_id)
    if not guide:
        return None
    steps = []
    for raw in guide["steps"]:
        selector, label = TARGETS[raw["target"]]
        steps.append({
            "target": raw["target"], "selector": selector, "label": label, "say": raw["say"],
            "advance": raw.get("advance", "click"), "wait": raw.get("wait", 4),
            "sidebar": raw["target"] in SIDEBAR_TARGETS,
        })
    return {"id": guide_id, "title": guide["title"], "steps": steps}


def intro(guide_id: str) -> str:
    """The one-line chat reply that goes with a guide."""
    guide = GUIDES.get(guide_id)
    if not guide:
        return ""
    return f"Sure. I'll point it out on screen: {guide['title'].lower()}. Click what I ring and I'll show the next step. Press Esc to stop."


def catalog() -> list[dict]:
    return [{"id": gid, "title": g["title"], "steps": len(g["steps"])} for gid, g in GUIDES.items()]
