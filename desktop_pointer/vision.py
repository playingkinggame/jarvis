"""Gemini vision: "which ONE control should the person use next?"

Mirrors how the rest of JARVIS talks to Gemini (REST, ``x-goog-api-key`` header, a
fallback model, no OpenAI sampling fields, optional thinking level) but is synchronous
because the guide runs in its own process and thread.

Gemini is sometimes overloaded (503); that is retried, then the fallback model is tried.
The screenshot is only ever held in memory and is never logged.
"""
from __future__ import annotations

import base64
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from .core import RESPONSE_SCHEMA, SYSTEM_PROMPT, Shot, Step, VisionError, parse_step

logger = logging.getLogger(__name__)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_TASK_CHARS = 300


def clean_task(task: str) -> str:
    return " ".join(str(task or "").split())[:MAX_TASK_CHARS]


def build_payload(task: str, history: list[str], shot: Shot, hint: str = "", thinking_level: str | None = "low",
                  with_schema: bool = True) -> dict[str, Any]:
    done = "\n".join(f"{i}. {s}" for i, s in enumerate(history[-8:], 1)) or "none yet"
    text = (
        f"Steps already shown to the person (they did each one): {done}\n"
        f"What is the single next control? Look at the screenshot and answer."
    )
    if hint:
        text += f"\n{hint}"
    config: dict[str, Any] = {"responseMimeType": "application/json"}
    if with_schema:
        config["responseSchema"] = RESPONSE_SCHEMA
    if thinking_level:
        config["thinkingConfig"] = {"thinkingLevel": thinking_level}
    return {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT.replace("{task}", clean_task(task))}]},
        "contents": [{
            "role": "user",
            "parts": [
                {"text": text},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(shot.jpeg).decode("ascii")}},
            ],
        }],
        "generationConfig": config,
    }


def _error_text(response: httpx.Response) -> str:
    try:
        err = response.json().get("error", {})
        return str(err.get("message") or err.get("status") or "")[:300]
    except Exception:  # noqa: BLE001
        return response.text[:300]


def _answer_text(data: dict[str, Any]) -> str:
    feedback = data.get("promptFeedback") or {}
    if feedback.get("blockReason"):
        raise VisionError("Gemini declined to look at this screenshot.")
    candidates = data.get("candidates") or []
    if not candidates:
        raise VisionError("Gemini sent no answer.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought"))
    if not text.strip():
        raise VisionError("Gemini's answer was empty.")
    return text


class GeminiVision:
    """``next_step`` for the loop in ``core.run_guide``."""

    def __init__(
        self,
        api_key: str,
        models: list[str],
        *,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
        thinking_level: str | None = "low",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        models = [m for m in dict.fromkeys(m.strip() for m in models if m and m.strip())]
        if not api_key or not models:
            raise VisionError("Pointing needs GEMINI_API_KEY in your .env file.")
        self._key = api_key
        self._models = models
        self._client = client or httpx.Client(timeout=httpx.Timeout(timeout, connect=6.0))
        self._thinking = thinking_level
        self._sleep = sleep

    def next_step(self, task: str, history: list[str], shot: Shot, hint: str = "") -> Step:
        headers = {"x-goog-api-key": self._key, "content-type": "application/json"}
        last_problem = "Gemini could not be reached."
        for model in self._models:
            url = f"{BASE_URL}/models/{model}:generateContent"
            thinking, schema = self._thinking, True
            for attempt in range(3):
                payload = build_payload(task, history, shot, hint, thinking, schema)
                try:
                    response = self._client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    last_problem = "Gemini timed out." if isinstance(exc, httpx.TimeoutException) else "Gemini could not be reached."
                    logger.warning("desktop pointer: %s on %s", type(exc).__name__, model)
                    break                                   # next model
                code = response.status_code
                if code == 200:
                    try:
                        return parse_step(_answer_text(response.json()))
                    except VisionError as exc:
                        last_problem = str(exc)
                        if attempt == 0:
                            continue                         # one more try on the same model
                        break
                if code in (401, 403):
                    raise VisionError("Gemini rejected the API key. Check GEMINI_API_KEY in .env.")
                body = _error_text(response)
                if code == 400 and thinking and "thinking" in body.lower():
                    thinking = None                          # this model has no thinking level
                    continue
                if code == 400 and schema and any(w in body.lower() for w in ("schema", "enum", "responseschema")):
                    schema = False                           # JSON mode alone still works
                    continue
                if code in RETRY_STATUSES:
                    last_problem = "Gemini is busy right now." if code != 429 else "Gemini's rate limit was hit."
                    logger.warning("desktop pointer: Gemini HTTP %s on %s", code, model)
                    if attempt == 0:
                        self._sleep(1.2)
                        continue
                    break
                raise VisionError(f"Gemini refused the request (HTTP {code}). {body}".strip())
        raise VisionError(last_problem + " Try again in a moment.")
