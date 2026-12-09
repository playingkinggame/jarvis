"""JARVIS hub: one window, one chat, every app in the sidebar.

    /            hub UI (chat + sidebar + activity)
    /github/     the GitHub app (its full UI + API)
    /insta/      the Instagram app (its full UI + API)
    /api/hub/*   hub API (unified chat, status, memory, activity)"""
from __future__ import annotations

import functools
import logging
import time
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.agent.confirmations import ConfirmationMismatch, ConfirmationNotFound
from backend.agent.loop import AgentSessionError
from backend.config import get_settings
from backend.llm import LLMError, LLMNotConfigured
from backend.llm.router import router_state
from backend.main import app as github_app
from backend.security import redact_secrets
from instagram.app import app as insta_app

from voice import launcher as voice_launcher

from . import actions, chat, commitments, desktop, memory, plugins, pointer, voice_routes

logger = logging.getLogger("jarvis")
STATIC = Path(__file__).resolve().parent / "static"
api = APIRouter(prefix="/api/hub", tags=["hub"])


class HubChat(BaseModel):
    messages: list[dict]
    session_id: str | None = None
    #: Local folder attached with the hub's "+" menu; read-only chat context.
    project_path: str | None = Field(default=None, max_length=2000)
    #: The owner is speaking: the reply is read aloud, so it is kept short and plain.
    voice: bool = False


class CommitmentIn(BaseModel):
    text: str = Field(min_length=1, max_length=400)
    #: A phrase ("in 10 minutes", "tomorrow at 9am", "2026-12-03 18:30:15"); optional.
    when: str | None = Field(default=None, max_length=80)


class CommitmentSnooze(BaseModel):
    minutes: float = Field(default=10, gt=0, le=7 * 24 * 60)


class CommitmentReschedule(BaseModel):
    when: str = Field(min_length=1, max_length=80)


class DesktopPointerStart(BaseModel):
    task: str = Field(min_length=3, max_length=300)
    #: The owner said yes to screenshots going to Gemini (the chat card sends this).
    consent: bool = False


class DesktopPointerConsent(BaseModel):
    always: bool


class HubConfirm(BaseModel):
    session_id: str
    id: str
    approve: bool
    repo_name: str | None = None


class HubAction(BaseModel):
    """One card action: it runs the publish/DM code directly, never through the model."""

    session_id: str
    action: str
    media: str | None = Field(default=None, max_length=300)
    files: list[str] | None = None
    destination: str | None = Field(default=None, max_length=20)
    caption: str | None = Field(default=None, max_length=2200)
    when: str | None = Field(default=None, max_length=40)
    username: str | None = Field(default=None, max_length=100)
    text: str | None = Field(default=None, max_length=1000)
    user_tags: list[str] | None = None


def _persist(user_text: str | None, res: dict) -> None:
    try:
        if user_text:
            memory.add_chat("user", user_text)
        memory.add_chat("assistant", res.get("reply", ""), res.get("plugin"),
                        {"steps": res.get("steps", []), "suggestions": res.get("suggestions", []), "provider": res.get("provider")})
    except Exception:  # history must never break a turn
        logger.debug("could not persist chat", exc_info=True)


def _llm_errors(fn):
    @functools.wraps(fn)
    async def wrapper(*a, **k):
        try:
            return await fn(*a, **k)
        except LLMNotConfigured as e:
            raise HTTPException(503, redact_secrets(str(e)))
        except LLMError as e:
            raise HTTPException(502, redact_secrets(str(e)))
        except HTTPException:
            raise
        except ValueError as e:
            raise HTTPException(400, redact_secrets(str(e)))
    return wrapper


@api.post("/chat")
@_llm_errors
async def hub_chat(body: HubChat):
    res = await chat.hub_chat(body.messages, body.session_id, body.project_path, voice=body.voice)
    _persist(str(body.messages[-1].get("content") or "") if body.messages else None, res)
    return res


@api.post("/action")
@_llm_errors
async def hub_action(body: HubAction):
    """Run a button press from a poster card: instant, zero tokens, same publish code."""
    res = await actions.run(body.session_id, body.model_dump(exclude_none=True))
    res["session_id"] = body.session_id
    _persist(f"[card] {body.action}", res)
    return res


@api.post("/confirm")
@_llm_errors
async def hub_confirm(body: HubConfirm):
    try:
        res = await plugins.confirm(body.session_id, body.id, body.approve, body.repo_name)
    except AgentSessionError as e:
        raise HTTPException(404, redact_secrets(str(e)))
    except ConfirmationNotFound as e:
        raise HTTPException(404, redact_secrets(str(e)))
    except ConfirmationMismatch as e:
        raise HTTPException(409, redact_secrets(str(e)))
    res["session_id"] = body.session_id
    _persist(None, res)
    return res


@api.get("/status")
async def hub_status():
    s, state = get_settings(), router_state()
    try:
        local_time = datetime.now(ZoneInfo(s.timezone or "Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p %Z")
    except Exception:
        local_time = None
    return {"dry_run": s.dry_run, "owner": s.owner_label, "active_provider": state.active_provider,
            "providers": [{"name": n, "ready": s.provider_ready(n)} for n in ("groq", "nvidia", "gemini", "ollama")],
            "integrations": {"images": s.image_providers, "search": s.search_providers,
                             "stocks": s.stock_providers, "weather": "open-meteo",
                             "crypto": "coingecko", "currency": "open.er-api.com"},
            "local_time": local_time, "apps": await plugins.status(),
            "reminders": {"open": commitments.open_count(), "next_due": commitments.next_due()}}


@api.get("/activity")
async def hub_activity(limit: int = 40):
    return plugins.activity(max(1, min(limit, 100)))


@api.get("/memory")
async def hub_memory():
    return memory.facts()


@api.get("/people")
async def hub_people():
    return memory.people()


@api.delete("/people/{pid}")
async def hub_people_delete(pid: str):
    memory.delete_person(pid)
    return {"ok": True}


@api.delete("/memory/{fid}")
async def hub_memory_delete(fid: str):
    memory.del_fact(fid)
    return {"ok": True}


# --------------------------------------------------------------- commitments + reminders
def _commitment_or_404(cid: str) -> dict:
    item = commitments.get(cid)
    if not item:
        raise HTTPException(404, "No such reminder.")
    return item


@api.get("/commitments")
async def commitments_list(status: str = "open", limit: int = 100):
    """``now`` lets the page correct for a clock that differs from the server's."""
    return {"now": time.time(), "items": commitments.list_items(status, limit)}


@api.post("/commitments")
async def commitments_add(body: CommitmentIn):
    due = None
    if body.when and body.when.strip():
        due, _rest = commitments.parse_when(body.when)
        if not due:
            raise HTTPException(400, "I could not understand that time. Try “in 10 minutes”, “tonight” or “tomorrow at 9am”.")
    item = commitments.add(body.text, due, source="manual")
    if not item:
        raise HTTPException(400, "Nothing saved: the text was empty or looked like a credential.")
    return item


@api.get("/reminders/due")
async def reminders_due():
    """Called by the page at the exact second something is due.  Marks them nudged once."""
    return {"now": time.time(), "items": commitments.fire_due()}


@api.post("/commitments/{cid}/done")
async def commitments_done(cid: str):
    _commitment_or_404(cid)
    commitments.set_status(cid, "done")
    return {"ok": True}


@api.post("/commitments/{cid}/snooze")
async def commitments_snooze(cid: str, body: CommitmentSnooze):
    _commitment_or_404(cid)
    return commitments.snooze(cid, body.minutes)


@api.post("/commitments/{cid}/reschedule")
async def commitments_reschedule(cid: str, body: CommitmentReschedule):
    _commitment_or_404(cid)
    due, _rest = commitments.parse_when(body.when)
    if not due:
        raise HTTPException(400, "I could not understand that time.")
    return commitments.reschedule(cid, due)


@api.delete("/commitments/{cid}")
async def commitments_delete(cid: str):
    _commitment_or_404(cid)
    commitments.delete(cid)
    return {"ok": True}


# --------------------------------------------------------------- pointer mode
# --------------------------------------------------------------- desktop pointer (other programs)
def _require_ui(request: Request) -> None:
    """Only the JARVIS page sets this header.  A web page open in another tab cannot: a custom header forces a
    cross-origin preflight, which this server never approves.  Screenshots must not be triggerable from there."""
    if request.headers.get("x-jarvis-ui") != "1":
        raise HTTPException(403, "Only the JARVIS window can start the screen pointer.")


@api.post("/desktop-pointer/start")
async def desktop_pointer_start(body: DesktopPointerStart, request: Request):
    _require_ui(request)
    if not body.consent and not desktop.always_allowed():
        raise HTTPException(400, "I need your permission before I look at your screen.")
    ok, reason = desktop.availability()
    if not ok:
        raise HTTPException(503, reason)
    try:
        return desktop.start(body.task)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@api.get("/desktop-pointer/consent")
async def desktop_pointer_consent():
    return {"always": desktop.always_allowed()}


@api.post("/desktop-pointer/consent")
async def desktop_pointer_set_consent(body: DesktopPointerConsent, request: Request):
    """Save or withdraw "Always allow" on this computer (so voice requests from any window just start)."""
    _require_ui(request)
    try:
        return {"always": desktop.set_always_allowed(body.always)}
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc


@api.get("/desktop-pointer/status")
async def desktop_pointer_status():
    return desktop.status()


@api.post("/desktop-pointer/stop")
async def desktop_pointer_stop(request: Request):
    _require_ui(request)
    desktop.stop()
    return desktop.status()


@api.get("/pointer/guides")
async def pointer_guides():
    return pointer.catalog()


@api.get("/pointer/guides/{guide_id}")
async def pointer_guide(guide_id: str):
    guide = pointer.build(guide_id)
    if not guide:
        raise HTTPException(404, "No such guide.")
    return guide


@api.get("/history")
async def hub_history():
    return memory.history(40)


@api.delete("/history")
async def hub_history_clear():
    memory.clear_chat()
    chat.SESSIONS.clear()
    return {"ok": True}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Mounted apps don't get their own startup/shutdown, so the hub runs them."""
    # One memory for every app: the hub registers its callbacks here instead of
    # backend/ importing hub/. Without this the apps fall back to their own memory.
    from backend.memory import shared as shared_memory

    shared_memory.register(
        shared_context=memory.shared_context,
        remember_fact=memory.add_fact,
        forget_facts=memory.forget,
        find_person=memory.find_person,
        upsert_person=memory.upsert_person,
    )
    async with AsyncExitStack() as stack:
        for sub in (github_app, insta_app):
            await stack.enter_async_context(sub.router.lifespan_context(sub))
        if get_settings().voice_autostart and voice_launcher.start_worker():
            logger.info("Voice worker running (mic button is live)")
        logger.info("JARVIS ready")
        try:
            yield
        finally:
            desktop.stop()
            voice_launcher.stop_worker()


app = FastAPI(title="JARVIS", docs_url="/api/hub/docs", redoc_url=None, openapi_url="/api/hub/openapi.json", lifespan=lifespan)
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}
_PUBLIC_PREFIXES = ("/insta/media/", "/insta/webhook", "/github/api/webhook/")   # Instagram fetches media; Meta/GitHub call webhooks
_TUNNEL_HEADERS = ("x-forwarded-for", "x-forwarded-host", "forwarded", "cf-connecting-ip")


@app.middleware("http")
async def tunnel_guard(request: Request, call_next):
    """Requests that arrive through a tunnel (ngrok, cloudflared) may only reach the signed/public endpoints.
    Everything else (chat, DMs, posting, GitHub actions) stays reachable from this computer only."""
    external = (request.url.hostname or "") not in _LOCAL_HOSTS or any(h in request.headers for h in _TUNNEL_HEADERS)
    if external and not request.url.path.startswith(_PUBLIC_PREFIXES):
        return JSONResponse({"detail": "This address is only reachable from this computer."}, status_code=403)
    return await call_next(request)


app.include_router(api)
app.include_router(voice_routes.router)
app.mount("/github", github_app)
app.mount("/insta", insta_app)
app.mount("/", StaticFiles(directory=STATIC, html=True), name="hub")
