"""FastAPI application factory for GitPilot-AI.

Run with ``python main.py`` (or ``uvicorn backend.main:app``).  The server binds
to loopback by default and serves the no-build frontend from ``static/``.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    ENV_PATH,
    LOGS_DIR,
    STATIC_DIR,
    ensure_directories,
    get_settings,
)
from backend.db import init_db
from backend.github_api import close_client
from backend.jobs.scheduler import start_scheduler, stop_scheduler
from backend.routes import actions as actions_routes
from backend.routes import chat as chat_routes
from backend.routes import fs_browser as fs_routes
from backend.routes import memory as memory_routes
from backend.routes import projects as projects_routes
from backend.routes import profile as profile_routes
from backend.routes import publish as publish_routes
from backend.routes import repos as repos_routes
from backend.routes import settings as settings_routes
from backend.routes import status as status_routes
from backend.routes import upload as upload_routes
from backend.routes import webhook as webhook_routes
from backend.security import RedactionFilter

logger = logging.getLogger("backend")

_LOG_MARKER = "_gitpilot_handler"


def configure_logging() -> None:
    """Configure console and rotating-file logging with secret redaction."""
    ensure_directories()
    root = logging.getLogger()
    if any(getattr(handler, _LOG_MARKER, False) for handler in root.handlers):
        return

    root.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(RedactionFilter())
    setattr(console, _LOG_MARKER, True)

    log_file = RotatingFileHandler(
        LOGS_DIR / "gitpilot.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    log_file.setFormatter(formatter)
    log_file.addFilter(RedactionFilter())
    setattr(log_file, _LOG_MARKER, True)

    root.addHandler(console)
    root.addHandler(log_file)

    # Third-party request logging is noisy and may include URLs; keep warnings.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Prepare directories and the database, then log configuration warnings."""
    ensure_directories()
    init_db()
    settings = get_settings()

    if not ENV_PATH.exists():
        logger.warning(".env not found - copy .env.example to .env and add your keys")
    if not settings.llm_configured:
        logger.warning(
            "No LLM API key configured; chat will return 503 until GROQ_API_KEY, "
            "NVIDIA_API_KEY or GEMINI_API_KEY is set (or OLLAMA_MODEL for a local model)"
        )
    if not settings.github_configured:
        logger.warning("GITHUB_TOKEN is not set; GitHub tools will be unavailable")
    if settings.dry_run:
        logger.info("DRY_RUN is enabled: all write actions will be simulated")
    if settings.auto_approve:
        logger.warning("AUTO_APPROVE is enabled: publishing will skip manual approval")

    scheduler = start_scheduler()
    await scheduler.start()

    logger.info(
        "GitPilot AI %s started (loopback-only; configured %s:%d)",
        settings.version,
        settings.host,
        settings.port,
    )
    try:
        yield
    finally:
        await stop_scheduler()
        await close_client()
        logger.info("GitPilot AI stopped")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    configure_logging()
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "Local-first GitHub operations agent. "
            "The API is bound to loopback; secrets never leave the machine."
        ),
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.started_at = time.monotonic()

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Add conservative response headers to every response."""
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        """Log unexpected failures without leaking details to the client."""
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "code": "internal_error"},
        )

    app.include_router(status_routes.router)
    app.include_router(chat_routes.router)
    app.include_router(fs_routes.router)
    app.include_router(projects_routes.router)
    app.include_router(profile_routes.router)
    app.include_router(upload_routes.router)
    app.include_router(publish_routes.router)
    app.include_router(repos_routes.router)
    app.include_router(repos_routes.search_router)
    app.include_router(actions_routes.router)
    app.include_router(memory_routes.router)
    app.include_router(settings_routes.router)
    app.include_router(webhook_routes.router)

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app


app = create_app()
