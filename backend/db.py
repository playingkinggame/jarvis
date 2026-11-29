"""SQLite persistence layer: engine, sessions and schema bootstrap.

SQLite is configured with WAL mode and a busy timeout so the web server, the
SSE activity stream and background jobs can share the file safely.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, event, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.config import ensure_directories, get_settings
from backend.models import Base

logger = logging.getLogger(__name__)

_settings = get_settings()
ensure_directories()

engine: Engine = create_engine(
    _settings.database_url,
    echo=False,
    future=True,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False, "timeout": 10},
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


@event.listens_for(engine, "connect")
def _configure_sqlite(dbapi_connection: Any, _connection_record: Any) -> None:
    """Apply WAL, foreign keys and a busy timeout to every new connection."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
    finally:
        cursor.close()


def init_db() -> None:
    """Create all tables that do not exist yet."""
    ensure_directories()
    Base.metadata.create_all(bind=engine)
    logger.info("Database ready at %s", _settings.database_url)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional session scope for jobs and scripts."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency that yields a database session."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def check_db() -> bool:
    """Return True when the database answers a trivial query."""
    try:
        with engine.connect() as connection:
            connection.execute(select(text("1")))
        return True
    except Exception:  # pragma: no cover - defensive health check
        logger.exception("Database health check failed")
        return False
