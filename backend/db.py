"""Async SQLAlchemy 2.0 database models, Alembic migration bootstrap, structured logging, and audit cache."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Any, AsyncGenerator
import uuid

from fastapi import Depends
from fastapi_users.db import SQLAlchemyBaseUserTableUUID, SQLAlchemyUserDatabase
from fastapi_users_db_sqlalchemy.access_token import (
    SQLAlchemyAccessTokenDatabase,
    SQLAlchemyBaseAccessTokenTableUUID,
)
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, delete, desc, inspect as sa_inspect, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import Uuid

BACKEND_DIR = Path(__file__).resolve().parent
ALEMBIC_INI_PATH = BACKEND_DIR / "alembic.ini"
MIGRATIONS_DIR = BACKEND_DIR / "migrations"
BASELINE_REVISION = "0001_initial_schema"

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="")

_STANDARD_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class _JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter writing single-line records to stderr."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        req_id = request_id_ctx.get()
        if req_id:
            payload["request_id"] = req_id
        for key, val in record.__dict__.items():
            if key in _STANDARD_LOG_ATTRS or key.startswith("_"):
                continue
            try:
                json.dumps(val)
                payload[key] = val
            except TypeError:
                payload[key] = str(val)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


_logging_configured = False
_logging_lock = threading.Lock()


def configure_logging(level_name: str | None = None) -> logging.Logger:
    """Idempotently configure structured JSON logging to stderr for backend and colab_dashboard loggers."""
    global _logging_configured
    with _logging_lock:
        raw_level = (level_name or os.environ.get("LOG_LEVEL", "INFO")).strip().upper()
        level = getattr(logging, raw_level, logging.INFO)
        target_loggers = (logging.getLogger("backend"), logging.getLogger("colab_dashboard"))
        for target in target_loggers:
            target.setLevel(level)
        if not _logging_configured:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(_JsonLogFormatter())
            for target in target_loggers:
                target.handlers.clear()
                target.addHandler(handler)
                target.propagate = False
            _logging_configured = True
        return target_loggers[0]


logger = configure_logging()

APP_ENV = os.environ.get("APP_ENV", "").strip().lower()
_ALLOW_INSECURE_DEFAULTS = APP_ENV in ("development", "test")

_raw_database_url = os.environ.get("DATABASE_URL", "").strip()
if not _raw_database_url:
    if _ALLOW_INSECURE_DEFAULTS:
        _raw_database_url = "postgresql+asyncpg://llmstudio:changeme@postgres:5432/llmstudio"
        logger.warning(
            "DATABASE_URL is not set; using insecure local development default because APP_ENV allows it.",
            extra={"app_env": APP_ENV},
        )
    else:
        raise RuntimeError(
            "DATABASE_URL environment variable is required. "
            "Set DATABASE_URL explicitly (or set APP_ENV=development|test for local dev only)."
        )

DATABASE_URL = _raw_database_url

engine = create_async_engine(DATABASE_URL, pool_pre_ping=True)
async_session_maker = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class User(SQLAlchemyBaseUserTableUUID, Base):
    pass


class AccessToken(SQLAlchemyBaseAccessTokenTableUUID, Base):
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="cascade"), nullable=False
    )


class RuntimeConfigRow(Base):
    __tablename__ = "runtime_config"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class AuditLogRow(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


_audit_cache_lock = threading.Lock()
_audit_cache: dict[int, list[dict[str, Any]]] = {}
_audit_cache_version = 0


def invalidate_audit_cache() -> None:
    """Invalidate the in-memory recent audit log cache."""
    global _audit_cache_version
    with _audit_cache_lock:
        _audit_cache_version += 1
        _audit_cache.clear()


async def record_audit(actor: str, action: str, detail: str) -> None:
    """Persist an audit log row and invalidate the in-memory audit cache."""
    async with async_session_maker() as session:
        session.add(AuditLogRow(actor=actor[:128], action=action[:64], detail=detail[:500]))
        await session.commit()
    invalidate_audit_cache()


async def get_recent_audits(limit: int = 15) -> list[dict[str, Any]]:
    """Return the most recent audit rows using a write-invalidated in-memory cache."""
    bounded_limit = max(1, min(100, int(limit)))
    with _audit_cache_lock:
        cached = _audit_cache.get(bounded_limit)
        if cached is not None:
            return [dict(item) for item in cached]
        read_version = _audit_cache_version

    async with async_session_maker() as session:
        res = await session.execute(
            select(AuditLogRow).order_by(desc(AuditLogRow.id)).limit(bounded_limit)
        )
        rows = res.scalars().all()
        items = [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "detail": r.detail,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]

    with _audit_cache_lock:
        if _audit_cache_version == read_version:
            _audit_cache[bounded_limit] = [dict(item) for item in items]
    return items


def _is_sqlite_url(url: str) -> bool:
    return url.strip().lower().startswith("sqlite")


def _run_alembic_upgrade_sync(sync_conn: Any) -> None:
    """Run Alembic upgrade head using an existing SQLAlchemy sync connection."""
    from alembic import command as alembic_command
    from alembic.config import Config as AlembicConfig

    alembic_cfg = AlembicConfig(str(ALEMBIC_INI_PATH))
    alembic_cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    alembic_cfg.attributes["connection"] = sync_conn

    inspector = sa_inspect(sync_conn)
    existing_tables = set(inspector.get_table_names())
    if "alembic_version" not in existing_tables and "user" in existing_tables:
        # Seamless upgrade for existing pre-Alembic databases created via metadata.create_all().
        logger.info("Detected pre-Alembic database schema; ensuring baseline tables and stamping revision.")
        Base.metadata.create_all(bind=sync_conn)
        alembic_command.stamp(alembic_cfg, BASELINE_REVISION)

    alembic_command.upgrade(alembic_cfg, "head")


async def create_db_and_tables() -> None:
    """Initialize schema: Alembic upgrade head on PostgreSQL (when available), create_all on SQLite."""
    use_alembic = (
        not _is_sqlite_url(DATABASE_URL)
        and ALEMBIC_INI_PATH.is_file()
        and MIGRATIONS_DIR.is_dir()
        and importlib.util.find_spec("alembic") is not None
    )
    if use_alembic:
        async with engine.begin() as conn:
            await conn.run_sync(_run_alembic_upgrade_sync)
        logger.info("Database schema verified via Alembic migrations.")
    else:
        if not _is_sqlite_url(DATABASE_URL):
            logger.warning(
                "Alembic is not installed or migrations directory missing; falling back to metadata.create_all()."
            )
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    invalidate_audit_cache()


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_maker() as session:
        yield session


async def get_user_db(session: AsyncSession = Depends(get_async_session)):
    yield SQLAlchemyUserDatabase(session, User)


async def get_access_token_db(session: AsyncSession = Depends(get_async_session)):
    yield SQLAlchemyAccessTokenDatabase(session, AccessToken)


async def prune_expired_tokens_and_audits(
    token_lifetime_seconds: int = 60 * 60 * 24 * 7,
    max_audit_rows: int = 10_000,
) -> tuple[int, int]:
    """Delete expired login access tokens and keep audit_log bounded to the newest rows."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=max(60, int(token_lifetime_seconds)))
    async with async_session_maker() as session:
        tok_res = await session.execute(delete(AccessToken).where(AccessToken.created_at < cutoff))
        pruned_tokens = int(tok_res.rowcount or 0)

        pruned_audits = 0
        if max_audit_rows > 0:
            threshold_res = await session.execute(
                select(AuditLogRow.id)
                .order_by(desc(AuditLogRow.id))
                .offset(max_audit_rows - 1)
                .limit(1)
            )
            min_keep_id = threshold_res.scalar_one_or_none()
            if min_keep_id is not None:
                aud_res = await session.execute(delete(AuditLogRow).where(AuditLogRow.id < min_keep_id))
                pruned_audits = int(aud_res.rowcount or 0)

        await session.commit()
    if pruned_audits > 0:
        invalidate_audit_cache()
    if pruned_tokens > 0 or pruned_audits > 0:
        logger.info(
            "Pruned expired database records",
            extra={"pruned_tokens": pruned_tokens, "pruned_audits": pruned_audits},
        )
    return pruned_tokens, pruned_audits
