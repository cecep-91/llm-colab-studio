"""Authentication module powered by fastapi-users (Argon2id + PostgreSQL DatabaseStrategy)."""

from __future__ import annotations

from collections import deque
import os
import secrets
import threading
import time
from typing import Any, Callable, Optional
import uuid

from fastapi import Depends, HTTPException, Request, status
from fastapi_users import BaseUserManager, FastAPIUsers, UUIDIDMixin, schemas
from fastapi_users.authentication import (
    AuthenticationBackend,
    BearerTransport,
    CookieTransport,
)
from fastapi_users.authentication.strategy.db import (
    AccessTokenDatabase,
    DatabaseStrategy,
)
from fastapi_users.db import SQLAlchemyUserDatabase
from fastapi_users.exceptions import InvalidPasswordException, UserAlreadyExists
from sqlalchemy import delete

from backend.db import (
    APP_ENV,
    AccessToken,
    AuditLogRow,
    User,
    async_session_maker,
    get_access_token_db,
    get_user_db,
    invalidate_audit_cache,
    logger,
    record_audit,
)

_ALLOW_INSECURE_DEFAULTS = APP_ENV in ("development", "test")

_raw_auth_secret = os.environ.get("AUTH_SECRET", "").strip()
if len(_raw_auth_secret) < 32:
    if _ALLOW_INSECURE_DEFAULTS:
        _raw_auth_secret = secrets.token_urlsafe(48)
        logger.warning(
            "AUTH_SECRET is missing or shorter than 32 characters; generated ephemeral dev/test secret.",
            extra={"app_env": APP_ENV},
        )
    else:
        raise RuntimeError(
            "AUTH_SECRET must be set to at least 32 characters. "
            "Set AUTH_SECRET explicitly (or set APP_ENV=development|test for local dev only)."
        )

AUTH_SECRET = _raw_auth_secret
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "true").lower() in ("1", "true", "yes")
SESSION_LIFETIME_SECONDS = 60 * 60 * 24 * 7  # 7 days


class SlidingWindowLimiter:
    """Thread-safe bounded sliding-window rate limiter that evicts expired keys."""

    def __init__(self, max_attempts: int, window_sec: float = 60.0, max_keys: int = 10_000) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.window_sec = float(window_sec)
        self.max_keys = max(64, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._buckets.get(key)
            if q is not None:
                while q and now - q[0] > self.window_sec:
                    q.popleft()
                if not q:
                    self._buckets.pop(key, None)
                    q = None
            if q is not None and len(q) >= self.max_attempts:
                return False
            if q is None:
                if len(self._buckets) >= self.max_keys:
                    self._prune_locked(now)
                    if len(self._buckets) >= self.max_keys:
                        oldest_key = next(iter(self._buckets))
                        self._buckets.pop(oldest_key, None)
                q = deque()
                self._buckets[key] = q
            q.append(now)
            return True

    def _prune_locked(self, now: float) -> None:
        stale = [k for k, dq in self._buckets.items() if not dq or (now - dq[-1] > self.window_sec)]
        for k in stale:
            self._buckets.pop(k, None)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_login_account_limiter = SlidingWindowLimiter(
    int(
        os.environ.get(
            "LOGIN_ACCOUNT_RATE_LIMIT_PER_MIN",
            os.environ.get("LOGIN_RATE_LIMIT_PER_MIN", "5"),
        )
    ),
    60.0,
)

_client_ip_resolver: Callable[[Request], str] | None = None


def set_client_ip_resolver(resolver: Callable[[Request], str]) -> None:
    """Register the hardened client IP extractor from backend.app without circular imports."""
    global _client_ip_resolver
    _client_ip_resolver = resolver


def _extract_client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    if _client_ip_resolver is not None:
        try:
            return _client_ip_resolver(request)
        except Exception:
            pass
    return request.client.host if request.client else "unknown"


def _extract_current_token(request: Optional[Request]) -> str | None:
    if request is None:
        return None
    current_token = request.cookies.get("llm_studio_session") or None
    if not current_token:
        auth_hdr = request.headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            current_token = auth_hdr[7:].strip() or None
    return current_token


def reset_login_account_rate_limits() -> None:
    _login_account_limiter.reset()


class UserRead(schemas.BaseUser[uuid.UUID]):
    pass


class UserCreate(schemas.BaseUserCreate):
    pass


class UserUpdate(schemas.BaseUserUpdate):
    current_password: Optional[str] = None

    def create_update_dict(self) -> dict[str, Any]:
        data = super().create_update_dict()
        data.pop("current_password", None)
        return data

    def create_update_dict_superuser(self) -> dict[str, Any]:
        data = super().create_update_dict_superuser()
        data.pop("current_password", None)
        return data


class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
    reset_password_token_secret = AUTH_SECRET
    verification_token_secret = AUTH_SECRET

    def __init__(self, user_db: SQLAlchemyUserDatabase):
        super().__init__(user_db)
        self._pending_old_email: str | None = None

    async def validate_password(self, password: str, user: UserCreate | User) -> None:
        if len(password) < 10:
            raise InvalidPasswordException(reason="Password must be at least 10 characters.")

    async def authenticate(self, credentials: Any) -> Optional[User]:
        account_key = (getattr(credentials, "username", None) or "").strip().lower()[:320]
        if account_key and not _login_account_limiter.allow(account_key):
            logger.warning("Per-account login rate limit exceeded", extra={"account": account_key})
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many login attempts for this account. Please wait 60 seconds.",
                headers={"Retry-After": "60"},
            )
        return await super().authenticate(credentials)

    async def update(
        self,
        user_update: UserUpdate,
        user: User,
        safe: bool = False,
        request: Optional[Request] = None,
    ) -> User:
        old_email = user.email
        if safe:
            changing_password = user_update.password is not None
            changing_email = user_update.email is not None and user_update.email != user.email
            if changing_password or changing_email:
                cur_pw = getattr(user_update, "current_password", None) or ""
                verified, _ = (
                    self.password_helper.verify_and_update(cur_pw, user.hashed_password)
                    if cur_pw
                    else (False, None)
                )
                if not verified:
                    await record_audit(
                        user.email,
                        "update_credentials_rejected",
                        "missing or invalid current_password on PATCH /api/users/me",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            "Current password verification is required to update password or email. "
                            "Use POST /api/users/me/change-password to change your password."
                        ),
                    )
        self._pending_old_email = old_email
        try:
            return await super().update(user_update, user, safe=safe, request=request)
        finally:
            self._pending_old_email = None

    async def _revoke_other_sessions_and_audit(
        self,
        user: User,
        request: Optional[Request],
        audit_entries: list[tuple[str, str]],
    ) -> int:
        current_token = _extract_current_token(request)
        async with async_session_maker() as session:
            stmt = delete(AccessToken).where(AccessToken.user_id == user.id)
            if current_token:
                stmt = stmt.where(AccessToken.token != current_token)
            res = await session.execute(stmt)
            revoked = int(res.rowcount or 0)
            for action, detail_template in audit_entries:
                detail = detail_template.format(revoked=revoked)
                session.add(
                    AuditLogRow(
                        actor=user.email[:128],
                        action=action[:64],
                        detail=detail[:500],
                    )
                )
            await session.commit()
        invalidate_audit_cache()
        return revoked

    async def change_password(
        self,
        user: User,
        current_password: str,
        new_password: str,
        request: Optional[Request] = None,
    ) -> int:
        """Verify current password, rotate to a new Argon2id hash, revoke other sessions, and audit."""
        verified, _ = (
            self.password_helper.verify_and_update(current_password, user.hashed_password)
            if current_password
            else (False, None)
        )
        if not verified:
            await record_audit(user.email, "change_password_failed", "invalid current_password")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect.",
            )

        try:
            await self.validate_password(new_password, user)
        except InvalidPasswordException as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc.reason),
            ) from exc

        new_hash = self.password_helper.hash(new_password)
        updated_user = await self.user_db.update(user, {"hashed_password": new_hash})
        revoked = await self._revoke_other_sessions_and_audit(
            updated_user,
            request,
            [("update_password", "password updated; revoked {revoked} other session(s)")],
        )
        logger.info(
            "User password rotated",
            extra={"user_id": str(updated_user.id), "revoked_sessions": revoked},
        )
        return revoked

    async def on_after_login(
        self,
        user: User,
        request: Optional[Request] = None,
        response=None,
    ) -> None:
        path = request.url.path if request is not None else ""
        mode = "bearer" if "/bearer/" in path else "cookie"
        client_ip = _extract_client_ip(request)
        await record_audit(user.email, "login", f"mode={mode} ip={client_ip}")
        logger.info(
            "User login succeeded",
            extra={"user_id": str(user.id), "mode": mode, "client_ip": client_ip},
        )

    async def on_after_update(
        self,
        user: User,
        update_dict: dict[str, Any],
        request: Optional[Request] = None,
    ) -> None:
        password_changed = bool(update_dict.get("password") or update_dict.get("hashed_password"))
        old_email = self._pending_old_email
        email_changed = (
            "email" in update_dict
            and update_dict["email"] is not None
            and (old_email is None or old_email != user.email)
        )
        if not (password_changed or email_changed):
            return

        audits: list[tuple[str, str]] = []
        if password_changed:
            audits.append(("update_password", "password updated; revoked {revoked} other session(s)"))
        if email_changed:
            prev_label = old_email or "previous"
            audits.append(
                (
                    "update_email",
                    f"email updated from {prev_label} to {user.email}; revoked {{revoked}} other session(s)",
                )
            )
        await self._revoke_other_sessions_and_audit(user, request, audits)


async def get_user_manager(user_db: SQLAlchemyUserDatabase = Depends(get_user_db)):
    yield UserManager(user_db)


def get_database_strategy(
    access_token_db: AccessTokenDatabase[AccessToken] = Depends(get_access_token_db),
) -> DatabaseStrategy[User, uuid.UUID, AccessToken]:
    return DatabaseStrategy(access_token_db, lifetime_seconds=SESSION_LIFETIME_SECONDS)


cookie_transport = CookieTransport(
    cookie_name="llm_studio_session",
    cookie_max_age=SESSION_LIFETIME_SECONDS,
    cookie_secure=COOKIE_SECURE,
    cookie_httponly=True,
    cookie_samesite="strict",
)

bearer_transport = BearerTransport(tokenUrl="/api/auth/bearer/login")

cookie_auth_backend = AuthenticationBackend(
    name="cookie-db",
    transport=cookie_transport,
    get_strategy=get_database_strategy,
)

bearer_auth_backend = AuthenticationBackend(
    name="bearer-db",
    transport=bearer_transport,
    get_strategy=get_database_strategy,
)

fastapi_users = FastAPIUsers[User, uuid.UUID](
    get_user_manager,
    [cookie_auth_backend, bearer_auth_backend],
)

current_active_user = fastapi_users.current_user(active=True)


async def ensure_initial_admin() -> None:
    """Provision initial admin user via fastapi-users UserManager if configured in env."""
    admin_email = os.environ.get("ADMIN_EMAIL", "").strip()
    admin_password = os.environ.get("ADMIN_PASSWORD", "").strip()
    if not admin_email or not admin_password:
        return

    async with async_session_maker() as session:
        user_db = SQLAlchemyUserDatabase(session, User)
        existing = await user_db.get_by_email(admin_email)
        if existing is not None:
            return
        manager = UserManager(user_db)
        try:
            await manager.create(
                UserCreate(
                    email=admin_email,
                    password=admin_password,
                    is_superuser=True,
                    is_verified=True,
                )
            )
        except UserAlreadyExists:
            pass
