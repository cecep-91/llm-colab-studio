"""Authentication module powered by fastapi-users (Argon2id + PostgreSQL DatabaseStrategy)."""

from __future__ import annotations

import os
from typing import Optional
import uuid

from fastapi import Depends, Request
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
from fastapi_users.exceptions import UserAlreadyExists

from backend.db import (
    AccessToken,
    User,
    async_session_maker,
    get_access_token_db,
    get_user_db,
)

AUTH_SECRET = os.environ.get("AUTH_SECRET", "")
if os.environ.get("APP_ENV", "").lower() == "production" and len(AUTH_SECRET) < 32:
    raise RuntimeError("AUTH_SECRET must be at least 32 characters when APP_ENV=production")
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "true").lower() in ("1", "true", "yes")
SESSION_LIFETIME_SECONDS = 60 * 60 * 24 * 7  # 7 days


class UserRead(schemas.BaseUser[uuid.UUID]):
    pass


class UserCreate(schemas.BaseUserCreate):
    pass


class UserUpdate(schemas.BaseUserUpdate):
    pass


class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
    reset_password_token_secret = AUTH_SECRET or "ephemeral-dev-secret-override-in-env"
    verification_token_secret = AUTH_SECRET or "ephemeral-dev-secret-override-in-env"

    async def validate_password(self, password: str, user: UserCreate | User) -> None:
        if len(password) < 10:
            from fastapi_users.exceptions import InvalidPasswordException

            raise InvalidPasswordException(reason="Password must be at least 10 characters.")

    async def on_after_login(
        self,
        user: User,
        request: Optional[Request] = None,
        response=None,
    ) -> None:
        return None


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
    cookie_samesite="lax",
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
