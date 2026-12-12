"""Hardened FastAPI application with fastapi-users Auth, PostgreSQL persistence, Rate Limiting, and SPA hosting."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
import fcntl
import inspect
import ipaddress
import json
import math
import os
from pathlib import Path
import pty
import re
import signal
import struct
import subprocess
import termios
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse
import uuid

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, JSONResponse
import httpx
from pydantic import BaseModel
from sqlalchemy import select

from backend.auth import (
    COOKIE_SECURE,
    SESSION_LIFETIME_SECONDS,
    SlidingWindowLimiter,
    UserManager,
    UserRead,
    UserUpdate,
    bearer_auth_backend,
    cookie_auth_backend,
    current_active_user,
    ensure_initial_admin,
    fastapi_users,
    get_database_strategy,
    get_user_manager,
    reset_login_account_rate_limits,
    set_client_ip_resolver,
)
from backend.colab_engine import (
    MAX_MODEL_META_BYTES,
    STOP_TARGET_RE,
    ColabDisconnectBlockedError,
    ColabEngineController,
)
from backend.concurrency import calculate_concurrency
from backend.db import (
    RuntimeConfigRow,
    User,
    async_session_maker,
    configure_logging,
    create_db_and_tables,
    engine,
    get_access_token_db,
    get_recent_audits,
    get_user_db,
    invalidate_audit_cache,
    logger,
    prune_expired_tokens_and_audits,
    record_audit,
    request_id_ctx,
)
from backend.hf_inspector import inspect_hf_model, sanitize_model_meta
from backend.launch_args import (
    extract_extra_arg_values,
    get_allowed_args_schema,
    normalize_engine,
    parse_and_validate_full_command,
    parse_hf_model_input,
    validate_model_id,
    validate_model_subpath,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
ALLOWED_ORIGINS = {
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:8787,http://127.0.0.1:8787,http://localhost:5173",
    ).split(",")
    if o.strip()
}

MAX_CHAT_TEST_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB strict response cap
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

TRUST_PROXY_HEADERS = os.environ.get(
    "TRUST_PROXY_HEADERS",
    "true" if COOKIE_SECURE else "false",
).lower() in ("1", "true", "yes")

_login_limiter = SlidingWindowLimiter(int(os.environ.get("LOGIN_RATE_LIMIT_PER_MIN", "5")), 60.0)
_password_change_limiter = SlidingWindowLimiter(
    int(os.environ.get("PASSWORD_CHANGE_RATE_LIMIT_PER_MIN", "10")),
    60.0,
)
_oauth_limiter = SlidingWindowLimiter(int(os.environ.get("OAUTH_RATE_LIMIT_PER_MIN", "10")), 60.0)
_chat_limiter = SlidingWindowLimiter(int(os.environ.get("CHAT_TEST_RATE_LIMIT_PER_MIN", "20")), 60.0)
_inspect_limiter = SlidingWindowLimiter(int(os.environ.get("MODEL_INSPECT_RATE_LIMIT_PER_MIN", "20")), 60.0)
_validate_limiter = SlidingWindowLimiter(int(os.environ.get("LAUNCH_VALIDATE_RATE_LIMIT_PER_MIN", "60")), 60.0)
_action_limiter = SlidingWindowLimiter(int(os.environ.get("ACTION_RATE_LIMIT_PER_MIN", "30")), 60.0)

OAUTH_RATE_LIMITED_PATHS = (
    "/api/colab-oauth/start",
    "/api/colab-oauth/finish",
    "/api/colab-oauth/disconnect",
)
ACTION_RATE_LIMITED_PATHS = (
    "/api/refresh",
    "/api/ping",
    "/api/deploy",
    "/api/stop-session",
    "/api/stop-engine",
)

_RATE_LIMIT_RULES: tuple[tuple[tuple[str, ...], SlidingWindowLimiter, str], ...] = (
    (("/api/auth/login", "/api/auth/bearer/login"), _login_limiter, "Too many login attempts. Please wait 60 seconds."),
    (("/api/users/me/change-password",), _password_change_limiter, "Too many password change attempts. Please wait 60 seconds."),
    (OAUTH_RATE_LIMITED_PATHS, _oauth_limiter, "Too many Colab OAuth requests. Please wait 60 seconds."),
    (("/api/chat/test",), _chat_limiter, "Too many quick test chat requests. Please wait 60 seconds."),
    (("/api/model/inspect",), _inspect_limiter, "Too many model inspection requests. Please wait 60 seconds."),
    (("/api/launch-command/validate",), _validate_limiter, "Too many launch command validation requests. Please wait 60 seconds."),
    (ACTION_RATE_LIMITED_PATHS, _action_limiter, "Too many runtime control requests. Please wait 60 seconds."),
)

current_superuser = fastapi_users.current_user(active=True, superuser=True)

controller: ColabEngineController | None = None
_config_write_lock: asyncio.Lock | None = None
_inflight_actions_lock = threading.Lock()
_inflight_actions: dict[str, Future[Any]] = {}
_dev_ssh_limiter = SlidingWindowLimiter(max_attempts=10, window_sec=60.0)
_active_ssh_lock = threading.Lock()
_active_ssh_count = 0
_MAX_CONCURRENT_SSH = 2
_DEV_SSH_IDLE_TIMEOUT_SEC = 1200.0
_dev_logs_limiter = SlidingWindowLimiter(max_attempts=30, window_sec=60.0)
_active_log_streams_lock = threading.Lock()
_active_log_streams_count = 0
_MAX_CONCURRENT_LOG_STREAMS = 2
_DEV_LOG_STREAM_MAX_SEC = 1800.0
_HOST_HEADER_RE = re.compile(r"^[A-Za-z0-9.\-:\[\]]+$")


def _get_config_write_lock() -> asyncio.Lock:
    global _config_write_lock
    if _config_write_lock is None:
        _config_write_lock = asyncio.Lock()
    return _config_write_lock


_TRUSTED_PROXY_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)


def _is_trusted_proxy_ip(raw_ip: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(raw_ip)
        return any(ip_obj in net for net in _TRUSTED_PROXY_NETS)
    except ValueError:
        return False


def _header_values(request: Request, header_name: str) -> list[str]:
    getlist = getattr(request.headers, "getlist", None)
    if callable(getlist):
        return [str(v) for v in getlist(header_name) if v]
    single = request.headers.get(header_name, "")
    return [str(single)] if single else []


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if not TRUST_PROXY_HEADERS or not _is_trusted_proxy_ip(peer):
        return peer
    xff_values = _header_values(request, "x-forwarded-for")
    if xff_values:
        xff = ",".join(xff_values)
        # Walk from the right past trusted private proxy hops; never trust client-supplied index [0].
        for raw_hop in reversed(xff.split(",")):
            hop = raw_hop.strip()
            if not hop:
                continue
            try:
                ip_obj = ipaddress.ip_address(hop)
            except ValueError:
                continue
            if not any(ip_obj in net for net in _TRUSTED_PROXY_NETS):
                return str(ip_obj)
    return peer


set_client_ip_resolver(_client_ip)


def reset_login_rate_limits() -> None:
    _login_limiter.reset()
    reset_login_account_rate_limits()


def reset_password_change_rate_limits() -> None:
    _password_change_limiter.reset()


def reset_oauth_rate_limits() -> None:
    _oauth_limiter.reset()


def reset_chat_test_rate_limits() -> None:
    _chat_limiter.reset()


def reset_model_inspect_rate_limits() -> None:
    _inspect_limiter.reset()


def reset_launch_validate_rate_limits() -> None:
    _validate_limiter.reset()


def reset_action_rate_limits() -> None:
    _action_limiter.reset()


async def _load_db_config(ctrl: ColabEngineController) -> None:
    async with async_session_maker() as session:
        res = await session.execute(select(RuntimeConfigRow).where(RuntimeConfigRow.id == 1))
        row = res.scalar_one_or_none()
        if row:
            ctrl.apply_loaded_config(json.loads(row.config_json))


async def _save_db_config(cfg: dict[str, Any]) -> None:
    payload = json.dumps(cfg, allow_nan=False)
    async with async_session_maker() as session:
        res = await session.execute(select(RuntimeConfigRow).where(RuntimeConfigRow.id == 1))
        row = res.scalar_one_or_none()
        if row is None:
            session.add(RuntimeConfigRow(id=1, config_json=payload))
        else:
            row.config_json = payload
        await session.commit()


async def _audit(actor: str, action: str, detail: str) -> None:
    await record_audit(actor, action, detail)


async def _recent_audits(limit: int = 15) -> list[dict[str, Any]]:
    return await get_recent_audits(limit)


def get_controller() -> ColabEngineController:
    assert controller is not None, "Controller not initialized"
    return controller


def _get_config_snapshot(ctrl: ColabEngineController) -> dict[str, Any]:
    getter = getattr(ctrl, "get_config_snapshot", None)
    if callable(getter):
        return getter()
    with ctrl.lock:
        cfg = dict(ctrl.config)
        if isinstance(cfg.get("gpu_chain"), list):
            cfg["gpu_chain"] = list(cfg["gpu_chain"])
        return cfg


def _get_chat_proxy_target(ctrl: ColabEngineController) -> dict[str, Any]:
    getter = getattr(ctrl, "get_chat_proxy_target", None)
    if callable(getter):
        return getter()
    with ctrl.lock:
        tun = dict(ctrl.state.get("tunnel") or {})
        running = bool(tun.get("running"))
        bound_port = tun.get("port")
        if bound_port is None and running:
            parsed_url = urlparse(str(tun.get("local_url") or ""))
            bound_port = parsed_url.port
        if bound_port is None and running:
            bound_port = int(ctrl.config.get("local_port", 8000))
        port_int = int(bound_port) if (isinstance(bound_port, int) and not isinstance(bound_port, bool) and 1024 <= bound_port <= 65535) else None
        return {
            "running": running and port_int is not None,
            "port": port_int,
            "url": f"http://127.0.0.1:{port_int}/v1/chat/completions" if (running and port_int is not None) else None,
            "session_name": tun.get("session_name"),
            "served_model_name": str(ctrl.config.get("served_model_name") or "qwen3.8-27b"),
            "api_key": str(ctrl.env_vars.get("VLLM_API_KEY") or ""),
            "engine": str(ctrl.config.get("engine") or "vllm"),
        }


def _lock_is_busy(lock_obj: Any) -> bool:
    if lock_obj is None:
        return False
    acquire = getattr(lock_obj, "acquire", None)
    release = getattr(lock_obj, "release", None)
    if not callable(acquire) or not callable(release):
        return False
    acquired = acquire(blocking=False)
    if acquired:
        release()
        return False
    return True


def _submit_background_action(
    request: Request,
    action_key: str,
    fn: Callable[..., Any],
    *args: Any,
    busy_lock: Any = None,
    **kwargs: Any,
) -> tuple[bool, bool]:
    """Submit a bounded background controller action, deduplicating in-flight work.

    Returns ``(started, already_running)``.
    """
    executor: ThreadPoolExecutor | None = getattr(request.app.state, "action_executor", None)

    def _run_logged() -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            logger.exception("Background action failed", extra={"action": action_key, "error": str(exc)})
            return None

    with _inflight_actions_lock:
        existing = _inflight_actions.get(action_key)
        if existing is not None and not existing.done():
            return False, True
        if _lock_is_busy(busy_lock):
            return False, True
        if executor is None:
            raise RuntimeError("Background action executor not initialized")
        fut = executor.submit(_run_logged)
        _inflight_actions[action_key] = fut
        return True, False


PENDING_ACTION_KEYS = ("refresh", "ping", "deploy", "stop_session")


def _pending_actions_snapshot() -> dict[str, bool]:
    """User-submitted background actions still running, so the UI can keep their buttons busy."""
    with _inflight_actions_lock:
        futures = {key: _inflight_actions.get(key) for key in PENDING_ACTION_KEYS}
    return {key: fut is not None and not fut.done() for key, fut in futures.items()}


async def _periodic_db_prune_loop() -> None:
    while True:
        await asyncio.sleep(6 * 3600)
        try:
            await prune_expired_tokens_and_audits(SESSION_LIFETIME_SECONDS)
        except Exception as exc:
            logger.warning("Periodic database prune failed", extra={"error": str(exc)})


@asynccontextmanager
async def lifespan(app: FastAPI):
    global controller, _config_write_lock
    configure_logging()
    _config_write_lock = asyncio.Lock()
    await create_db_and_tables()
    await ensure_initial_admin()
    try:
        await prune_expired_tokens_and_audits(SESSION_LIFETIME_SECONDS)
    except Exception as exc:
        logger.warning("Startup database prune failed", extra={"error": str(exc)})

    app.state.chat_http_client = httpx.AsyncClient(
        timeout=90.0,
        follow_redirects=False,
        trust_env=False,
    )
    app.state.action_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="colab-action")
    with _inflight_actions_lock:
        _inflight_actions.clear()

    honor_auto = os.environ.get("DISABLE_AUTOSTART", "").lower() not in ("1", "true", "yes")
    controller = ColabEngineController(honor_autostart=honor_auto)
    await _load_db_config(controller)

    worker = None
    prune_task = None
    if os.environ.get("DISABLE_WORKER", "").lower() not in ("1", "true", "yes"):
        worker = threading.Thread(target=controller.worker_loop, daemon=True, name="colab-worker")
        worker.start()
        prune_task = asyncio.create_task(_periodic_db_prune_loop())
    try:
        yield
    finally:
        if prune_task is not None:
            prune_task.cancel()
            with suppress(asyncio.CancelledError):
                await prune_task

        def _shutdown_controller_and_worker() -> None:
            if controller is not None:
                controller.stop_event.set()
                controller.wake_event.set()
                try:
                    controller.stop_tunnel()
                except Exception as exc:
                    logger.warning("Error stopping SSH tunnel during shutdown", extra={"error": str(exc)})
            if worker is not None and worker.is_alive():
                worker.join(timeout=5.0)
                if worker.is_alive():
                    logger.warning("Background worker thread did not stop within 5s timeout")

        await asyncio.to_thread(_shutdown_controller_and_worker)

        action_executor: ThreadPoolExecutor | None = getattr(app.state, "action_executor", None)
        if action_executor is not None:
            action_executor.shutdown(wait=False, cancel_futures=True)
            app.state.action_executor = None
        with _inflight_actions_lock:
            _inflight_actions.clear()

        chat_client: httpx.AsyncClient | None = getattr(app.state, "chat_http_client", None)
        if chat_client is not None:
            await chat_client.aclose()
            app.state.chat_http_client = None

        invalidate_audit_cache()
        await engine.dispose()


app = FastAPI(
    title="LLM Colab Studio API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


def _request_is_https(request: Request | None) -> bool:
    if COOKIE_SECURE:
        return True
    if request is None:
        return False
    if request.url.scheme == "https":
        return True
    peer = request.client.host if request.client else ""
    if not TRUST_PROXY_HEADERS or not _is_trusted_proxy_ip(peer):
        return False
    raw_vals = _header_values(request, "x-forwarded-proto")
    hops = [h.strip().lower() for val in raw_vals for h in val.split(",") if h.strip()]
    return bool(hops) and hops[-1] == "https"


def _normalize_origin(raw: str) -> str | None:
    parsed = urlparse((raw or "").strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if scheme not in ("http", "https") or not netloc:
        return None
    return f"{scheme}://{netloc}"


def _origin_is_allowed(raw_origin_or_referer: str, expected_origin: str) -> bool:
    candidate = _normalize_origin(raw_origin_or_referer)
    if not candidate:
        return False
    if expected_origin and candidate == expected_origin:
        return True
    for allowed in ALLOWED_ORIGINS:
        norm_allowed = _normalize_origin(allowed)
        if norm_allowed and candidate == norm_allowed:
            return True
    return False


def _with_security_headers(
    response: Response,
    request: Request | None = None,
    request_id: str | None = None,
) -> Response:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if request_id:
        response.headers["X-Request-ID"] = request_id
    if _request_is_https(request):
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    ws_scheme = "wss" if _request_is_https(request) else "ws"
    req_host = (request.headers.get("host") or "").strip() if request is not None else ""
    connect_src = f"'self' {ws_scheme}://{req_host}" if (req_host and _HOST_HEADER_RE.match(req_host)) else "'self'"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self' data:; "
        f"connect-src {connect_src}; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    return response


@app.middleware("http")
async def security_headers_and_csrf_middleware(request: Request, call_next):
    inbound_rid = (request.headers.get("x-request-id") or "").strip()
    req_id = inbound_rid if _REQUEST_ID_RE.match(inbound_rid) else uuid.uuid4().hex[:16]
    ctx_token = request_id_ctx.set(req_id)
    t0 = time.monotonic()
    path = request.url.path
    is_api = path.startswith("/api/")

    def _finalize(resp: Response) -> Response:
        if is_api:
            resp.headers.setdefault("Cache-Control", "no-store")
        out = _with_security_headers(resp, request, request_id=req_id)
        if is_api:
            dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
            extra = {
                "method": request.method,
                "path": path,
                "status_code": out.status_code,
                "duration_ms": dur_ms,
                "client_ip": _client_ip(request),
            }
            if out.status_code >= 400:
                logger.warning("API request rejected/failed", extra=extra)
            elif request.method in ("POST", "PUT", "PATCH", "DELETE"):
                logger.info("API mutation completed", extra=extra)
            else:
                logger.debug("API request completed", extra=extra)
        return out

    try:
        # Enforce fail-closed, scheme-aware same-origin CSRF protection on state-mutating API requests
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and is_api:
            sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
            if sec_fetch_site and sec_fetch_site != "same-origin":
                return _finalize(JSONResponse(status_code=403, content={"detail": "Cross-site request blocked"}))

            expected_scheme = "https" if _request_is_https(request) else request.url.scheme.lower()
            host = request.headers.get("host", "").strip().lower()
            expected_origin = f"{expected_scheme}://{host}" if host else ""

            origin_verified = False
            if "origin" in request.headers:
                origin = request.headers.get("origin") or ""
                if not _origin_is_allowed(origin, expected_origin):
                    return _finalize(JSONResponse(status_code=403, content={"detail": "Cross-origin request blocked"}))
                origin_verified = True
            elif "referer" in request.headers:
                referer = request.headers.get("referer") or ""
                if not _origin_is_allowed(referer, expected_origin):
                    return _finalize(JSONResponse(status_code=403, content={"detail": "Invalid referer origin"}))
                origin_verified = True

            has_session_cookie = bool(request.cookies.get("llm_studio_session"))
            auth_header = request.headers.get("authorization", "").strip()
            is_pure_bearer = auth_header.lower().startswith("bearer ") and not has_session_cookie
            is_login_route = path in ("/api/auth/login", "/api/auth/bearer/login")
            if has_session_cookie and not is_pure_bearer and not is_login_route:
                x_requested_with = request.headers.get("x-requested-with", "").strip().lower()
                if not (
                    origin_verified
                    or sec_fetch_site == "same-origin"
                    or x_requested_with == "xmlhttprequest"
                ):
                    return _finalize(
                        JSONResponse(
                            status_code=403,
                            content={"detail": "Missing same-origin CSRF verification header"},
                        )
                    )

        if request.method == "POST":
            for paths, limiter, err_msg in _RATE_LIMIT_RULES:
                if path in paths:
                    if not limiter.allow(_client_ip(request)):
                        return _finalize(
                            JSONResponse(
                                status_code=429,
                                content={"detail": err_msg},
                                headers={"Retry-After": "60"},
                            )
                        )
                    break

        response: Response = await call_next(request)
        return _finalize(response)
    finally:
        request_id_ctx.reset(ctx_token)


class ChangePasswordPayload(BaseModel):
    current_password: str
    new_password: str


@app.post("/api/users/me/change-password")
async def api_change_password(
    payload: ChangePasswordPayload,
    request: Request,
    response: Response,
    user: User = Depends(current_active_user),
    user_manager: UserManager = Depends(get_user_manager),
):
    response.headers["Cache-Control"] = "no-store"
    revoked = await user_manager.change_password(
        user=user,
        current_password=payload.current_password,
        new_password=payload.new_password,
        request=request,
    )
    return {
        "ok": True,
        "email": user.email,
        "revoked_sessions": revoked,
    }


# Established authentication & user management routers via fastapi-users (no open public /register)
app.include_router(fastapi_users.get_auth_router(cookie_auth_backend), prefix="/api/auth", tags=["auth"])
app.include_router(fastapi_users.get_auth_router(bearer_auth_backend), prefix="/api/auth/bearer", tags=["auth"])
app.include_router(fastapi_users.get_users_router(UserRead, UserUpdate), prefix="/api/users", tags=["users"])


@app.get("/api/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/api/state")
async def api_state(user: User = Depends(current_active_user)):
    ctrl = get_controller()
    snap = await asyncio.to_thread(ctrl.snapshot)
    snap["pending_actions"] = _pending_actions_snapshot()
    snap["viewer"] = {"id": str(user.id), "email": user.email, "is_superuser": user.is_superuser}
    snap["audits"] = await _recent_audits(15)
    return snap


class ModelInspectPayload(BaseModel):
    model: str
    subpath: str | None = None
    gguf_quant: str | None = None
    engine: str | None = None
    max_model_len: int | None = None
    gpu_tier: str | None = None
    kv_cache_dtype: str | None = None
    enable_ram_offload: bool | None = None


class LaunchCommandValidatePayload(BaseModel):
    command: str
    engine: str | None = None


@app.post("/api/model/inspect")
async def api_model_inspect(
    payload: ModelInspectPayload,
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        clean_model, clean_subpath = parse_hf_model_input(payload.model, payload.subpath)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    ctrl = get_controller()
    cfg = _get_config_snapshot(ctrl)
    with ctrl.lock:
        hf_token = str(ctrl.env_vars.get("HF_TOKEN") or "")
        remote = ctrl.state.get("remote") or {}
        gpu = dict(remote.get("gpu") or {})
        vm = dict(remote.get("vm") or {})
        sessions = list(ctrl.state.get("sessions") or [])

    inspection = await asyncio.to_thread(inspect_hf_model, clean_model, hf_token, 10.0, clean_subpath)

    try:
        eff_engine = (
            normalize_engine(payload.engine)
            if payload.engine
            else (
                str(inspection.get("recommended_engine") or cfg.get("engine") or "vllm")
                if inspection.get("verified")
                else str(cfg.get("engine") or "vllm")
            )
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    try:
        eff_max_len = int(payload.max_model_len) if payload.max_model_len is not None else int(cfg["max_model_len"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid max_model_len")
    if not (2048 <= eff_max_len <= 1048576):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="max_model_len must be between 2048 and 1048576")

    hint_cfg = dict(cfg)
    hint_cfg["engine"] = eff_engine
    gpu_mem_util, cfg_kv_dtype = ctrl._extract_concurrency_hints(hint_cfg)
    eff_kv_dtype = payload.kv_cache_dtype if payload.kv_cache_dtype is not None else cfg_kv_dtype
    eff_gguf_quant = payload.gguf_quant or inspection.get("selected_gguf_quant")
    eff_ram_offload = (
        bool(payload.enable_ram_offload)
        if payload.enable_ram_offload is not None
        else bool(cfg.get("enable_ram_offload", False))
    )
    active_hw = payload.gpu_tier or gpu.get("name") or (sessions[0].get("hardware") if sessions else None)

    concurrency = calculate_concurrency(
        model_id=clean_model,
        max_model_len=eff_max_len,
        gpu_name_or_tier=active_hw,
        detected_vram_mib=gpu.get("mem_total_mib") if not payload.gpu_tier else None,
        gpu_chain=cfg["gpu_chain"],
        gpu_mem_util=gpu_mem_util,
        engine=eff_engine,
        model_meta=inspection if inspection.get("verified") else None,
        gguf_quant=eff_gguf_quant,
        model_subpath=inspection.get("selected_safetensors_path") if inspection.get("verified") else (clean_subpath or None),
        kv_cache_dtype=eff_kv_dtype,
        detected_ram_gib=vm.get("ram_total_gib"),
        enable_ram_offload=eff_ram_offload,
        assume_high_mem=ctrl.should_assume_high_mem(
            active_hw or (cfg["gpu_chain"][0] if cfg.get("gpu_chain") else None),
            cfg,
            enable_ram_offload=eff_ram_offload,
        ),
    )
    return {"inspection": inspection, "concurrency": concurrency}


@app.post("/api/launch-command/validate")
async def api_launch_command_validate(
    payload: LaunchCommandValidatePayload,
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        parsed = parse_and_validate_full_command(payload.command, expected_engine=payload.engine)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    return {"valid": True, "parsed": parsed}


@app.get("/api/launch-command/schema")
async def api_launch_command_schema(
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    ctrl = get_controller()
    cfg = _get_config_snapshot(ctrl)
    schema = get_allowed_args_schema()
    return {
        "engines": schema["engines"],
        "protected_flags": schema["protected_flags"],
        "forbidden_operators": schema["forbidden_operators"],
        "canonical_command": ctrl.get_launch_command_preview(),
        "current_engine": cfg.get("engine", "vllm"),
    }


@app.post("/api/concurrency/preview")
async def api_concurrency_preview(
    payload: dict[str, Any],
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    ctrl = get_controller()
    cfg = _get_config_snapshot(ctrl)
    with ctrl.lock:
        remote = ctrl.state.get("remote") or {}
        gpu = dict(remote.get("gpu") or {})
        vm = dict(remote.get("vm") or {})
        sessions = list(ctrl.state.get("sessions") or [])

    try:
        engine_name = normalize_engine(str(payload["engine"])) if payload.get("engine") else str(cfg.get("engine") or "vllm")
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    try:
        raw_max_len = payload.get("max_model_len")
        max_len = int(cfg["max_model_len"]) if raw_max_len is None else int(raw_max_len)
    except (TypeError, ValueError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid max_model_len")
    if not (2048 <= max_len <= 1048576):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="max_model_len must be between 2048 and 1048576")

    model_id = str(payload.get("model") or cfg["model"]).strip()[:256]

    if "model_meta" in payload:
        raw_meta = payload.get("model_meta")
        if raw_meta is None:
            model_meta = None
        else:
            try:
                encoded = json.dumps(raw_meta)
                if len(encoded.encode("utf-8")) > MAX_MODEL_META_BYTES:
                    raise ValueError("model_meta exceeds maximum size")
                model_meta = sanitize_model_meta(raw_meta)
            except (TypeError, ValueError) as ve:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    else:
        model_meta = cfg.get("model_meta")

    hint_cfg = dict(cfg)
    hint_cfg["engine"] = engine_name
    gpu_mem_util, kv_cache_dtype = ctrl._extract_concurrency_hints(hint_cfg)
    if payload.get("extra_args") is not None:
        try:
            extra_vals = extract_extra_arg_values(engine_name, str(payload.get("extra_args") or ""))
            if engine_name == "vllm" and "--gpu-memory-utilization" in extra_vals:
                gpu_mem_util = float(extra_vals["--gpu-memory-utilization"])
            elif engine_name == "sglang" and "--mem-fraction-static" in extra_vals:
                gpu_mem_util = float(extra_vals["--mem-fraction-static"])
            if engine_name in ("vllm", "sglang") and "--kv-cache-dtype" in extra_vals:
                kv_cache_dtype = str(extra_vals["--kv-cache-dtype"])
            elif engine_name == "polystrata" and "--kv" in extra_vals:
                kv_cache_dtype = str(extra_vals["--kv"])
            elif engine_name == "llama_cpp":
                ctk = extra_vals.get("--cache-type-k")
                ctv = extra_vals.get("--cache-type-v")
                if ctk and ctv:
                    kv_cache_dtype = str(ctk) if ctk == ctv else f"{ctk}/{ctv}"
                elif ctk or ctv:
                    kv_cache_dtype = str(ctk or ctv)
        except ValueError as ve:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    if payload.get("gpu_mem_util") is not None:
        try:
            util_f = float(payload["gpu_mem_util"])
            if not math.isfinite(util_f):
                raise ValueError("gpu_mem_util must be finite")
            gpu_mem_util = max(0.50, min(0.98, util_f))
        except (TypeError, ValueError):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid gpu_mem_util")

    if payload.get("kv_cache_dtype") is not None:
        kv_cache_dtype = str(payload["kv_cache_dtype"]).strip() or None

    raw_subpath = payload.get("model_subpath")
    if raw_subpath is None:
        model_subpath = str(cfg.get("model_subpath") or "") or None
    else:
        try:
            model_subpath = validate_model_subpath(str(raw_subpath)) or None
        except ValueError as ve:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    gguf_quant = payload.get("gguf_file") or payload.get("gguf_quant")
    if not gguf_quant:
        gguf_quant = cfg.get("gguf_file") or cfg.get("gguf_quant") or None

    enable_ram_offload = (
        bool(payload["enable_ram_offload"])
        if "enable_ram_offload" in payload and payload["enable_ram_offload"] is not None
        else bool(cfg.get("enable_ram_offload", False))
    )

    detected_ram_gib = vm.get("ram_total_gib")
    if payload.get("detected_ram_gib") is not None:
        try:
            ram_f = float(payload["detected_ram_gib"])
            if math.isfinite(ram_f) and 0.0 < ram_f <= 4096.0:
                detected_ram_gib = ram_f
        except (TypeError, ValueError):
            detected_ram_gib = vm.get("ram_total_gib")

    raw_chain = payload.get("gpu_chain")
    gpu_chain = (
        [str(g).strip().upper() for g in raw_chain[:10] if str(g).strip()]
        if isinstance(raw_chain, list)
        else cfg["gpu_chain"]
    )
    active_hw = payload.get("gpu_tier") or gpu.get("name") or (sessions[0].get("hardware") if sessions else None)
    return calculate_concurrency(
        model_id=model_id,
        max_model_len=max_len,
        gpu_name_or_tier=active_hw,
        detected_vram_mib=gpu.get("mem_total_mib") if not payload.get("gpu_tier") else None,
        gpu_chain=gpu_chain,
        gpu_mem_util=gpu_mem_util,
        engine=engine_name,
        model_meta=model_meta,
        gguf_quant=str(gguf_quant) if gguf_quant else None,
        model_subpath=model_subpath,
        kv_cache_dtype=kv_cache_dtype,
        detected_ram_gib=detected_ram_gib,
        enable_ram_offload=enable_ram_offload,
        assume_high_mem=ctrl.should_assume_high_mem(
            active_hw or (gpu_chain[0] if gpu_chain else None),
            cfg,
            enable_ram_offload=enable_ram_offload,
        ),
    )


@app.post("/api/config")
async def api_update_config(
    payload: dict[str, Any],
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    ctrl = get_controller()
    async with _get_config_write_lock():
        try:
            candidate = ctrl.validate_config_patch(payload)
        except (ValueError, TypeError) as ve:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
        await _save_db_config(candidate)
        cfg = ctrl.commit_validated_config(candidate)
    await _audit(
        user.email,
        "update_config",
        f"engine={cfg['engine']} alias={cfg['served_model_name']} seqs={cfg['max_num_seqs']} model={cfg['model']}",
    )
    ctrl.log(
        f"Updated settings (engine={cfg['engine']}, alias={cfg['served_model_name']}, concurrency={cfg['max_num_seqs']})."
    )
    snap = await asyncio.to_thread(ctrl.snapshot)
    return {
        "ok": True,
        "config": cfg,
        "concurrency": snap["concurrency"],
        "launch_command_preview": snap["launch_command_preview"],
    }


class TogglePayload(BaseModel):
    enabled: bool = True


class DeployPayload(BaseModel):
    force_restart: bool = False


class StopPayload(BaseModel):
    session_name: str | None = None


class OAuthCodePayload(BaseModel):
    code: str


class OAuthDisconnectPayload(BaseModel):
    stop_runtimes_first: bool = False
    force_keep_running: bool = False
    confirm_phrase: str = ""


class ChatTestPayload(BaseModel):
    prompt: str
    max_tokens: int = 256


@app.post("/api/auto")
async def api_auto(payload: TogglePayload, user: User = Depends(current_active_user)):
    ctrl = get_controller()
    if payload.enabled:
        gpu_avail = ctrl.get_gpu_availability()
        if (
            not gpu_avail["can_launch"]
            and not gpu_avail["checked"]
            and gpu_avail["subscription_tier"] != "UNLINKED"
        ):
            gpu_avail = await asyncio.to_thread(ctrl.refresh_gpu_availability, True)
        if not gpu_avail["can_launch"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=gpu_avail.get("reason")
                or "This Google Colab account does not have access to G4, H100, or A100 GPUs.",
            )
    ctrl.set_auto_enabled(payload.enabled)
    await _audit(user.email, "set_auto", str(payload.enabled))
    return {"ok": True}


@app.post("/api/refresh")
async def api_refresh(request: Request, user: User = Depends(current_active_user)):
    ctrl = get_controller()
    started, already_running = _submit_background_action(
        request,
        "refresh",
        ctrl.refresh_colab_status,
        busy_lock=getattr(ctrl, "refresh_lock", None),
        force_check=True,
    )
    return {
        "ok": True,
        "started": started,
        "already_running": already_running,
        "status": "already_running" if already_running else "started",
    }


@app.post("/api/ping")
async def api_ping(request: Request, user: User = Depends(current_active_user)):
    ctrl = get_controller()
    sess = str(_get_config_snapshot(ctrl)["session_name"])
    started, already_running = _submit_background_action(
        request,
        "ping",
        ctrl._probe_and_keepalive,
        sess,
        busy_lock=getattr(ctrl, "probe_lock", None),
    )
    return {
        "ok": True,
        "started": started,
        "already_running": already_running,
        "status": "already_running" if already_running else "started",
    }


@app.post("/api/deploy")
async def api_deploy(
    payload: DeployPayload,
    request: Request,
    user: User = Depends(current_active_user),
):
    ctrl = get_controller()
    deploy_kwargs: dict[str, Any] = {}
    try:
        if "reset_failures" in inspect.signature(ctrl.deploy_vllm_on_active_session).parameters:
            deploy_kwargs["reset_failures"] = True
    except (TypeError, ValueError):
        pass

    started, already_running = _submit_background_action(
        request,
        "deploy",
        ctrl.deploy_vllm_on_active_session,
        payload.force_restart,
        busy_lock=getattr(ctrl, "deploy_lock", None),
        **deploy_kwargs,
    )
    if started:
        mark_queued = getattr(ctrl, "mark_deploy_queued", None)
        if callable(mark_queued):
            mark_queued(reset_failures=True)
        await _audit(user.email, "deploy_vllm", f"force={payload.force_restart}")
    return {
        "ok": True,
        "started": started,
        "already_running": already_running,
        "status": "already_running" if already_running else "started",
    }


@app.post("/api/stop-engine")
async def api_stop_engine(user: User = Depends(current_active_user)):
    ctrl = get_controller()
    sess_name = str(_get_config_snapshot(ctrl)["session_name"])
    await _audit(user.email, "stop_engine", sess_name)
    return await asyncio.to_thread(ctrl.stop_remote_engine)


@app.post("/api/stop-session")
async def api_stop_session(
    payload: StopPayload,
    request: Request,
    user: User = Depends(current_active_user),
):
    ctrl = get_controller()
    if payload.session_name and not STOP_TARGET_RE.match(payload.session_name):
        raise HTTPException(status_code=400, detail="Invalid session identifier")
    target = str(payload.session_name or _get_config_snapshot(ctrl)["session_name"])
    started, already_running = _submit_background_action(
        request,
        "stop_session",
        ctrl.stop_remote_session,
        payload.session_name,
        busy_lock=getattr(ctrl, "stop_lock", None),
    )
    if started:
        await _audit(user.email, "stop_session", target)
    return {
        "ok": True,
        "started": started,
        "already_running": already_running,
        "status": "already_running" if already_running else "started",
    }


@app.post("/api/chat/test")
async def api_chat_test(
    payload: ChatTestPayload,
    request: Request,
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    prompt = (payload.prompt or "").strip()
    if not (1 <= len(prompt) <= 2000):
        raise HTTPException(status_code=400, detail="prompt must be between 1 and 2000 characters")
    if not (16 <= int(payload.max_tokens) <= 1024):
        raise HTTPException(status_code=400, detail="max_tokens must be between 16 and 1024")

    ctrl = get_controller()
    target_info = _get_chat_proxy_target(ctrl)
    active_engine = str(target_info.get("engine") or "vllm")
    engine_label = {
        "vllm": "vLLM",
        "sglang": "SGLang",
        "llama_cpp": "llama.cpp",
        "polystrata": "PolyStrata",
    }.get(active_engine, active_engine)
    served_model = str(target_info.get("served_model_name") or "qwen3.8-27b")
    vllm_api_key = str(target_info.get("api_key") or "")

    raw_port = target_info.get("port")
    bound_port: int | None = None
    if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1024 <= raw_port <= 65535:
        bound_port = raw_port

    if not target_info.get("running") or bound_port is None:
        raise HTTPException(
            status_code=503,
            detail=f"Local {engine_label} endpoint is unavailable. Ensure the runtime and SSH tunnel are online.",
        )

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if vllm_api_key:
        headers["Authorization"] = f"Bearer {vllm_api_key}"

    target_url = f"http://127.0.0.1:{bound_port}/v1/chat/completions"
    req_body = {
        "model": served_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(payload.max_tokens),
        "stream": False,
    }

    shared_client: httpx.AsyncClient | None = getattr(request.app.state, "chat_http_client", None)
    if shared_client is None:
        raise HTTPException(
            status_code=503,
            detail=f"Local {engine_label} proxy client is not ready.",
        )

    t0 = time.monotonic()
    buf = bytearray()
    try:
        async with shared_client.stream("POST", target_url, json=req_body, headers=headers) as upstream:
            if 300 <= upstream.status_code < 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Upstream {engine_label} returned unexpected redirect (HTTP {upstream.status_code}).",
                )
            if upstream.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Upstream {engine_label} returned HTTP {upstream.status_code}.",
                )
            cl_raw = (upstream.headers or {}).get("content-length")
            if cl_raw is not None:
                try:
                    if int(cl_raw) > MAX_CHAT_TEST_RESPONSE_BYTES:
                        raise HTTPException(
                            status_code=502,
                            detail=f"Upstream {engine_label} response exceeded 2 MiB limit.",
                        )
                except ValueError:
                    pass
            async for chunk in upstream.aiter_bytes(chunk_size=65536):
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > MAX_CHAT_TEST_RESPONSE_BYTES:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Upstream {engine_label} response exceeded 2 MiB limit.",
                    )
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail=f"Local {engine_label} endpoint timed out.")
    except httpx.HTTPError:
        raise HTTPException(
            status_code=503,
            detail=f"Local {engine_label} endpoint is unavailable. Ensure the runtime and SSH tunnel are online.",
        )

    elapsed_sec = max(0.001, time.monotonic() - t0)
    latency_ms = int(elapsed_sec * 1000)

    try:
        data = json.loads(buf.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=502, detail=f"Invalid JSON response from local {engine_label} endpoint.")

    choices = data.get("choices") if isinstance(data, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else {}
    msg = first.get("message") if isinstance(first, dict) else {}
    reply = str((msg or {}).get("content") or "")
    reasoning = str((msg or {}).get("reasoning_content") or (msg or {}).get("reasoning") or "")
    model_used = str((data.get("model") if isinstance(data, dict) else None) or served_model)

    usage = data.get("usage") if isinstance(data, dict) and isinstance(data.get("usage"), dict) else {}
    timings = data.get("timings") if isinstance(data, dict) and isinstance(data.get("timings"), dict) else {}

    raw_comp = usage.get("completion_tokens")
    if raw_comp is None:
        raw_comp = timings.get("predicted_n")
    raw_prompt = usage.get("prompt_tokens")
    if raw_prompt is None:
        raw_prompt = timings.get("prompt_n")

    completion_tokens = (
        int(raw_comp)
        if isinstance(raw_comp, (int, float)) and not isinstance(raw_comp, bool) and raw_comp >= 0
        else None
    )
    prompt_tokens = (
        int(raw_prompt)
        if isinstance(raw_prompt, (int, float)) and not isinstance(raw_prompt, bool) and raw_prompt >= 0
        else None
    )

    tokens_per_sec: float | None = None
    raw_pred_tps = timings.get("predicted_per_second")
    if isinstance(raw_pred_tps, (int, float)) and not isinstance(raw_pred_tps, bool) and raw_pred_tps > 0:
        tokens_per_sec = round(float(raw_pred_tps), 1)
    elif completion_tokens is not None and completion_tokens > 0:
        tokens_per_sec = round(completion_tokens / elapsed_sec, 1)

    ctrl.record_activity()
    ctrl.record_token_speed(
        measured_tps=tokens_per_sec,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        latency_ms=latency_ms,
    )
    return {
        "reply": reply,
        "reasoning": reasoning,
        "latency_ms": latency_ms,
        "model": model_used,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "tokens_per_sec": tokens_per_sec,
        "experimental": True,
    }


@app.post("/api/colab-oauth/start")
async def api_colab_oauth_start(response: Response, user: User = Depends(current_superuser)):
    ctrl = get_controller()
    response.headers["Cache-Control"] = "no-store"
    try:
        res = await asyncio.to_thread(ctrl.start_colab_oauth_flow)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    await _audit(user.email, "colab_oauth_start", "initiated")
    return res


@app.post("/api/colab-oauth/finish")
async def api_colab_oauth_finish(
    payload: OAuthCodePayload,
    response: Response,
    user: User = Depends(current_superuser),
):
    ctrl = get_controller()
    response.headers["Cache-Control"] = "no-store"
    try:
        res = await asyncio.to_thread(ctrl.finish_colab_oauth_flow, payload.code)
    except ValueError as ve:
        await _audit(user.email, "colab_oauth_finish", "ok=False")
        raise HTTPException(status_code=400, detail=str(ve))
    await _audit(user.email, "colab_oauth_finish", f"ok=True email={res.get('email', 'unknown')}")
    return res


@app.post("/api/colab-oauth/disconnect")
async def api_colab_oauth_disconnect(
    response: Response,
    payload: OAuthDisconnectPayload | None = Body(default=None),
    user: User = Depends(current_superuser),
):
    ctrl = get_controller()
    req = payload or OAuthDisconnectPayload()
    response.headers["Cache-Control"] = "no-store"
    try:
        res = await asyncio.to_thread(
            ctrl.disconnect_colab_account,
            stop_runtimes_first=req.stop_runtimes_first,
            force_keep_running=req.force_keep_running,
            confirm_phrase=req.confirm_phrase,
        )
    except ColabDisconnectBlockedError as blocked:
        await _audit(
            user.email,
            "colab_oauth_disconnect_blocked",
            f"code={blocked.code} active_sessions={len(blocked.active_sessions)} active_assignments={blocked.active_assignments}",
        )
        return JSONResponse(
            status_code=blocked.status_code,
            content={
                "detail": blocked.detail,
                "code": blocked.code,
                "active_sessions": blocked.active_sessions,
                "active_assignments": blocked.active_assignments,
            },
            headers={"Cache-Control": "no-store"},
        )

    prev = res.get("previous_email") or "none"
    if res.get("forced_with_active_runtimes"):
        left_sessions = res.get("left_running_sessions") or []
        left_ids = [s.get("endpoint") or s.get("name") or "?" for s in left_sessions]
        left_count = max(len(left_sessions), int(res.get("left_running_assignments") or 0))
        audit_detail = (
            f"force_disconnected prev={prev} active_runtimes_left_billing={left_count} "
            f"sessions={','.join(left_ids) or 'unlisted'}"
        )
    elif res.get("stopped_sessions"):
        audit_detail = f"stopped_and_disconnected prev={prev} stopped={','.join(res['stopped_sessions'])}"
    else:
        audit_detail = f"disconnected prev={prev}"

    await _audit(user.email, "colab_oauth_disconnect", audit_detail)
    return {
        "ok": True,
        "disconnected": True,
        "previous_email": res.get("previous_email"),
        "stopped_sessions": res.get("stopped_sessions", []),
        "forced_with_active_runtimes": bool(res.get("forced_with_active_runtimes", False)),
    }


def _ws_origin_allowed(websocket: WebSocket) -> bool:
    sec_fetch_site = (websocket.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site and sec_fetch_site != "same-origin":
        return False
    origin = (websocket.headers.get("origin") or "").strip()
    if not origin:
        return False
    is_https = COOKIE_SECURE or websocket.url.scheme in ("https", "wss")
    if not is_https and TRUST_PROXY_HEADERS:
        peer = websocket.client.host if websocket.client else ""
        if _is_trusted_proxy_ip(peer):
            xfp = (websocket.headers.get("x-forwarded-proto") or "").strip().lower()
            hops = [h.strip() for h in xfp.split(",") if h.strip()]
            if hops and hops[-1] == "https":
                is_https = True
    expected_scheme = "https" if is_https else "http"
    host = (websocket.headers.get("host") or "").strip().lower()
    expected_origin = f"{expected_scheme}://{host}" if host else ""
    return _origin_is_allowed(origin, expected_origin)


async def _authenticate_ws_superuser(websocket: WebSocket) -> User | None:
    token = (websocket.cookies.get("llm_studio_session") or "").strip()
    if not token:
        return None
    async with async_session_maker() as session:
        async for user_db in get_user_db(session):
            async for token_db in get_access_token_db(session):
                strategy = get_database_strategy(token_db)
                user_manager = UserManager(user_db)
                user = await strategy.read_token(token, user_manager)
                if user is not None and getattr(user, "is_active", False) and getattr(user, "is_superuser", False):
                    return user
                return None
    return None


@app.get("/api/dev/state")
async def api_dev_state(response: Response, user: User = Depends(current_superuser)):
    _ = user
    response.headers["Cache-Control"] = "no-store"
    ctrl = get_controller()
    return await asyncio.to_thread(ctrl.get_dev_snapshot)


@app.websocket("/api/dev/ssh")
async def api_dev_ssh(websocket: WebSocket):
    global _active_ssh_count
    if not _ws_origin_allowed(websocket):
        await websocket.close(code=4403, reason="Cross-origin WebSocket blocked")
        return
    user = await _authenticate_ws_superuser(websocket)
    if user is None:
        await websocket.close(code=4401, reason="Unauthorized")
        return
    peer_ip = websocket.client.host if websocket.client else "unknown"
    if not _dev_ssh_limiter.allow(f"{user.id}:{peer_ip}"):
        await websocket.close(code=4429, reason="Too many SSH terminal sessions")
        return

    with _active_ssh_lock:
        if _active_ssh_count >= _MAX_CONCURRENT_SSH:
            await websocket.close(code=4429, reason="Maximum concurrent SSH sessions reached")
            return
        _active_ssh_count += 1

    proc: subprocess.Popen[bytes] | None = None
    master_fd: int | None = None
    sess_name = ""
    await websocket.accept()
    try:
        ctrl = get_controller()
        await websocket.send_text(json.dumps({"type": "status", "status": "connecting", "detail": "Preparing pinned SSH session to Colab runtime..."}))
        try:
            ssh_cmd, ssh_env, sess_name = await asyncio.to_thread(ctrl.build_interactive_ssh_command)
        except Exception as exc:
            await websocket.send_text(json.dumps({"type": "error", "detail": ctrl._scrub_secrets(str(exc))}))
            await websocket.close(code=1011)
            return

        master_fd, slave_fd = pty.openpty()
        try:
            winsize = struct.pack("HHHH", 28, 110, 0, 0)
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)
            proc = subprocess.Popen(
                ssh_cmd,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=ssh_env,
                start_new_session=True,
                close_fds=True,
                shell=False,
            )
        finally:
            os.close(slave_fd)

        await _audit(user.email, "dev_ssh_open", f"session={sess_name} ip={peer_ip}")
        await websocket.send_text(json.dumps({"type": "status", "status": "connected", "session": sess_name}))

        loop = asyncio.get_running_loop()
        read_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=128)
        fd_ref = master_fd

        def _on_pty_readable() -> None:
            try:
                chunk = os.read(fd_ref, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                with suppress(Exception):
                    loop.remove_reader(fd_ref)
                with suppress(asyncio.QueueFull):
                    read_queue.put_nowait(None)
                return
            if read_queue.full():
                with suppress(asyncio.QueueEmpty):
                    read_queue.get_nowait()
            with suppress(asyncio.QueueFull):
                read_queue.put_nowait(chunk)

        loop.add_reader(fd_ref, _on_pty_readable)

        async def _pump_stdout() -> None:
            try:
                while True:
                    chunk = await read_queue.get()
                    if chunk is None:
                        break
                    text = ctrl._scrub_secrets(chunk.decode("utf-8", errors="replace"))
                    if text:
                        await websocket.send_text(json.dumps({"type": "output", "data": text}))
            finally:
                with suppress(Exception):
                    loop.remove_reader(fd_ref)

        async def _pump_stdin() -> None:
            while True:
                raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=_DEV_SSH_IDLE_TIMEOUT_SEC)
                if len(raw_msg) > 16384:
                    continue
                try:
                    msg = json.loads(raw_msg)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "input":
                    data = str(msg.get("data") or "")[:8192]
                    if data and master_fd is not None:
                        encoded = data.encode("utf-8", errors="ignore")
                        await asyncio.to_thread(os.write, master_fd, encoded)
                elif mtype == "resize" and master_fd is not None:
                    try:
                        cols = max(20, min(300, int(msg.get("cols") or 110)))
                        rows = max(5, min(120, int(msg.get("rows") or 28)))
                        fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
                    except (TypeError, ValueError, OSError):
                        pass

        out_task = asyncio.create_task(_pump_stdout())
        in_task = asyncio.create_task(_pump_stdin())
        done, pending = await asyncio.wait({out_task, in_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        for task in done:
            exc = task.exception()
            if isinstance(exc, asyncio.TimeoutError):
                with suppress(Exception):
                    await websocket.send_text(json.dumps({"type": "status", "status": "disconnected", "detail": "SSH console closed after 20m inactivity."}))
            elif exc is not None and not isinstance(exc, (WebSocketDisconnect, RuntimeError)):
                logger.warning("Dev SSH stream error", extra={"error": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        if master_fd is not None:
            with suppress(Exception):
                asyncio.get_running_loop().remove_reader(master_fd)
            with suppress(OSError):
                os.close(master_fd)
        if proc is not None:
            if proc.poll() is None:
                with suppress(OSError):
                    pgid = os.getpgid(proc.pid)
                    if pgid != os.getpgid(os.getpid()):
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, 2.0)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    with suppress(Exception):
                        await asyncio.to_thread(proc.wait, 1.0)
            else:
                with suppress(Exception):
                    await asyncio.to_thread(proc.wait, 1.0)
        with _active_ssh_lock:
            _active_ssh_count = max(0, _active_ssh_count - 1)


@app.websocket("/api/dev/logs")
async def api_dev_logs(websocket: WebSocket):
    global _active_log_streams_count
    if not _ws_origin_allowed(websocket):
        await websocket.close(code=4403, reason="Cross-origin WebSocket blocked")
        return
    user = await _authenticate_ws_superuser(websocket)
    if user is None:
        await websocket.close(code=4401, reason="Unauthorized")
        return
    source = (websocket.query_params.get("source") or "bootstrap").strip().lower()
    if source not in ("bootstrap", "engine"):
        await websocket.close(code=4400, reason="Invalid log source")
        return
    peer_ip = websocket.client.host if websocket.client else "unknown"
    if not _dev_logs_limiter.allow(f"{user.id}:{peer_ip}"):
        await websocket.close(code=4429, reason="Too many live log streams")
        return

    with _active_log_streams_lock:
        if _active_log_streams_count >= _MAX_CONCURRENT_LOG_STREAMS:
            await websocket.close(code=4429, reason="Maximum concurrent log streams reached")
            return
        _active_log_streams_count += 1

    proc: asyncio.subprocess.Process | None = None
    await websocket.accept()
    try:
        ctrl = get_controller()
        await websocket.send_text(json.dumps({"type": "status", "status": "connecting", "source": source}))
        try:
            ssh_cmd, ssh_env, sess_name = await asyncio.to_thread(ctrl.build_log_stream_ssh_command, source)
        except Exception as exc:
            await websocket.send_text(json.dumps({"type": "status", "status": "fallback", "source": source, "detail": ctrl._scrub_secrets(str(exc))}))
            await websocket.close(code=1011)
            return

        proc = await asyncio.create_subprocess_exec(
            *ssh_cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=ssh_env,
            start_new_session=True,
            close_fds=True,
        )
        await websocket.send_text(json.dumps({"type": "status", "status": "streaming", "session": sess_name, "source": source}))

        async def _pump_log_stdout() -> None:
            assert proc is not None and proc.stdout is not None
            sent_reset = False
            while True:
                chunk = await asyncio.wait_for(proc.stdout.read(4096), timeout=_DEV_LOG_STREAM_MAX_SEC)
                if not chunk:
                    break
                text = ctrl._scrub_secrets(chunk.decode("utf-8", errors="replace"))
                if text:
                    if not sent_reset:
                        await websocket.send_text(json.dumps({"type": "reset", "source": source}))
                        sent_reset = True
                    await websocket.send_text(json.dumps({"type": "chunk", "source": source, "data": text}))

        async def _watch_client_close() -> None:
            while True:
                await asyncio.wait_for(websocket.receive_text(), timeout=_DEV_LOG_STREAM_MAX_SEC)

        out_task = asyncio.create_task(_pump_log_stdout())
        in_task = asyncio.create_task(_watch_client_close())
        done, pending = await asyncio.wait({out_task, in_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        for task in done:
            with suppress(WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
                task.result()
        if out_task in done and proc.returncode not in (None, 0) and proc.stderr is not None:
            err_raw = await asyncio.wait_for(proc.stderr.read(512), timeout=1.0)
            detail = ctrl._scrub_secrets(err_raw.decode("utf-8", errors="replace").strip())
            with suppress(Exception):
                await websocket.send_text(json.dumps({"type": "status", "status": "fallback", "source": source, "detail": detail or "Log stream ended."}))
    except WebSocketDisconnect:
        pass
    finally:
        if proc is not None and proc.returncode is None:
            with suppress(OSError):
                pgid = os.getpgid(proc.pid)
                if pgid != os.getpgid(os.getpid()):
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                with suppress(OSError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                with suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
        with _active_log_streams_lock:
            _active_log_streams_count = max(0, _active_log_streams_count - 1)
        if sess_name:
            with suppress(Exception):
                await _audit(user.email, "dev_ssh_close", f"session={sess_name} ip={peer_ip}")
        with suppress(Exception):
            await websocket.close()


@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path == "api":
        raise HTTPException(status_code=404, detail="Not found")
    if not FRONTEND_DIST.exists():
        raise HTTPException(status_code=503, detail="Frontend bundle not built")
    dist_root = FRONTEND_DIST.resolve()
    if full_path:
        candidate = (dist_root / full_path).resolve()
        if candidate.is_file() and candidate.is_relative_to(dist_root):
            cache_ctrl = "public, max-age=31536000, immutable" if full_path.startswith("assets/") else "no-cache"
            return FileResponse(candidate, headers={"Cache-Control": cache_ctrl})
    return FileResponse(dist_root / "index.html", headers={"Cache-Control": "no-cache"})
