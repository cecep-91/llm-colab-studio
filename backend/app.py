"""Hardened FastAPI application with fastapi-users Auth, PostgreSQL persistence, Rate Limiting, and SPA hosting."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import ipaddress
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse
import httpx
from pydantic import BaseModel
from sqlalchemy import desc, select

from backend.auth import (
    UserRead,
    UserUpdate,
    bearer_auth_backend,
    cookie_auth_backend,
    current_active_user,
    ensure_initial_admin,
    fastapi_users,
)
from backend.colab_engine import (
    MAX_MODEL_META_BYTES,
    STOP_TARGET_RE,
    ColabDisconnectBlockedError,
    ColabEngineController,
)
from backend.concurrency import calculate_concurrency
from backend.db import (
    AuditLogRow,
    RuntimeConfigRow,
    User,
    async_session_maker,
    create_db_and_tables,
)
from backend.hf_inspector import inspect_hf_model, sanitize_model_meta
from backend.launch_args import (
    extract_extra_arg_values,
    get_allowed_args_schema,
    normalize_engine,
    parse_and_validate_full_command,
    validate_model_id,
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

LOGIN_MAX_ATTEMPTS = int(os.environ.get("LOGIN_RATE_LIMIT_PER_MIN", "5"))
LOGIN_WINDOW_SEC = 60.0
_login_lock = threading.Lock()
_login_buckets: dict[str, deque[float]] = {}

OAUTH_MAX_ATTEMPTS = int(os.environ.get("OAUTH_RATE_LIMIT_PER_MIN", "10"))
OAUTH_WINDOW_SEC = 60.0
_oauth_rl_lock = threading.Lock()
_oauth_rl_buckets: dict[str, deque[float]] = {}
OAUTH_RATE_LIMITED_PATHS = (
    "/api/colab-oauth/start",
    "/api/colab-oauth/finish",
    "/api/colab-oauth/disconnect",
)

CHAT_TEST_MAX_ATTEMPTS = int(os.environ.get("CHAT_TEST_RATE_LIMIT_PER_MIN", "20"))
CHAT_TEST_WINDOW_SEC = 60.0
_chat_rl_lock = threading.Lock()
_chat_rl_buckets: dict[str, deque[float]] = {}

MODEL_INSPECT_MAX_ATTEMPTS = int(os.environ.get("MODEL_INSPECT_RATE_LIMIT_PER_MIN", "20"))
MODEL_INSPECT_WINDOW_SEC = 60.0
_inspect_rl_lock = threading.Lock()
_inspect_rl_buckets: dict[str, deque[float]] = {}

LAUNCH_VALIDATE_MAX_ATTEMPTS = int(os.environ.get("LAUNCH_VALIDATE_RATE_LIMIT_PER_MIN", "60"))
LAUNCH_VALIDATE_WINDOW_SEC = 60.0
_validate_rl_lock = threading.Lock()
_validate_rl_buckets: dict[str, deque[float]] = {}

current_superuser = fastapi_users.current_user(active=True, superuser=True)

controller: ColabEngineController | None = None


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    try:
        ip_obj = ipaddress.ip_address(peer)
        trusted_proxy = ip_obj.is_private or ip_obj.is_loopback
    except ValueError:
        trusted_proxy = False
    if trusted_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return xff.split(",")[0].strip()
        xri = request.headers.get("x-real-ip", "")
        if xri:
            return xri.strip()
    return peer


def _allow_login_attempt(ip: str) -> bool:
    now = time.monotonic()
    with _login_lock:
        q = _login_buckets.setdefault(ip, deque())
        while q and now - q[0] > LOGIN_WINDOW_SEC:
            q.popleft()
        if len(q) >= LOGIN_MAX_ATTEMPTS:
            return False
        q.append(now)
        return True


def reset_login_rate_limits() -> None:
    with _login_lock:
        _login_buckets.clear()


def _allow_oauth_attempt(ip: str) -> bool:
    now = time.monotonic()
    with _oauth_rl_lock:
        q = _oauth_rl_buckets.setdefault(ip, deque())
        while q and now - q[0] > OAUTH_WINDOW_SEC:
            q.popleft()
        if len(q) >= OAUTH_MAX_ATTEMPTS:
            return False
        q.append(now)
        return True


def reset_oauth_rate_limits() -> None:
    with _oauth_rl_lock:
        _oauth_rl_buckets.clear()


def _allow_chat_test_attempt(ip: str) -> bool:
    now = time.monotonic()
    with _chat_rl_lock:
        q = _chat_rl_buckets.setdefault(ip, deque())
        while q and now - q[0] > CHAT_TEST_WINDOW_SEC:
            q.popleft()
        if len(q) >= CHAT_TEST_MAX_ATTEMPTS:
            return False
        q.append(now)
        return True


def reset_chat_test_rate_limits() -> None:
    with _chat_rl_lock:
        _chat_rl_buckets.clear()


def _allow_model_inspect_attempt(ip: str) -> bool:
    now = time.monotonic()
    with _inspect_rl_lock:
        q = _inspect_rl_buckets.setdefault(ip, deque())
        while q and now - q[0] > MODEL_INSPECT_WINDOW_SEC:
            q.popleft()
        if len(q) >= MODEL_INSPECT_MAX_ATTEMPTS:
            return False
        q.append(now)
        return True


def reset_model_inspect_rate_limits() -> None:
    with _inspect_rl_lock:
        _inspect_rl_buckets.clear()


def _allow_launch_validate_attempt(ip: str) -> bool:
    now = time.monotonic()
    with _validate_rl_lock:
        q = _validate_rl_buckets.setdefault(ip, deque())
        while q and now - q[0] > LAUNCH_VALIDATE_WINDOW_SEC:
            q.popleft()
        if len(q) >= LAUNCH_VALIDATE_MAX_ATTEMPTS:
            return False
        q.append(now)
        return True


def reset_launch_validate_rate_limits() -> None:
    with _validate_rl_lock:
        _validate_rl_buckets.clear()


async def _load_db_config(ctrl: ColabEngineController) -> None:
    async with async_session_maker() as session:
        res = await session.execute(select(RuntimeConfigRow).where(RuntimeConfigRow.id == 1))
        row = res.scalar_one_or_none()
        if row:
            ctrl.apply_loaded_config(json.loads(row.config_json))


async def _save_db_config(cfg: dict[str, Any]) -> None:
    async with async_session_maker() as session:
        res = await session.execute(select(RuntimeConfigRow).where(RuntimeConfigRow.id == 1))
        row = res.scalar_one_or_none()
        payload = json.dumps(cfg)
        if row is None:
            session.add(RuntimeConfigRow(id=1, config_json=payload))
        else:
            row.config_json = payload
        await session.commit()


async def _audit(actor: str, action: str, detail: str) -> None:
    async with async_session_maker() as session:
        session.add(AuditLogRow(actor=actor, action=action, detail=detail[:500]))
        await session.commit()


async def _recent_audits(limit: int = 15) -> list[dict[str, Any]]:
    async with async_session_maker() as session:
        res = await session.execute(select(AuditLogRow).order_by(desc(AuditLogRow.id)).limit(limit))
        rows = res.scalars().all()
        return [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "detail": r.detail,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]


def get_controller() -> ColabEngineController:
    assert controller is not None, "Controller not initialized"
    return controller


@asynccontextmanager
async def lifespan(app: FastAPI):
    global controller
    await create_db_and_tables()
    await ensure_initial_admin()

    honor_auto = os.environ.get("DISABLE_AUTOSTART", "").lower() not in ("1", "true", "yes")
    controller = ColabEngineController(honor_autostart=honor_auto)
    await _load_db_config(controller)

    worker = None
    if os.environ.get("DISABLE_WORKER", "").lower() not in ("1", "true", "yes"):
        worker = threading.Thread(target=controller.worker_loop, daemon=True)
        worker.start()
    try:
        yield
    finally:
        if controller:
            controller.stop_event.set()
            controller.stop_tunnel()


app = FastAPI(
    title="LLM Colab Studio API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


def _with_security_headers(response: Response) -> Response:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    return response


@app.middleware("http")
async def security_headers_and_csrf_middleware(request: Request, call_next):
    # Enforce same-origin / allowed-origin check on state-mutating requests (CSRF defense-in-depth)
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/"):
        sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
        if sec_fetch_site == "cross-site":
            return _with_security_headers(
                JSONResponse(status_code=403, content={"detail": "Cross-site request blocked"})
            )
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")
        host = request.headers.get("host", "")
        if origin:
            parsed = urlparse(origin)
            if (not parsed.netloc or parsed.netloc != host) and origin not in ALLOWED_ORIGINS:
                return _with_security_headers(
                    JSONResponse(status_code=403, content={"detail": "Cross-origin request blocked"})
                )
        elif referer:
            parsed_ref = urlparse(referer)
            ref_origin = f"{parsed_ref.scheme}://{parsed_ref.netloc}"
            if (not parsed_ref.netloc or parsed_ref.netloc != host) and ref_origin not in ALLOWED_ORIGINS:
                return _with_security_headers(
                    JSONResponse(status_code=403, content={"detail": "Invalid referer origin"})
                )

    # Brute-force protection on login endpoints (default 5 attempts / 60s / client IP)
    if request.method == "POST" and request.url.path in ("/api/auth/login", "/api/auth/bearer/login"):
        if not _allow_login_attempt(_client_ip(request)):
            return _with_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many login attempts. Please wait 60 seconds."},
                    headers={"Retry-After": "60"},
                )
            )

    # Dedicated rate limiting on Colab OAuth endpoints (default 10 attempts / 60s / client IP)
    if request.method == "POST" and request.url.path in OAUTH_RATE_LIMITED_PATHS:
        if not _allow_oauth_attempt(_client_ip(request)):
            return _with_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many Colab OAuth requests. Please wait 60 seconds."},
                    headers={"Retry-After": "60"},
                )
            )

    # Rate limiting on built-in Quick Test Chat endpoint (default 20 requests / 60s / client IP)
    if request.method == "POST" and request.url.path == "/api/chat/test":
        if not _allow_chat_test_attempt(_client_ip(request)):
            return _with_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many quick test chat requests. Please wait 60 seconds."},
                    headers={"Retry-After": "60"},
                )
            )

    # Rate limiting on HuggingFace model inspector endpoint (default 20 requests / 60s / client IP)
    if request.method == "POST" and request.url.path == "/api/model/inspect":
        if not _allow_model_inspect_attempt(_client_ip(request)):
            return _with_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many model inspection requests. Please wait 60 seconds."},
                    headers={"Retry-After": "60"},
                )
            )

    # Rate limiting on launch command validator endpoint (default 60 requests / 60s / client IP)
    if request.method == "POST" and request.url.path == "/api/launch-command/validate":
        if not _allow_launch_validate_attempt(_client_ip(request)):
            return _with_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many launch command validation requests. Please wait 60 seconds."},
                    headers={"Retry-After": "60"},
                )
            )

    response: Response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return _with_security_headers(response)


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
    snap = ctrl.snapshot()
    snap["viewer"] = {"id": str(user.id), "email": user.email, "is_superuser": user.is_superuser}
    snap["audits"] = await _recent_audits(15)
    return snap


class ModelInspectPayload(BaseModel):
    model: str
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
        clean_model = validate_model_id(payload.model)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    ctrl = get_controller()
    with ctrl.lock:
        hf_token = str(ctrl.env_vars.get("HF_TOKEN") or "")
        cfg = dict(ctrl.config)
        remote = ctrl.state.get("remote") or {}
        gpu = dict(remote.get("gpu") or {})
        vm = dict(remote.get("vm") or {})
        sessions = list(ctrl.state.get("sessions") or [])

    inspection = await asyncio.to_thread(inspect_hf_model, clean_model, hf_token)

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
        kv_cache_dtype=eff_kv_dtype,
        detected_ram_gib=vm.get("ram_total_gib"),
        enable_ram_offload=eff_ram_offload,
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
    schema = get_allowed_args_schema()
    return {
        "engines": schema["engines"],
        "protected_flags": schema["protected_flags"],
        "forbidden_operators": schema["forbidden_operators"],
        "canonical_command": ctrl.get_launch_command_preview(),
        "current_engine": ctrl.config.get("engine", "vllm"),
    }


@app.post("/api/concurrency/preview")
async def api_concurrency_preview(
    payload: dict[str, Any],
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    ctrl = get_controller()
    snap = ctrl.snapshot()
    cfg = snap["config"]
    remote = snap["state"]["remote"] or {}
    gpu = remote.get("gpu") or {}
    vm = remote.get("vm") or {}
    sessions = snap["state"]["sessions"] or []

    try:
        engine = normalize_engine(str(payload["engine"])) if payload.get("engine") else str(cfg.get("engine") or "vllm")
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
    hint_cfg["engine"] = engine
    gpu_mem_util, kv_cache_dtype = ctrl._extract_concurrency_hints(hint_cfg)
    if payload.get("extra_args") is not None:
        try:
            extra_vals = extract_extra_arg_values(engine, str(payload.get("extra_args") or ""))
            if engine == "vllm" and "--gpu-memory-utilization" in extra_vals:
                gpu_mem_util = float(extra_vals["--gpu-memory-utilization"])
            elif engine == "sglang" and "--mem-fraction-static" in extra_vals:
                gpu_mem_util = float(extra_vals["--mem-fraction-static"])
            if engine in ("vllm", "sglang") and "--kv-cache-dtype" in extra_vals:
                kv_cache_dtype = str(extra_vals["--kv-cache-dtype"])
            elif engine == "llama_cpp":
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
            gpu_mem_util = max(0.50, min(0.98, float(payload["gpu_mem_util"])))
        except (TypeError, ValueError):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid gpu_mem_util")

    if payload.get("kv_cache_dtype") is not None:
        kv_cache_dtype = str(payload["kv_cache_dtype"]).strip() or None

    gguf_quant = payload.get("gguf_quant")
    if gguf_quant is None:
        gguf_quant = payload.get("gguf_file") or cfg.get("gguf_quant") or cfg.get("gguf_file") or None

    enable_ram_offload = (
        bool(payload["enable_ram_offload"])
        if "enable_ram_offload" in payload and payload["enable_ram_offload"] is not None
        else bool(cfg.get("enable_ram_offload", False))
    )

    detected_ram_gib = vm.get("ram_total_gib")
    if payload.get("detected_ram_gib") is not None:
        try:
            detected_ram_gib = float(payload["detected_ram_gib"])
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
        engine=engine,
        model_meta=model_meta,
        gguf_quant=str(gguf_quant) if gguf_quant else None,
        kv_cache_dtype=kv_cache_dtype,
        detected_ram_gib=detected_ram_gib,
        enable_ram_offload=enable_ram_offload,
    )


@app.post("/api/config")
async def api_update_config(
    payload: dict[str, Any],
    response: Response,
    user: User = Depends(current_active_user),
):
    response.headers["Cache-Control"] = "no-store"
    ctrl = get_controller()
    try:
        cfg = ctrl.validate_and_update_config(payload)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    await _save_db_config(cfg)
    await _audit(
        user.email,
        "update_config",
        f"engine={cfg['engine']} alias={cfg['served_model_name']} seqs={cfg['max_num_seqs']} model={cfg['model']}",
    )
    ctrl.log(
        f"Updated settings (engine={cfg['engine']}, alias={cfg['served_model_name']}, concurrency={cfg['max_num_seqs']})."
    )
    snap = ctrl.snapshot()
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
async def api_refresh(user: User = Depends(current_active_user)):
    ctrl = get_controller()
    threading.Thread(
        target=ctrl.refresh_colab_status,
        kwargs={"force_check": True},
        daemon=True,
    ).start()
    return {"ok": True}


@app.post("/api/ping")
async def api_ping(user: User = Depends(current_active_user)):
    ctrl = get_controller()
    sess = ctrl.config["session_name"]
    threading.Thread(target=ctrl._probe_and_keepalive, args=(sess,), daemon=True).start()
    return {"ok": True}


@app.post("/api/deploy")
async def api_deploy(payload: DeployPayload, user: User = Depends(current_active_user)):
    ctrl = get_controller()
    await _audit(user.email, "deploy_vllm", f"force={payload.force_restart}")
    threading.Thread(target=ctrl.deploy_vllm_on_active_session, args=(payload.force_restart,), daemon=True).start()
    return {"ok": True}


@app.post("/api/stop-engine")
async def api_stop_engine(user: User = Depends(current_active_user)):
    ctrl = get_controller()
    await _audit(user.email, "stop_engine", str(ctrl.config["session_name"]))
    return await asyncio.to_thread(ctrl.stop_remote_engine)


@app.post("/api/tunnel")
async def api_tunnel(payload: TogglePayload, user: User = Depends(current_active_user)):
    ctrl = get_controller()
    if payload.enabled:
        threading.Thread(target=ctrl.start_tunnel, daemon=True).start()
    else:
        ctrl.stop_tunnel()
    await _audit(user.email, "toggle_tunnel", str(payload.enabled))
    return {"ok": True}


@app.post("/api/stop-session")
async def api_stop_session(payload: StopPayload, user: User = Depends(current_active_user)):
    ctrl = get_controller()
    if payload.session_name and not STOP_TARGET_RE.match(payload.session_name):
        raise HTTPException(status_code=400, detail="Invalid session identifier")
    await _audit(user.email, "stop_session", str(payload.session_name or ctrl.config["session_name"]))
    threading.Thread(target=ctrl.stop_remote_session, args=(payload.session_name,), daemon=True).start()
    return {"ok": True}


@app.post("/api/chat/test")
async def api_chat_test(
    payload: ChatTestPayload,
    response: Response,
    user: User = Depends(current_active_user),
):
    prompt = (payload.prompt or "").strip()
    if not (1 <= len(prompt) <= 2000):
        raise HTTPException(status_code=400, detail="prompt must be between 1 and 2000 characters")
    if not (16 <= int(payload.max_tokens) <= 1024):
        raise HTTPException(status_code=400, detail="max_tokens must be between 16 and 1024")

    ctrl = get_controller()
    with ctrl.lock:
        local_port = int(ctrl.config.get("local_port", 8000))
        served_model = str(ctrl.config.get("served_model_name") or "qwen3.8-27b")
        vllm_api_key = str(ctrl.env_vars.get("VLLM_API_KEY") or "")

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if vllm_api_key:
        headers["Authorization"] = f"Bearer {vllm_api_key}"

    target_url = f"http://127.0.0.1:{local_port}/v1/chat/completions"
    req_body = {
        "model": served_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(payload.max_tokens),
        "stream": False,
    }

    response.headers["Cache-Control"] = "no-store"
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            upstream = await client.post(target_url, json=req_body, headers=headers)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Local vLLM endpoint timed out.")
    except httpx.HTTPError:
        raise HTTPException(
            status_code=503,
            detail="Local vLLM endpoint is unavailable. Ensure the runtime and SSH tunnel are online.",
        )

    elapsed_sec = max(0.001, time.monotonic() - t0)
    latency_ms = int(elapsed_sec * 1000)
    if upstream.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream vLLM returned HTTP {upstream.status_code}.",
        )

    try:
        data = upstream.json()
    except Exception:
        raise HTTPException(status_code=502, detail="Invalid JSON response from local vLLM endpoint.")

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
