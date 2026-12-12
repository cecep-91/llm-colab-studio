"""Colab CLI Orchestrator Engine with Dynamic Concurrency, Simple Served Alias, and In-Docker OAuth."""

from __future__ import annotations

from collections import deque
import contextlib
import datetime
import hashlib
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlencode, urlparse

from google.oauth2.credentials import Credentials
import httpx
import keyring
from keyring.errors import PasswordDeleteError
from keyrings.alt.file import PlaintextKeyring

from backend.colab_keyring import EncryptedFileKeyring
from backend.colab_oauth import (
    COLAB_KEYRING_SERVICE,
    COLAB_KEYRING_USERNAME,
    COLAB_PUBLIC_SCOPES,
    COLAB_REMOTE_REDIRECT_URI,
    GOOGLE_AUTH_URL_PREFIX,
    GOOGLE_REVOKE_URL,
    GOOGLE_TOKEN_URI_PREFIXES,
    GOOGLE_TOKENINFO_URL,
    GOOGLE_USERINFO_URL,
    OAUTH_CODE_RE,
    OAUTH_ERROR_CODE_RE,
    OAUTH_FLOW_TTL_SECONDS,
    ColabDisconnectBlockedError,
    _PendingOAuthFlow,
    _pkce_code_challenge,
    load_colab_oauth_client_config,
    parse_oauth_callback_input,
)
from backend.colab_parsers import (
    ALL_COLAB_GPUS,
    ALLOWED_GPUS,
    COLAB_ESTIMATED_CU_PER_HR,
    COLAB_REGION_MAP,
    _GENERIC_503_CAPACITY_RE,
    _is_tos_error,
    _parse_xssi_json,
    _resolve_tier_for_cu_rate,
    load_dotenv_file,
    parse_colab_gpu_eligibility,
    parse_colab_region,
    parse_sessions_output,
    parse_usage_output,
    parse_whoami_output,
    strip_ansi,
)
from backend.concurrency import GPU_TOTAL_VRAM_GIB, calculate_concurrency
from backend.hf_inspector import inspect_hf_model, sanitize_model_meta
from backend.launch_args import (
    VALID_ENGINES,
    assert_safe_raw_string,
    build_canonical_launch_argv,
    build_canonical_launch_command,
    extract_extra_arg_values,
    get_allowed_args_schema,
    merge_extra_args,
    normalize_engine,
    parse_and_validate_full_command,
    validate_extra_args,
    validate_gguf_file,
    validate_model_id,
    validate_model_subpath,
    validate_served_model_name,
)
from backend.remote_scripts import (
    LLAMA_CPP_PINNED_COMMIT,
    LLAMA_CPP_PINNED_TAG,
    POLYSTRATA_PINNED_COMMIT,
    POLYSTRATA_PINNED_TAG,
    SGLANG_QWEN4_PR_COMMIT,
    build_remote_llama_launch_code,
    build_remote_polystrata_launch_code,
    build_remote_probe_code,
    build_remote_sglang_launch_code,
    build_remote_ssh_host_key_probe_code,
    build_remote_stop_engine_code,
    build_remote_vllm_launch_code,
)

logger = logging.getLogger("colab_dashboard.engine")

BASE_DIR = Path(__file__).resolve().parent.parent
STATE_DIR = Path(os.environ.get("STATE_DIR", str(BASE_DIR / ".state")))
ENV_PATH = Path(os.environ.get("ENV_FILE_PATH", str(BASE_DIR / ".env")))
COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or str(Path.home() / ".local/bin/colab")

_SUBPROCESS_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "PYTHON_KEYRING_BACKEND",
    "KEYRING_ENCRYPTION_KEY",
    "COLAB_AUTH",
    "COLAB_CLIENT_OAUTH_CONFIG",
    "SSL_CERT_FILE",
    "TERM",
    "PYTHONPATH",
)
_SSH_HOST_KEY_RE = re.compile(
    r"^(ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa)\s+([A-Za-z0-9+/=]{20,2048})$"
)

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
STOP_TARGET_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
SERVED_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,64}$")
GGUF_QUANT_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
MAX_MODEL_META_BYTES = 65536

DEFAULT_EXTRA_VLLM_ARGS = (
    "--gpu-memory-utilization 0.90 --kv-cache-dtype auto "
    "--enable-chunked-prefill --trust-remote-code "
    "--reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4"
)
DEFAULT_EXTRA_SGLANG_ARGS = (
    "--mem-fraction-static 0.88 --trust-remote-code "
    "--reasoning-parser qwen4 --tool-call-parser qwen4"
)
DEFAULT_EXTRA_LLAMA_ARGS = (
    "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --n-gpu-layers 999"
)
DEFAULT_EXTRA_POLYSTRATA_ARGS = ""

LOCKED_PRECISION = {
    "id": "fp8_weights_bf16_kv",
    "label": "FP8 Weights + Auto/BF16 KV",
    "kv_cache_dtype": "auto",
    "min_vram_gb": 75,
}

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_SERVED_NAME = "qwen4-35b-a3b"

CURATED_MODELS: list[dict[str, Any]] = [
    {
        "id": DEFAULT_MODEL,
        "name": "Qwen4 35B-A3B FP8",
        "badge": "Default",
        "summary": "Official Qwen4 35B MoE (3B active params) FP8 checkpoint for high-throughput coding, reasoning, and tool use.",
        "weights": "Native FP8 · 56 GiB",
        "gated": False,
    },
]


def _extra_args_key_for_engine(engine: str) -> str:
    eng = normalize_engine(engine)
    if eng == "sglang":
        return "extra_sglang_args"
    if eng == "llama_cpp":
        return "extra_llama_args"
    if eng == "polystrata":
        return "extra_polystrata_args"
    return "extra_vllm_args"


class ColabEngineController:
    def __init__(
        self,
        colab_bin: str = COLAB_BIN,
        env_path: Path = ENV_PATH,
        state_dir: Path | None = None,
        honor_autostart: bool = False,
    ) -> None:
        self.colab_bin = colab_bin
        self.env_path = env_path
        self.state_dir = state_dir or STATE_DIR
        self.lock = threading.RLock()
        self.provision_lock = threading.Lock()
        self.deploy_lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self.refresh_lock = self._refresh_lock
        self._stop_lock = threading.Lock()
        self.stop_lock = self._stop_lock
        self.tunnel_lock = threading.Lock()
        self.probe_lock = threading.Lock()
        self._auth_lock = threading.RLock()
        self._history_scrub_lock = threading.Lock()
        self._tunnel_err_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.tunnel_proc: subprocess.Popen[str] | None = None
        self._tunnel_stderr_tail: deque[str] = deque(maxlen=20)
        self._tunnel_bound_port: int | None = None
        self._tunnel_bound_session: str | None = None
        self._pending_oauth: _PendingOAuthFlow | None = None
        self._colab_installed: bool = Path(self.colab_bin).exists()
        self._session_epoch: int = 0
        self._auth_epoch: int = 0
        self._config_version: int = 0
        self._remote_version: int = 0
        self._cached_concurrency_key: Any = None
        self._cached_concurrency: dict[str, Any] | None = None
        self._cached_preview_key: Any = None
        self._cached_preview: str | None = None

        self.env_vars: dict[str, str] = {}
        self.config: dict[str, Any] = {
            "autostart": True,
            "session_name": "llm-studio",
            "gpu_chain": ["G4", "H100", "A100"],
            "high_mem": False,
            "strict_hardware": True,
            "engine": "vllm",
            "model": DEFAULT_MODEL,
            "model_subpath": "",
            "gguf_file": "",
            "gguf_quant": "",
            "mmproj_file": "",
            "enable_vision": False,
            "served_model_name": DEFAULT_SERVED_NAME,
            "max_model_len": 262144,
            "auto_concurrency": True,
            "max_num_seqs": 5,
            "enable_ram_offload": False,
            "extra_vllm_args": DEFAULT_EXTRA_VLLM_ARGS,
            "extra_sglang_args": DEFAULT_EXTRA_SGLANG_ARGS,
            "extra_llama_args": DEFAULT_EXTRA_LLAMA_ARGS,
            "extra_polystrata_args": DEFAULT_EXTRA_POLYSTRATA_ARGS,
            "model_meta": None,
            "retry_interval_sec": 60,
            "auto_ping_enabled": True,
            "auto_ping_interval_sec": 45,
            "min_cu_floor": 15.0,
            "auto_stop_on_floor": False,
            "idle_stop_enabled": False,
            "idle_stop_minutes": 30,
            "max_session_hours": 0.0,
            "max_session_cu_spend": 0.0,
            "auto_tunnel": True,
            "local_port": 8000,
        }
        self._honor_autostart = honor_autostart
        self.state: dict[str, Any] = {
            "auto_enabled": bool(honor_autostart),
            "phase": "autostart_queued" if honor_autostart else "idle",
            "last_check_ts": None,
            "next_retry_ts": None,
            "assign_attempts": 0,
            "account": {},
            "colab_tos_required": False,
            "colab_tos_detail": None,
            "gpu_availability": {
                "checked": False,
                "subscription_tier": "UNLINKED",
                "eligible_gpus": [],
                "supported_gpus": {gpu: False for gpu in ALLOWED_GPUS},
                "all_gpus": {gpu: False for gpu in ALL_COLAB_GPUS},
                "has_any_supported_gpu": False,
                "can_launch": False,
                "reason": "Connect a Google Colab account first.",
            },
            "usage": {
                "balance_cu": None,
                "usage_rate_hr": None,
                "active_assignments": 0,
                "estimated_hours_left": None,
                "rate_estimated": False,
            },
            "sessions": [],
            "region": None,
            "token_speed": {
                "measured_tps": None,
                "completion_tokens": None,
                "prompt_tokens": None,
                "latency_ms": None,
                "measured_at": None,
                "experimental": True,
            },
            "cost_guard": {
                "session_started_ts": None,
                "session_start_cu": None,
                "last_active_ts": None,
                "idle_minutes": 0.0,
                "session_cu_spent": 0.0,
                "session_hours": 0.0,
                "last_trigger_reason": None,
            },
            "keepalive": {"last_ping_ts": None, "ping_count": 0, "latency_ms": None, "status": "standby"},
            "remote": {
                "gpu": None,
                "vm": {},
                "vllm_alive": False,
                "vllm_ready": False,
                "vllm_pid": None,
                "models": [],
                "log_tail": "",
            },
            "telemetry_history": [],
            "tunnel": {
                "running": False,
                "local_url": None,
                "bind_hosts": ["127.0.0.1"],
                "pid": None,
                "port": None,
                "session_name": None,
            },
            "oauth_flow": {"pending": False, "auth_url": None, "error": None},
            "engine_stopped_by_user": False,
            "events": [],
            "last_error": None,
        }
        self._last_whoami_ts = 0.0
        self._last_gpu_avail_ts = 0.0
        self._tracked_session_endpoint: str | None = None
        self._session_started_ts: float | None = None
        self._session_uptime_synced: bool = False
        self._session_start_cu: float | None = None
        self._last_active_ts: float | None = None
        self._consecutive_deploy_failures: int = 0
        self._deploy_in_flight: bool = False
        self._deploy_pending_readiness: bool = False
        self._last_kernel_exec_ts: float = 0.0
        self._dev_cli_trace: deque[dict[str, Any]] = deque(maxlen=60)
        self.reload_env(quiet=True)
        self._recompute_concurrency()

    def apply_loaded_config(self, saved: Any) -> None:
        if not isinstance(saved, dict):
            self.log(
                "Saved runtime config is corrupt or not a JSON object; keeping safe defaults and disabling autostart.",
                "warn",
            )
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["phase"] = "idle"
                self.state["next_retry_ts"] = None
            return

        had_invalid = False
        try:
            self.validate_and_update_config(saved)
        except Exception as exc:
            had_invalid = True
            self.log(
                f"Saved runtime config failed full validation ({exc}); applying valid fields individually and disabling autostart.",
                "warn",
            )
            priority_keys = ("engine", "model", "model_subpath", "model_meta", "enable_ram_offload", "gguf_file", "gguf_quant")
            ordered_keys = [k for k in priority_keys if k in saved] + [
                k for k in saved.keys() if k not in priority_keys and k != "launch_command"
            ]
            for key in ordered_keys:
                try:
                    self.validate_and_update_config({key: saved[key]})
                except Exception as field_exc:
                    self.log(f"Ignored invalid saved config field '{key}': {field_exc}", "warn")

        if had_invalid:
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["phase"] = "idle"
                self.state["next_retry_ts"] = None
        elif self._honor_autostart:
            with self.lock:
                self.state["auto_enabled"] = bool(self.config.get("autostart", True))
                if self.state["auto_enabled"]:
                    self.state["phase"] = "autostart_queued"

    def _scrub_secrets(self, text: str) -> str:
        """Redact known secret values (VLLM_API_KEY, HF_TOKEN, etc.) from logs/errors/telemetry."""
        if not text:
            return ""
        with self.lock:
            ev = dict(self.env_vars)
        secrets_to_mask: set[str] = set()
        for key_name in ("VLLM_API_KEY", "HF_TOKEN"):
            val = (ev.get(key_name) or "").strip()
            if len(val) >= 6:
                secrets_to_mask.add(val)
        for env_name in (
            "VLLM_API_KEY",
            "HF_TOKEN",
            "AUTH_SECRET",
            "KEYRING_ENCRYPTION_KEY",
            "DATABASE_URL",
            "POSTGRES_PASSWORD",
            "ADMIN_PASSWORD",
        ):
            val = (os.environ.get(env_name) or "").strip()
            if len(val) >= 6:
                secrets_to_mask.add(val)
        scrubbed = text
        for secret in sorted(secrets_to_mask, key=len, reverse=True):
            if secret in scrubbed:
                scrubbed = scrubbed.replace(secret, "[REDACTED]")
        return scrubbed

    def log(self, msg: str, level: str = "info") -> None:
        clean_msg = self._scrub_secrets(strip_ansi(str(msg or "")).strip())
        stamp = time.strftime("%H:%M:%S")
        entry = {"time": stamp, "level": level, "msg": clean_msg}
        with self.lock:
            self.state["events"] = ([entry] + self.state["events"])[:100]
            if level == "error":
                self.state["last_error"] = clean_msg
        lvl_low = (level or "info").lower()
        if lvl_low == "error":
            py_level = logging.ERROR
        elif lvl_low in ("warn", "warning"):
            py_level = logging.WARNING
        elif lvl_low == "debug":
            py_level = logging.DEBUG
        else:
            py_level = logging.INFO
        logger.log(py_level, "%s", clean_msg)

    def reload_env(self, quiet: bool = False) -> dict[str, Any]:
        file_vals = load_dotenv_file(self.env_path)
        def _val(k: str) -> str:
            return (os.environ.get(k) or file_vals.get(k) or "").strip()

        vllm_key = _val("VLLM_API_KEY")
        hf_token = _val("HF_TOKEN")
        colab_auth = _val("COLAB_AUTH").lower()
        if colab_auth not in ("", "oauth2", "adc"):
            colab_auth = ""
        tunnel_binds = _val("TUNNEL_BIND_HOSTS")
        allow_unauth_tunnel = _val("ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL")
        public_proxy_url = _val("PUBLIC_PROXY_URL").rstrip("/")

        with self.lock:
            self.env_vars = {
                "VLLM_API_KEY": vllm_key,
                "HF_TOKEN": hf_token,
                "COLAB_AUTH": colab_auth,
                "TUNNEL_BIND_HOSTS": tunnel_binds,
                "ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL": allow_unauth_tunnel,
                "PUBLIC_PROXY_URL": public_proxy_url,
            }
        if not quiet:
            self.log("Reloaded environment configuration.")
        return self.env_status()

    def get_config_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe read-only copy of the current runtime configuration."""
        with self.lock:
            cfg = dict(self.config)
            if isinstance(cfg.get("gpu_chain"), list):
                cfg["gpu_chain"] = list(cfg["gpu_chain"])
            if isinstance(cfg.get("model_meta"), dict):
                cfg["model_meta"] = dict(cfg["model_meta"])
            return cfg

    def get_chat_proxy_target(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the bound loopback tunnel target for /api/chat/test."""
        if self.tunnel_proc is not None:
            self._refresh_tunnel_status()
        with self.lock:
            tun = self.state.get("tunnel") or {}
            running = bool(tun.get("running"))
            bound_port: int | None = None
            raw_port = tun.get("port")
            if running and isinstance(raw_port, int) and not isinstance(raw_port, bool) and (1024 <= raw_port <= 65535):
                bound_port = raw_port
            elif running and isinstance(tun.get("local_url"), str):
                parsed_u = urlparse(tun["local_url"])
                if parsed_u.hostname in ("127.0.0.1", "localhost") and parsed_u.port and (1024 <= parsed_u.port <= 65535):
                    bound_port = int(parsed_u.port)

            if running and bound_port is not None:
                url: str | None = f"http://127.0.0.1:{bound_port}/v1/chat/completions"
                sess_name: str | None = str(tun.get("session_name")) if tun.get("session_name") else None
            else:
                running = False
                bound_port = None
                url = None
                sess_name = None

            return {
                "running": running,
                "port": bound_port,
                "url": url,
                "session_name": sess_name,
                "served_model_name": str(self.config.get("served_model_name") or DEFAULT_SERVED_NAME),
                "api_key": str(self.env_vars.get("VLLM_API_KEY") or ""),
                "engine": str(self.config.get("engine") or "vllm"),
            }

    def env_status(self) -> dict[str, Any]:
        with self.lock:
            ev = dict(self.env_vars)
        pub_url = ev.get("PUBLIC_PROXY_URL") or None
        return {
            "public_proxy_url": pub_url or "",
            "public_url": pub_url,
            "has_vllm_api_key": bool(ev.get("VLLM_API_KEY")),
            "has_hf_token": bool(ev.get("HF_TOKEN")),
            "colab_auth": ev.get("COLAB_AUTH") or "oauth2",
        }

    @staticmethod
    def _extract_concurrency_hints(cfg: dict[str, Any]) -> tuple[float, str | None]:
        eng = str(cfg.get("engine") or "vllm")
        try:
            eng = normalize_engine(eng)
        except ValueError:
            eng = "vllm"
        raw_extra = str(cfg.get(_extra_args_key_for_engine(eng)) or "")
        try:
            parsed = extract_extra_arg_values(eng, raw_extra)
        except ValueError:
            parsed = {}

        if eng == "vllm":
            gpu_mem_util = float(parsed.get("--gpu-memory-utilization", 0.92))
            kv_dtype = parsed.get("--kv-cache-dtype")
            return gpu_mem_util, str(kv_dtype) if kv_dtype else None
        if eng == "sglang":
            gpu_mem_util = float(parsed.get("--mem-fraction-static", 0.88))
            kv_dtype = parsed.get("--kv-cache-dtype")
            return gpu_mem_util, str(kv_dtype) if kv_dtype else None

        if eng == "polystrata":
            kv_dtype = parsed.get("--kv")
            return 0.92, str(kv_dtype) if kv_dtype else None

        # llama_cpp
        ctk = parsed.get("--cache-type-k")
        ctv = parsed.get("--cache-type-v")
        if ctk and ctv:
            kv_dtype_str: str | None = str(ctk) if ctk == ctv else f"{ctk}/{ctv}"
        elif ctk or ctv:
            kv_dtype_str = str(ctk or ctv)
        else:
            kv_dtype_str = None
        return 0.92, kv_dtype_str

    @staticmethod
    def _effective_extra_args(cfg: dict[str, Any], concurrency: dict[str, Any] | None = None) -> str:
        eng = normalize_engine(str(cfg.get("engine") or "vllm"))
        base_extra = str(cfg.get(_extra_args_key_for_engine(eng)) or "")
        if cfg.get("enable_ram_offload") and isinstance(concurrency, dict):
            ram_offload = concurrency.get("ram_offload")
            if (
                isinstance(ram_offload, dict)
                and ram_offload.get("supported") is True
                and ram_offload.get("fits_with_offload") is True
            ):
                rec_flag = ram_offload.get("recommended_flag")
                if isinstance(rec_flag, str) and rec_flag.strip():
                    return merge_extra_args(eng, base_extra, rec_flag)
        return " ".join(validate_extra_args(eng, base_extra))

    @staticmethod
    def _allows_mid_tier_gpus_for_cfg(cfg: dict[str, Any]) -> bool:
        eng = str(cfg.get("engine") or "vllm").strip().lower()
        if eng in ("llama_cpp", "polystrata"):
            return True
        meta = cfg.get("model_meta")
        model_id = str(cfg.get("model") or "").strip().lower()
        if (
            isinstance(meta, dict)
            and meta.get("verified")
            and str(meta.get("model_id") or "").strip().lower() == model_id
        ):
            w = meta.get("weights_gib")
            if isinstance(w, (int, float)) and 0 < float(w) <= 18.5:
                return True
            if cfg.get("enable_ram_offload") and eng == "vllm" and isinstance(w, (int, float)) and float(w) > 0:
                return True
        return False

    def _can_use_high_mem(
        self,
        gpu: str | None,
        cfg: dict[str, Any],
        *,
        tier: str | None = None,
        enable_ram_offload: bool | None = None,
    ) -> bool:
        eff_tier = (
            tier
            if tier is not None
            else str((self.state.get("gpu_availability") or {}).get("subscription_tier") or "UNKNOWN")
        ).strip().upper()
        if eff_tier == "FREE":
            return False
        offload = bool(cfg.get("enable_ram_offload", False)) if enable_ram_offload is None else bool(enable_ram_offload)
        return bool(cfg.get("high_mem") or str(gpu or "").strip().upper() == "A100" or offload)

    def should_assume_high_mem(
        self,
        target_gpu: str | None,
        cfg: dict[str, Any],
        *,
        enable_ram_offload: bool | None = None,
    ) -> bool:
        with self.lock:
            sessions = list(self.state.get("sessions") or [])
            tier = str((self.state.get("gpu_availability") or {}).get("subscription_tier") or "UNKNOWN")
            target_name = str(cfg.get("session_name") or "")
        active = next((s for s in sessions if s.get("name") == target_name), sessions[0] if sessions else None)
        if active is not None:
            endpoint = str(active.get("endpoint") or "").lower()
            active_hw = str(active.get("hardware") or "").strip().upper()
            norm_target = str(target_gpu or "").strip().upper()
            if not norm_target or not active_hw or active_hw in norm_target or norm_target in active_hw:
                if "-hm-" in endpoint:
                    return True
                if "-s-" in endpoint:
                    return False
        return self._can_use_high_mem(target_gpu, cfg, tier=tier, enable_ram_offload=enable_ram_offload)

    def _concurrency_cache_key_locked(self, cfg: dict[str, Any]) -> tuple[Any, ...]:
        remote = self.state.get("remote") or {}
        gpu = remote.get("gpu") or {}
        vm = remote.get("vm") or {}
        sessions = self.state.get("sessions") or []
        active_hw = gpu.get("name") or (sessions[0].get("hardware") if sessions else None)
        active_endpoint = sessions[0].get("endpoint") if sessions else None
        sub_tier = str((self.state.get("gpu_availability") or {}).get("subscription_tier") or "UNKNOWN")
        vram_mib = gpu.get("mem_total_mib")
        ram_gib = vm.get("ram_total_gib")
        eng = str(cfg.get("engine") or "vllm")
        try:
            extra_key = _extra_args_key_for_engine(eng)
        except ValueError:
            extra_key = "extra_vllm_args"
        meta = cfg.get("model_meta")
        meta_sig = (id(meta), meta.get("model_id"), meta.get("verified")) if isinstance(meta, dict) else None
        return (
            self._config_version,
            self._remote_version,
            eng,
            str(cfg.get("model") or ""),
            str(cfg.get("model_subpath") or ""),
            str(cfg.get("gguf_file") or ""),
            str(cfg.get("gguf_quant") or ""),
            int(cfg.get("max_model_len") or 0),
            bool(cfg.get("high_mem", False)),
            bool(cfg.get("enable_ram_offload", False)),
            sub_tier,
            active_endpoint,
            tuple(cfg.get("gpu_chain") or ()),
            str(cfg.get(extra_key) or ""),
            meta_sig,
            active_hw,
            vram_mib,
            ram_gib,
        )

    def _preview_cache_key_locked(self, cfg: dict[str, Any], concurrency: dict[str, Any]) -> tuple[Any, ...]:
        eng = str(cfg.get("engine") or "vllm")
        try:
            extra_key = _extra_args_key_for_engine(eng)
        except ValueError:
            extra_key = "extra_vllm_args"
        ram_off = concurrency.get("ram_offload") if isinstance(concurrency, dict) else None
        rec_flag = ram_off.get("recommended_flag") if isinstance(ram_off, dict) else None
        off_fits = (
            bool(ram_off.get("supported") is True and ram_off.get("fits_with_offload") is True)
            if isinstance(ram_off, dict)
            else False
        )
        return (
            self._config_version,
            self._remote_version,
            eng,
            str(cfg.get("model") or ""),
            str(cfg.get("served_model_name") or ""),
            int(cfg.get("max_model_len") or 0),
            int(cfg.get("max_num_seqs") or 1),
            str(cfg.get("gguf_file") or ""),
            bool(cfg.get("enable_ram_offload", False)),
            str(cfg.get(extra_key) or ""),
            off_fits,
            rec_flag,
        )

    def get_launch_command_preview(self, concurrency: dict[str, Any] | None = None) -> str:
        if concurrency is None:
            concurrency = self._recompute_concurrency()
        with self.lock:
            cfg = dict(self.config)
            cache_key = self._preview_cache_key_locked(cfg, concurrency)
            if self._cached_preview_key == cache_key and self._cached_preview is not None:
                return self._cached_preview
        eng = normalize_engine(str(cfg.get("engine") or "vllm"))
        eff_extra = self._effective_extra_args(cfg, concurrency)
        preview = build_canonical_launch_command(
            engine=eng,
            model=str(cfg["model"]),
            served_model_name=str(cfg["served_model_name"]),
            max_model_len=int(cfg["max_model_len"]),
            max_num_seqs=int(cfg["max_num_seqs"]),
            extra_args=eff_extra,
            gguf_file=str(cfg.get("gguf_file") or "") or None,
        )
        with self.lock:
            if self._preview_cache_key_locked(self.config, concurrency) == cache_key:
                self._cached_preview_key = cache_key
                self._cached_preview = preview
        return preview

    def record_token_speed(
        self,
        *,
        measured_tps: float | None,
        completion_tokens: int | None,
        prompt_tokens: int | None,
        latency_ms: int,
    ) -> None:
        with self.lock:
            self.state["token_speed"] = {
                "measured_tps": measured_tps,
                "completion_tokens": completion_tokens,
                "prompt_tokens": prompt_tokens,
                "latency_ms": int(latency_ms),
                "measured_at": int(time.time()),
                "experimental": True,
            }

    def _compute_concurrency_for_cfg(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            remote = self.state.get("remote") or {}
            gpu = remote.get("gpu") or {}
            vm = remote.get("vm") or {}
            sessions = list(self.state["sessions"])
            active_hw = gpu.get("name") or (sessions[0].get("hardware") if sessions else None)
            vram_mib = gpu.get("mem_total_mib")
            ram_gib = vm.get("ram_total_gib")

        gpu_mem_util, kv_cache_dtype = self._extract_concurrency_hints(cfg)
        target_gpu = active_hw or (cfg["gpu_chain"][0] if cfg.get("gpu_chain") else None)
        return calculate_concurrency(
            model_id=cfg["model"],
            max_model_len=int(cfg["max_model_len"]),
            gpu_name_or_tier=active_hw,
            detected_vram_mib=vram_mib,
            gpu_chain=cfg["gpu_chain"],
            gpu_mem_util=gpu_mem_util,
            engine=str(cfg.get("engine") or "vllm"),
            model_meta=cfg.get("model_meta"),
            gguf_quant=cfg.get("gguf_file") or cfg.get("gguf_quant") or None,
            model_subpath=str(cfg.get("model_subpath") or "") or None,
            kv_cache_dtype=kv_cache_dtype,
            detected_ram_gib=ram_gib,
            enable_ram_offload=bool(cfg.get("enable_ram_offload", False)),
            assume_high_mem=self.should_assume_high_mem(target_gpu, cfg),
        )

    def _recompute_concurrency(self) -> dict[str, Any]:
        with self.lock:
            start_ver = self._config_version
            cfg = dict(self.config)
            cache_key = self._concurrency_cache_key_locked(cfg)
            if self._cached_concurrency_key == cache_key and self._cached_concurrency is not None:
                cached = self._cached_concurrency
                if (
                    not cfg.get("auto_concurrency", True)
                    or not cached.get("known")
                    or cached.get("recommended_seqs") is None
                    or int(cfg.get("max_num_seqs") or 0) == int(cached["recommended_seqs"])
                ):
                    return dict(cached)
        rec = self._compute_concurrency_for_cfg(cfg)
        with self.lock:
            if self._config_version == start_ver:
                if (
                    self.config.get("auto_concurrency", True)
                    and rec.get("known")
                    and rec.get("recommended_seqs") is not None
                ):
                    new_seqs = int(rec["recommended_seqs"])
                    if self.config.get("max_num_seqs") != new_seqs:
                        self.config["max_num_seqs"] = new_seqs
                        self._config_version += 1
                self._cached_concurrency_key = self._concurrency_cache_key_locked(self.config)
                self._cached_concurrency = dict(rec)
        return rec

    def validate_config_patch(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate a config patch and return a new candidate config dict without mutating memory."""
        if not isinstance(patch, dict):
            raise ValueError("Config payload must be a JSON object")

        with self.lock:
            cfg = dict(self.config)
            prev_model = str(cfg.get("model") or "")
            prev_max_num_seqs = int(cfg.get("max_num_seqs") or 4)

        if "session_name" in patch:
            name = str(patch["session_name"]).strip()
            if not SESSION_RE.match(name):
                raise ValueError("Invalid session_name (1-32 alphanumeric/_/-)")
            cfg["session_name"] = name

        if "engine" in patch and patch["engine"] is not None:
            cfg["engine"] = normalize_engine(str(patch["engine"]))

        if "served_model_name" in patch:
            cfg["served_model_name"] = validate_served_model_name(str(patch["served_model_name"]))

        if "model" in patch:
            model = validate_model_id(str(patch["model"]))
            cfg["model"] = model
            if model.lower() != prev_model.lower():
                if "model_meta" not in patch:
                    existing_meta = cfg.get("model_meta")
                    if (
                        isinstance(existing_meta, dict)
                        and str(existing_meta.get("model_id") or "").strip().lower() != model.lower()
                    ):
                        cfg["model_meta"] = None
                if "model_subpath" not in patch:
                    cfg["model_subpath"] = ""
                if "gguf_file" not in patch:
                    cfg["gguf_file"] = ""
                if "gguf_quant" not in patch:
                    cfg["gguf_quant"] = ""
                if "mmproj_file" not in patch:
                    cfg["mmproj_file"] = ""

        if "model_subpath" in patch:
            raw_sub = "" if patch["model_subpath"] is None else str(patch["model_subpath"]).strip()
            cfg["model_subpath"] = validate_model_subpath(raw_sub) if raw_sub else ""

        if "gguf_file" in patch:
            raw_gguf = "" if patch["gguf_file"] is None else str(patch["gguf_file"]).strip()
            cfg["gguf_file"] = validate_gguf_file(raw_gguf) if raw_gguf else ""

        if "mmproj_file" in patch:
            raw_mp = "" if patch["mmproj_file"] is None else str(patch["mmproj_file"]).strip()
            if raw_mp:
                clean_mp = validate_gguf_file(raw_mp)
                if "mmproj" not in clean_mp.rsplit("/", 1)[-1].lower():
                    raise ValueError("mmproj_file must reference a valid mmproj .gguf file.")
                cfg["mmproj_file"] = clean_mp
            else:
                cfg["mmproj_file"] = ""

        if "gguf_quant" in patch:
            raw_quant = "" if patch["gguf_quant"] is None else str(patch["gguf_quant"]).strip()
            if raw_quant:
                assert_safe_raw_string(raw_quant, field_name="gguf_quant")
                if not GGUF_QUANT_RE.match(raw_quant):
                    raise ValueError("gguf_quant must be 1-40 safe characters (A-Z, a-z, 0-9, ., _, -)")
            cfg["gguf_quant"] = raw_quant

        if "model_meta" in patch:
            raw_meta = patch["model_meta"]
            if raw_meta is None:
                cfg["model_meta"] = None
            else:
                try:
                    encoded_meta = json.dumps(raw_meta, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise ValueError("model_meta must be finite JSON-serializable") from exc
                if len(encoded_meta.encode("utf-8")) > MAX_MODEL_META_BYTES:
                    raise ValueError(f"model_meta exceeds maximum size of {MAX_MODEL_META_BYTES} bytes")
                cfg["model_meta"] = sanitize_model_meta(raw_meta)

        for bool_key in (
            "autostart",
            "high_mem",
            "strict_hardware",
            "auto_concurrency",
            "enable_ram_offload",
            "enable_vision",
            "auto_ping_enabled",
            "auto_stop_on_floor",
            "idle_stop_enabled",
            "auto_tunnel",
        ):
            if bool_key in patch:
                cfg[bool_key] = bool(patch[bool_key])

        for int_key, lo, hi in (
            ("max_model_len", 2048, 1048576),
            ("max_num_seqs", 1, 16 if cfg["engine"] == "polystrata" else (32 if cfg["engine"] == "llama_cpp" else 64)),
            ("retry_interval_sec", 15, 3600),
            ("auto_ping_interval_sec", 20, 300),
            ("idle_stop_minutes", 5, 720),
            ("local_port", 1024, 65535),
        ):
            if int_key in patch:
                raw_int = patch[int_key]
                if isinstance(raw_int, bool) or raw_int is None:
                    raise ValueError(f"{int_key} must be an integer between {lo} and {hi}")
                try:
                    val = int(raw_int)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{int_key} must be an integer between {lo} and {hi}") from exc
                if not (lo <= val <= hi):
                    raise ValueError(f"{int_key} must be between {lo} and {hi}")
                cfg[int_key] = val

        if "min_cu_floor" in patch:
            raw_floor = patch["min_cu_floor"]
            if isinstance(raw_floor, bool) or raw_floor is None:
                raise ValueError("min_cu_floor must be a finite number >= 0")
            try:
                val_f = float(raw_floor)
            except (TypeError, ValueError) as exc:
                raise ValueError("min_cu_floor must be a finite number >= 0") from exc
            if not math.isfinite(val_f) or val_f < 0 or val_f > 100000:
                raise ValueError("min_cu_floor must be a finite number between 0 and 100000")
            cfg["min_cu_floor"] = round(val_f, 2)

        if "max_session_hours" in patch:
            raw_h = patch["max_session_hours"]
            if isinstance(raw_h, bool) or raw_h is None:
                raise ValueError("max_session_hours must be between 0 and 24")
            try:
                val_h = float(raw_h)
            except (TypeError, ValueError) as exc:
                raise ValueError("max_session_hours must be between 0 and 24") from exc
            if not math.isfinite(val_h) or not (0.0 <= val_h <= 24.0):
                raise ValueError("max_session_hours must be between 0 and 24")
            cfg["max_session_hours"] = round(val_h, 2)

        if "max_session_cu_spend" in patch:
            raw_cu = patch["max_session_cu_spend"]
            if isinstance(raw_cu, bool) or raw_cu is None:
                raise ValueError("max_session_cu_spend must be between 0 and 1000")
            try:
                val_cu = float(raw_cu)
            except (TypeError, ValueError) as exc:
                raise ValueError("max_session_cu_spend must be between 0 and 1000") from exc
            if not math.isfinite(val_cu) or not (0.0 <= val_cu <= 1000.0):
                raise ValueError("max_session_cu_spend must be between 0 and 1000")
            cfg["max_session_cu_spend"] = round(val_cu, 2)

        for extra_key, extra_engine in (
            ("extra_vllm_args", "vllm"),
            ("extra_sglang_args", "sglang"),
            ("extra_llama_args", "llama_cpp"),
            ("extra_polystrata_args", "polystrata"),
        ):
            if extra_key in patch:
                raw_extra = "" if patch[extra_key] is None else str(patch[extra_key])
                validated_tokens = validate_extra_args(extra_engine, raw_extra)
                cfg[extra_key] = " ".join(validated_tokens)

        if "launch_command" in patch and patch["launch_command"] is not None:
            raw_cmd = str(patch["launch_command"]).strip()
            if not raw_cmd:
                raise ValueError("launch_command cannot be empty")
            parsed = parse_and_validate_full_command(raw_cmd)
            cfg["engine"] = parsed["engine"]
            cfg["model"] = parsed["model"]
            model_changed = parsed["model"].lower() != prev_model.lower()
            if parsed["engine"] in ("llama_cpp", "polystrata"):
                if model_changed and "mmproj_file" not in patch:
                    cfg["mmproj_file"] = ""
                if parsed["gguf_file"]:
                    cfg["gguf_file"] = parsed["gguf_file"]
                    if model_changed and "gguf_quant" not in patch:
                        cfg["gguf_quant"] = ""
                elif model_changed:
                    cfg["gguf_file"] = ""
                    cfg["gguf_quant"] = ""
            elif model_changed:
                if "model_subpath" not in patch:
                    cfg["model_subpath"] = ""
                if "gguf_file" not in patch:
                    cfg["gguf_file"] = ""
                if "gguf_quant" not in patch:
                    cfg["gguf_quant"] = ""
            if parsed["served_model_name"]:
                cfg["served_model_name"] = parsed["served_model_name"]
            if parsed["max_model_len"] is not None:
                cfg["max_model_len"] = int(parsed["max_model_len"])
            if parsed["max_num_seqs"] is not None:
                parsed_seqs = int(parsed["max_num_seqs"])
                cfg["max_num_seqs"] = parsed_seqs
                if parsed_seqs != prev_max_num_seqs:
                    cfg["auto_concurrency"] = False
            cfg[_extra_args_key_for_engine(parsed["engine"])] = parsed["extra_args"]

            existing_meta = cfg.get("model_meta")
            if (
                isinstance(existing_meta, dict)
                and str(existing_meta.get("model_id") or "").strip().lower() != parsed["model"].lower()
            ):
                cfg["model_meta"] = None
            elif (
                parsed["engine"] in ("llama_cpp", "polystrata")
                and parsed["gguf_file"]
                and isinstance(existing_meta, dict)
                and isinstance(existing_meta.get("gguf_quants"), list)
            ):
                for q in existing_meta["gguf_quants"]:
                    if isinstance(q, dict) and parsed["gguf_file"] in (q.get("filename"), q.get("primary_file")):
                        cfg["gguf_quant"] = str(q.get("quant") or "")
                        break

        allow_mid = self._allows_mid_tier_gpus_for_cfg(cfg)
        allowed_gpu_pool = ALL_COLAB_GPUS if allow_mid else ALLOWED_GPUS
        if "gpu_chain" in patch:
            raw_chain = patch["gpu_chain"]
            if isinstance(raw_chain, str):
                chain = [g.strip().upper() for g in raw_chain.split(",") if g.strip()]
            elif isinstance(raw_chain, (list, tuple)):
                chain = [str(g).strip().upper() for g in raw_chain if str(g).strip()]
            else:
                raise ValueError("gpu_chain must be a list of GPU names")
            if not chain or any(g not in allowed_gpu_pool for g in chain):
                if allow_mid:
                    raise ValueError(f"Allowed Colab GPUs: {ALL_COLAB_GPUS}")
                raise ValueError(f"Allowed 80GB+ GPUs: {ALLOWED_GPUS}")
            cfg["gpu_chain"] = chain
        elif not allow_mid and any(g not in ALLOWED_GPUS for g in cfg.get("gpu_chain", [])):
            filtered = [g for g in cfg["gpu_chain"] if g in ALLOWED_GPUS]
            cfg["gpu_chain"] = filtered or list(ALLOWED_GPUS)

        if cfg["engine"] == "polystrata" and int(cfg["max_num_seqs"]) > 16:
            cfg["max_num_seqs"] = 16
        elif cfg["engine"] == "llama_cpp" and int(cfg["max_num_seqs"]) > 32:
            cfg["max_num_seqs"] = 32

        # Precompute auto-concurrency on the candidate so DB and memory stay identical
        if cfg.get("auto_concurrency", True):
            rec = self._compute_concurrency_for_cfg(cfg)
            if rec.get("known") and rec.get("recommended_seqs") is not None:
                cfg["max_num_seqs"] = int(rec["recommended_seqs"])
        return cfg

    def commit_validated_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Swap in an already-validated config dict and recompute concurrency."""
        with self.lock:
            self.config = dict(cfg)
            self._config_version += 1
        self._recompute_concurrency()
        with self.lock:
            return dict(self.config)

    def validate_and_update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        cfg = self.validate_config_patch(patch)
        return self.commit_validated_config(cfg)

    def record_activity(self, now: float | None = None) -> None:
        ts = float(now if now is not None else time.time())
        with self.lock:
            self._last_active_ts = ts
            if self.state.get("cost_guard") is not None:
                self.state["cost_guard"]["last_active_ts"] = int(ts)

    def _reset_session_telemetry_locked(self, *, clear_remote: bool = True) -> None:
        """Reset all per-session runtime metrics (must be called under self.lock)."""
        self.state["telemetry_history"] = []
        self.state["keepalive"] = {
            "last_ping_ts": None,
            "ping_count": 0,
            "latency_ms": None,
            "status": "standby",
        }
        self.state["token_speed"] = {
            "measured_tps": None,
            "completion_tokens": None,
            "prompt_tokens": None,
            "latency_ms": None,
            "measured_at": None,
            "experimental": True,
        }
        if clear_remote:
            self.state["region"] = None
            self.state["remote"] = {
                "gpu": None,
                "vm": {},
                "vllm_alive": False,
                "vllm_ready": False,
                "vllm_pid": None,
                "models": [],
                "log_tail": "",
            }
            self._deploy_pending_readiness = False
            self._remote_version += 1

    def _enrich_usage_runway_locked(self) -> None:
        """Keep Compute Runway accurate right on VM launch and cleanly idle on stop (must hold self.lock)."""
        usage = dict(self.state.get("usage") or {})
        sessions = list(self.state.get("sessions") or [])
        sess_name = str(self.config.get("session_name") or "")
        target = next((s for s in sessions if s.get("name") == sess_name), None)
        if target is None and sessions:
            target = sessions[0]

        bal = usage.get("balance_cu")
        raw_rate = usage.get("usage_rate_hr")
        was_estimated = bool(usage.get("rate_estimated"))

        if target is not None:
            if raw_rate is not None and float(raw_rate) > 0 and not was_estimated:
                rate = float(raw_rate)
                usage["usage_rate_hr"] = rate
                usage["rate_estimated"] = False
                usage["estimated_hours_left"] = round(float(bal) / rate, 2) if bal is not None else None
            else:
                gpu_name = ((self.state.get("remote") or {}).get("gpu") or {}).get("name")
                tier = _resolve_tier_for_cu_rate(target.get("hardware") or gpu_name)
                est_rate = COLAB_ESTIMATED_CU_PER_HR.get(tier or "")
                if est_rate is not None:
                    usage["usage_rate_hr"] = est_rate
                    usage["rate_estimated"] = True
                    usage["estimated_hours_left"] = round(float(bal) / est_rate, 2) if bal is not None else None
                else:
                    usage["rate_estimated"] = False
                    usage["estimated_hours_left"] = None
            if int(usage.get("active_assignments") or 0) < len(sessions):
                usage["active_assignments"] = len(sessions)
        else:
            usage["usage_rate_hr"] = 0.0 if bal is not None else None
            usage["estimated_hours_left"] = None
            usage["rate_estimated"] = False
        self.state["usage"] = usage

    def _sync_cost_guard_tracking(self, now: float | None = None) -> dict[str, Any]:
        ts = float(now if now is not None else time.time())
        with self.lock:
            sess_name = str(self.config.get("session_name") or "")
            sessions = list(self.state.get("sessions") or [])
            target = next((s for s in sessions if s.get("name") == sess_name), None)
            if target is None and sessions:
                target = sessions[0]
            cur_cu = (self.state.get("usage") or {}).get("balance_cu")
            vm_uptime = ((self.state.get("remote") or {}).get("vm") or {}).get("uptime_sec")
            prev_reason = (self.state.get("cost_guard") or {}).get("last_trigger_reason")

            if target is not None:
                ep = str(target.get("endpoint") or target.get("name") or "")
                if self._tracked_session_endpoint != ep:
                    switched_vm = self._tracked_session_endpoint is not None
                    self._reset_session_telemetry_locked(clear_remote=switched_vm)
                    self._tracked_session_endpoint = ep
                    if vm_uptime and float(vm_uptime) > 0 and not switched_vm:
                        self._session_started_ts = ts - float(vm_uptime)
                        self._session_uptime_synced = True
                    else:
                        self._session_started_ts = ts
                        self._session_uptime_synced = False
                    self._session_start_cu = float(cur_cu) if cur_cu is not None else None
                    self._last_active_ts = ts
                if self._session_start_cu is None and cur_cu is not None:
                    self._session_start_cu = float(cur_cu)
                if self._session_started_ts is None:
                    self._session_started_ts = ts
                if not self._session_uptime_synced and vm_uptime is not None and float(vm_uptime) > 0:
                    self._session_started_ts = min(self._session_started_ts, ts - float(vm_uptime))
                    self._session_uptime_synced = True
                if self._last_active_ts is None:
                    self._last_active_ts = ts

                idle_minutes = round(max(0.0, (ts - self._last_active_ts) / 60.0), 1)
                session_hours = round(max(0.0, (ts - self._session_started_ts) / 3600.0), 2)
                session_cu_spent = (
                    round(max(0.0, self._session_start_cu - float(cur_cu)), 2)
                    if (self._session_start_cu is not None and cur_cu is not None)
                    else 0.0
                )
                region = target.get("region") or parse_colab_region(ep)
                if region and not target.get("region"):
                    target["region"] = region
                self.state["region"] = region
                cg = {
                    "session_started_ts": int(self._session_started_ts),
                    "session_start_cu": self._session_start_cu,
                    "last_active_ts": int(self._last_active_ts),
                    "idle_minutes": idle_minutes,
                    "session_cu_spent": session_cu_spent,
                    "session_hours": session_hours,
                    "last_trigger_reason": prev_reason,
                }
            else:
                had_tracked = self._tracked_session_endpoint is not None
                self._tracked_session_endpoint = None
                self._session_started_ts = None
                self._session_uptime_synced = False
                self._session_start_cu = None
                self._last_active_ts = None
                if had_tracked:
                    self._reset_session_telemetry_locked(clear_remote=True)
                else:
                    self.state["region"] = None
                cg = {
                    "session_started_ts": None,
                    "session_start_cu": None,
                    "last_active_ts": None,
                    "idle_minutes": 0.0,
                    "session_cu_spent": 0.0,
                    "session_hours": 0.0,
                    "last_trigger_reason": prev_reason,
                }
            self.state["cost_guard"] = cg
            self._enrich_usage_runway_locked()
            return dict(cg)

    def evaluate_cost_guard(self, now: float | None = None) -> str | None:
        """Stop the active session if enabled idle, duration, per-session CU spend, or CU floor caps trigger."""
        cg = self._sync_cost_guard_tracking(now=now)
        with self.lock:
            cfg = dict(self.config)
            sess_name = str(cfg.get("session_name") or "")
            sessions = list(self.state.get("sessions") or [])
            has_active = any(s.get("name") == sess_name for s in sessions)
            balance_cu = (self.state.get("usage") or {}).get("balance_cu")
            sub_tier = str((self.state.get("gpu_availability") or {}).get("subscription_tier") or "UNKNOWN").strip().upper()
        if not has_active:
            return None

        reason: str | None = None
        stop_phase = "stopped_cost_guard"
        if (
            sub_tier != "FREE"
            and cfg.get("auto_stop_on_floor")
            and balance_cu is not None
            and float(balance_cu) < float(cfg.get("min_cu_floor", 15.0))
        ):
            reason = (
                f"Low Compute Unit floor reached ({float(balance_cu):.2f} CU < "
                f"{float(cfg.get('min_cu_floor', 15.0)):g} CU floor)"
            )
            stop_phase = "paused_low_cu"
        elif cfg.get("idle_stop_enabled") and cg["idle_minutes"] >= float(cfg.get("idle_stop_minutes", 30)):
            reason = f"Idle auto-stop triggered ({cg['idle_minutes']:.1f}m >= {int(cfg['idle_stop_minutes'])}m idle)"
        elif float(cfg.get("max_session_hours", 0.0)) > 0 and cg["session_hours"] >= float(cfg["max_session_hours"]):
            reason = f"Max session duration reached ({cg['session_hours']:.2f}h >= {float(cfg['max_session_hours']):g}h)"
        elif float(cfg.get("max_session_cu_spend", 0.0)) > 0 and cg["session_cu_spent"] >= float(cfg["max_session_cu_spend"]):
            reason = (
                f"Per-session CU spend cap reached ({cg['session_cu_spent']:.2f} CU >= "
                f"{float(cfg['max_session_cu_spend']):g} CU)"
            )

        if not reason:
            return None

        self.log(f"Cost guard: {reason}; stopping Colab session to save Compute Units.", "warn")
        with self.lock:
            self.state["cost_guard"]["last_trigger_reason"] = reason
        self.stop_remote_session(sess_name)
        with self.lock:
            self.state["auto_enabled"] = False
            self.state["phase"] = stop_phase
            self.state["next_retry_ts"] = None
            self.state["cost_guard"]["last_trigger_reason"] = reason
        return reason

    @staticmethod
    def _copy_state_for_snapshot(state: dict[str, Any]) -> dict[str, Any]:
        """Produce an isolated shallow/nested copy of state without json serialize/deserialize."""
        remote = state.get("remote") or {}
        gpu_avail = state.get("gpu_availability") or {}
        tunnel = state.get("tunnel") or {}
        return {
            "auto_enabled": bool(state.get("auto_enabled", False)),
            "phase": state.get("phase"),
            "last_check_ts": state.get("last_check_ts"),
            "next_retry_ts": state.get("next_retry_ts"),
            "assign_attempts": int(state.get("assign_attempts") or 0),
            "account": dict(state.get("account") or {}),
            "colab_tos_required": bool(state.get("colab_tos_required", False)),
            "colab_tos_detail": state.get("colab_tos_detail"),
            "gpu_availability": {
                **gpu_avail,
                "eligible_gpus": list(gpu_avail.get("eligible_gpus") or []),
                "supported_gpus": dict(gpu_avail.get("supported_gpus") or {}),
                "all_gpus": dict(gpu_avail.get("all_gpus") or {}),
            },
            "usage": dict(state.get("usage") or {}),
            "sessions": [dict(s) for s in (state.get("sessions") or [])],
            "region": state.get("region"),
            "token_speed": dict(state.get("token_speed") or {}),
            "cost_guard": dict(state.get("cost_guard") or {}),
            "keepalive": dict(state.get("keepalive") or {}),
            "remote": {
                "gpu": dict(remote["gpu"]) if isinstance(remote.get("gpu"), dict) else remote.get("gpu"),
                "vm": dict(remote.get("vm") or {}),
                "vllm_alive": bool(remote.get("vllm_alive", False)),
                "vllm_ready": bool(remote.get("vllm_ready", False)),
                "vllm_pid": remote.get("vllm_pid"),
                "models": list(remote.get("models") or []),
                "log_tail": str(remote.get("log_tail") or ""),
                **({k: v for k, v in remote.items() if k not in ("gpu", "vm", "vllm_alive", "vllm_ready", "vllm_pid", "models", "log_tail")}),
            },
            "telemetry_history": [dict(pt) for pt in (state.get("telemetry_history") or [])],
            "tunnel": {
                **tunnel,
                "bind_hosts": list(tunnel.get("bind_hosts") or ["127.0.0.1"]),
            },
            "oauth_flow": dict(state.get("oauth_flow") or {}),
            "engine_stopped_by_user": bool(state.get("engine_stopped_by_user", False)),
            "events": [dict(e) for e in (state.get("events") or [])],
            "last_error": state.get("last_error"),
        }

    def snapshot(self) -> dict[str, Any]:
        self._refresh_tunnel_status()
        self._expire_pending_oauth_if_needed()
        self._sync_cost_guard_tracking()
        concurrency = self._recompute_concurrency()
        gpu_avail = self.get_gpu_availability()
        launch_preview = self.get_launch_command_preview(concurrency)
        with self.lock:
            self.state["gpu_availability"] = gpu_avail
            cfg_copy = dict(self.config)
            if isinstance(cfg_copy.get("gpu_chain"), list):
                cfg_copy["gpu_chain"] = list(cfg_copy["gpu_chain"])
            state_copy = self._copy_state_for_snapshot(self.state)
            env_copy = self.env_status()
            colab_installed = self._colab_installed
        return {
            "colab_installed": colab_installed,
            "locked_precision": LOCKED_PRECISION,
            "curated_models": CURATED_MODELS,
            "concurrency": concurrency,
            "launch_command_preview": launch_preview,
            "allowed_launch_args": get_allowed_args_schema(),
            "env": env_copy,
            "config": cfg_copy,
            "state": state_copy,
        }

    def _scrub_colab_cli_history(self) -> None:
        """Atomic, locked best-effort scrub of local colab-cli history JSONL entries containing secrets."""
        with self._history_scrub_lock:
            with self.lock:
                ev = dict(self.env_vars)
            secret_markers = ["VLLM_API_KEY", "SGLANG_API_KEY", "LLAMA_API_KEY", "HF_TOKEN", "PROBE_KEY"]
            for key_name in ("VLLM_API_KEY", "HF_TOKEN"):
                val = (ev.get(key_name) or "").strip()
                if len(val) >= 6:
                    secret_markers.append(val)

            candidate_dirs = [Path.home() / ".config" / "colab-cli" / "history"]
            xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
            if xdg_cfg:
                xdg_hist = Path(xdg_cfg) / "colab-cli" / "history"
                if xdg_hist not in candidate_dirs:
                    candidate_dirs.append(xdg_hist)

            for hist_dir in candidate_dirs:
                if not hist_dir.is_dir():
                    continue
                with contextlib.suppress(OSError):
                    for entry in hist_dir.iterdir():
                        if not entry.is_file() or entry.suffix not in (".jsonl", ".json", ".log"):
                            continue
                        tmp_path: Path | None = None
                        try:
                            raw_lines = entry.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                            kept = [
                                ln for ln in raw_lines if not any(marker in ln for marker in secret_markers)
                            ]
                            if len(kept) != len(raw_lines):
                                tmp_path = entry.parent / f".{entry.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
                                fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                                    fh.write("".join(kept))
                                    fh.flush()
                                    os.fsync(fh.fileno())
                                os.replace(tmp_path, entry)
                                tmp_path = None
                                with contextlib.suppress(OSError):
                                    os.chmod(entry, 0o600)
                        except OSError:
                            if tmp_path is not None:
                                with contextlib.suppress(OSError):
                                    tmp_path.unlink()
                            continue

    def _build_subprocess_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        """Build a minimal allowlisted environment for child processes (never leaks DB/app/API secrets)."""
        env: dict[str, str] = {}
        for key in _SUBPROCESS_ENV_ALLOWLIST:
            val = os.environ.get(key)
            if val is not None and val != "":
                env[key] = val

        # Forward AUTH_SECRET strictly as fallback when EncryptedFileKeyring is active and KEYRING_ENCRYPTION_KEY is unset.
        if (
            not env.get("KEYRING_ENCRYPTION_KEY")
            and env.get("PYTHON_KEYRING_BACKEND") == "backend.colab_keyring.EncryptedFileKeyring"
        ):
            auth_secret = os.environ.get("AUTH_SECRET", "").strip()
            if auth_secret:
                env["AUTH_SECRET"] = auth_secret

        with self.lock:
            colab_auth = self.env_vars.get("COLAB_AUTH", "")
        if colab_auth in ("oauth2", "adc"):
            env["COLAB_AUTH"] = colab_auth

        # Ensure console scripts (e.g. /opt/venv/bin/colab) can import backend.colab_keyring.EncryptedFileKeyring
        base_str = str(BASE_DIR)
        existing_py = env.get("PYTHONPATH", "")
        py_parts = [p for p in existing_py.split(os.pathsep) if p]
        if base_str not in py_parts:
            py_parts.insert(0, base_str)
        env["PYTHONPATH"] = os.pathsep.join(py_parts)

        if extra:
            for k, v in extra.items():
                if v is not None:
                    env[k] = str(v)
        return env

    def _run_colab(
        self,
        args: list[str],
        stdin_text: str | None = None,
        timeout: int = 90,
        *,
        raise_on_timeout: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        env = self._build_subprocess_env(
            {
                "COLAB_CLI_ASSIGN_RETRIES": os.environ.get("COLAB_CLI_ASSIGN_RETRIES", "0"),
                "COLAB_CLI_REQUEST_TIMEOUT": str(timeout),
            }
        )
        with self.lock:
            colab_auth = self.env_vars.get("COLAB_AUTH", "")
        full_cmd = [self.colab_bin]
        if colab_auth in ("oauth2", "adc"):
            full_cmd.append(f"--auth={colab_auth}")
        full_cmd.extend(args)
        t0 = time.monotonic()
        trace_rc: int | None = None
        trace_status = "error"
        trace_detail = ""
        try:
            if stdin_text is not None:
                cp = subprocess.run(
                    full_cmd,
                    input=stdin_text,
                    text=True,
                    capture_output=True,
                    timeout=timeout + 15,
                    env=env,
                )
            else:
                cp = subprocess.run(
                    full_cmd,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    capture_output=True,
                    timeout=timeout + 15,
                    env=env,
                )
            trace_rc = int(cp.returncode)
            trace_status = "ok" if cp.returncode == 0 else "error"
            raw_out = strip_ansi((cp.stderr or "") if cp.returncode != 0 else (cp.stdout or ""))
            first_line = next((ln.strip() for ln in raw_out.splitlines() if ln.strip()), "")
            if first_line.startswith("COLAB_PROBE_JSON:"):
                first_line = "probe telemetry ok"
            trace_detail = self._scrub_secrets(first_line)[:220]
            return cp
        except subprocess.TimeoutExpired:
            trace_rc = 124
            trace_status = "timeout"
            trace_detail = f"timed out after {timeout}s"
            if raise_on_timeout:
                raise
            cmd_label = args[0] if args else "colab"
            self.log(f"colab {cmd_label} timed out after {timeout}s.", "warn")
            return subprocess.CompletedProcess(full_cmd, 124, "", f"colab {cmd_label} timed out after {timeout}s")
        except OSError as exc:
            trace_rc = 127
            trace_status = "error"
            trace_detail = self._scrub_secrets(str(exc))[:220]
            cmd_label = args[0] if args else "colab"
            self.log(f"colab {cmd_label} execution error: {exc}", "warn")
            return subprocess.CompletedProcess(full_cmd, 127, "", str(exc))
        finally:
            dur_ms = int((time.monotonic() - t0) * 1000)
            safe_args = " ".join(str(a) for a in args)[:180]
            entry = {
                "ts": int(time.time()),
                "time": time.strftime("%H:%M:%S"),
                "cmd": f"colab {safe_args}".strip(),
                "returncode": trace_rc,
                "duration_ms": dur_ms,
                "status": trace_status,
                "detail": trace_detail,
            }
            with self.lock:
                self._dev_cli_trace.appendleft(entry)
            if args and args[0] == "exec":
                with contextlib.suppress(Exception):
                    self._scrub_colab_cli_history()

    def _colab_python_bin(self) -> str:
        try:
            first = Path(self.colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first.startswith("#!"):
                interp = first[2:].strip().split()[0]
                if Path(interp).exists():
                    return interp
        except Exception:
            pass
        return shutil.which("python3") or "python3"

    def _get_colab_keyring(self):
        """Return the active keyring backend matching colab_cli's storage format."""
        backend_spec = (os.environ.get("PYTHON_KEYRING_BACKEND") or "").strip()
        if backend_spec == "backend.colab_keyring.EncryptedFileKeyring":
            return EncryptedFileKeyring()
        if backend_spec == "keyrings.alt.file.PlaintextKeyring":
            return PlaintextKeyring()
        return keyring.get_keyring()

    def _read_stored_oauth_token_json(self) -> str | None:
        token_json: str | None = None
        try:
            kr = self._get_colab_keyring()
            token_json = kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)
        except Exception:
            token_json = None

        if not token_json:
            legacy_dir = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "colab-cli"
            legacy_token = legacy_dir / "token.json"
            if legacy_token.is_file():
                with contextlib.suppress(OSError):
                    token_json = legacy_token.read_text(encoding="utf-8")
        return token_json

    def _revoke_google_oauth_tokens(self, token_json: str | None) -> bool:
        """Best-effort revoke stored Google OAuth2 refresh/access token upstream before local deletion."""
        if not token_json:
            return False
        try:
            data = json.loads(token_json)
        except Exception:
            return False
        if not isinstance(data, dict):
            return False

        candidates: list[str] = []
        for field in ("refresh_token", "token", "access_token"):
            val = str(data.get(field) or "").strip()
            if val and val not in candidates:
                candidates.append(val)
        if not candidates:
            return False

        for tok in candidates:
            try:
                resp = httpx.post(
                    GOOGLE_REVOKE_URL,
                    data={"token": tok},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=8.0,
                    follow_redirects=False,
                )
                if resp.status_code == 200:
                    return True
            except Exception as exc:
                self.log(f"Google OAuth token revocation request failed (continuing local disconnect): {exc}", "warn")
                return False
        return False

    @staticmethod
    def _ensure_secure_keyring_file(file_path: str | None) -> None:
        if not file_path:
            return
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(parent, 0o700)
        if not os.path.exists(file_path):
            fd = os.open(file_path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        os.chmod(file_path, 0o600)

    def _save_oauth_token_to_keyring(self, token_json: str) -> None:
        kr = self._get_colab_keyring()
        file_path = getattr(kr, "file_path", None)
        if file_path:
            self._ensure_secure_keyring_file(file_path)
        kr.set_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME, token_json)
        if file_path:
            os.chmod(file_path, 0o600)
        else:
            # If using ChainerBackend with a file-backed sub-backend, enforce 0600 if present.
            for sub in getattr(kr, "backends", ()) or ():
                sub_path = getattr(sub, "file_path", None)
                if sub_path and os.path.exists(sub_path):
                    with contextlib.suppress(OSError):
                        os.chmod(sub_path, 0o600)

        # Clean up any legacy plaintext token.json just as colab_cli does.
        legacy_dir = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "colab-cli"
        legacy_token = legacy_dir / "token.json"
        if legacy_token.exists():
            with contextlib.suppress(OSError):
                legacy_token.unlink()

    def _delete_oauth_token_from_keyring(self) -> bool:
        removed = False
        kr = self._get_colab_keyring()
        backends = list(getattr(kr, "backends", None) or [kr])
        for backend in backends:
            try:
                backend.delete_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)
                removed = True
            except (PasswordDeleteError, NotImplementedError):
                pass
            except Exception:
                pass
            b_path = getattr(backend, "file_path", None)
            if b_path and os.path.exists(b_path):
                with contextlib.suppress(OSError):
                    os.chmod(b_path, 0o600)

        legacy_dir = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "colab-cli"
        legacy_token = legacy_dir / "token.json"
        if legacy_token.exists():
            with contextlib.suppress(OSError):
                legacy_token.unlink()
                removed = True
        return removed

    def _build_gpu_availability(
        self,
        *,
        checked: bool,
        subscription_tier: str,
        eligible_gpus: list[str],
        eligible_gpus_known: bool | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            account_email = str((self.state.get("account") or {}).get("email") or "").strip()
            sessions = list(self.state.get("sessions") or [])
            cfg = dict(self.config)
            target_name = str(cfg.get("session_name") or "")
            strict_hw = bool(cfg.get("strict_hardware", True))
            balance_cu = (self.state.get("usage") or {}).get("balance_cu")

        allow_mid = self._allows_mid_tier_gpus_for_cfg(cfg)
        active_gpu_pool = ALL_COLAB_GPUS if allow_mid else ALLOWED_GPUS

        has_valid_target_session = any(
            s.get("name") == target_name
            and (not strict_hw or not s.get("hardware") or s.get("hardware") in active_gpu_pool)
            for s in sessions
        )
        eligible_norm: list[str] = []
        seen: set[str] = set()
        for gpu in eligible_gpus:
            norm = str(gpu or "").strip().upper()
            if norm and norm != "NONE" and norm not in seen:
                seen.add(norm)
                eligible_norm.append(norm)

        supported_gpus = {gpu: (gpu in seen) for gpu in active_gpu_pool}
        all_gpus = {gpu: (gpu in seen) for gpu in ALL_COLAB_GPUS}
        has_any_supported = any(supported_gpus.values())

        if not account_email and not has_valid_target_session:
            return {
                "checked": False,
                "subscription_tier": "UNLINKED",
                "eligible_gpus": [],
                "supported_gpus": {gpu: False for gpu in active_gpu_pool},
                "all_gpus": {gpu: False for gpu in ALL_COLAB_GPUS},
                "has_any_supported_gpu": False,
                "can_launch": False,
                "reason": "Connect a Google Colab account first.",
            }

        tier = (subscription_tier or "UNKNOWN").strip().upper()
        if tier == "UNLINKED" and account_email:
            tier = "UNKNOWN"

        explicit_eligible = bool(checked if eligible_gpus_known is None else (checked and eligible_gpus_known))

        if explicit_eligible:
            can_launch = bool(has_any_supported or has_valid_target_session)
            if can_launch:
                reason = None
            elif allow_mid:
                reason = (
                    f"This Google Colab account ({tier}) does not have access to any supported Colab GPUs "
                    "(G4, H100, A100, L4, or T4)."
                )
            else:
                reason = (
                    f"This Google Colab account ({tier}) does not have access to G4, H100, or A100 "
                    "(80GB+ VRAM required for this model configuration)."
                )
        elif balance_cu is not None and balance_cu <= 0 and not has_valid_target_session and not allow_mid:
            tier = "FREE"
            supported_gpus = {gpu: False for gpu in active_gpu_pool}
            has_any_supported = False
            can_launch = False
            reason = "No Compute Units available; 80GB+ GPUs require Colab Compute Units."
        else:
            # Fail-open when eligibleGpus wasn't explicitly returned and user has positive or unknown CU balance
            if balance_cu is not None and balance_cu > 0 and tier in ("UNKNOWN", "UNLINKED", ""):
                tier = "PAID"
            can_launch = True
            reason = None

        return {
            "checked": bool(explicit_eligible),
            "subscription_tier": tier,
            "eligible_gpus": eligible_norm,
            "supported_gpus": supported_gpus,
            "all_gpus": all_gpus,
            "has_any_supported_gpu": has_any_supported,
            "can_launch": can_launch,
            "reason": reason,
        }

    def get_gpu_availability(self) -> dict[str, Any]:
        with self.lock:
            cur = dict(self.state.get("gpu_availability") or {})
        return self._build_gpu_availability(
            checked=bool(cur.get("checked", False)),
            subscription_tier=str(cur.get("subscription_tier") or "UNLINKED"),
            eligible_gpus=list(cur.get("eligible_gpus") or []),
            eligible_gpus_known=bool(cur.get("checked", False)),
        )

    def _get_colab_access_token_noninteractive(self) -> str | None:
        """Obtain a valid Google OAuth2 access token without blocking on interactive login."""
        with self.lock:
            colab_auth = self.env_vars.get("COLAB_AUTH", "")
            start_auth_epoch = self._auth_epoch

        if colab_auth == "adc":
            try:
                import google.auth
                from google.auth.transport.requests import Request as GoogleAuthRequest

                creds, _ = google.auth.default(scopes=list(COLAB_PUBLIC_SCOPES))
                if creds and not creds.valid:
                    creds.refresh(GoogleAuthRequest())
                return str(creds.token) if creds and creds.token else None
            except Exception:
                return None

        token_json = self._read_stored_oauth_token_json()
        if not token_json:
            return None

        try:
            creds = Credentials.from_authorized_user_info(json.loads(token_json))
        except Exception:
            return None

        if not creds.valid and creds.refresh_token:
            try:
                from google.auth.transport.requests import Request as GoogleAuthRequest

                creds.refresh(GoogleAuthRequest())
                with self._auth_lock:
                    with self.lock:
                        same_epoch = self._auth_epoch == start_auth_epoch
                    if not same_epoch:
                        return None
                    with contextlib.suppress(Exception):
                        self._save_oauth_token_to_keyring(creds.to_json())
            except Exception:
                return None

        return str(creds.token) if creds and creds.token else None

    def _mark_tos_required(self, detail: str | None = None) -> None:
        default_msg = (
            "Open https://colab.research.google.com/ once in a browser with this Google account "
            "to accept Google Colab's Terms of Service, then click Check Again."
        )
        clean_detail = " ".join((detail or "").split()).strip()
        if len(clean_detail) > 280:
            clean_detail = clean_detail[:280] + "..."
        with self.lock:
            already = bool(self.state.get("colab_tos_required"))
            self.state["colab_tos_required"] = True
            self.state["colab_tos_detail"] = clean_detail or default_msg
            self.state["phase"] = "tos_acceptance_required"
            self.state["auto_enabled"] = False
            self.state["next_retry_ts"] = None
        if not already:
            self.log(
                "Google Colab Terms of Service acceptance required. "
                "Open https://colab.research.google.com/ once in a browser to accept the Terms of Service.",
                "warn",
            )

    def _clear_tos_required(self) -> None:
        with self.lock:
            was_req = bool(self.state.get("colab_tos_required"))
            self.state["colab_tos_required"] = False
            self.state["colab_tos_detail"] = None
            if was_req and self.state.get("phase") == "tos_acceptance_required":
                self.state["phase"] = "idle"

    def _fetch_colab_user_info(self) -> dict[str, Any] | None:
        """Query official colab_cli ccu-info endpoint (same route as `colab usage`) for eligible GPUs."""
        access_token = self._get_colab_access_token_noninteractive()
        if not access_token:
            return None

        try:
            from colab_cli.client import Prod as ColabProd, TUN_ENDPOINT as COLAB_TUN_ENDPOINT

            ccu_url = f"{ColabProd().domain.rstrip('/')}{COLAB_TUN_ENDPOINT}/ccu-info?authuser=0"
        except Exception:
            ccu_url = "https://colab.research.google.com/tun/m/ccu-info?authuser=0"

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
        }
        try:
            resp = httpx.get(ccu_url, headers=headers, timeout=12.0, follow_redirects=False)
            if resp.status_code != 200:
                if _is_tos_error(resp.text):
                    self._mark_tos_required(resp.text)
                return None
            data = _parse_xssi_json(resp.text)
            if not data:
                return None
            if isinstance(data.get("error"), dict) and _is_tos_error(json.dumps(data["error"])):
                self._mark_tos_required(str(data["error"].get("message") or resp.text))
                return None
            if any(
                k in data
                for k in (
                    "eligibleGpus",
                    "eligible_gpus",
                    "eligibleAccelerators",
                    "eligible_accelerators",
                    "currentBalance",
                    "paidComputeUnitsBalance",
                    "subscriptionTier",
                    "subscription_tier",
                )
            ):
                return data
        except Exception:
            return None
        return None

    def refresh_gpu_availability(self, force: bool = False) -> dict[str, Any]:
        """Refresh and cache the authenticated Google Colab account's GPU eligibility."""
        with self.lock:
            start_auth_epoch = self._auth_epoch
            account_email = str((self.state.get("account") or {}).get("email") or "").strip()
            is_adc = self.env_vars.get("COLAB_AUTH", "") == "adc"
            cur = dict(self.state.get("gpu_availability") or {})
            last_ts = self._last_gpu_avail_ts

        is_authed = bool(account_email) or is_adc or self._has_stored_oauth_token()
        if not is_authed:
            avail = self._build_gpu_availability(
                checked=False,
                subscription_tier="UNLINKED",
                eligible_gpus=[],
                eligible_gpus_known=False,
            )
            with self.lock:
                if self._auth_epoch == start_auth_epoch:
                    self.state["gpu_availability"] = avail
                    self._last_gpu_avail_ts = 0.0
            return avail

        now = time.time()
        if not force and cur.get("checked") and (now - last_ts) < 300:
            avail = self.get_gpu_availability()
            with self.lock:
                if self._auth_epoch == start_auth_epoch:
                    self.state["gpu_availability"] = avail
            return avail

        raw_info = self._fetch_colab_user_info()
        if isinstance(raw_info, dict):
            parsed = parse_colab_gpu_eligibility(raw_info)
            with self.lock:
                if self._auth_epoch != start_auth_epoch:
                    return self.get_gpu_availability()
                if parsed.get("balance_cu") is not None and self.state["usage"].get("balance_cu") is None:
                    self.state["usage"]["balance_cu"] = parsed["balance_cu"]
            avail = self._build_gpu_availability(
                checked=bool(parsed["eligible_gpus_known"]),
                subscription_tier=parsed["subscription_tier"],
                eligible_gpus=parsed["eligible_gpus"],
                eligible_gpus_known=bool(parsed["eligible_gpus_known"]),
            )
            with self.lock:
                if self._auth_epoch != start_auth_epoch:
                    return self.get_gpu_availability()
                self.state["gpu_availability"] = avail
                self._last_gpu_avail_ts = now
            return avail

        avail = self._build_gpu_availability(
            checked=bool(cur.get("checked", False)),
            subscription_tier=str(cur.get("subscription_tier") or "UNKNOWN"),
            eligible_gpus=list(cur.get("eligible_gpus") or []),
            eligible_gpus_known=bool(cur.get("checked", False)),
        )
        with self.lock:
            if self._auth_epoch == start_auth_epoch:
                self.state["gpu_availability"] = avail
        return avail

    def _has_stored_oauth_token(self) -> bool:
        try:
            kr = self._get_colab_keyring()
            if kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME):
                return True
        except Exception:
            pass
        legacy_dir = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "colab-cli"
        return (legacy_dir / "token.json").is_file()

    def _expire_pending_oauth_if_needed(self) -> None:
        with self.lock:
            pending = self._pending_oauth
            if pending is not None and time.monotonic() > pending.expires_mono:
                self._pending_oauth = None
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": None,
                }

    def start_colab_oauth_flow(self) -> dict[str, Any]:
        """Generate a fresh PKCE + state OAuth2 authorization URL without touching existing credentials."""
        cfg = load_colab_oauth_client_config()
        code_verifier = secrets.token_urlsafe(64)
        code_challenge = _pkce_code_challenge(code_verifier)
        state_nonce = secrets.token_urlsafe(32)

        params: dict[str, str] = {
            "response_type": "code",
            "client_id": cfg["client_id"],
            "redirect_uri": cfg["redirect_uri"],
            "scope": " ".join(cfg["scopes"]),
            "state": state_nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "access_type": "offline",
            "prompt": "select_account consent",
        }
        if cfg["token_usage"]:
            params["token_usage"] = cfg["token_usage"]

        auth_url = f"{cfg['auth_uri']}?{urlencode(params)}"
        parsed_auth = urlparse(auth_url)
        if (
            not auth_url.startswith(GOOGLE_AUTH_URL_PREFIX)
            or parsed_auth.scheme != "https"
            or parsed_auth.netloc != "accounts.google.com"
        ):
            raise ValueError("Generated OAuth URL failed strict Google origin validation.")

        now = time.time()
        expires_at = now + OAUTH_FLOW_TTL_SECONDS
        pending = _PendingOAuthFlow(
            state=state_nonce,
            code_verifier=code_verifier,
            redirect_uri=cfg["redirect_uri"],
            client_id=cfg["client_id"],
            client_secret=cfg["client_secret"],
            token_uri=cfg["token_uri"],
            scopes=list(cfg["scopes"]),
            created_at=now,
            expires_at=expires_at,
            expires_mono=time.monotonic() + OAUTH_FLOW_TTL_SECONDS,
        )

        with self.lock:
            self._pending_oauth = pending
            # Do not expose state/auth_url in shared /api/state snapshot; return auth_url directly to caller.
            self.state["oauth_flow"] = {
                "pending": True,
                "auth_url": None,
                "error": None,
            }

        return {
            "pending": True,
            "auth_url": auth_url,
            "expires_at": int(expires_at),
            "expires_in": OAUTH_FLOW_TTL_SECONDS,
            "error": None,
        }

    def _exchange_oauth_code(self, pending: _PendingOAuthFlow, auth_code: str) -> dict[str, Any]:
        if not pending.token_uri.startswith(GOOGLE_TOKEN_URI_PREFIXES):
            raise ValueError("Refusing to send OAuth credentials to non-Google token endpoint.")
        form_data = {
            "code": auth_code,
            "client_id": pending.client_id,
            "redirect_uri": pending.redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": pending.code_verifier,
        }
        if pending.client_secret:
            form_data["client_secret"] = pending.client_secret

        try:
            resp = httpx.post(
                pending.token_uri,
                data=form_data,
                headers={"Accept": "application/json"},
                timeout=15.0,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            raise ValueError("Unable to reach Google OAuth token server. Please try again.")

        try:
            payload = resp.json()
        except Exception:
            payload = {}

        if resp.status_code != 200 or not isinstance(payload, dict) or "error" in payload:
            raw_err = str(payload.get("error") or "") if isinstance(payload, dict) else ""
            safe_err = raw_err if OAUTH_ERROR_CODE_RE.match(raw_err) else f"http_{resp.status_code}"
            if safe_err == "invalid_grant":
                raise ValueError(
                    "Authorization code is invalid, already used, or expired. Please generate a new sign-in link."
                )
            raise ValueError(f"Google token exchange failed ({safe_err}). Please generate a new sign-in link.")
        return payload

    def _verify_google_access_token(self, access_token: str) -> str:
        """Verify exchanged access token over HTTPS and return the authenticated account email."""
        email = ""
        try:
            resp = httpx.get(
                GOOGLE_USERINFO_URL,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/json",
                },
                timeout=10.0,
                follow_redirects=False,
            )
            if resp.status_code == 200:
                info = resp.json()
                if isinstance(info, dict):
                    email = str(info.get("email") or "").strip()
        except httpx.HTTPError:
            email = ""
        except Exception:
            email = ""

        if not email or "@" not in email:
            try:
                resp2 = httpx.post(
                    GOOGLE_TOKENINFO_URL,
                    data={"access_token": access_token},
                    headers={"Accept": "application/json"},
                    timeout=10.0,
                    follow_redirects=False,
                )
                if resp2.status_code == 200:
                    info2 = resp2.json()
                    if isinstance(info2, dict):
                        email = str(info2.get("email") or "").strip()
            except Exception:
                email = ""

        if not email or "@" not in email:
            raise ValueError("Unable to verify Google account email for the new OAuth token.")
        return email

    def finish_colab_oauth_flow(self, raw_code_or_url: str) -> dict[str, Any]:
        """Validate state/code, exchange PKCE code for tokens, verify identity, and save to colab_cli keyring."""
        with self.lock:
            pending = self._pending_oauth
            if pending is None:
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": "No pending OAuth session.",
                }
                raise ValueError("No pending OAuth session; start a new Google sign-in flow.")
            if time.monotonic() > pending.expires_mono:
                self._pending_oauth = None
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": "OAuth sign-in link expired.",
                }
                raise ValueError("OAuth sign-in link expired (5-minute limit). Please generate a new link.")

        try:
            auth_code = parse_oauth_callback_input(
                raw_code_or_url,
                expected_state=pending.state,
                allowed_redirect_uri=pending.redirect_uri,
            )
        except ValueError as exc:
            # Invalidate the pending flow on state mismatch to prevent mix-up/replay probing.
            if "state mismatch" in str(exc).lower():
                with self.lock:
                    if self._pending_oauth is pending:
                        self._pending_oauth = None
                    self.state["oauth_flow"] = {
                        "pending": False,
                        "auth_url": None,
                        "error": str(exc),
                    }
            raise

        # Atomically consume pending PKCE flow (single-use guarantee).
        with self.lock:
            if self._pending_oauth is not pending:
                raise ValueError("OAuth session was already consumed or replaced. Please start again.")
            if time.monotonic() > pending.expires_mono:
                self._pending_oauth = None
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": "OAuth sign-in link expired.",
                }
                raise ValueError("OAuth sign-in link expired (5-minute limit). Please generate a new link.")
            self._pending_oauth = None

        try:
            token_data = self._exchange_oauth_code(pending, auth_code)
            access_token = str(token_data.get("access_token") or "").strip()
            refresh_token = str(token_data.get("refresh_token") or "").strip()
            if not access_token:
                raise ValueError("Google OAuth response did not include an access token.")
            if not refresh_token:
                raise ValueError(
                    "Google OAuth response did not include a refresh token. Please retry and grant consent."
                )

            try:
                expires_in = max(60, int(token_data.get("expires_in", 3600)))
            except (TypeError, ValueError):
                expires_in = 3600

            granted_scopes = str(token_data.get("scope") or "").split() or list(pending.scopes)
            verified_email = self._verify_google_access_token(access_token)

            expiry = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None) + datetime.timedelta(
                seconds=expires_in
            )
            creds = Credentials(
                token=access_token,
                refresh_token=refresh_token,
                token_uri=pending.token_uri,
                client_id=pending.client_id,
                client_secret=pending.client_secret,
                scopes=granted_scopes,
                expiry=expiry,
            )
            with self._auth_lock:
                self._save_oauth_token_to_keyring(creds.to_json())
                with self.lock:
                    self._auth_epoch += 1
        except ValueError as exc:
            with self.lock:
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": str(exc),
                }
            raise
        except Exception:
            msg = "Failed to persist Google Colab OAuth credentials securely."
            with self.lock:
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": msg,
                }
            raise ValueError(msg)

        with self.lock:
            self.state["account"] = {
                "auth_provider": "oauth2",
                "email": verified_email,
                "expires_in": f"{max(1, expires_in // 60)}m",
            }
            self.state["oauth_flow"] = {
                "pending": False,
                "auth_url": None,
                "error": None,
            }
            self._last_whoami_ts = 0.0
            self._last_gpu_avail_ts = 0.0
            self.state["gpu_availability"] = self._build_gpu_availability(
                checked=False,
                subscription_tier="UNKNOWN",
                eligible_gpus=[],
            )
        self._clear_tos_required()

        self.log(f"Connected Google Colab account ({verified_email}).")
        self.refresh_colab_status(include_probe=False, must_run=True)
        return {"ok": True, "email": verified_email, "auth_provider": "oauth2"}

    def _refresh_live_runtime_state(self) -> tuple[list[dict[str, str]], int]:
        """Refresh active Colab sessions and usage when authenticated so disconnect checks aren't stale."""
        with self.lock:
            has_account = bool((self.state.get("account") or {}).get("email"))
            is_adc = self.env_vars.get("COLAB_AUTH", "") == "adc"
        is_authed = has_account or is_adc or self._has_stored_oauth_token()

        if is_authed:
            try:
                sess_cp = self._run_colab(["sessions"], timeout=25)
                if sess_cp.returncode == 0:
                    parsed_sessions = parse_sessions_output(sess_cp.stdout)
                    with self.lock:
                        self.state["sessions"] = parsed_sessions
            except Exception as exc:
                self.log(f"Pre-disconnect sessions check failed: {exc}", "warn")

            try:
                usage_cp = self._run_colab(["usage"], timeout=25)
                if usage_cp.returncode == 0:
                    parsed_usage = parse_usage_output(usage_cp.stdout)
                    with self.lock:
                        self.state["usage"] = parsed_usage
            except Exception as exc:
                self.log(f"Pre-disconnect usage check failed: {exc}", "warn")

        with self.lock:
            sessions = [dict(s) for s in (self.state.get("sessions") or [])]
            active_assignments = int((self.state.get("usage") or {}).get("active_assignments") or 0)
        return sessions, active_assignments

    def disconnect_colab_account(
        self,
        *,
        stop_runtimes_first: bool = False,
        force_keep_running: bool = False,
        confirm_phrase: str = "",
    ) -> dict[str, Any]:
        """Clear stored Google Colab OAuth2 credentials with runtime-aware billing safety checks."""
        if not self.provision_lock.acquire(timeout=30.0):
            raise ColabDisconnectBlockedError(
                "A GPU provisioning operation is currently in progress; wait for it to finish before disconnecting.",
                code="OPERATION_IN_PROGRESS",
                status_code=409,
            )
        try:
            if not self.deploy_lock.acquire(timeout=30.0):
                raise ColabDisconnectBlockedError(
                    "An engine deployment is currently in progress; wait for it to finish before disconnecting.",
                    code="OPERATION_IN_PROGRESS",
                    status_code=409,
                )
            try:
                return self._disconnect_colab_account_locked(
                    stop_runtimes_first=stop_runtimes_first,
                    force_keep_running=force_keep_running,
                    confirm_phrase=confirm_phrase,
                )
            finally:
                self.deploy_lock.release()
        finally:
            self.provision_lock.release()

    def _disconnect_colab_account_locked(
        self,
        *,
        stop_runtimes_first: bool = False,
        force_keep_running: bool = False,
        confirm_phrase: str = "",
    ) -> dict[str, Any]:
        active_sessions, active_assignments = self._refresh_live_runtime_state()
        has_active = len(active_sessions) > 0 or active_assignments > 0
        stopped_targets: list[str] = []
        forced_with_active = False

        if has_active:
            if stop_runtimes_first:
                with self.lock:
                    self.state["auto_enabled"] = False
                    self.state["next_retry_ts"] = None
                    self.state["phase"] = "stopping"
                self.stop_tunnel()

                targets: list[str] = []
                for sess in active_sessions:
                    candidate = (sess.get("endpoint") or "").strip()
                    if not candidate:
                        sname = (sess.get("name") or "").strip()
                        if sname and sname != "?":
                            candidate = sname
                    if candidate and candidate not in targets:
                        targets.append(candidate)

                stop_errors: list[str] = []
                if targets:
                    for target in targets:
                        try:
                            cp = self._run_colab(["stop", "-s", target], timeout=35)
                            if cp.returncode == 0:
                                stopped_targets.append(target)
                                self.log(f"Stopped Colab session '{target}' before account disconnect.")
                            else:
                                err_txt = (cp.stderr or cp.stdout or f"exit {cp.returncode}").strip()
                                stop_errors.append(f"{target}: {err_txt}")
                                self.log(f"Failed stopping '{target}' before disconnect: {err_txt}", "error")
                        except Exception as exc:
                            stop_errors.append(f"{target}: {exc}")
                            self.log(f"Failed stopping '{target}' before disconnect: {exc}", "error")
                elif active_assignments > 0:
                    try:
                        cp = self._run_colab(["stop", "--all"], timeout=35)
                        if cp.returncode == 0:
                            stopped_targets.append("--all")
                            self.log("Stopped all active Colab sessions before account disconnect.")
                        else:
                            err_txt = (cp.stderr or cp.stdout or f"exit {cp.returncode}").strip()
                            stop_errors.append(f"--all: {err_txt}")
                            self.log(f"Failed stopping active Colab sessions: {err_txt}", "error")
                    except Exception as exc:
                        stop_errors.append(f"--all: {exc}")
                        self.log(f"Failed stopping active Colab sessions: {exc}", "error")

                try:
                    self.refresh_colab_status(include_probe=False, must_run=True)
                except Exception as exc:
                    stop_errors.append(f"verify: {exc}")
                    self.log(f"Post-stop verification failed before disconnect: {exc}", "error")

                with self.lock:
                    remaining_sessions = [dict(s) for s in (self.state.get("sessions") or [])]
                    remaining_assignments = int((self.state.get("usage") or {}).get("active_assignments") or 0)

                if stop_errors or remaining_sessions or remaining_assignments > 0:
                    detail_msg = (
                        "Failed to stop all active Colab GPU runtime(s); Colab credentials were kept intact "
                        "so you retain control over your running VM."
                    )
                    if stop_errors:
                        detail_msg = f"{detail_msg} ({'; '.join(stop_errors[:3])})"
                    raise ColabDisconnectBlockedError(
                        detail_msg,
                        code="STOP_RUNTIME_FAILED",
                        active_sessions=remaining_sessions or active_sessions,
                        active_assignments=max(remaining_assignments, len(remaining_sessions)),
                        status_code=500 if stop_errors else 409,
                    )
            elif force_keep_running and (confirm_phrase or "").strip() == "DISCONNECT":
                forced_with_active = True
                with self.lock:
                    self.state["auto_enabled"] = False
                    self.state["next_retry_ts"] = None
                    self.state["phase"] = "idle"
                self.stop_tunnel()
            else:
                raise ColabDisconnectBlockedError(
                    "Active Colab GPU runtime(s) are still running and billing Compute Units. "
                    "Stop them first or complete force-disconnect confirmation.",
                    code="ACTIVE_RUNTIME_RUNNING",
                    active_sessions=active_sessions,
                    active_assignments=active_assignments,
                    status_code=409,
                )
        else:
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["next_retry_ts"] = None
                self.state["phase"] = "idle"
            self.stop_tunnel()

        stored_token_json = self._read_stored_oauth_token_json()

        with self._auth_lock:
            with self.lock:
                self._auth_epoch += 1
                self._session_epoch += 1
                prev_email = (self.state.get("account") or {}).get("email")
                self._pending_oauth = None
                self.state["oauth_flow"] = {
                    "pending": False,
                    "auth_url": None,
                    "error": None,
                }

        # Best-effort revoke OAuth token with Google before wiping local keyring storage
        revoked = self._revoke_google_oauth_tokens(stored_token_json)

        with self._auth_lock:
            removed = self._delete_oauth_token_from_keyring()

        self._clear_session_known_hosts()

        with self.lock:
            self.state["account"] = {}
            self._last_whoami_ts = 0.0
            self._last_gpu_avail_ts = 0.0
            self.state["colab_tos_required"] = False
            self.state["colab_tos_detail"] = None
            self.state["gpu_availability"] = {
                "checked": False,
                "subscription_tier": "UNLINKED",
                "eligible_gpus": [],
                "supported_gpus": {
                    gpu: False for gpu in (ALL_COLAB_GPUS if self._allows_mid_tier_gpus_for_cfg(self.config) else ALLOWED_GPUS)
                },
                "all_gpus": {gpu: False for gpu in ALL_COLAB_GPUS},
                "has_any_supported_gpu": False,
                "can_launch": False,
                "reason": "Connect a Google Colab account first.",
            }
            self.state["usage"] = {
                "balance_cu": None,
                "usage_rate_hr": None,
                "active_assignments": 0,
                "estimated_hours_left": None,
                "rate_estimated": False,
            }
            self.state["sessions"] = []
            self._tracked_session_endpoint = None
            self._session_started_ts = None
            self._session_uptime_synced = False
            self._session_start_cu = None
            self._last_active_ts = None
            self._deploy_pending_readiness = False
            self._consecutive_deploy_failures = 0
            self._reset_session_telemetry_locked(clear_remote=True)

        if forced_with_active:
            self.log(
                f"Force-disconnected Google Colab account while {max(len(active_sessions), active_assignments)} "
                "runtime(s) remained active and billing.",
                "warn",
            )
        elif stopped_targets:
            self.log(
                f"Stopped {len(stopped_targets)} active runtime(s) and disconnected Google Colab OAuth2 account."
            )
        else:
            self.log("Disconnected Google Colab OAuth2 account.")

        return {
            "ok": True,
            "disconnected": True,
            "removed_token": removed,
            "revoked_token": revoked,
            "previous_email": prev_email,
            "stopped_sessions": stopped_targets,
            "forced_with_active_runtimes": forced_with_active,
            "left_running_sessions": active_sessions if forced_with_active else [],
            "left_running_assignments": active_assignments if forced_with_active else 0,
        }

    def _adopt_untracked_session(self, endpoint: str, sess_name: str) -> bool:
        with self.lock:
            colab_auth = self.env_vars.get("COLAB_AUTH", "") or "oauth2"
        payload = json.dumps({"endpoint": endpoint, "sess_name": sess_name, "auth": colab_auth})
        script = (
            "import json, urllib.request\n"
            "from colab_cli.auth import AuthProvider\n"
            "from colab_cli.common import state\n"
            "from colab_cli.state import SessionState\n"
            f"cfg = json.loads({payload!r})\n"
            "state.auth_provider = AuthProvider(cfg['auth'])\n"
            "match = next((a for a in state.client.list_assignments() if a.endpoint == cfg['endpoint']), None)\n"
            "if match is None:\n"
            "    raise SystemExit('ENDPOINT_NOT_FOUND')\n"
            "kid = None\n"
            "try:\n"
            "    req = urllib.request.Request(\n"
            "        match.runtime_proxy_info.url.rstrip('/') + '/api/kernels',\n"
            "        headers={'X-Colab-Runtime-Proxy-Token': match.runtime_proxy_info.token, 'X-Colab-Client-Agent': 'colab-cli'},\n"
            "    )\n"
            "    kernels = json.loads(urllib.request.urlopen(req, timeout=6).read().decode())\n"
            "    if isinstance(kernels, list) and kernels:\n"
            "        kid = kernels[0].get('id')\n"
            "except Exception:\n"
            "    pass\n"
            "s = SessionState(\n"
            "    name=cfg['sess_name'],\n"
            "    token=match.runtime_proxy_info.token,\n"
            "    url=match.runtime_proxy_info.url,\n"
            "    endpoint=match.endpoint,\n"
            "    token_expires_at=match.runtime_proxy_info.expires_at(),\n"
            "    variant=match.variant.name,\n"
            "    accelerator=match.accelerator.value,\n"
            "    machine_shape=match.machine_shape.name,\n"
            "    kernel_id=kid,\n"
            ")\n"
            "state.store.add(s)\n"
            "print('ADOPTED:' + match.endpoint + ':' + (kid or 'new'))\n"
        )
        try:
            cp = subprocess.run(
                [self._colab_python_bin(), "-c", script],
                text=True,
                capture_output=True,
                timeout=30,
                env=self._build_subprocess_env(),
            )
            if cp.returncode == 0 and "ADOPTED:" in cp.stdout:
                self.log(f"Adopted Colab runtime {endpoint} as '{sess_name}'.")
                return True
        except Exception as exc:
            self.log(f"Adopt {endpoint} error: {exc}", "warn")
        return False

    def refresh_colab_status(
        self,
        include_probe: bool = True,
        force_check: bool = False,
        *,
        must_run: bool = False,
    ) -> None:
        if not self._refresh_lock.acquire(blocking=must_run):
            return
        try:
            self._refresh_colab_status_locked(include_probe=include_probe, force_check=force_check)
        finally:
            self._refresh_lock.release()

    def _refresh_colab_status_locked(self, *, include_probe: bool = True, force_check: bool = False) -> None:
        self._colab_installed = Path(self.colab_bin).exists()
        self.reload_env(quiet=True)
        with self.lock:
            start_auth_epoch = self._auth_epoch
        if force_check:
            self._clear_tos_required()
        now = time.time()
        if force_check or now - self._last_whoami_ts > 300:
            who = self._run_colab(["whoami"], timeout=20)
            if who.returncode == 0:
                parsed_who = parse_whoami_output(who.stdout)
                with self.lock:
                    if self._auth_epoch != start_auth_epoch:
                        return
                    self.state["account"] = parsed_who
                self._last_whoami_ts = now
            elif not self._has_stored_oauth_token() and self.env_vars.get("COLAB_AUTH", "") != "adc":
                with self.lock:
                    if self._auth_epoch != start_auth_epoch:
                        return
                    self.state["account"] = {}

        usage_cp = self._run_colab(["usage"], timeout=25)
        usage = parse_usage_output(usage_cp.stdout) if usage_cp.returncode == 0 else None
        if usage_cp.returncode != 0:
            usage_err = f"{usage_cp.stdout}\n{usage_cp.stderr}".strip()
            if _is_tos_error(usage_err):
                self._mark_tos_required(usage_err)

        sess_cp = self._run_colab(["sessions"], timeout=25)
        sessions = parse_sessions_output(sess_cp.stdout) if sess_cp.returncode == 0 else None
        if sess_cp.returncode != 0:
            sess_err = f"{sess_cp.stdout}\n{sess_cp.stderr}".strip()
            if _is_tos_error(sess_err):
                self._mark_tos_required(sess_err)

        if sessions:
            self._clear_tos_required()

        with self.lock:
            if self._auth_epoch != start_auth_epoch:
                return
            self.state["last_check_ts"] = int(now)
            if usage is not None:
                self.state["usage"] = usage
            if sessions is not None:
                self.state["sessions"] = sessions
                self._remote_version += 1
            target_name = self.config["session_name"]
            target = next((s for s in self.state["sessions"] if s.get("name") == target_name), None)

        # Sync tracked VM endpoint & Compute Runway BEFORE probing so a new/stopped VM resets stale charts immediately
        self._sync_cost_guard_tracking()

        if target and include_probe:
            self._probe_and_keepalive(target_name)
        elif not target:
            self.stop_tunnel()
            self._clear_session_known_hosts(target_name)
            with self.lock:
                if self._auth_epoch != start_auth_epoch:
                    return
                self._reset_session_telemetry_locked(clear_remote=True)
                self._enrich_usage_runway_locked()
                if (
                    not self.state["auto_enabled"]
                    and not self.state.get("colab_tos_required")
                    and self.state.get("phase") not in ("stopped_cost_guard", "paused_low_cu")
                ):
                    self.state["phase"] = "idle"
        self.refresh_gpu_availability(force=force_check)
        self._sync_cost_guard_tracking()
        self._recompute_concurrency()

    def _probe_local_tunnel_models(self) -> list[str]:
        """Query /v1/models over the local loopback SSH tunnel so VLLM_API_KEY never enters remote IPython."""
        target = self.get_chat_proxy_target()
        if not target.get("running") or not target.get("port"):
            return []
        headers = {"Accept": "application/json"}
        api_key = str(target.get("api_key") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            resp = httpx.get(
                f"http://127.0.0.1:{int(target['port'])}/v1/models",
                headers=headers,
                timeout=2.5,
                follow_redirects=False,
                trust_env=False,
            )
            if resp.status_code == 200 and len(resp.content) <= 262144:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                    return [
                        str(m.get("id") or "")
                        for m in payload["data"]
                        if isinstance(m, dict) and m.get("id")
                    ]
        except Exception:
            pass
        return []

    def _probe_and_keepalive(self, session_name: str) -> dict[str, Any] | None:
        if not self.probe_lock.acquire(blocking=False):
            return None
        try:
            t0 = time.monotonic()
            with self.lock:
                start_auth_epoch = self._auth_epoch
                last_kernel_ts = self._last_kernel_exec_ts
            probe_code = build_remote_probe_code()
            cp = None
            if (time.monotonic() - last_kernel_ts) < 180.0:
                cp = self._run_mux_python(session_name, probe_code, timeout=15, label="probe")
            if cp is None:
                cp = self._run_colab(
                    ["exec", "-s", session_name, "--timeout", "30"],
                    stdin_text=probe_code,
                    timeout=45,
                    raise_on_timeout=True,
                )
                if cp.returncode == 0:
                    with self.lock:
                        self._last_kernel_exec_ts = time.monotonic()
            elapsed_ms = int((time.monotonic() - t0) * 1000)
        except subprocess.TimeoutExpired:
            with self.lock:
                self.state["keepalive"]["status"] = "busy_compiling"
            return None
        except OSError as exc:
            self.log(f"Probe failed to execute colab CLI: {exc}", "warn")
            with self.lock:
                self.state["keepalive"]["status"] = "degraded"
            return None
        finally:
            self.probe_lock.release()

        for line in (cp.stdout or "").splitlines():
            if line.startswith("COLAB_PROBE_JSON:"):
                raw_json = line.split("COLAB_PROBE_JSON:", 1)[1]
                try:
                    data = json.loads(raw_json)
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    self.log(f"Malformed probe telemetry JSON ignored: {exc}", "warn")
                    with self.lock:
                        self.state["keepalive"]["status"] = "degraded"
                    return None
                if not isinstance(data, dict):
                    with self.lock:
                        self.state["keepalive"]["status"] = "degraded"
                    return None

                if "log_tail" in data:
                    data["log_tail"] = self._scrub_secrets(str(data.get("log_tail") or ""))
                if "engine_log_tail" in data:
                    data["engine_log_tail"] = self._scrub_secrets(str(data.get("engine_log_tail") or ""))
                if "vllm_cmdline" in data and data["vllm_cmdline"]:
                    data["vllm_cmdline"] = self._scrub_secrets(str(data.get("vllm_cmdline") or ""))
                if isinstance(data.get("active_processes"), list):
                    for proc_item in data["active_processes"]:
                        if isinstance(proc_item, dict) and proc_item.get("cmd"):
                            proc_item["cmd"] = self._scrub_secrets(str(proc_item["cmd"]))
                if "gpu_error" in data and data["gpu_error"]:
                    data["gpu_error"] = self._scrub_secrets(str(data["gpu_error"]))
                if data.get("vllm_ready") and not data.get("models"):
                    tunnel_models = self._probe_local_tunnel_models()
                    if tunnel_models:
                        data["models"] = tunnel_models

                gpu = data.get("gpu") or {}
                vm = data.get("vm") or {}
                vram_pct = round((gpu.get("mem_used_mib", 0.0) / max(1.0, gpu.get("mem_total_mib", 1.0))) * 100.0, 1) if gpu else 0.0
                ram_pct = round((vm.get("ram_used_gib", 0.0) / max(0.01, vm.get("ram_total_gib", 1.0))) * 100.0, 1) if vm else 0.0
                point = {
                    "ts": int(time.time()),
                    "time": time.strftime("%H:%M:%S"),
                    "vram_pct": vram_pct,
                    "gpu_util_pct": round(float(gpu.get("util_pct", 0.0)), 1) if gpu else 0.0,
                    "ram_pct": ram_pct,
                    "temp_c": round(float(gpu.get("temp_c", 0.0)), 1) if gpu else 0.0,
                    "ping_ms": elapsed_ms,
                }
                crash_log: tuple[str, str] | None = None
                with self.lock:
                    if self._auth_epoch != start_auth_epoch:
                        return None
                    if not any(s.get("name") == session_name for s in (self.state.get("sessions") or [])):
                        return None
                    prev_ready = bool((self.state.get("remote") or {}).get("vllm_ready"))
                    self.state["remote"] = data
                    self._remote_version += 1
                    self.state["keepalive"] = {
                        "last_ping_ts": int(time.time()),
                        "ping_count": int(self.state["keepalive"].get("ping_count", 0)) + 1,
                        "latency_ms": elapsed_ms,
                        "status": "healthy",
                    }
                    self.state["telemetry_history"] = (self.state["telemetry_history"] + [point])[-60:]
                    now_ready = bool(data.get("vllm_ready"))
                    deploy_preflight = self._deploy_in_flight and not self._deploy_pending_readiness
                    if deploy_preflight:
                        pass
                    elif now_ready:
                        self.state["phase"] = "serving"
                        self.state["engine_stopped_by_user"] = False
                        self._consecutive_deploy_failures = 0
                        self._deploy_pending_readiness = False
                        self.state["next_retry_ts"] = None
                        self.state["last_error"] = None
                    elif data.get("vllm_alive"):
                        self.state["phase"] = "loading_model"
                    elif self._deploy_pending_readiness and not self.state.get("engine_stopped_by_user"):
                        self._deploy_pending_readiness = False
                        self._consecutive_deploy_failures += 1
                        fails = self._consecutive_deploy_failures
                        if fails >= 3:
                            self.state["auto_enabled"] = False
                            self.state["next_retry_ts"] = None
                            self.state["phase"] = "deploy_failed"
                            crash_log = (
                                f"Paused auto-deploy after {fails} consecutive engine crashes before readiness. "
                                "Inspect logs in Telemetry & GPU or adjust settings, then retry.",
                                "warn",
                            )
                        else:
                            wait_s = min(300, 20 * (2 ** (fails - 1)))
                            self.state["next_retry_ts"] = int(time.time() + wait_s)
                            self.state["phase"] = "deploy_failed"
                            crash_log = (
                                f"Inference engine exited before becoming ready (attempt {fails}/3); backing off {wait_s}s.",
                                "error",
                            )
                    elif self.state.get("phase") in ("serving", "loading_model"):
                        self.state["phase"] = (
                            "engine_stopped" if self.state.get("engine_stopped_by_user") else "idle"
                        )
                    if point["gpu_util_pct"] >= 5.0 or (now_ready and not prev_ready):
                        self._last_active_ts = time.time()
                if crash_log is not None:
                    self.log(crash_log[0], crash_log[1])
                self._sync_cost_guard_tracking()
                self._recompute_concurrency()
                return data

        with self.lock:
            self.state["keepalive"]["status"] = "degraded"
        return None

    def _ensure_tunnel_key(self) -> Path:
        key_path = self.state_dir / "tunnel_ed25519"
        if not key_path.exists():
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
                env=self._build_subprocess_env(),
            )
        with contextlib.suppress(OSError):
            os.chmod(key_path, 0o600)
        return key_path

    def _known_hosts_path(self, session_name: str) -> Path:
        safe_sess = re.sub(r"[^A-Za-z0-9_-]", "_", session_name or "default")[:64] or "default"
        return self.state_dir / f"known_hosts_{safe_sess}"

    def _clear_session_known_hosts(self, session_name: str | None = None) -> None:
        if session_name:
            with contextlib.suppress(OSError):
                self._known_hosts_path(session_name).unlink(missing_ok=True)
            return
        with contextlib.suppress(OSError):
            for entry in self.state_dir.glob("known_hosts_*"):
                if entry.is_file():
                    entry.unlink(missing_ok=True)

    def _fetch_and_pin_ssh_host_key(self, session_name: str) -> tuple[Path, bool]:
        """Pin the ephemeral Colab VM's SSH host key into a per-session mode-0600 known_hosts file."""
        kh_path = self._known_hosts_path(session_name)
        pinned_lines: list[str] = []
        try:
            cp = self._run_colab(
                ["exec", "-s", session_name, "--timeout", "15"],
                stdin_text=build_remote_ssh_host_key_probe_code(),
                timeout=25,
            )
            if cp.returncode == 0 and cp.stdout:
                for raw_line in cp.stdout.splitlines():
                    if not raw_line.startswith("COLAB_SSH_HOST_KEY:"):
                        continue
                    candidate = raw_line.split("COLAB_SSH_HOST_KEY:", 1)[1].strip()
                    m = _SSH_HOST_KEY_RE.match(candidate)
                    if m:
                        pinned_lines.append(f"colab-runtime {m.group(1)} {m.group(2)}\n")
        except Exception as exc:
            self.log(f"SSH host key probe skipped ({exc}); using per-session accept-new fallback.", "warn")

        tmp_path = kh_path.parent / f".{kh_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("".join(pinned_lines))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, kh_path)
            with contextlib.suppress(OSError):
                os.chmod(kh_path, 0o600)
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        if not pinned_lines:
            self.log(
                "Remote VM sshd host key not yet available; using StrictHostKeyChecking=accept-new with per-session known_hosts.",
                "warn",
            )
        return kh_path, bool(pinned_lines)

    def _resolve_tunnel_bind_hosts(self) -> list[str]:
        with self.lock:
            raw_override = self.env_vars.get("TUNNEL_BIND_HOSTS", "")
            has_vllm_key = bool((self.env_vars.get("VLLM_API_KEY") or "").strip())
            allow_unauth_cfg = (self.env_vars.get("ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL") or "").strip().lower()

        if raw_override:
            tokens = [ip.strip() for ip in raw_override.split(",") if ip.strip()]
            if not tokens:
                raise ValueError("TUNNEL_BIND_HOSTS contains no valid IP addresses.")
        else:
            tokens = ["127.0.0.1"]

        parsed_hosts: list[str] = []
        has_non_loopback = False
        for tok in tokens:
            try:
                ip_obj = ipaddress.ip_address(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid IP address in TUNNEL_BIND_HOSTS: {tok!r}") from exc
            norm = str(ip_obj)
            if not ip_obj.is_loopback:
                has_non_loopback = True
            if norm not in parsed_hosts:
                parsed_hosts.append(norm)

        app_env = (os.environ.get("APP_ENV") or "").strip().lower()
        cookie_secure = (os.environ.get("COOKIE_SECURE", "true")).strip().lower() in ("1", "true", "yes")
        allow_unauth_env = (os.environ.get("ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL") or "").strip().lower()
        allow_unauth = (allow_unauth_env or allow_unauth_cfg) in ("1", "true", "yes")

        if has_non_loopback and app_env == "production" and not has_vllm_key and cookie_secure and not allow_unauth:
            raise ValueError(
                "Refusing non-loopback SSH tunnel bind in production without VLLM_API_KEY "
                "(set VLLM_API_KEY, bind 127.0.0.1, or explicitly set ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL=true)."
            )
        return parsed_hosts

    def _refresh_tunnel_status(self) -> None:
        with self.lock:
            proc = self.tunnel_proc
            alive = proc is not None and proc.poll() is None
            if not alive and proc is not None:
                self.tunnel_proc = None
                self._tunnel_bound_port = None
                self._tunnel_bound_session = None
            binds = list((self.state.get("tunnel") or {}).get("bind_hosts") or ["127.0.0.1"])
            if alive and proc is not None:
                bound_port = self._tunnel_bound_port if self._tunnel_bound_port is not None else int(self.config["local_port"])
                bound_sess = self._tunnel_bound_session if self._tunnel_bound_session is not None else str(self.config["session_name"])
                self.state["tunnel"] = {
                    "running": True,
                    "local_url": f"http://127.0.0.1:{bound_port}/v1",
                    "bind_hosts": binds,
                    "pid": proc.pid,
                    "port": bound_port,
                    "session_name": bound_sess,
                }
            else:
                self.state["tunnel"] = {
                    "running": False,
                    "local_url": None,
                    "bind_hosts": binds,
                    "pid": None,
                    "port": None,
                    "session_name": None,
                }

    @staticmethod
    def _drain_stderr(stream: Any, tail: deque[str], lock: threading.Lock) -> None:
        try:
            for line in stream:
                cleaned = line.strip()
                if cleaned:
                    with lock:
                        tail.append(cleaned)
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    def _stop_tunnel_unlocked(self) -> None:
        """Stop the SSH tunnel process group cleanly (caller MUST hold self.tunnel_lock)."""
        with self.lock:
            proc = self.tunnel_proc
            prev_sess = self._tunnel_bound_session
            self.tunnel_proc = None
            self._tunnel_bound_port = None
            self._tunnel_bound_session = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    pgid = os.getpgid(proc.pid)
                    if pgid != os.getpgid(os.getpid()):
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except OSError:
                    with contextlib.suppress(OSError):
                        proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        pgid = os.getpgid(proc.pid)
                        if pgid != os.getpgid(os.getpid()):
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except OSError:
                        with contextlib.suppress(OSError):
                            proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        proc.wait(timeout=3)
            else:
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=1)
        if prev_sess:
            with contextlib.suppress(OSError):
                self._ssh_control_path(prev_sess).unlink()
        self._refresh_tunnel_status()

    _DEV_LOG_STREAM_COMMANDS: dict[str, str] = {
        "bootstrap": "tail -n 250 -F /content/vllm.log 2>/dev/null",
        "engine": "tail -n 250 -F /content/polystrata-engine.log 2>/dev/null",
    }

    def _ssh_control_path(self, session_name: str) -> Path:
        digest = hashlib.sha256(session_name.encode("utf-8")).hexdigest()[:12]
        candidate = self.state_dir / f"mux-{digest}.sock"
        if len(str(candidate)) <= 96:
            return candidate
        return Path(tempfile.gettempdir()) / f"cs-mux-{os.getuid()}-{digest}.sock"

    def _is_ssh_mux_ready(self, session_name: str) -> Path | None:
        with self.lock:
            proc = self.tunnel_proc
            bound = self._tunnel_bound_session
        if proc is None or proc.poll() is not None or bound != session_name:
            return None
        ctrl_path = self._ssh_control_path(session_name)
        try:
            if ctrl_path.is_socket():
                return ctrl_path
        except OSError:
            return None
        return None

    def _run_mux_python(
        self,
        session_name: str,
        code: str,
        *,
        timeout: int,
        label: str,
    ) -> subprocess.CompletedProcess[str] | None:
        """Execute python code on stdin over the multiplexed SSH master socket if ready."""
        mux_sock = self._is_ssh_mux_ready(session_name)
        if mux_sock is None:
            return None
        cmd = [
            "ssh",
            "-T",
            "-o", "ControlMaster=no",
            "-o", f"ControlPath={mux_sock}",
            "-o", "BatchMode=yes",
            "-o", "ForwardAgent=no",
            "-o", "PermitLocalCommand=no",
            "-o", "ConnectTimeout=6",
            "-o", "LogLevel=ERROR",
            "root@colab-runtime",
            "python3 -",
        ]
        started = time.monotonic()
        try:
            cp = subprocess.run(
                cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._build_subprocess_env(),
                shell=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        elapsed_ms = int((time.monotonic() - started) * 1000)
        entry = {
            "ts": int(time.time()),
            "args": ["ssh-mux", session_name, label],
            "rc": cp.returncode,
            "duration_ms": elapsed_ms,
            "timed_out": False,
            "detail": self._scrub_secrets((cp.stderr or "").strip()[:180]) if cp.returncode != 0 else "",
        }
        with self.lock:
            self._dev_cli_trace.appendleft(entry)
        if cp.returncode == 255:
            return None
        return cp

    def _build_colab_ssh_command(
        self,
        *,
        allocate_pty: bool,
        remote_command: str | None = None,
        extra_env: dict[str, str] | None = None,
        require_tunnel: bool = False,
    ) -> tuple[list[str], dict[str, str], str]:
        """Build a hardened OpenSSH argv targeting only the active Colab runtime.

        Reuses the active tunnel's OpenSSH ControlMaster socket whenever the tunnel
        is alive so interactive shells and live log streams do not collide with
        Google Colab's single-session ``colab ssh --proxy-mode`` limit (HTTP 429).
        """
        with self.lock:
            sess = str(self.config["session_name"])
            colab_auth = self.env_vars.get("COLAB_AUTH", "")
            sessions = list(self.state.get("sessions") or [])
            active = next((s for s in sessions if s.get("name") == sess), None)
            tun_proc = self.tunnel_proc
            tun_sess = self._tunnel_bound_session
        if active is None:
            raise RuntimeError(f"No active Colab session named '{sess}' is running.")

        tty_flag = "-tt" if allocate_pty else "-T"
        if tun_proc is not None and tun_proc.poll() is None and tun_sess == sess:
            deadline = time.monotonic() + 6.0
            mux_sock = self._is_ssh_mux_ready(sess)
            while mux_sock is None and time.monotonic() < deadline and tun_proc.poll() is None:
                time.sleep(0.25)
                mux_sock = self._is_ssh_mux_ready(sess)
            if mux_sock is None:
                raise RuntimeError("SSH tunnel is still initializing its control socket; retry in a few seconds.")
            ssh_cmd = [
                "ssh",
                tty_flag,
                "-o", "ControlMaster=no",
                "-o", f"ControlPath={mux_sock}",
                "-o", "BatchMode=yes",
                "-o", "ForwardAgent=no",
                "-o", "PermitLocalCommand=no",
                "-o", "ServerAliveInterval=20",
                "-o", "ServerAliveCountMax=3",
                "-o", "LogLevel=ERROR",
                "root@colab-runtime",
            ]
        elif require_tunnel:
            raise RuntimeError("Waiting for SSH tunnel before streaming live logs; using snapshot polling.")
        else:
            key_path = self._ensure_tunnel_key()
            kh_path, host_key_pinned = self._fetch_and_pin_ssh_host_key(sess)
            strict_opt = "StrictHostKeyChecking=yes" if host_key_pinned else "StrictHostKeyChecking=accept-new"
            auth_part = f" --auth={shlex.quote(colab_auth)}" if colab_auth in ("oauth2", "adc") else ""
            proxy_cmd = (
                f"{shlex.quote(self.colab_bin)}{auth_part} ssh --proxy-mode "
                f"-s {shlex.quote(sess)} -i {shlex.quote(str(key_path))}"
            )
            ssh_cmd = [
                "ssh",
                tty_flag,
                "-o", f"ProxyCommand={proxy_cmd}",
                "-o", "BatchMode=yes",
                "-o", "ForwardAgent=no",
                "-o", "PermitLocalCommand=no",
                "-o", "GlobalKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=20",
                "-o", "ServerAliveCountMax=3",
                "-o", "IdentitiesOnly=yes",
                "-o", strict_opt,
                "-o", f"UserKnownHostsFile={kh_path}",
                "-o", "LogLevel=ERROR",
                "-i", str(key_path),
                "root@colab-runtime",
            ]
        if remote_command is not None:
            ssh_cmd.append(remote_command)
        ssh_env = self._build_subprocess_env(extra_env)
        return ssh_cmd, ssh_env, sess

    def build_interactive_ssh_command(self) -> tuple[list[str], dict[str, str], str]:
        """Build a hardened OpenSSH PTY argv targeting only the active Colab runtime."""
        return self._build_colab_ssh_command(allocate_pty=True, extra_env={"TERM": "xterm-256color"})

    def build_log_stream_ssh_command(self, source: str) -> tuple[list[str], dict[str, str], str]:
        """Build a read-only OpenSSH tail -F argv for an allowlisted Colab log file."""
        remote_cmd = self._DEV_LOG_STREAM_COMMANDS.get(source)
        if remote_cmd is None:
            raise ValueError("Unsupported log source; expected 'bootstrap' or 'engine'.")
        return self._build_colab_ssh_command(allocate_pty=False, remote_command=remote_cmd, require_tunnel=True)

    def get_dev_snapshot(self) -> dict[str, Any]:
        """Return scrubbed developer diagnostics, full log tails, processes, and Colab CLI traces."""
        launch_preview = self.get_launch_command_preview()
        with self.lock:
            cfg = dict(self.config)
            sess_name = str(cfg.get("session_name") or "")
            sessions = [dict(s) for s in (self.state.get("sessions") or []) if isinstance(s, dict)]
            active_sess = next((s for s in sessions if s.get("name") == sess_name), sessions[0] if sessions else None)
            remote = dict(self.state.get("remote") or {})
            tunnel = dict(self.state.get("tunnel") or {})
            keepalive = dict(self.state.get("keepalive") or {})
            events = list(self.state.get("events") or [])[:60]
            cli_trace = list(self._dev_cli_trace)
            phase = str(self.state.get("phase") or "standby")
            last_error = self.state.get("last_error")
            consec_failures = int(self._consecutive_deploy_failures)
        return {
            "ts": int(time.time()),
            "phase": phase,
            "engine": normalize_engine(str(cfg.get("engine") or "vllm")),
            "model": str(cfg.get("model") or ""),
            "model_subpath": str(cfg.get("model_subpath") or ""),
            "gguf_file": str(cfg.get("gguf_file") or ""),
            "served_model_name": str(cfg.get("served_model_name") or ""),
            "session_name": sess_name,
            "session": active_sess,
            "tunnel": tunnel,
            "keepalive": keepalive,
            "last_error": last_error,
            "consecutive_deploy_failures": consec_failures,
            "launch_command": launch_preview,
            "gpu": remote.get("gpu"),
            "vm": remote.get("vm") or {},
            "vllm_alive": bool(remote.get("vllm_alive")),
            "vllm_ready": bool(remote.get("vllm_ready")),
            "vllm_pid": remote.get("vllm_pid"),
            "vllm_cmdline": str(remote.get("vllm_cmdline") or ""),
            "models": list(remote.get("models") or []),
            "heartbeat_ts": remote.get("heartbeat_ts"),
            "log_tail": str(remote.get("log_tail") or ""),
            "log_size_bytes": int(remote.get("log_size_bytes") or 0),
            "engine_log_tail": str(remote.get("engine_log_tail") or ""),
            "engine_log_size_bytes": int(remote.get("engine_log_size_bytes") or 0),
            "active_processes": list(remote.get("active_processes") or []),
            "workspace": remote.get("workspace") or {"entries": [], "models": [], "venvs": {}},
            "events": events,
            "cli_trace": cli_trace,
        }

    def start_tunnel(self) -> None:
        with self.tunnel_lock:
            self._refresh_tunnel_status()
            with self.lock:
                sess = str(self.config["session_name"])
                port = int(self.config["local_port"])
                colab_auth = self.env_vars.get("COLAB_AUTH", "")
                cur_tun = dict(self.state.get("tunnel") or {})
            try:
                bind_hosts = self._resolve_tunnel_bind_hosts()
            except ValueError as exc:
                self.log(f"SSH tunnel blocked: {exc}", "error")
                return

            if cur_tun.get("running"):
                same_target = (
                    cur_tun.get("session_name") == sess
                    and cur_tun.get("port") == port
                    and list(cur_tun.get("bind_hosts") or []) == bind_hosts
                )
                if same_target:
                    return
                self.log(
                    f"Restarting SSH tunnel for updated target (session={sess}, port={port}, hosts={', '.join(bind_hosts)})."
                )
                self._stop_tunnel_unlocked()

            try:
                key_path = self._ensure_tunnel_key()
            except (subprocess.SubprocessError, OSError) as exc:
                self.log(f"Failed to prepare SSH tunnel key: {exc}", "error")
                return

            kh_path, host_key_pinned = self._fetch_and_pin_ssh_host_key(sess)
            strict_opt = "StrictHostKeyChecking=yes" if host_key_pinned else "StrictHostKeyChecking=accept-new"

            ctrl_path = self._ssh_control_path(sess)
            with contextlib.suppress(OSError):
                ctrl_path.unlink()
            auth_part = f" --auth={shlex.quote(colab_auth)}" if colab_auth in ("oauth2", "adc") else ""
            proxy_cmd = f"{shlex.quote(self.colab_bin)}{auth_part} ssh --proxy-mode -s {shlex.quote(sess)} -i {shlex.quote(str(key_path))}"
            ssh_cmd = ["ssh", "-N", "-T"]
            for host_ip in bind_hosts:
                bind_spec = f"[{host_ip}]" if ":" in host_ip else host_ip
                ssh_cmd.extend(["-L", f"{bind_spec}:{port}:127.0.0.1:8000"])
            ssh_cmd.extend([
                "-o", f"ProxyCommand={proxy_cmd}",
                "-o", "ControlMaster=yes",
                "-o", f"ControlPath={ctrl_path}",
                "-o", "ControlPersist=no",
                "-o", "BatchMode=yes",
                "-o", "ForwardAgent=no",
                "-o", "PermitLocalCommand=no",
                "-o", "GlobalKnownHostsFile=/dev/null",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=20",
                "-o", "ServerAliveCountMax=3",
                "-o", "IdentitiesOnly=yes",
                "-o", strict_opt,
                "-o", f"UserKnownHostsFile={kh_path}",
                "-o", "LogLevel=ERROR",
                "-i", str(key_path),
                "root@colab-runtime",
            ])
            err_tail: deque[str] = deque(maxlen=20)
            try:
                proc = subprocess.Popen(
                    ssh_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=self._build_subprocess_env(),
                    start_new_session=True,
                )
            except OSError as exc:
                self.log(f"Failed to launch SSH tunnel process: {exc}", "error")
                return
            if proc.stderr is not None:
                threading.Thread(
                    target=self._drain_stderr,
                    args=(proc.stderr, err_tail, self._tunnel_err_lock),
                    daemon=True,
                ).start()
            time.sleep(1.4)
            if proc.poll() is not None:
                with self._tunnel_err_lock:
                    err = " | ".join(err_tail).strip()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=1)
                self.log(f"SSH tunnel exited: {err or 'closed'}", "warn")
                return
            with self.lock:
                self.tunnel_proc = proc
                self._tunnel_stderr_tail = err_tail
                self._tunnel_bound_port = port
                self._tunnel_bound_session = sess
                self.state["tunnel"]["bind_hosts"] = bind_hosts
            self._refresh_tunnel_status()
            self.log(f"SSH tunnel open on port {port} ({', '.join(bind_hosts)}).")

    def stop_tunnel(self) -> None:
        with self.tunnel_lock:
            self._stop_tunnel_unlocked()

    def stop_remote_engine(self) -> dict[str, Any]:
        """Stop only the inference model server on the active Colab GPU VM without stopping the VM."""
        if not self._stop_lock.acquire(blocking=False):
            return {"ok": True, "stopped": False, "gpu_kept": True, "already_stopping": True}
        try:
            with self.lock:
                self._session_epoch += 1
                sess_name = str(self.config["session_name"])
                has_sess = any(s.get("name") == sess_name for s in self.state["sessions"])
                self.state["auto_enabled"] = False
                self.state["engine_stopped_by_user"] = True
                self.state["next_retry_ts"] = None
                self._consecutive_deploy_failures = 0
                self._deploy_pending_readiness = False
                if has_sess:
                    self.state["phase"] = "stopping_engine"
                else:
                    self.state["phase"] = "idle"

            if not has_sess:
                self.log("No active Colab GPU session to stop model server on.", "warn")
                return {"ok": True, "stopped": False, "gpu_kept": False}

            stop_code = build_remote_stop_engine_code()
            cp = self._run_mux_python(sess_name, stop_code, timeout=45, label="stop-engine")
            if cp is None:
                cp = self._run_colab(
                    ["exec", "-s", sess_name, "--timeout", "40"],
                    stdin_text=stop_code,
                    timeout=50,
                )
            raw_out = strip_ansi(f"{cp.stdout}\n{cp.stderr}").strip()
            if cp.returncode != 0:
                self.log(f"Stop model server returned warning: {raw_out[-240:]}", "warn")
            else:
                self.log(f"Stopped model server on '{sess_name}' (Colab GPU VM remains active).")

            with self.lock:
                self.state["remote"]["vllm_alive"] = False
                self.state["remote"]["vllm_ready"] = False
                self.state["remote"]["vllm_pid"] = None
                self.state["remote"]["models"] = []
                self._remote_version += 1
                self.state["token_speed"] = {
                    "measured_tps": None,
                    "completion_tokens": None,
                    "prompt_tokens": None,
                    "latency_ms": None,
                    "measured_at": None,
                    "experimental": True,
                }
                self.state["phase"] = "engine_stopped"

            self._probe_and_keepalive(sess_name)
            return {"ok": True, "stopped": True, "gpu_kept": True}
        finally:
            self._stop_lock.release()

    def stop_remote_session(self, session_name: str | None = None) -> None:
        if not self._stop_lock.acquire(blocking=False):
            return
        try:
            with self.lock:
                self._session_epoch += 1
                cfg_sess = str(self.config["session_name"])
                sessions = list(self.state.get("sessions") or [])
                if session_name:
                    target = str(session_name).strip()
                elif any(s.get("name") == cfg_sess for s in sessions):
                    target = cfg_sess
                elif sessions:
                    first = sessions[0]
                    ep = str(first.get("endpoint") or "").strip()
                    sname = str(first.get("name") or "").strip()
                    target = ep or (sname if sname and sname != "?" else cfg_sess)
                else:
                    target = cfg_sess

                matches_active = any(
                    s.get("name") == target or s.get("endpoint") == target
                    for s in sessions
                )
                if target == cfg_sess or matches_active or session_name is None:
                    self.state["auto_enabled"] = False
                    self.state["engine_stopped_by_user"] = False
                    self._consecutive_deploy_failures = 0
                    self._deploy_pending_readiness = False
                    self.state["phase"] = "stopping"
            self.stop_tunnel()
            self._clear_session_known_hosts(target)
            if target != cfg_sess:
                self._clear_session_known_hosts(cfg_sess)
            cp = self._run_colab(["stop", "-s", target], timeout=35)
            if cp.returncode == 0:
                self.log(f"Stopped Colab session '{target}' and ended GPU billing.")
            else:
                self.log(f"Stop '{target}': {(cp.stderr or cp.stdout).strip()}", "warn")
            with self.lock:
                self.state["sessions"] = [
                    s for s in (self.state.get("sessions") or [])
                    if s.get("name") != target and s.get("endpoint") != target
                ]
                self._remote_version += 1
                if not self.state["sessions"]:
                    self._tracked_session_endpoint = None
                    self._session_started_ts = None
                    self._session_uptime_synced = False
                    self._session_start_cu = None
                    self._last_active_ts = None
                    self._reset_session_telemetry_locked(clear_remote=True)
                    self._enrich_usage_runway_locked()
            self.refresh_colab_status(include_probe=False, must_run=True)
        finally:
            self._stop_lock.release()

    def mark_deploy_queued(self, *, reset_failures: bool = False) -> None:
        """Immediately reflect a queued engine deploy before background pre-flight probes finish."""
        with self.lock:
            sess_name = self.config.get("session_name")
            if not any(s.get("name") == sess_name for s in (self.state.get("sessions") or [])):
                return
            self.state["phase"] = "bootstrapping_vllm"
            self.state["engine_stopped_by_user"] = False
            self.state["next_retry_ts"] = None
            self.state["last_error"] = None
            self._deploy_in_flight = True
            self._deploy_pending_readiness = False
            if reset_failures:
                self._consecutive_deploy_failures = 0

    def deploy_vllm_on_active_session(
        self,
        force_restart: bool = False,
        *,
        release_on_mismatch: bool = False,
        reset_failures: bool = False,
    ) -> bool:
        if not self.deploy_lock.acquire(blocking=False):
            self.log("Skipped duplicate deploy: an engine launch is already in progress.", "warn")
            return False
        try:
            return self._deploy_vllm_locked(
                force_restart=force_restart,
                release_on_mismatch=release_on_mismatch,
                reset_failures=reset_failures,
            )
        finally:
            with self.lock:
                self._deploy_in_flight = False
            self.deploy_lock.release()

    def _deploy_vllm_locked(
        self,
        *,
        force_restart: bool = False,
        release_on_mismatch: bool = False,
        reset_failures: bool = False,
    ) -> bool:
        self.reload_env(quiet=True)
        with self.lock:
            start_epoch = self._session_epoch
            start_auth_epoch = self._auth_epoch
            prev_phase = str(self.state.get("phase") or "idle")
            cfg = dict(self.config)
            ev = dict(self.env_vars)
            sess_name = cfg["session_name"]
            sess = next((s for s in self.state["sessions"] if s.get("name") == sess_name), None)
            if sess:
                self.state["phase"] = "bootstrapping_vllm"
                self.state["engine_stopped_by_user"] = False
                self.state["next_retry_ts"] = None
                self.state["last_error"] = None
                self._deploy_in_flight = True
                self._deploy_pending_readiness = False
                self.state["token_speed"] = {
                    "measured_tps": None,
                    "completion_tokens": None,
                    "prompt_tokens": None,
                    "latency_ms": None,
                    "measured_at": None,
                    "experimental": True,
                }
                if reset_failures:
                    self._consecutive_deploy_failures = 0
        if not sess:
            with self.lock:
                if self.state.get("phase") == "bootstrapping_vllm":
                    self.state["phase"] = prev_phase
            self.log(f"Session '{sess_name}' is not active on server.", "warn")
            return False

        probe = self._probe_and_keepalive(sess_name)
        with self.lock:
            if self._session_epoch != start_epoch or self._auth_epoch != start_auth_epoch:
                return False
        gpu_info = (probe or {}).get("gpu") or {}
        assigned_hw = sess.get("hardware", "")
        total_vram_gb = (gpu_info.get("mem_total_mib") or 0.0) / 1024.0

        if cfg["strict_hardware"]:
            if assigned_hw not in cfg["gpu_chain"]:
                if release_on_mismatch:
                    self.log(f"Server assigned {assigned_hw} instead of {cfg['gpu_chain']}; releasing VM.", "warn")
                    self.stop_remote_session(sess_name)
                    return False
                self.log(
                    f"Active GPU ({assigned_hw or 'unknown'}) is not in your GPU Assignment list ({', '.join(cfg['gpu_chain'])}). "
                    f"Kept your GPU VM running; enable {assigned_hw or 'this GPU'} in Model & Scaling or stop the instance manually.",
                    "error",
                )
                with self.lock:
                    self.state["auto_enabled"] = False
                    self.state["next_retry_ts"] = None
                    self.state["phase"] = "deploy_failed"
                return False
            allow_mid = self._allows_mid_tier_gpus_for_cfg(cfg)
            if (
                not allow_mid
                and not cfg.get("enable_ram_offload")
                and total_vram_gb
                and total_vram_gb < LOCKED_PRECISION["min_vram_gb"]
            ):
                if release_on_mismatch:
                    self.log(f"Assigned GPU has {total_vram_gb:.1f} GiB (< 75 GiB required); releasing VM.", "warn")
                    self.stop_remote_session(sess_name)
                    return False
                self.log(
                    f"Active GPU has {total_vram_gb:.1f} GiB (< 75 GiB required for this model without RAM offload). "
                    "Kept your GPU VM running; switch to a smaller/GGUF model or enable Host RAM Offload.",
                    "error",
                )
                with self.lock:
                    self.state["auto_enabled"] = False
                    self.state["next_retry_ts"] = None
                    self.state["phase"] = "deploy_failed"
                return False

        # Recompute exact concurrency after real GPU VRAM and host RAM are known!
        rec = self._recompute_concurrency()
        with self.lock:
            if self._session_epoch != start_epoch or self._auth_epoch != start_auth_epoch:
                return False
            cfg = dict(self.config)
            effective_seqs = int(cfg["max_num_seqs"])
            served_name = str(cfg["served_model_name"])
            engine = normalize_engine(str(cfg.get("engine") or "vllm"))

        # Pre-flight hardware check: SGLang's Qwen4 FP8 Triton kernels require Hopper/Blackwell (sm_89+)
        compute_cap = float(gpu_info.get("compute_cap") or 0.0)
        if (
            engine == "sglang"
            and "qwen4" in str(cfg.get("model") or "").lower()
            and 0.0 < compute_cap < 8.9
        ):
            gpu_label = str(gpu_info.get("name") or assigned_hw or "this GPU")
            self.log(
                f"SGLang Qwen4 FP8 kernels require Hopper/Blackwell GPUs (H100/G4, sm_89+); "
                f"active GPU is {gpu_label} (sm_{int(round(compute_cap * 10))}). "
                "Switch Inference Engine to vLLM (Marlin FP8) or llama.cpp (GGUF).",
                "error",
            )
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["next_retry_ts"] = None
                self.state["phase"] = "deploy_failed"
            return False

        with self.lock:
            self.state["phase"] = "bootstrapping_vllm"

        eff_extra = self._effective_extra_args(cfg, rec)
        engine_label = {
            "vllm": "vLLM",
            "sglang": "SGLang",
            "llama_cpp": "llama-server (GGUF)",
            "polystrata": "PolyStrata (GGUF)",
        }.get(engine, engine)
        self.log(
            f"Deploying {cfg['model']} via {engine_label} as '{served_name}' "
            f"(max_num_seqs={effective_seqs}, recommended={rec.get('recommended_seqs')})..."
        )
        if engine == "llama_cpp":
            code = build_remote_llama_launch_code(
                cfg["model"],
                served_name=served_name,
                max_num_seqs=effective_seqs,
                cfg=cfg,
                hf_token=ev.get("HF_TOKEN", ""),
                vllm_api_key=ev.get("VLLM_API_KEY", ""),
                force_restart=force_restart,
                extra_args_override=eff_extra,
            )
            exec_timeout = 90
        elif engine == "polystrata":
            code = build_remote_polystrata_launch_code(
                cfg["model"],
                served_name=served_name,
                max_num_seqs=effective_seqs,
                cfg=cfg,
                hf_token=ev.get("HF_TOKEN", ""),
                vllm_api_key=ev.get("VLLM_API_KEY", ""),
                force_restart=force_restart,
                extra_args_override=eff_extra,
            )
            exec_timeout = 90
        elif engine == "sglang":
            code = build_remote_sglang_launch_code(
                cfg["model"],
                served_name=served_name,
                max_num_seqs=effective_seqs,
                cfg=cfg,
                hf_token=ev.get("HF_TOKEN", ""),
                vllm_api_key=ev.get("VLLM_API_KEY", ""),
                force_restart=force_restart,
                extra_args_override=eff_extra,
            )
            exec_timeout = 90
        else:
            code = build_remote_vllm_launch_code(
                cfg["model"],
                served_name=served_name,
                max_num_seqs=effective_seqs,
                cfg=cfg,
                hf_token=ev.get("HF_TOKEN", ""),
                vllm_api_key=ev.get("VLLM_API_KEY", ""),
                force_restart=force_restart,
                extra_args_override=eff_extra,
            )
            exec_timeout = 90

        cp = self._run_mux_python(sess_name, code, timeout=exec_timeout + 20, label=f"deploy:{engine}")
        if cp is None:
            cp = self._run_colab(["exec", "-s", sess_name, "--timeout", str(exec_timeout)], stdin_text=code, timeout=exec_timeout + 20)
            if cp.returncode == 0:
                with self.lock:
                    self._last_kernel_exec_ts = time.monotonic()
        out = strip_ansi((cp.stdout + "\n" + cp.stderr)).strip()
        if cp.returncode != 0:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            concise = " | ".join(lines[-3:]) if lines else f"exit code {cp.returncode}"
            if len(concise) > 320:
                concise = concise[-320:]
            self.log(f"{engine_label} launch failed: {concise}", "error")
            with self.lock:
                self._deploy_pending_readiness = False
                self._consecutive_deploy_failures += 1
                fails = self._consecutive_deploy_failures
                if fails >= 3:
                    self.state["auto_enabled"] = False
                    self.state["next_retry_ts"] = None
                    self.state["phase"] = "deploy_failed"
                else:
                    wait_s = min(300, 20 * (2 ** (fails - 1)))
                    self.state["next_retry_ts"] = int(time.time() + wait_s)
                    self.state["phase"] = "deploy_failed"
            if fails >= 3:
                self.log(
                    f"Paused auto-deploy after {fails} consecutive {engine_label} launch failures. "
                    "Inspect logs in Telemetry & GPU or adjust settings, then retry.",
                    "warn",
                )
            return False

        with self.lock:
            if self._session_epoch != start_epoch or self._auth_epoch != start_auth_epoch:
                return False
            # Keep _consecutive_deploy_failures intact until _probe_and_keepalive observes vllm_ready=True
            self._deploy_pending_readiness = True
            self.state["next_retry_ts"] = None
            self.state["last_error"] = None
        self.log(f"{engine_label} launched as '{served_name}' ({out.splitlines()[-1] if out else 'ok'}).")
        if cfg["auto_tunnel"]:
            self.start_tunnel()
        self._probe_and_keepalive(sess_name)
        return True

    def _reconcile_single_runtime(self, sess_name: str) -> tuple[str, dict[str, str] | None]:
        sess_cp = self._run_colab(["sessions"], timeout=25)
        if sess_cp.returncode != 0:
            return "error", None

        live = parse_sessions_output(sess_cp.stdout)
        with self.lock:
            allowed_chain = list(self.config["gpu_chain"])
            strict_hw = bool(self.config["strict_hardware"])

        def _is_adoptable(item: dict[str, str]) -> bool:
            if item.get("name") != "?" or not item.get("endpoint"):
                return False
            hw = item.get("hardware", "")
            if strict_hw and hw not in allowed_chain:
                return False
            if strict_hw and hw == "A100" and item.get("shape") != "High-RAM":
                return False
            return True

        candidates: list[dict[str, str]] = []
        for s in live:
            if s.get("name") == "?" and not _is_adoptable(s):
                if s.get("endpoint"):
                    self._run_colab(["stop", "-s", s["endpoint"]], timeout=30)
            else:
                candidates.append(s)

        if len(candidates) > 1:
            candidates.sort(key=lambda x: (0 if x.get("name") == sess_name else (1 if x.get("name") != "?" else 2)))
            primary = candidates[0]
            for extra in candidates[1:]:
                target_id = extra.get("endpoint") if extra.get("name") == "?" else (extra.get("endpoint") or extra.get("name", ""))
                if target_id:
                    self._run_colab(["stop", "-s", target_id], timeout=30)
            candidates = [primary]

        if len(candidates) == 1 and candidates[0].get("name") == "?":
            ep = candidates[0]["endpoint"]
            if self._adopt_untracked_session(ep, sess_name):
                candidates[0]["name"] = sess_name
            else:
                with self.lock:
                    self.state["sessions"] = list(candidates)
                    self._remote_version += 1
                return "blocked", candidates[0]

        with self.lock:
            self.state["sessions"] = list(candidates)
            self._remote_version += 1

        raw_active_assignments = 0
        usage_cp = self._run_colab(["usage"], timeout=25)
        if usage_cp.returncode == 0:
            usage = parse_usage_output(usage_cp.stdout)
            raw_active_assignments = int(usage.get("active_assignments") or 0)
            with self.lock:
                self.state["usage"] = usage

        self._sync_cost_guard_tracking()

        if len(candidates) == 1:
            only = candidates[0]
            return ("adopt", only) if only.get("name") == sess_name else ("blocked", only)

        if raw_active_assignments > 0:
            return "blocked", None
        return "none", None

    def _attempt_assign_and_run(self) -> None:
        if not self.provision_lock.acquire(blocking=False):
            return
        try:
            self._attempt_assign_and_run_locked()
        finally:
            self.provision_lock.release()

    def _attempt_assign_and_run_locked(self) -> None:
        with self.lock:
            cfg = dict(self.config)
            sess_name = cfg["session_name"]
            start_auth_epoch = self._auth_epoch
            if not self.state["auto_enabled"]:
                return

        status_code, active_sess = self._reconcile_single_runtime(sess_name)
        with self.lock:
            if self._auth_epoch != start_auth_epoch:
                return
            balance = self.state["usage"].get("balance_cu")

        gpu_avail = self.get_gpu_availability()
        if gpu_avail["subscription_tier"] != "FREE" and balance is not None and balance < cfg["min_cu_floor"]:
            if active_sess and active_sess.get("name") == sess_name and cfg["auto_stop_on_floor"]:
                self.stop_remote_session(sess_name)
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["phase"] = "paused_low_cu"
            self.log(
                f"Paused auto-provisioner: Compute Unit balance ({float(balance):.2f} CU) is below the "
                f"{float(cfg['min_cu_floor']):g} CU floor.",
                "warn",
            )
            return

        if status_code in ("error", "blocked"):
            with self.lock:
                self.state["phase"] = "single_vm_guard_hold"
                self.state["next_retry_ts"] = int(time.time() + cfg["retry_interval_sec"])
            return

        if status_code == "adopt" and active_sess is not None:
            with self.lock:
                auto_on = bool(self.state.get("auto_enabled"))
                user_stopped = bool(self.state.get("engine_stopped_by_user"))
                cur_next_retry = self.state.get("next_retry_ts")
                vllm_alive = self.state["remote"].get("vllm_alive", False)
            if not auto_on or user_stopped:
                return
            if not vllm_alive:
                if cur_next_retry is None or time.time() >= cur_next_retry:
                    self.deploy_vllm_on_active_session()
            elif cfg["auto_tunnel"]:
                self.start_tunnel()
            return

        gpu_avail = self.get_gpu_availability()
        if gpu_avail["subscription_tier"] == "UNLINKED":
            with self.lock:
                self.state["phase"] = "idle"
                self.state["next_retry_ts"] = int(time.time() + cfg["retry_interval_sec"])
            return
        if not gpu_avail["can_launch"]:
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["phase"] = "idle"
                self.state["next_retry_ts"] = None
            self.log(
                gpu_avail["reason"] or "Colab account is not eligible for G4, H100, or A100 GPUs.",
                "warn",
            )
            return

        eligible_chain = [
            gpu
            for gpu in cfg["gpu_chain"]
            if not (
                gpu_avail["checked"]
                and gpu_avail["has_any_supported_gpu"]
                and gpu_avail["supported_gpus"].get(gpu) is False
            )
        ]
        if not eligible_chain:
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["phase"] = "idle"
                self.state["next_retry_ts"] = None
            return

        for gpu in eligible_chain:
            with self.lock:
                if not self.state["auto_enabled"] or self._auth_epoch != start_auth_epoch:
                    return
                start_session_epoch = self._session_epoch

            recheck, late_sess = self._reconcile_single_runtime(sess_name)
            if recheck == "adopt" and late_sess is not None:
                with self.lock:
                    if (
                        not self.state["auto_enabled"]
                        or self.state.get("engine_stopped_by_user")
                        or self._session_epoch != start_session_epoch
                        or self._auth_epoch != start_auth_epoch
                    ):
                        return
                if self.deploy_vllm_on_active_session():
                    with self.lock:
                        self.state["next_retry_ts"] = None
                return
            if recheck != "none":
                return

            want_high_mem = self._can_use_high_mem(gpu, cfg, tier=gpu_avail["subscription_tier"])
            ram_attempts = [True, False] if (want_high_mem and gpu != "A100") else [want_high_mem]
            for use_high_mem in ram_attempts:
                gpu_label = f"{gpu} (High-RAM)" if use_high_mem else gpu
                with self.lock:
                    # A pause or account switch can land during the slow reconcile above: never request a VM after it.
                    if not self.state["auto_enabled"] or self._auth_epoch != start_auth_epoch:
                        return
                    self.state["phase"] = f"assigning_{gpu}"
                    self.state["assign_attempts"] += 1
                    attempt_no = self.state["assign_attempts"]

                cmd = ["new", "-s", sess_name, "--gpu", gpu]
                if use_high_mem:
                    cmd.append("--high-mem")
                self.log(f"Attempt #{attempt_no}: requesting Colab {gpu_label}...")
                cp = self._run_colab(cmd, timeout=95)
                if cp.returncode == 0:
                    self._clear_tos_required()
                    post_code, _ = self._reconcile_single_runtime(sess_name)
                    if post_code == "adopt":
                        with self.lock:
                            if (
                                not self.state["auto_enabled"]
                                or self.state.get("engine_stopped_by_user")
                                or self._session_epoch != start_session_epoch
                                or self._auth_epoch != start_auth_epoch
                            ):
                                return
                        if self.deploy_vllm_on_active_session(release_on_mismatch=True):
                            with self.lock:
                                self.state["next_retry_ts"] = None
                        # VM was allocated via `colab new`; NEVER fall through to overwrite deploy_failed with "All GPUs busy"
                        return
                    if post_code == "blocked":
                        return
                    break

                assign_err = "\n".join(p for p in (cp.stdout, cp.stderr) if p).strip()
                if _is_tos_error(assign_err):
                    self._mark_tos_required(assign_err)
                    return
                post_fail, late_sess = self._reconcile_single_runtime(sess_name)
                if post_fail == "adopt" and late_sess is not None:
                    self._clear_tos_required()
                    with self.lock:
                        if (
                            not self.state["auto_enabled"]
                            or self.state.get("engine_stopped_by_user")
                            or self._session_epoch != start_session_epoch
                            or self._auth_epoch != start_auth_epoch
                        ):
                            return
                    if self.deploy_vllm_on_active_session(release_on_mismatch=True):
                        with self.lock:
                            self.state["next_retry_ts"] = None
                    return
                if post_fail == "blocked":
                    return
                if (
                    use_high_mem
                    and gpu != "A100"
                    and re.search(
                        r"high[-_ ]?mem|memory shape|not eligible|ineligible|not allowed|forbidden|\b403\b|permission|subscription|compute unit|\bpro\b",
                        assign_err,
                        re.IGNORECASE,
                    )
                ):
                    self.log(f"{gpu_label} not available for this account; retrying {gpu} with standard RAM.", "warn")
                    continue
                if _GENERIC_503_CAPACITY_RE.search(assign_err):
                    self.log(f"{gpu_label} temporarily unavailable (HTTP 503), checking next option.", "warn")
                else:
                    brief = self._scrub_secrets(" ".join(assign_err.split()))[:180]
                    detail = f" ({brief})" if brief else ""
                    self.log(f"{gpu_label} slot unavailable{detail}, checking next option.", "warn")
                break

        with self.lock:
            if not self.state["auto_enabled"] or self._auth_epoch != start_auth_epoch:
                return
            wait_s = cfg["retry_interval_sec"]
            self.state["phase"] = "waiting_retry"
            self.state["next_retry_ts"] = int(time.time() + wait_s)
        self.log(f"All GPUs busy; retrying in {wait_s}s.")

    def set_auto_enabled(self, enabled: bool) -> None:
        if enabled:
            self._clear_tos_required()
        with self.lock:
            self.state["auto_enabled"] = enabled
            self.state["next_retry_ts"] = None
            if enabled:
                self.state["engine_stopped_by_user"] = False
                self._consecutive_deploy_failures = 0
                self._deploy_pending_readiness = False
            elif self.state["phase"].startswith(("assigning", "waiting")) or self.state["phase"] in (
                "autostart_queued",
                "single_vm_guard_hold",
            ):
                self.state["phase"] = "idle"
        self.log("Auto-provisioner enabled." if enabled else "Auto-provisioner paused.")
        self.wake_event.set()

    def worker_loop(self) -> None:
        next_status_ts = 0.0
        next_ping_ts = 0.0
        while not self.stop_event.is_set():
            now = time.time()
            self._refresh_tunnel_status()
            with self.lock:
                ping_on = bool(self.config["auto_ping_enabled"])
                ping_interval = int(self.config["auto_ping_interval_sec"])
                cur_phase = str(self.state.get("phase") or "")
                loading_active = cur_phase in ("bootstrapping_vllm", "loading_model")
                effective_ping_interval = 10 if loading_active else ping_interval
                sess_name = str(self.config["session_name"])
                has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])

            try:
                if now >= next_status_ts:
                    self.refresh_colab_status(include_probe=has_active_target and (ping_on or loading_active))
                    next_status_ts = time.time() + (15 if loading_active else min(30, max(15, ping_interval)))
                    next_ping_ts = time.time() + effective_ping_interval
                elif has_active_target and (ping_on or loading_active) and now >= next_ping_ts:
                    self._probe_and_keepalive(sess_name)
                    next_ping_ts = time.time() + effective_ping_interval

                # Re-read state under lock after blocking status/probe calls
                with self.lock:
                    sess_name = str(self.config["session_name"])
                    has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])

                if has_active_target:
                    self.evaluate_cost_guard()

                self._refresh_tunnel_status()
                with self.lock:
                    sess_name = str(self.config["session_name"])
                    local_port = int(self.config["local_port"])
                    has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])
                    auto_tun = bool(self.config["auto_tunnel"])
                    tun = self.state.get("tunnel") or {}
                    tun_alive = bool(tun.get("running"))
                    tun_mismatch = (
                        tun.get("port") != local_port
                        or tun.get("session_name") != sess_name
                    )

                if has_active_target and auto_tun and (not tun_alive or tun_mismatch):
                    self.start_tunnel()

                # Re-read fresh config/state under lock before alias-switch decision
                with self.lock:
                    auto_on = bool(self.state["auto_enabled"])
                    user_stopped_engine = bool(self.state.get("engine_stopped_by_user"))
                    cur_next_retry = self.state.get("next_retry_ts")
                    sess_name = str(self.config["session_name"])
                    served_name = str(self.config["served_model_name"])
                    has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])
                    vllm_alive = bool(self.state["remote"].get("vllm_alive"))
                    loaded_models = list(self.state["remote"].get("models") or [])

                if (
                    auto_on
                    and not user_stopped_engine
                    and (cur_next_retry is None or time.time() >= cur_next_retry)
                    and has_active_target
                    and vllm_alive
                    and loaded_models
                    and served_name not in loaded_models
                ):
                    self.log(f"Switching live model served alias from {loaded_models[0]} -> '{served_name}'...")
                    self.deploy_vllm_on_active_session(force_restart=True, reset_failures=False)

                # Re-read fresh state/config under lock after alias-switch deploy
                with self.lock:
                    auto_on = bool(self.state["auto_enabled"])
                    user_stopped_engine = bool(self.state.get("engine_stopped_by_user"))
                    cur_next_retry = self.state.get("next_retry_ts")
                    sess_name = str(self.config["session_name"])
                    has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])
                    vllm_alive = bool(self.state["remote"].get("vllm_alive"))

                needs_provision = (not has_active_target) or (not vllm_alive and not user_stopped_engine)
                gpu_avail = self.get_gpu_availability()
                eligible_to_provision = has_active_target or bool(gpu_avail["can_launch"])
                if not has_active_target and not gpu_avail["can_launch"] and gpu_avail["subscription_tier"] != "UNLINKED" and auto_on:
                    with self.lock:
                        self.state["auto_enabled"] = False
                        self.state["phase"] = "idle"
                        self.state["next_retry_ts"] = None
                    auto_on = False
                if (
                    auto_on
                    and needs_provision
                    and eligible_to_provision
                    and (cur_next_retry is None or time.time() >= cur_next_retry)
                ):
                    self._attempt_assign_and_run()
            except Exception as exc:
                self.log(f"Worker error: {exc}", "error")

            self.wake_event.wait(timeout=2.0)
            self.wake_event.clear()
