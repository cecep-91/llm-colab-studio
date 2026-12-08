"""Colab CLI Orchestrator Engine with Dynamic Concurrency, Simple Served Alias, and In-Docker OAuth."""

from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass
import datetime
import hashlib
import hmac
from importlib import resources
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from google.oauth2.credentials import Credentials
import httpx
import keyring
from keyring.errors import PasswordDeleteError
from keyrings.alt.file import PlaintextKeyring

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
    validate_served_model_name,
)

try:
    from colab_cli.auth import (
        KEYRING_SERVICE_NAME as COLAB_KEYRING_SERVICE,
        KEYRING_USERNAME as COLAB_KEYRING_USERNAME,
        PUBLIC_SCOPES as COLAB_PUBLIC_SCOPES,
        REMOTE_REDIRECT_URI as COLAB_REMOTE_REDIRECT_URI,
    )
except Exception:
    COLAB_KEYRING_SERVICE = "google-colab-cli"
    COLAB_KEYRING_USERNAME = "oauth_token"
    COLAB_REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
    COLAB_PUBLIC_SCOPES = [
        "openid",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/colaboratory",
        "https://www.googleapis.com/auth/drive.file",
    ]

GOOGLE_AUTH_URL_PREFIX = "https://accounts.google.com/o/oauth2/"
GOOGLE_TOKEN_URI_PREFIXES = (
    "https://oauth2.googleapis.com/",
    "https://accounts.google.com/o/oauth2/",
)
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
OAUTH_FLOW_TTL_SECONDS = 300
OAUTH_CODE_RE = re.compile(r"^[A-Za-z0-9/._~%+=:-]{4,1024}$")
OAUTH_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_GENERIC_503_CAPACITY_RE = re.compile(
    r"\bhttp\s+503\b|otherwise,\s*capacity|temporarily\s+unavailable|if\s+this\s+is\s+a\s+newly\s+entitled",
    re.I,
)
_TOS_ERROR_PATTERNS = (
    re.compile(r"terms\s+of\s+service", re.I),
    re.compile(r"accept.{0,40}terms", re.I),
    re.compile(r"\bfailed_precondition\b", re.I),
    re.compile(r"\bprecondition\s+failed\b", re.I),
    re.compile(r"\btos\b|tos_not_accepted|tos_required", re.I),
)


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(text: str) -> str:
    """Remove terminal ANSI color/cursor escape sequences from CLI output."""
    if not text:
        return ""
    return _ANSI_ESCAPE_RE.sub("", text)


def _is_tos_error(text: str) -> bool:
    """Return True only for definite Terms of Service / precondition rejections, never generic HTTP 503 capacity hints."""
    if not text or _GENERIC_503_CAPACITY_RE.search(text):
        return False
    return any(pat.search(text) for pat in _TOS_ERROR_PATTERNS)


@dataclass(slots=True)
class _PendingOAuthFlow:
    state: str
    code_verifier: str
    redirect_uri: str
    client_id: str
    client_secret: str
    token_uri: str
    scopes: list[str]
    created_at: float
    expires_at: float
    expires_mono: float


class ColabDisconnectBlockedError(Exception):
    """Raised when disconnecting Colab is blocked or cannot safely verify active runtimes stopped."""

    def __init__(
        self,
        detail: str,
        *,
        code: str = "ACTIVE_RUNTIME_RUNNING",
        active_sessions: list[dict[str, str]] | None = None,
        active_assignments: int = 0,
        status_code: int = 409,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code
        self.active_sessions = list(active_sessions or [])
        self.active_assignments = int(active_assignments)
        self.status_code = int(status_code)


def _pkce_code_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def load_colab_oauth_client_config(config_path: str | None = None) -> dict[str, Any]:
    """Load colab_cli's OAuth client configuration without hardcoding secrets."""
    cfg_path = (
        config_path
        or os.environ.get("COLAB_CLIENT_OAUTH_CONFIG")
        or os.path.expanduser("~/.colab-cli-oauth-config.json")
    )
    raw_cfg: dict[str, Any] | None = None
    if cfg_path and os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw_cfg = json.load(fh)
    else:
        config_resource = resources.files("colab_cli").joinpath("oauth_config.json")
        if config_resource.is_file():
            raw_cfg = json.loads(config_resource.read_text(encoding="utf-8"))

    if not isinstance(raw_cfg, dict):
        raise ValueError("Unable to load Google Colab OAuth client configuration.")

    section = raw_cfg.get("installed") or raw_cfg.get("web")
    if not isinstance(section, dict):
        raise ValueError("Invalid OAuth client configuration structure.")

    client_id = str(section.get("client_id") or "").strip()
    client_secret = str(section.get("client_secret") or "").strip()
    auth_uri = str(section.get("auth_uri") or "https://accounts.google.com/o/oauth2/auth").strip()
    token_uri = str(section.get("token_uri") or "https://oauth2.googleapis.com/token").strip()
    redirect_uris = section.get("redirect_uris") or ["http://localhost"]

    if not client_id:
        raise ValueError("OAuth client configuration is missing client_id.")
    if not auth_uri.startswith(GOOGLE_AUTH_URL_PREFIX):
        raise ValueError("OAuth auth_uri must start with https://accounts.google.com/o/oauth2/.")
    if not token_uri.startswith(GOOGLE_TOKEN_URI_PREFIXES):
        raise ValueError("OAuth token_uri must be an official Google HTTPS endpoint.")

    # Match colab_cli's remote copy-paste redirect URI for Google's bundled Cloud SDK client;
    # fall back to the client's registered localhost redirect URI for custom OAuth clients.
    if client_id.startswith("764086051850-"):
        redirect_uri = COLAB_REMOTE_REDIRECT_URI
        token_usage = "remote"
    else:
        redirect_uri = str(redirect_uris[0]).strip() if redirect_uris else "http://localhost"
        token_usage = ""

    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "auth_uri": auth_uri,
        "token_uri": token_uri,
        "redirect_uri": redirect_uri,
        "token_usage": token_usage,
        "scopes": list(COLAB_PUBLIC_SCOPES),
    }


def parse_oauth_callback_input(
    raw_input: str,
    expected_state: str,
    allowed_redirect_uri: str | None = None,
) -> str:
    """Extract authorization code from either a raw code or a full redirect callback URL.

    If a callback URL (or query string) includes a `state` parameter, verifies it matches
    `expected_state` using constant-time `hmac.compare_digest`.
    """
    cleaned = (raw_input or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ValueError("Authorization code or callback URL is required.")
    if len(cleaned) > 4096:
        raise ValueError("Authorization input is too long.")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("Authorization input must be a single-line code or callback URL.")

    is_url = "://" in cleaned
    is_query_like = not is_url and (
        cleaned.startswith("?") or bool(re.search(r"(?:^|[?&])(?:code|state|error)=", cleaned))
    )

    if is_url or is_query_like:
        if is_url:
            parsed = urlparse(cleaned)
            if parsed.scheme not in ("http", "https"):
                raise ValueError("Callback URL must use http:// or https://.")
            hostname = (parsed.hostname or "").lower()
            allowed_hosts = {"localhost", "127.0.0.1", "::1", "sdk.cloud.google.com"}
            if allowed_redirect_uri:
                redir_host = (urlparse(allowed_redirect_uri).hostname or "").lower()
                if redir_host:
                    allowed_hosts.add(redir_host)
            if hostname not in allowed_hosts:
                raise ValueError("Callback URL host is not a recognized OAuth redirect target.")
            query_str = parsed.query
        else:
            query_str = cleaned.lstrip("?")

        params = parse_qs(query_str, keep_blank_values=True)
        if "error" in params:
            raise ValueError("Google authorization was declined or returned an error.")

        if "state" in params:
            provided_state = (params["state"][0] if params["state"] else "").strip()
            if not provided_state or not hmac.compare_digest(provided_state, expected_state):
                raise ValueError("OAuth state mismatch. Please start a new Google sign-in flow.")

        code_vals = params.get("code")
        code = (code_vals[0] if code_vals else "").strip()
        if not code:
            raise ValueError("Callback URL does not contain a valid authorization code.")
    else:
        code = unquote(cleaned) if ("%2f" in cleaned.lower()) else cleaned

    if not OAUTH_CODE_RE.match(code):
        raise ValueError("Invalid Google authorization code format.")
    return code

BASE_DIR = Path(__file__).resolve().parent.parent
STATE_DIR = Path(os.environ.get("STATE_DIR", str(BASE_DIR / ".state")))
ENV_PATH = Path(os.environ.get("ENV_FILE_PATH", str(BASE_DIR / ".env")))
COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or str(Path.home() / ".local/bin/colab")

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
STOP_TARGET_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
SERVED_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,64}$")
GGUF_QUANT_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
ALLOWED_GPUS = ("G4", "H100", "A100")
ALL_COLAB_GPUS = ("G4", "H100", "A100", "L4", "T4")
MAX_MODEL_META_BYTES = 65536

DEFAULT_EXTRA_VLLM_ARGS = (
    "--gpu-memory-utilization 0.92 --max-num-batched-tokens 16384 "
    "--enable-chunked-prefill --reasoning-parser qwen3 "
    "--enable-auto-tool-choice --tool-call-parser qwen3_coder"
)
DEFAULT_EXTRA_SGLANG_ARGS = (
    "--mem-fraction-static 0.88 --reasoning-parser auto --tool-call-parser auto"
)
DEFAULT_EXTRA_LLAMA_ARGS = (
    "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --n-gpu-layers 999"
)

LOCKED_PRECISION = {
    "id": "fp8_weights_bf16_kv",
    "label": "FP8 Weights + Auto/BF16 KV",
    "kv_cache_dtype": "auto",
    "min_vram_gb": 75,
}

DEFAULT_MODEL = "cbert33/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-FP8-KV-Calibrated"
DEFAULT_SERVED_NAME = "qwen3.8-27b"

CURATED_MODELS: list[dict[str, Any]] = [
    {
        "id": "cbert33/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-FP8-KV-Calibrated",
        "name": "Cold-Fusion 27B Heretic",
        "badge": "Recommended",
        "summary": "Balanced coding, deep reasoning, and security research. Calibrated FP8 KV enables 4 concurrent 262K sessions on 80GB (6 on G4 96GB).",
        "weights": "Native FP8 · 34 GiB",
        "gated": False,
    },
    {
        "id": "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
        "name": "Qwen4 35B-A3B Heretic",
        "badge": "Fast MoE",
        "summary": "Multi-trial Heretic v2.0 (Trial #100, KL=0.057) on Qwen4 35B MoE (3B active params) for high-throughput coding, math, and security analysis.",
        "weights": "Native FP8 · 56 GiB",
        "gated": False,
    },
    {
        "id": "NousResearch/Arete-27B",
        "name": "Nous Arete 27B",
        "badge": "Full SFT",
        "summary": "1,202-step full supervised fine-tune by Nous Research removing false refusals while preserving coding and reasoning benchmarks.",
        "weights": "BF16 -> FP8 · 34 GiB",
        "gated": False,
    },
    {
        "id": "orcarouter/Qwen3.8-27B-Uncensored-FP8",
        "name": "OrcaRouter 27B FP8",
        "badge": "HF Token Required",
        "summary": "Gated FP8 27B model for unrestricted coding and cybersecurity workflows. Accept the model page on HuggingFace and set HF_TOKEN in .env.",
        "weights": "Native FP8 · 29 GiB",
        "gated": True,
    },
]


def load_dotenv_file(path: Path = ENV_PATH) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        values[k] = v
    return values


def normalize_domain(raw: str) -> str:
    d = re.sub(r"^https?://", "", raw.strip(), flags=re.I)
    return d.strip("/").strip()


COLAB_ESTIMATED_CU_PER_HR: dict[str, float] = {
    "T4": 1.96,
    "L4": 2.73,
    "G4": 9.0,
    "A100": 13.10,
    "H100": 18.0,
}


def _resolve_tier_for_cu_rate(hardware: str | None) -> str | None:
    text = (hardware or "").upper()
    for tier in ("H100", "G4", "A100", "L4", "T4"):
        if tier in text:
            return tier
    return None


def parse_usage_output(text: str) -> dict[str, Any]:
    bal = re.search(r"Current balance:\s*([0-9.]+)", text)
    rate = re.search(r"Usage rate:\s*([0-9.]+)", text)
    cnt = re.search(r"Active assignments:\s*(\d+)", text)
    balance = float(bal.group(1)) if bal else None
    usage_rate = float(rate.group(1)) if rate else None
    hours_left = round(balance / usage_rate, 2) if (balance is not None and usage_rate and usage_rate > 0) else None
    return {
        "balance_cu": balance,
        "usage_rate_hr": usage_rate,
        "active_assignments": int(cnt.group(1)) if cnt else 0,
        "estimated_hours_left": hours_left,
        "rate_estimated": False,
    }


COLAB_REGION_MAP: tuple[tuple[str, str], ...] = (
    ("euw4", "Europe West 4 (NL)"),
    ("euw1", "Europe West 1 (BE)"),
    ("euw2", "Europe West 2 (UK)"),
    ("euw3", "Europe West 3 (DE)"),
    ("usc1", "US Central 1 (IA)"),
    ("use1", "US East 1 (SC)"),
    ("use4", "US East 4 (VA)"),
    ("usw1", "US West 1 (OR)"),
    ("usw4", "US West 4 (NV)"),
    ("ase1", "Asia SE 1 (SG)"),
    ("ane1", "Asia NE 1 (JP)"),
    ("as1", "Asia South 1 (IN)"),
)


def parse_colab_region(endpoint: str) -> str | None:
    """Decode GCP datacenter region from a Google Colab runtime endpoint identifier."""
    ep = (endpoint or "").strip().lower()
    if not ep:
        return None
    tokens = [t for t in re.split(r"[-_/.]+", ep) if t]
    for code, label in COLAB_REGION_MAP:
        for tok in tokens:
            if tok == code or re.match(rf"^{re.escape(code)}[a-z]\d*$", tok):
                return label
    return None


def parse_sessions_output(text: str) -> list[dict[str, str]]:
    by_endpoint: dict[str, dict[str, str]] = {}
    ordered_keys: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("[") or line.startswith("[colab]"):
            continue
        parts = [p.strip() for p in line.split("|")]
        m = re.match(r"^\[([^\]]+)\]\s+(\S+)$", parts[0])
        if not m:
            continue
        item: dict[str, str] = {"name": m.group(1), "endpoint": m.group(2)}
        for p in parts[1:]:
            if ":" in p:
                k, v = p.split(":", 1)
                item[k.strip().lower()] = v.strip()
        ep = item["endpoint"]
        region = parse_colab_region(ep)
        if region:
            item["region"] = region
        if ep not in by_endpoint:
            by_endpoint[ep] = item
            ordered_keys.append(ep)
        elif by_endpoint[ep].get("name") == "?" and item.get("name") != "?":
            by_endpoint[ep] = item
    return [by_endpoint[k] for k in ordered_keys]


def parse_whoami_output(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        for key in ("Auth provider", "Email", "Expires in"):
            if line.startswith(f"{key}:"):
                out[key.lower().replace(" ", "_")] = line.split(":", 1)[1].strip()
    return out


def _parse_xssi_json(text: str) -> dict[str, Any] | None:
    cleaned = text or ""
    if cleaned.startswith(")]}'\n"):
        cleaned = cleaned[5:]
    elif cleaned.startswith(")]}'"):
        cleaned = cleaned[4:].lstrip("\r\n")
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def parse_colab_gpu_eligibility(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize official colab_cli ccu-info JSON into tier, balance, and eligible GPU list."""
    raw_tier = payload.get("subscriptionTier")
    if raw_tier is None:
        raw_tier = payload.get("subscription_tier")
    if raw_tier is None:
        raw_tier = payload.get("tier")

    raw_balance = payload.get("currentBalance")
    if raw_balance is None:
        raw_balance = payload.get("paidComputeUnitsBalance")
    balance_f: float | None = None
    if raw_balance is not None:
        try:
            balance_f = float(raw_balance)
        except (TypeError, ValueError):
            balance_f = None

    eligible_gpus: list[str] = []
    seen: set[str] = set()
    eligible_gpus_known = any(
        k in payload
        for k in ("eligibleGpus", "eligible_gpus", "eligibleAccelerators", "eligible_accelerators")
    )

    def _add_gpu(name: Any) -> None:
        norm = str(name or "").strip().upper()
        if norm and norm != "NONE" and norm not in seen:
            seen.add(norm)
            eligible_gpus.append(norm)

    accel_groups = payload.get("eligibleAccelerators") or payload.get("eligible_accelerators") or []
    if isinstance(accel_groups, list):
        for group in accel_groups:
            if not isinstance(group, dict):
                continue
            variant = str(group.get("variant") or "").strip().upper()
            if variant in ("VARIANT_GPU", "GPU", "1"):
                models = group.get("models") or []
                if isinstance(models, list):
                    for m in models:
                        _add_gpu(m)

    flat_gpus = payload.get("eligibleGpus") or payload.get("eligible_gpus") or []
    if isinstance(flat_gpus, list):
        for m in flat_gpus:
            _add_gpu(m)

    supported_gpus = {gpu: (gpu in seen) for gpu in ALLOWED_GPUS}
    all_gpus = {gpu: (gpu in seen) for gpu in ALL_COLAB_GPUS}
    has_any_supported = any(supported_gpus.values())

    tier_str = str(raw_tier).strip().upper() if raw_tier is not None else ""
    if tier_str in ("SUBSCRIPTION_TIER_PRO_PLUS", "PRO_PLUS", "2"):
        subscription_tier = "PRO_PLUS"
    elif tier_str in ("SUBSCRIPTION_TIER_PRO", "PRO", "1"):
        subscription_tier = "PRO"
    elif tier_str in ("SUBSCRIPTION_TIER_FREE", "FREE"):
        subscription_tier = "FREE"
    elif tier_str in ("SUBSCRIPTION_TIER_NONE", "NONE", "0"):
        subscription_tier = "PAID" if (balance_f is not None and balance_f > 0) else "FREE"
    elif tier_str in ("SUBSCRIPTION_TIER_UNSPECIFIED", "UNSPECIFIED", ""):
        if has_any_supported or (balance_f is not None and balance_f > 0):
            subscription_tier = "PAID"
        elif eligible_gpus_known or (balance_f is not None and balance_f <= 0):
            subscription_tier = "FREE"
        else:
            subscription_tier = "UNKNOWN"
    else:
        subscription_tier = tier_str.removeprefix("SUBSCRIPTION_TIER_")

    return {
        "subscription_tier": subscription_tier,
        "eligible_gpus": eligible_gpus,
        "eligible_gpus_known": eligible_gpus_known,
        "supported_gpus": supported_gpus,
        "all_gpus": all_gpus,
        "has_any_supported_gpu": has_any_supported,
        "balance_cu": balance_f,
    }


def build_remote_probe_code(vllm_api_key: str = "") -> str:
    header = f"import json, os, shutil, subprocess, time, urllib.request\nPROBE_KEY = {json.dumps(vllm_api_key)}\n"
    return header + """
res = {
    "heartbeat_ts": int(time.time()),
    "gpu": None,
    "vm": {},
    "vllm_alive": False,
    "vllm_ready": False,
    "vllm_pid": None,
    "models": [],
    "cf_alive": False,
    "cf_pid": None,
    "log_tail": "",
    "cf_log_tail": "",
}

try:
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,compute_cap",
            "--format=csv,noheader,nounits"
        ], text=True, timeout=8).strip().splitlines()
        if out:
            def _f(v):
                try:
                    return float(v)
                except Exception:
                    return 0.0
            c = [x.strip() for x in out[0].split(",")]
            res["gpu"] = {
                "name": c[0],
                "mem_used_mib": _f(c[1]),
                "mem_total_mib": _f(c[2]),
                "util_pct": _f(c[3]),
                "mem_util_pct": _f(c[4]),
                "temp_c": _f(c[5]),
                "power_w": _f(c[6]),
                "power_limit_w": _f(c[7]),
                "compute_cap": _f(c[8]),
            }
    except Exception as e:
        res["gpu_error"] = str(e)

    try:
        mem = {}
        for line in open("/proc/meminfo"):
            parts = line.split(":")
            if len(parts) == 2:
                mem[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot_kib = mem.get("MemTotal", 0)
        avail_kib = mem.get("MemAvailable", 0)
        used_kib = max(0, tot_kib - avail_kib)
        du = shutil.disk_usage("/content" if os.path.exists("/content") else "/")
        la1, la5, _ = os.getloadavg()
        up_s = float(open("/proc/uptime").read().split()[0])
        res["vm"] = {
            "cpu_count": os.cpu_count() or 1,
            "load_1m": round(la1, 2),
            "load_5m": round(la5, 2),
            "ram_used_gib": round(used_kib / 1048576.0, 2),
            "ram_total_gib": round(tot_kib / 1048576.0, 2),
            "disk_used_gib": round(du.used / 1073741824.0, 2),
            "disk_total_gib": round(du.total / 1073741824.0, 2),
            "uptime_sec": int(up_s),
        }
    except Exception:
        pass

    def _reap_zombies():
        while True:
            try:
                wpid, _ = os.waitpid(-1, os.WNOHANG)
                if wpid <= 0:
                    break
            except ChildProcessError:
                break
            except Exception:
                break

    def _pid_alive(pid):
        try:
            os.kill(pid, 0)
        except Exception:
            return False
        try:
            st = open(f"/proc/{pid}/stat").read()
            rp = st.rfind(")")
            if rp != -1:
                fields = st[rp + 2 :].split()
                if fields and fields[0] in ("Z", "X"):
                    return False
        except Exception:
            pass
        return True

    _reap_zombies()

    for pid_file, alive_key, pid_key in (
        ("/content/vllm.pid", "vllm_alive", "vllm_pid"),
        ("/content/cloudflared.pid", "cf_alive", "cf_pid"),
    ):
        if os.path.exists(pid_file):
            try:
                pid = int(open(pid_file).read().strip())
                if _pid_alive(pid):
                    res[alive_key] = True
                    res[pid_key] = pid
            except Exception:
                pass

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as hr:
            if hr.status == 200:
                res["vllm_ready"] = True
                res["vllm_alive"] = True
    except Exception:
        pass

    req = None
    try:
        req = urllib.request.Request("http://127.0.0.1:8000/v1/models")
        if PROBE_KEY:
            req.add_header("Authorization", "Bearer " + PROBE_KEY)
        with urllib.request.urlopen(req, timeout=2) as r:
            data = json.loads(r.read().decode())
            res["vllm_ready"] = True
            res["vllm_alive"] = True
            res["models"] = [m.get("id", "") for m in data.get("data", [])]
    except urllib.error.HTTPError as he:
        if he.code in (401, 403):
            res["vllm_ready"] = True
            res["vllm_alive"] = True
    except Exception:
        pass
    finally:
        req = None
        PROBE_KEY = ""

    for path, key in (("/content/vllm.log", "log_tail"), ("/content/cloudflared.log", "cf_log_tail")):
        if os.path.exists(path):
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                sz = f.tell()
                f.seek(max(0, sz - 6000))
                res[key] = f.read().decode("utf-8", "replace")

    print("COLAB_PROBE_JSON:" + json.dumps(res))
finally:
    PROBE_KEY = ""
    del PROBE_KEY
    for _k in ("req",):
        globals().pop(_k, None)
""".strip()


def _extra_args_key_for_engine(engine: str) -> str:
    eng = normalize_engine(engine)
    if eng == "sglang":
        return "extra_sglang_args"
    if eng == "llama_cpp":
        return "extra_llama_args"
    return "extra_vllm_args"


def build_remote_stop_engine_code() -> str:
    """Build remote Colab script to stop only the inference engine process (never stops the GPU VM)."""
    return """
import os, signal, time

def _reap_zombies():
    while True:
        try:
            wpid, _ = os.waitpid(-1, os.WNOHANG)
            if wpid <= 0:
                break
        except ChildProcessError:
            break
        except Exception:
            break

def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    try:
        st = open(f"/proc/{pid}/stat").read()
        rp = st.rfind(")")
        if rp != -1:
            fields = st[rp + 2 :].split()
            if fields and fields[0] in ("Z", "X"):
                return False
    except Exception:
        pass
    return True

def _stop_pid_tree(pid):
    if not _pid_alive(pid):
        return False
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            return False
    for _ in range(15):
        _reap_zombies()
        if not _pid_alive(pid):
            return True
        time.sleep(0.35)
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(0.3)
    _reap_zombies()
    return True

_reap_zombies()
stopped = []
seen = set()
my_pid = os.getpid()

for pid_file in ("/content/vllm.pid", "/content/engine.pid"):
    if os.path.exists(pid_file):
        try:
            pid = int(open(pid_file).read().strip())
            if pid > 1 and pid != my_pid and pid not in seen:
                seen.add(pid)
                if _stop_pid_tree(pid):
                    stopped.append(pid)
        except Exception:
            pass
        try:
            os.remove(pid_file)
        except Exception:
            pass

# Also clean up any detached inference server or active engine install subprocesses
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid <= 1 or pid == my_pid or pid in seen:
        continue
    try:
        cmdline = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\\x00", b" ").decode("utf-8", "replace")
    except Exception:
        continue
    if any(
        needle in cmdline
        for needle in (
            "vllm serve",
            "vllm.entrypoints",
            "sglang.launch_server",
            "llama-server",
            "/opt/sglang-venv",
            "/opt/vllm-venv",
        )
    ):
        seen.add(pid)
        if _stop_pid_tree(pid):
            stopped.append(pid)

with open("/content/vllm.log", "a") as lf:
    lf.write("[bootstrap] Engine stopped by user (pids=" + str(stopped) + "); GPU VM remains active.\\n")
print("STOPPED_ENGINE:" + ",".join(str(p) for p in stopped))
""".strip()


def build_remote_vllm_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_vllm_args", ""))
    # Validate full canonical argv through strict allowlist before building remote launch script
    build_canonical_launch_argv(
        engine="vllm",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        include_runtime_bind=True,
        host="127.0.0.1",
        port=8000,
    )
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_name)
    extra_tokens = validate_extra_args("vllm", raw_extra)
    payload = json.dumps(
        {
            "model": clean_model,
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "extra_tokens": extra_tokens,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
        }
    )
    return f"""
import json, os, shutil, signal, subprocess, time, urllib.request

cfg = json.loads({payload!r})
env = None
_hf_tok = ""
_vllm_key = ""

def _reap_zombies():
    while True:
        try:
            wpid, _ = os.waitpid(-1, os.WNOHANG)
            if wpid <= 0:
                break
        except ChildProcessError:
            break
        except Exception:
            break

def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    try:
        st = open(f"/proc/{{pid}}/stat").read()
        rp = st.rfind(")")
        if rp != -1:
            fields = st[rp + 2 :].split()
            if fields and fields[0] in ("Z", "X"):
                return False
    except Exception:
        pass
    return True

def _kill_pid_tree(pid):
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            return
    for _ in range(25):
        _reap_zombies()
        if not _pid_alive(pid):
            return
        time.sleep(0.4)
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(0.3)
    _reap_zombies()

try:
    _reap_zombies()
    if os.path.exists("/content/vllm.pid"):
        try:
            old_pid = int(open("/content/vllm.pid").read().strip())
            if _pid_alive(old_pid):
                if cfg["force_restart"]:
                    _kill_pid_tree(old_pid)
                else:
                    print("ALREADY_RUNNING:" + str(old_pid))
                    raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass

    _hf_tok = str(cfg.pop("hf_token", "") or "")
    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")
    env = os.environ.copy()
    if _hf_tok:
        env["HF_TOKEN"] = _hf_tok
    if _vllm_key:
        env["VLLM_API_KEY"] = _vllm_key

    extra_tokens = list(cfg["extra_tokens"])
    has_explicit_quant = "--quantization" in extra_tokens or "--dtype" in extra_tokens
    has_prebaked_quant = has_explicit_quant
    is_qwen4 = "qwen4" in cfg["model"].lower()
    req = None
    try:
        req = urllib.request.Request("https://huggingface.co/" + cfg["model"] + "/raw/main/config.json")
        if _hf_tok:
            req.add_header("Authorization", "Bearer " + _hf_tok)
        remote_cfg = json.loads(urllib.request.urlopen(req, timeout=12).read().decode())
        if not has_prebaked_quant:
            has_prebaked_quant = bool(remote_cfg.get("quantization_config"))
        archs = remote_cfg.get("architectures") or []
        mtype = str(remote_cfg.get("model_type") or "").lower()
        if mtype.startswith("qwen4") or any("qwen4" in str(a).lower() for a in archs):
            is_qwen4 = True
    except Exception:
        if not has_prebaked_quant:
            has_prebaked_quant = "fp8" in cfg["model"].lower()
    finally:
        req = None

    venv_dir = "/opt/vllm-venv"
    venv_py = venv_dir + "/bin/python"
    venv_vllm = venv_dir + "/bin/vllm"

    def _vllm_supports_qwen4(py_exe):
        if not os.path.exists(py_exe):
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import vllm.model_executor.models.registry as r; import inspect; src=inspect.getsource(r); raise SystemExit(0 if 'Qwen4MoeForConditionalGeneration' in src else 1)"],
                capture_output=True, text=True, timeout=20, shell=False
            )
            return chk.returncode == 0
        except Exception:
            return False

    vllm_bin = None
    if is_qwen4:
        if os.path.exists(venv_vllm) and _vllm_supports_qwen4(venv_py):
            vllm_bin = venv_vllm
        else:
            with open("/content/vllm.log", "a") as lf:
                lf.write("[bootstrap] Installing vLLM nightly (Qwen4 support) into isolated Python 3.12 venv (/opt/vllm-venv)...\\n")
                lf.flush()
                if not shutil.which("uv"):
                    subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, shell=False)
                if not os.path.exists(venv_py):
                    subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, shell=False)
                subprocess.check_call(
                    [
                        "uv", "pip", "install", "--python", venv_py, "--prerelease=allow", "-U",
                        "vllm", "tiktoken", "--torch-backend=auto",
                        "--extra-index-url", "https://wheels.vllm.ai/nightly",
                    ],
                    stdout=lf, stderr=lf, shell=False,
                )
            vllm_bin = venv_vllm
        env["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"
    else:
        if os.path.exists(venv_vllm):
            vllm_bin = venv_vllm
        elif shutil.which("vllm"):
            vllm_bin = shutil.which("vllm")
        else:
            with open("/content/vllm.log", "a") as lf:
                lf.write("[bootstrap] Installing vLLM into isolated Python 3.12 venv (/opt/vllm-venv)...\\n")
                lf.flush()
                if not shutil.which("uv"):
                    subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, shell=False)
                if not os.path.exists(venv_py):
                    subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, shell=False)
                subprocess.check_call(
                    ["uv", "pip", "install", "--python", venv_py, "-U", "vllm", "tiktoken"],
                    stdout=lf, stderr=lf, shell=False,
                )
            vllm_bin = venv_vllm

    cmd = [
        vllm_bin, "serve", cfg["model"],
        "--served-model-name", cfg["served_name"],
        "--host", "127.0.0.1",
        "--port", "8000",
        "--max-model-len", str(cfg["max_model_len"]),
        "--max-num-seqs", str(cfg["max_num_seqs"]),
    ]
    if "--tensor-parallel-size" not in extra_tokens:
        cmd.extend(["--tensor-parallel-size", "1"])
    if "--kv-cache-dtype" not in extra_tokens:
        cmd.extend(["--kv-cache-dtype", "auto"])
    if not has_prebaked_quant:
        cmd.extend(["--quantization", "fp8"])
    if is_qwen4 and "--trust-remote-code" not in extra_tokens:
        cmd.append("--trust-remote-code")
    cmd.extend(extra_tokens)

    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Launching vllm alias=" + cfg["served_name"] + " seqs=" + str(cfg["max_num_seqs"]) + ": " + " ".join(cmd) + "\\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)
        open("/content/vllm.pid", "w").write(str(proc.pid))
        open("/content/engine.pid", "w").write(str(proc.pid))
        print("LAUNCHED_PID:" + str(proc.pid))
finally:
    if isinstance(cfg, dict):
        cfg.pop("hf_token", None)
        cfg.pop("vllm_api_key", None)
    if isinstance(env, dict):
        env.pop("HF_TOKEN", None)
        env.pop("VLLM_API_KEY", None)
    _hf_tok = ""
    _vllm_key = ""
    del cfg, env, _hf_tok, _vllm_key
    for _k in ("req",):
        globals().pop(_k, None)
""".strip()


def build_remote_sglang_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_sglang_args", ""))
    cmd_argv = build_canonical_launch_argv(
        engine="sglang",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        include_runtime_bind=True,
        host="127.0.0.1",
        port=8000,
    )
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_name)
    payload = json.dumps(
        {
            "model": clean_model,
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "cmd_argv": cmd_argv,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
        }
    )
    return f"""
import json, os, shutil, signal, subprocess, time, urllib.request

cfg = json.loads({payload!r})
env = None
cmd = []
_hf_tok = ""
_vllm_key = ""

def _reap_zombies():
    while True:
        try:
            wpid, _ = os.waitpid(-1, os.WNOHANG)
            if wpid <= 0:
                break
        except ChildProcessError:
            break
        except Exception:
            break

def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    try:
        st = open(f"/proc/{{pid}}/stat").read()
        rp = st.rfind(")")
        if rp != -1:
            fields = st[rp + 2 :].split()
            if fields and fields[0] in ("Z", "X"):
                return False
    except Exception:
        pass
    return True

def _kill_pid_tree(pid):
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            return
    for _ in range(25):
        _reap_zombies()
        if not _pid_alive(pid):
            return
        time.sleep(0.4)
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(0.3)
    _reap_zombies()

try:
    _reap_zombies()
    if os.path.exists("/content/vllm.pid"):
        try:
            old_pid = int(open("/content/vllm.pid").read().strip())
            if _pid_alive(old_pid):
                if cfg["force_restart"]:
                    _kill_pid_tree(old_pid)
                else:
                    print("ALREADY_RUNNING:" + str(old_pid))
                    raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass

    _hf_tok = str(cfg.pop("hf_token", "") or "")
    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")
    env = os.environ.copy()
    if _hf_tok:
        env["HF_TOKEN"] = _hf_tok
    if _vllm_key:
        env["SGLANG_API_KEY"] = _vllm_key

    is_qwen4 = "qwen4" in cfg["model"].lower()
    req = None
    try:
        req = urllib.request.Request("https://huggingface.co/" + cfg["model"] + "/raw/main/config.json")
        if _hf_tok:
            req.add_header("Authorization", "Bearer " + _hf_tok)
        remote_cfg = json.loads(urllib.request.urlopen(req, timeout=12).read().decode())
        archs = remote_cfg.get("architectures") or []
        mtype = str(remote_cfg.get("model_type") or "").lower()
        if mtype.startswith("qwen4") or any("qwen4" in str(a).lower() for a in archs):
            is_qwen4 = True
    except Exception:
        pass
    finally:
        req = None

    venv_dir = "/opt/sglang-venv"
    venv_py = venv_dir + "/bin/python"

    def _has_sglang(py_exe):
        if not os.path.exists(py_exe):
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang') else 1)"],
                capture_output=True, text=True, timeout=15, shell=False,
            )
            return chk.returncode == 0
        except Exception:
            return False

    def _sglang_has_qwen4(py_exe):
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang.srt.function_call.qwen4_detector') else 1)"],
                capture_output=True, text=True, timeout=15, shell=False,
            )
            return chk.returncode == 0
        except Exception:
            return False

    if not _has_sglang(venv_py):
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Installing SGLang into isolated Python 3.12 venv (/opt/sglang-venv)...\\n")
            lf.flush()
            if not shutil.which("uv"):
                subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, shell=False)
            if not os.path.exists(venv_py):
                subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, shell=False)
            subprocess.check_call(
                ["uv", "pip", "install", "--python", venv_py, "--prerelease=allow", "-U", "sglang[all]", "tiktoken"],
                stdout=lf, stderr=lf, shell=False,
            )

    if is_qwen4 and not _sglang_has_qwen4(venv_py):
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Applying official SGLang Qwen4 day-0 support overlay (PR #55182)...\\n")
            lf.flush()
            q4_repo = "/opt/sglang-qwen4"
            if not os.path.isdir(q4_repo + "/.git"):
                os.makedirs(q4_repo, exist_ok=True)
                subprocess.check_call(["git", "init", q4_repo], stdout=lf, stderr=lf, shell=False)
                subprocess.check_call(
                    ["git", "-C", q4_repo, "remote", "add", "origin", "https://github.com/sgl-project/sglang.git"],
                    stdout=lf, stderr=lf, shell=False,
                )
            subprocess.check_call(
                ["git", "-C", q4_repo, "fetch", "--depth", "1", "origin", "refs/pull/55182/head"],
                stdout=lf, stderr=lf, shell=False,
            )
            subprocess.check_call(
                ["git", "-C", q4_repo, "checkout", "--detach", "FETCH_HEAD"],
                stdout=lf, stderr=lf, shell=False,
            )
            subprocess.check_call(
                ["uv", "pip", "install", "--python", venv_py, "--no-deps", "--no-build-isolation", "-e", q4_repo + "/python"],
                stdout=lf, stderr=lf, shell=False,
            )

    safe_cmd = list(cfg["cmd_argv"])
    if safe_cmd and safe_cmd[0] == "python3":
        safe_cmd[0] = venv_py
    if is_qwen4 and "--trust-remote-code" not in safe_cmd:
        safe_cmd.append("--trust-remote-code")
    cmd = list(safe_cmd)
    if _vllm_key:
        cmd.extend(["--api-key", _vllm_key])

    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Launching sglang alias=" + cfg["served_name"] + " seqs=" + str(cfg["max_num_seqs"]) + ": " + " ".join(safe_cmd) + "\\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)
        open("/content/vllm.pid", "w").write(str(proc.pid))
        open("/content/engine.pid", "w").write(str(proc.pid))
        print("LAUNCHED_PID:" + str(proc.pid))
finally:
    if isinstance(cfg, dict):
        cfg.pop("hf_token", None)
        cfg.pop("vllm_api_key", None)
    if isinstance(env, dict):
        env.pop("HF_TOKEN", None)
        env.pop("SGLANG_API_KEY", None)
        env.pop("VLLM_API_KEY", None)
    cmd = []
    _hf_tok = ""
    _vllm_key = ""
    del cfg, env, cmd, _hf_tok, _vllm_key
    for _k in ("api", "rel_req", "req"):
        globals().pop(_k, None)
""".strip()


def build_remote_llama_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_llama_args", ""))
    raw_gguf = str(cfg.get("gguf_file") or "").strip()
    clean_gguf = validate_gguf_file(raw_gguf) if raw_gguf else ""
    # Strictly validate all fields and extra flags through allowlist
    build_canonical_launch_argv(
        engine="llama_cpp",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        gguf_file=clean_gguf or None,
        include_runtime_bind=True,
        host="127.0.0.1",
        port=8000,
    )
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_name)
    extra_tokens = validate_extra_args("llama_cpp", raw_extra)
    payload = json.dumps(
        {
            "model": clean_model,
            "gguf_file": clean_gguf,
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "extra_tokens": extra_tokens,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
        }
    )
    return f"""
import importlib.util, json, os, re, shutil, signal, stat, subprocess, tarfile, time, urllib.request, zipfile

cfg = json.loads({payload!r})
env = None
cmd = []
_hf_tok = ""
_vllm_key = ""
try:
    def _reap_zombies():
        while True:
            try:
                wpid, _ = os.waitpid(-1, os.WNOHANG)
                if wpid <= 0:
                    break
            except ChildProcessError:
                break
            except Exception:
                break

    def _pid_alive(pid):
        try:
            os.kill(pid, 0)
        except Exception:
            return False
        try:
            st = open(f"/proc/{{pid}}/stat").read()
            rp = st.rfind(")")
            if rp != -1:
                fields = st[rp + 2 :].split()
                if fields and fields[0] in ("Z", "X"):
                    return False
        except Exception:
            pass
        return True

    def _kill_pid_tree(pid):
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgid(os.getpid()):
                os.killpg(pgid, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                return
        for _ in range(25):
            _reap_zombies()
            if not _pid_alive(pid):
                return
            time.sleep(0.4)
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgid(os.getpid()):
                os.killpg(pgid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except Exception:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        time.sleep(0.3)
        _reap_zombies()

    _reap_zombies()
    if os.path.exists("/content/vllm.pid"):
        try:
            old_pid = int(open("/content/vllm.pid").read().strip())
            if _pid_alive(old_pid):
                if cfg["force_restart"]:
                    _kill_pid_tree(old_pid)
                else:
                    print("ALREADY_RUNNING:" + str(old_pid))
                    raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass

    _hf_tok = str(cfg.pop("hf_token", "") or "")
    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")
    env = os.environ.copy()
    if _hf_tok:
        env["HF_TOKEN"] = _hf_tok
    if _vllm_key:
        env["LLAMA_API_KEY"] = _vllm_key

    def _find_llama_server():
        for candidate in (
            shutil.which("llama-server"),
            "/content/llama-bin/llama-server",
            "/content/llama.cpp/build/bin/llama-server",
            "/usr/local/bin/llama-server",
        ):
            if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        for root_dir in ("/content/llama-bin", "/content/llama.cpp/build"):
            if os.path.isdir(root_dir):
                for dp, _dn, fns in os.walk(root_dir):
                    if "llama-server" in fns:
                        p = os.path.join(dp, "llama-server")
                        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                        return p
        return None

    llama_bin = _find_llama_server()
    if not llama_bin:
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Installing llama-server (llama.cpp) on Colab runtime...\\n")
            lf.flush()
            installed_prebuilt = False
            try:
                rel_req = urllib.request.Request(
                    "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
                    headers={{"Accept": "application/vnd.github+json", "User-Agent": "llm-colab-studio-bootstrap/1.0"}},
                )
                rel = json.loads(urllib.request.urlopen(rel_req, timeout=20).read().decode())
                assets = rel.get("assets") if isinstance(rel, dict) else []
                chosen_url = ""
                chosen_name = ""
                for pattern in (
                    lambda n: n.startswith("llama-") and "bin-ubuntu-cuda-12." in n and "-x64.tar.gz" in n,
                    lambda n: n.startswith("llama-") and "bin-ubuntu-cuda-" in n and "-x64.tar.gz" in n,
                    lambda n: n.startswith("llama-") and "bin-ubuntu-cuda-" in n and "-x64.zip" in n,
                ):
                    for a in assets:
                        aname = str(a.get("name") or "").lower()
                        aurl = str(a.get("browser_download_url") or "")
                        if aurl.startswith("https://github.com/ggml-org/llama.cpp/releases/download/") and pattern(aname):
                            chosen_url = aurl
                            chosen_name = aname
                            break
                    if chosen_url:
                        break
                if chosen_url:
                    os.makedirs("/content/llama-bin", exist_ok=True)
                    arch_path = "/content/llama-bin/" + ("release.tar.gz" if chosen_name.endswith(".tar.gz") else "release.zip")
                    lf.write("[bootstrap] Downloading prebuilt llama.cpp release: " + chosen_name + "\\n")
                    lf.flush()
                    dl_req = urllib.request.Request(
                        chosen_url,
                        headers={{"User-Agent": "llm-colab-studio-bootstrap/1.0"}},
                    )
                    max_arch_bytes = 512 * 1024 * 1024
                    dl_bytes = 0
                    with urllib.request.urlopen(dl_req, timeout=120) as dl_resp, open(arch_path, "wb") as out_f:
                        while True:
                            chunk = dl_resp.read(1024 * 1024)
                            if not chunk:
                                break
                            dl_bytes += len(chunk)
                            if dl_bytes > max_arch_bytes:
                                raise RuntimeError("Prebuilt llama.cpp archive exceeded 512 MiB cap.")
                            out_f.write(chunk)
                    target_root = os.path.realpath("/content/llama-bin")
                    if arch_path.endswith(".tar.gz"):
                        with tarfile.open(arch_path, "r:gz") as tf:
                            for member in tf.getmembers():
                                if not (member.isfile() or member.isdir()):
                                    continue
                                dest = os.path.realpath(os.path.join(target_root, member.name))
                                if dest.startswith(target_root + os.sep) or dest == target_root:
                                    tf.extract(member, target_root)
                    else:
                        with zipfile.ZipFile(arch_path, "r") as zf:
                            for member in zf.infolist():
                                mode_type = (member.external_attr >> 16) & 0o170000
                                if mode_type not in (0, 0o100000, 0o040000):
                                    continue
                                dest = os.path.realpath(os.path.join(target_root, member.filename))
                                if dest.startswith(target_root + os.sep) or dest == target_root:
                                    zf.extract(member, target_root)
                    if os.path.exists(arch_path):
                        os.remove(arch_path)
                    llama_bin = _find_llama_server()
                    if llama_bin:
                        test_env = env.copy()
                        bdir = os.path.dirname(os.path.realpath(llama_bin))
                        test_env["LD_LIBRARY_PATH"] = bdir + ":/usr/local/cuda/lib64:" + test_env.get("LD_LIBRARY_PATH", "")
                        chk = subprocess.run([llama_bin, "--version"], env=test_env, capture_output=True, text=True, timeout=15, shell=False)
                        if chk.returncode != 0:
                            lf.write("[bootstrap] Prebuilt llama-server check failed (" + (chk.stderr or chk.stdout)[:200] + "); falling back to CUDA source build...\\n")
                            lf.flush()
                            llama_bin = None
                    installed_prebuilt = bool(llama_bin)
            except Exception as exc:
                lf.write("[bootstrap] Prebuilt llama-server download unavailable (" + str(exc) + "); building CUDA binary...\\n")
                lf.flush()

            if not installed_prebuilt:
                if not os.path.isdir("/content/llama.cpp"):
                    subprocess.check_call(
                        ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", "/content/llama.cpp"],
                        stdout=lf,
                        stderr=lf,
                        shell=False,
                    )
                subprocess.check_call(
                    [
                        "cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build",
                        "-DGGML_CUDA=ON", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_CURL=OFF",
                    ],
                    stdout=lf,
                    stderr=lf,
                    shell=False,
                )
                subprocess.check_call(
                    ["cmake", "--build", "/content/llama.cpp/build", "--target", "llama-server", "-j"],
                    stdout=lf,
                    stderr=lf,
                    shell=False,
                )
                llama_bin = _find_llama_server()
            if not llama_bin:
                raise RuntimeError("Failed to install or locate llama-server binary.")

    bin_dir = os.path.dirname(os.path.realpath(llama_bin))
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    ld_parts = [bin_dir, "/usr/local/cuda/lib64"] + ([existing_ld] if existing_ld else [])
    env["LD_LIBRARY_PATH"] = ":".join(p for p in ld_parts if p)

    if importlib.util.find_spec("huggingface_hub") is None:
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Installing huggingface_hub...\\n")
            lf.flush()
            installer = (
                ["uv", "pip", "install", "--system", "-U", "huggingface_hub"]
                if shutil.which("uv")
                else ["pip", "install", "-qU", "huggingface_hub"]
            )
            subprocess.check_call(installer, stdout=lf, stderr=lf, shell=False)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    safe_repo_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", cfg["model"])
    local_dir = os.path.join("/content/models", safe_repo_dir)
    os.makedirs(local_dir, exist_ok=True)
    gguf_file = str(cfg.get("gguf_file") or "").strip()

    if not gguf_file:
        api = HfApi(token=_hf_tok or None)
        repo_files = [
            f for f in api.list_repo_files(cfg["model"])
            if f.lower().endswith(".gguf")
            and "mmproj" not in os.path.basename(f).lower()
            and not re.search(r"(?:^|/)(?:lora|loras|adapter|adapters)/|(?:^|[-_.])lora(?:[-_.]|\\.gguf$)", f, re.IGNORECASE)
            and not f.startswith(("/", "-"))
            and ".." not in f
        ]
        if not repo_files:
            raise RuntimeError("No .gguf files found in HuggingFace repository " + cfg["model"])
        preferred = [f for f in repo_files if "q4_k_m" in f.lower()]
        gguf_file = sorted(preferred or repo_files)[0]

    shard_m = re.match(r"^(?P<base>.+)-(?P<idx>\\d{{5}})-of-(?P<total>\\d{{5}})\\.gguf$", gguf_file, re.IGNORECASE)
    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Downloading GGUF weights from " + cfg["model"] + " (" + gguf_file + ")...\\n")
        lf.flush()
    if shard_m:
        pattern = shard_m.group("base") + "-*-of-*.gguf"
        snapshot_download(
            repo_id=cfg["model"],
            allow_patterns=[pattern],
            local_dir=local_dir,
            token=_hf_tok or None,
        )
        local_gguf_path = os.path.realpath(os.path.join(local_dir, gguf_file))
    else:
        local_gguf_path = os.path.realpath(
            hf_hub_download(
                repo_id=cfg["model"],
                filename=gguf_file,
                local_dir=local_dir,
                token=_hf_tok or None,
            )
        )
    if not local_gguf_path.startswith(os.path.realpath(local_dir) + os.sep):
        raise RuntimeError("Resolved GGUF path escapes model download directory.")

    safe_cmd = [
        llama_bin,
        "-m", local_gguf_path,
        "--alias", cfg["served_name"],
        "--host", "127.0.0.1",
        "--port", "8000",
        "--ctx-size", str(cfg["max_model_len"]),
        "--parallel", str(cfg["max_num_seqs"]),
    ] + list(cfg["extra_tokens"])
    cmd = list(safe_cmd)
    if _vllm_key:
        cmd.extend(["--api-key", _vllm_key])

    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Launching llama-server alias=" + cfg["served_name"] + " parallel=" + str(cfg["max_num_seqs"]) + ": " + " ".join(safe_cmd) + "\\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)
        open("/content/vllm.pid", "w").write(str(proc.pid))
        open("/content/engine.pid", "w").write(str(proc.pid))
        print("LAUNCHED_PID:" + str(proc.pid))
finally:
    if isinstance(cfg, dict):
        cfg.pop("hf_token", None)
        cfg.pop("vllm_api_key", None)
    if isinstance(env, dict):
        env.pop("HF_TOKEN", None)
        env.pop("LLAMA_API_KEY", None)
        env.pop("VLLM_API_KEY", None)
    cmd = []
    _hf_tok = ""
    _vllm_key = ""
    del cfg, env, cmd, _hf_tok, _vllm_key
    for _k in ("api", "rel_req"):
        globals().pop(_k, None)
""".strip()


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
        self.probe_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.tunnel_proc: subprocess.Popen[str] | None = None
        self._pending_oauth: _PendingOAuthFlow | None = None

        self.env_vars: dict[str, str] = {}
        self.config: dict[str, Any] = {
            "autostart": True,
            "session_name": "llm-studio",
            "gpu_chain": ["G4", "H100", "A100"],
            "high_mem": False,
            "strict_hardware": True,
            "engine": "vllm",
            "model": DEFAULT_MODEL,
            "gguf_file": "",
            "gguf_quant": "",
            "served_model_name": DEFAULT_SERVED_NAME,
            "max_model_len": 262144,
            "auto_concurrency": True,
            "max_num_seqs": 4,
            "enable_ram_offload": False,
            "extra_vllm_args": DEFAULT_EXTRA_VLLM_ARGS,
            "extra_sglang_args": DEFAULT_EXTRA_SGLANG_ARGS,
            "extra_llama_args": DEFAULT_EXTRA_LLAMA_ARGS,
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
                "cf_alive": False,
                "cf_pid": None,
                "log_tail": "",
                "cf_log_tail": "",
            },
            "telemetry_history": [],
            "tunnel": {"running": False, "local_url": None, "bind_hosts": ["127.0.0.1"], "pid": None},
            "oauth_flow": {"pending": False, "auth_url": None, "error": None},
            "engine_stopped_by_user": False,
            "events": [],
            "last_error": None,
        }
        self._last_whoami_ts = 0.0
        self._last_gpu_avail_ts = 0.0
        self._tracked_session_endpoint: str | None = None
        self._session_started_ts: float | None = None
        self._session_start_cu: float | None = None
        self._last_active_ts: float | None = None
        self._consecutive_deploy_failures: int = 0
        self.reload_env(quiet=True)
        self._recompute_concurrency()

    def apply_loaded_config(self, saved: dict[str, Any]) -> None:
        try:
            self.validate_and_update_config(saved)
        except Exception:
            pass
        if self._honor_autostart:
            with self.lock:
                self.state["auto_enabled"] = bool(self.config.get("autostart", True))
                if self.state["auto_enabled"]:
                    self.state["phase"] = "autostart_queued"

    def log(self, msg: str, level: str = "info") -> None:
        clean_msg = strip_ansi(str(msg or "")).strip()
        stamp = time.strftime("%H:%M:%S")
        entry = {"time": stamp, "level": level, "msg": clean_msg}
        with self.lock:
            self.state["events"] = ([entry] + self.state["events"])[:100]
            if level == "error":
                self.state["last_error"] = clean_msg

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
        public_proxy_url = _val("PUBLIC_PROXY_URL").rstrip("/")

        with self.lock:
            self.env_vars = {
                "VLLM_API_KEY": vllm_key,
                "HF_TOKEN": hf_token,
                "COLAB_AUTH": colab_auth,
                "TUNNEL_BIND_HOSTS": tunnel_binds,
                "PUBLIC_PROXY_URL": public_proxy_url,
            }
        if not quiet:
            self.log("Reloaded environment configuration.")
        return self.env_status()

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
        if eng == "llama_cpp":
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

    def get_launch_command_preview(self, concurrency: dict[str, Any] | None = None) -> str:
        if concurrency is None:
            concurrency = self._recompute_concurrency()
        with self.lock:
            cfg = dict(self.config)
        eng = normalize_engine(str(cfg.get("engine") or "vllm"))
        eff_extra = self._effective_extra_args(cfg, concurrency)
        return build_canonical_launch_command(
            engine=eng,
            model=str(cfg["model"]),
            served_model_name=str(cfg["served_model_name"]),
            max_model_len=int(cfg["max_model_len"]),
            max_num_seqs=int(cfg["max_num_seqs"]),
            extra_args=eff_extra,
            gguf_file=str(cfg.get("gguf_file") or "") or None,
        )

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

    def _recompute_concurrency(self) -> dict[str, Any]:
        with self.lock:
            cfg = dict(self.config)
            remote = self.state.get("remote") or {}
            gpu = remote.get("gpu") or {}
            vm = remote.get("vm") or {}
            sessions = list(self.state["sessions"])
            active_hw = gpu.get("name") or (sessions[0].get("hardware") if sessions else None)
            vram_mib = gpu.get("mem_total_mib")
            ram_gib = vm.get("ram_total_gib")

        gpu_mem_util, kv_cache_dtype = self._extract_concurrency_hints(cfg)
        rec = calculate_concurrency(
            model_id=cfg["model"],
            max_model_len=int(cfg["max_model_len"]),
            gpu_name_or_tier=active_hw,
            detected_vram_mib=vram_mib,
            gpu_chain=cfg["gpu_chain"],
            gpu_mem_util=gpu_mem_util,
            engine=str(cfg.get("engine") or "vllm"),
            model_meta=cfg.get("model_meta"),
            gguf_quant=cfg.get("gguf_quant") or cfg.get("gguf_file") or None,
            kv_cache_dtype=kv_cache_dtype,
            detected_ram_gib=ram_gib,
            enable_ram_offload=bool(cfg.get("enable_ram_offload", False)),
        )
        with self.lock:
            if (
                self.config.get("auto_concurrency", True)
                and rec.get("known")
                and rec.get("recommended_seqs") is not None
            ):
                self.config["max_num_seqs"] = int(rec["recommended_seqs"])
        return rec

    def validate_and_update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "kv_cache_dtype" in patch:
            kv_raw = str(patch["kv_cache_dtype"]).strip().lower()
            if kv_raw not in ("auto", "bf16", "fp8", "fp8_e4m3", "fp8_e5m2", "f16", "q8_0", "q4_0", "q4_1", "iq4_nl"):
                raise ValueError("Unsupported kv_cache_dtype value")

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
            if model.lower() != prev_model.lower() and "model_meta" not in patch:
                existing_meta = cfg.get("model_meta")
                if (
                    isinstance(existing_meta, dict)
                    and str(existing_meta.get("model_id") or "").strip().lower() != model.lower()
                ):
                    cfg["model_meta"] = None

        if "gguf_file" in patch:
            raw_gguf = "" if patch["gguf_file"] is None else str(patch["gguf_file"]).strip()
            cfg["gguf_file"] = validate_gguf_file(raw_gguf) if raw_gguf else ""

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
                    encoded_meta = json.dumps(raw_meta)
                except (TypeError, ValueError) as exc:
                    raise ValueError("model_meta must be JSON-serializable") from exc
                if len(encoded_meta.encode("utf-8")) > MAX_MODEL_META_BYTES:
                    raise ValueError(f"model_meta exceeds maximum size of {MAX_MODEL_META_BYTES} bytes")
                cfg["model_meta"] = sanitize_model_meta(raw_meta)

        for bool_key in (
            "autostart",
            "high_mem",
            "strict_hardware",
            "auto_concurrency",
            "enable_ram_offload",
            "auto_ping_enabled",
            "auto_stop_on_floor",
            "idle_stop_enabled",
            "auto_tunnel",
        ):
            if bool_key in patch:
                cfg[bool_key] = bool(patch[bool_key])

        for int_key, lo, hi in (
            ("max_model_len", 2048, 1048576),
            ("max_num_seqs", 1, 32 if cfg["engine"] == "llama_cpp" else 64),
            ("retry_interval_sec", 15, 3600),
            ("auto_ping_interval_sec", 20, 300),
            ("idle_stop_minutes", 5, 720),
            ("local_port", 1024, 65535),
        ):
            if int_key in patch:
                val = int(patch[int_key])
                if not (lo <= val <= hi):
                    raise ValueError(f"{int_key} must be between {lo} and {hi}")
                cfg[int_key] = val

        if "min_cu_floor" in patch:
            val_f = float(patch["min_cu_floor"])
            if val_f < 0:
                raise ValueError("min_cu_floor must be >= 0")
            cfg["min_cu_floor"] = val_f

        if "max_session_hours" in patch:
            val_h = float(patch["max_session_hours"])
            if not (0.0 <= val_h <= 24.0):
                raise ValueError("max_session_hours must be between 0 and 24")
            cfg["max_session_hours"] = round(val_h, 2)

        if "max_session_cu_spend" in patch:
            val_cu = float(patch["max_session_cu_spend"])
            if not (0.0 <= val_cu <= 1000.0):
                raise ValueError("max_session_cu_spend must be between 0 and 1000")
            cfg["max_session_cu_spend"] = round(val_cu, 2)

        for extra_key, extra_engine in (
            ("extra_vllm_args", "vllm"),
            ("extra_sglang_args", "sglang"),
            ("extra_llama_args", "llama_cpp"),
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
            if parsed["engine"] == "llama_cpp":
                if parsed["gguf_file"]:
                    cfg["gguf_file"] = parsed["gguf_file"]
                elif parsed["model"].lower() != prev_model.lower():
                    cfg["gguf_file"] = ""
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

            # Clear stale model_meta if launch_command switched models
            existing_meta = cfg.get("model_meta")
            if (
                isinstance(existing_meta, dict)
                and str(existing_meta.get("model_id") or "").strip().lower() != parsed["model"].lower()
            ):
                cfg["model_meta"] = None
            elif (
                parsed["engine"] == "llama_cpp"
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
            chain = (
                [g.strip().upper() for g in raw_chain.split(",") if g.strip()]
                if isinstance(raw_chain, str)
                else [str(g).strip().upper() for g in raw_chain if str(g).strip()]
            )
            if not chain or any(g not in allowed_gpu_pool for g in chain):
                if allow_mid:
                    raise ValueError(f"Allowed Colab GPUs: {ALL_COLAB_GPUS}")
                raise ValueError(f"Allowed 80GB+ GPUs: {ALLOWED_GPUS}")
            cfg["gpu_chain"] = chain
        elif not allow_mid and any(g not in ALLOWED_GPUS for g in cfg.get("gpu_chain", [])):
            filtered = [g for g in cfg["gpu_chain"] if g in ALLOWED_GPUS]
            cfg["gpu_chain"] = filtered or list(ALLOWED_GPUS)

        if cfg["engine"] == "llama_cpp" and int(cfg["max_num_seqs"]) > 32:
            cfg["max_num_seqs"] = 32

        with self.lock:
            self.config = cfg
        self._recompute_concurrency()
        with self.lock:
            return dict(self.config)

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
                "cf_alive": False,
                "cf_pid": None,
                "log_tail": "",
                "cf_log_tail": "",
            }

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
                    self._session_started_ts = (
                        ts - float(vm_uptime) if (vm_uptime and float(vm_uptime) > 0 and not switched_vm) else ts
                    )
                    self._session_start_cu = float(cur_cu) if cur_cu is not None else None
                    self._last_active_ts = ts
                if self._session_start_cu is None and cur_cu is not None:
                    self._session_start_cu = float(cur_cu)
                if self._session_started_ts is None:
                    self._session_started_ts = ts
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
        """Stop the active session if enabled idle, duration, or per-session CU spend caps trigger."""
        cg = self._sync_cost_guard_tracking(now=now)
        with self.lock:
            cfg = dict(self.config)
            sess_name = str(cfg.get("session_name") or "")
            sessions = list(self.state.get("sessions") or [])
            has_active = any(s.get("name") == sess_name for s in sessions)
        if not has_active:
            return None

        reason: str | None = None
        if cfg.get("idle_stop_enabled") and cg["idle_minutes"] >= float(cfg.get("idle_stop_minutes", 30)):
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
            self.state["phase"] = "stopped_cost_guard"
            self.state["next_retry_ts"] = None
            self.state["cost_guard"]["last_trigger_reason"] = reason
        return reason

    def snapshot(self) -> dict[str, Any]:
        self._refresh_tunnel_status()
        self._expire_pending_oauth_if_needed()
        self._sync_cost_guard_tracking()
        concurrency = self._recompute_concurrency()
        gpu_avail = self.get_gpu_availability()
        launch_preview = self.get_launch_command_preview(concurrency)
        with self.lock:
            self.state["gpu_availability"] = gpu_avail
            return {
                "colab_installed": Path(self.colab_bin).exists(),
                "locked_precision": LOCKED_PRECISION,
                "curated_models": CURATED_MODELS,
                "concurrency": concurrency,
                "launch_command_preview": launch_preview,
                "allowed_launch_args": get_allowed_args_schema(),
                "env": self.env_status(),
                "config": dict(self.config),
                "state": json.loads(json.dumps(self.state)),
            }

    def _scrub_colab_cli_history(self) -> None:
        """Best-effort scrub of local colab-cli history JSONL entries that may contain API secrets."""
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
                    try:
                        raw_lines = entry.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                        kept = [
                            ln for ln in raw_lines if not any(marker in ln for marker in secret_markers)
                        ]
                        if len(kept) != len(raw_lines):
                            entry.write_text("".join(kept), encoding="utf-8")
                            with contextlib.suppress(OSError):
                                os.chmod(entry, 0o600)
                    except OSError:
                        continue

    def _run_colab(
        self,
        args: list[str],
        stdin_text: str | None = None,
        timeout: int = 90,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", str(timeout))
        with self.lock:
            colab_auth = self.env_vars.get("COLAB_AUTH", "")
        full_cmd = [self.colab_bin]
        if colab_auth in ("oauth2", "adc"):
            full_cmd.append(f"--auth={colab_auth}")
        full_cmd.extend(args)
        try:
            if stdin_text is not None:
                return subprocess.run(
                    full_cmd,
                    input=stdin_text,
                    text=True,
                    capture_output=True,
                    timeout=timeout + 15,
                    env=env,
                )
            return subprocess.run(
                full_cmd,
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=timeout + 15,
                env=env,
            )
        finally:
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
        if os.environ.get("PYTHON_KEYRING_BACKEND") == "keyrings.alt.file.PlaintextKeyring":
            return PlaintextKeyring()
        return keyring.get_keyring()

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
                self.state["gpu_availability"] = avail
                self._last_gpu_avail_ts = 0.0
            return avail

        now = time.time()
        if not force and cur.get("checked") and (now - last_ts) < 300:
            avail = self.get_gpu_availability()
            with self.lock:
                self.state["gpu_availability"] = avail
            return avail

        raw_info = self._fetch_colab_user_info()
        if isinstance(raw_info, dict):
            parsed = parse_colab_gpu_eligibility(raw_info)
            if parsed.get("balance_cu") is not None:
                with self.lock:
                    if self.state["usage"].get("balance_cu") is None:
                        self.state["usage"]["balance_cu"] = parsed["balance_cu"]
            avail = self._build_gpu_availability(
                checked=bool(parsed["eligible_gpus_known"]),
                subscription_tier=parsed["subscription_tier"],
                eligible_gpus=parsed["eligible_gpus"],
                eligible_gpus_known=bool(parsed["eligible_gpus_known"]),
            )
            with self.lock:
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
            self._save_oauth_token_to_keyring(creds.to_json())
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
        self.refresh_colab_status(include_probe=False)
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
                    self.refresh_colab_status(include_probe=False)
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

        with self.lock:
            prev_email = (self.state.get("account") or {}).get("email")
            self._pending_oauth = None
            self.state["oauth_flow"] = {
                "pending": False,
                "auth_url": None,
                "error": None,
            }

        removed = self._delete_oauth_token_from_keyring()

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
            cp = subprocess.run([self._colab_python_bin(), "-c", script], text=True, capture_output=True, timeout=30)
            if cp.returncode == 0 and "ADOPTED:" in cp.stdout:
                self.log(f"Adopted Colab runtime {endpoint} as '{sess_name}'.")
                return True
        except Exception as exc:
            self.log(f"Adopt {endpoint} error: {exc}", "warn")
        return False

    def refresh_colab_status(self, include_probe: bool = True, force_check: bool = False) -> None:
        self.reload_env(quiet=True)
        if force_check:
            self._clear_tos_required()
        now = time.time()
        if force_check or now - self._last_whoami_ts > 300:
            who = self._run_colab(["whoami"], timeout=20)
            if who.returncode == 0:
                with self.lock:
                    self.state["account"] = parse_whoami_output(who.stdout)
                self._last_whoami_ts = now
            elif not self._has_stored_oauth_token() and self.env_vars.get("COLAB_AUTH", "") != "adc":
                with self.lock:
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
            self.state["last_check_ts"] = int(now)
            if usage is not None:
                self.state["usage"] = usage
            if sessions is not None:
                self.state["sessions"] = sessions
            target_name = self.config["session_name"]
            target = next((s for s in self.state["sessions"] if s.get("name") == target_name), None)

        # Sync tracked VM endpoint & Compute Runway BEFORE probing so a new/stopped VM resets stale charts immediately
        self._sync_cost_guard_tracking()

        if target and include_probe:
            self._probe_and_keepalive(target_name)
        elif not target:
            self.stop_tunnel()
            with self.lock:
                self._reset_session_telemetry_locked(clear_remote=True)
                self._enrich_usage_runway_locked()
                if (
                    not self.state["auto_enabled"]
                    and not self.state.get("colab_tos_required")
                    and self.state.get("phase") != "stopped_cost_guard"
                ):
                    self.state["phase"] = "idle"
        self.refresh_gpu_availability(force=force_check)
        self._sync_cost_guard_tracking()
        self._recompute_concurrency()

    def _probe_and_keepalive(self, session_name: str) -> dict[str, Any] | None:
        if not self.probe_lock.acquire(blocking=False):
            return None
        try:
            t0 = time.monotonic()
            with self.lock:
                vllm_key = self.env_vars.get("VLLM_API_KEY", "")
            cp = self._run_colab(
                ["exec", "-s", session_name, "--timeout", "30"],
                stdin_text=build_remote_probe_code(vllm_key),
                timeout=45,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
        except subprocess.TimeoutExpired:
            with self.lock:
                self.state["keepalive"]["status"] = "busy_compiling"
            return None
        finally:
            self.probe_lock.release()

        for line in cp.stdout.splitlines():
            if line.startswith("COLAB_PROBE_JSON:"):
                data = json.loads(line.split("COLAB_PROBE_JSON:", 1)[1])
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
                with self.lock:
                    if not any(s.get("name") == session_name for s in (self.state.get("sessions") or [])):
                        return None
                    prev_ready = bool((self.state.get("remote") or {}).get("vllm_ready"))
                    self.state["remote"] = data
                    self.state["keepalive"] = {
                        "last_ping_ts": int(time.time()),
                        "ping_count": int(self.state["keepalive"].get("ping_count", 0)) + 1,
                        "latency_ms": elapsed_ms,
                        "status": "healthy",
                    }
                    self.state["telemetry_history"] = (self.state["telemetry_history"] + [point])[-60:]
                    now_ready = bool(data.get("vllm_ready"))
                    if now_ready:
                        self.state["phase"] = "serving"
                        self.state["engine_stopped_by_user"] = False
                    elif data.get("vllm_alive"):
                        self.state["phase"] = "loading_model"
                    elif self.state.get("phase") in ("serving", "loading_model"):
                        self.state["phase"] = (
                            "engine_stopped" if self.state.get("engine_stopped_by_user") else "idle"
                        )
                    if point["gpu_util_pct"] >= 5.0 or (now_ready and not prev_ready):
                        self._last_active_ts = time.time()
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
            )
            os.chmod(key_path, 0o600)
        return key_path

    def _resolve_tunnel_bind_hosts(self) -> list[str]:
        with self.lock:
            raw_override = self.env_vars.get("TUNNEL_BIND_HOSTS", "")
        if raw_override:
            return [ip.strip() for ip in raw_override.split(",") if ip.strip()]
        return ["127.0.0.1"]

    def _refresh_tunnel_status(self) -> None:
        with self.lock:
            alive = self.tunnel_proc is not None and self.tunnel_proc.poll() is None
            port = self.config["local_port"]
            binds = self.state["tunnel"].get("bind_hosts") or ["127.0.0.1"]
            self.state["tunnel"] = {
                "running": alive,
                "local_url": f"http://127.0.0.1:{port}/v1" if alive else None,
                "bind_hosts": binds,
                "pid": self.tunnel_proc.pid if alive and self.tunnel_proc else None,
            }

    def start_tunnel(self) -> None:
        self._refresh_tunnel_status()
        with self.lock:
            if self.state["tunnel"]["running"]:
                return
            sess = self.config["session_name"]
            port = self.config["local_port"]
            colab_auth = self.env_vars.get("COLAB_AUTH", "")
        bind_hosts = self._resolve_tunnel_bind_hosts()
        key_path = self._ensure_tunnel_key()
        auth_part = f" --auth={shlex.quote(colab_auth)}" if colab_auth in ("oauth2", "adc") else ""
        proxy_cmd = f"{shlex.quote(self.colab_bin)}{auth_part} ssh --proxy-mode -s {shlex.quote(sess)} -i {shlex.quote(str(key_path))}"
        ssh_cmd = ["ssh", "-N"]
        for host_ip in bind_hosts:
            ssh_cmd.extend(["-L", f"{host_ip}:{port}:127.0.0.1:8000"])
        ssh_cmd.extend([
            "-o", f"ProxyCommand={proxy_cmd}",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3",
            "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-i", str(key_path),
            "root@colab-runtime",
        ])
        proc = subprocess.Popen(ssh_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        time.sleep(1.4)
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "").strip()
            self.log(f"SSH tunnel exited: {err or 'closed'}", "warn")
            return
        with self.lock:
            self.tunnel_proc = proc
            self.state["tunnel"]["bind_hosts"] = bind_hosts
        self._refresh_tunnel_status()
        self.log(f"SSH tunnel open on port {port} ({', '.join(bind_hosts)}).")

    def stop_tunnel(self) -> None:
        with self.lock:
            proc = self.tunnel_proc
            self.tunnel_proc = None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._refresh_tunnel_status()

    def stop_remote_engine(self) -> dict[str, Any]:
        """Stop only the inference model server on the active Colab GPU VM without stopping the VM."""
        with self.lock:
            sess_name = str(self.config["session_name"])
            has_sess = any(s.get("name") == sess_name for s in self.state["sessions"])
            self.state["auto_enabled"] = False
            self.state["engine_stopped_by_user"] = True
            self.state["next_retry_ts"] = None
            self._consecutive_deploy_failures = 0
            if has_sess:
                self.state["phase"] = "stopping_engine"
            else:
                self.state["phase"] = "idle"

        if not has_sess:
            self.log("No active Colab GPU session to stop model server on.", "warn")
            return {"ok": True, "stopped": False, "gpu_kept": False}

        cp = self._run_colab(
            ["exec", "-s", sess_name, "--timeout", "40"],
            stdin_text=build_remote_stop_engine_code(),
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

    def stop_remote_session(self, session_name: str | None = None) -> None:
        with self.lock:
            target = session_name or self.config["session_name"]
            if target == self.config["session_name"]:
                self.state["auto_enabled"] = False
                self.state["engine_stopped_by_user"] = False
                self._consecutive_deploy_failures = 0
                self.state["phase"] = "stopping"
        self.stop_tunnel()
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
            if not self.state["sessions"]:
                self._tracked_session_endpoint = None
                self._reset_session_telemetry_locked(clear_remote=True)
                self._enrich_usage_runway_locked()
        self.refresh_colab_status(include_probe=False)

    def deploy_vllm_on_active_session(self, force_restart: bool = False) -> bool:
        self.reload_env(quiet=True)
        with self.lock:
            self.state["engine_stopped_by_user"] = False
            self.state["token_speed"] = {
                "measured_tps": None,
                "completion_tokens": None,
                "prompt_tokens": None,
                "latency_ms": None,
                "measured_at": None,
                "experimental": True,
            }
            if force_restart:
                self._consecutive_deploy_failures = 0
            cfg = dict(self.config)
            ev = dict(self.env_vars)
            sess_name = cfg["session_name"]
            sess = next((s for s in self.state["sessions"] if s.get("name") == sess_name), None)
        if not sess:
            self.log(f"Session '{sess_name}' is not active on server.", "warn")
            return False

        probe = self._probe_and_keepalive(sess_name)
        gpu_info = (probe or {}).get("gpu") or {}
        assigned_hw = sess.get("hardware", "")
        total_vram_gb = (gpu_info.get("mem_total_mib") or 0.0) / 1024.0

        if cfg["strict_hardware"]:
            if assigned_hw not in cfg["gpu_chain"]:
                self.log(f"Server assigned {assigned_hw} instead of {cfg['gpu_chain']}; releasing VM.", "warn")
                self._run_colab(["stop", "-s", sess_name], timeout=30)
                return False
            allow_mid = self._allows_mid_tier_gpus_for_cfg(cfg)
            if (
                not allow_mid
                and not cfg.get("enable_ram_offload")
                and total_vram_gb
                and total_vram_gb < LOCKED_PRECISION["min_vram_gb"]
            ):
                self.log(f"Assigned GPU has {total_vram_gb:.1f} GiB (< 75 GiB required); releasing VM.", "warn")
                self._run_colab(["stop", "-s", sess_name], timeout=30)
                return False

        # Recompute exact concurrency after real GPU VRAM and host RAM are known!
        rec = self._recompute_concurrency()
        with self.lock:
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
        engine_label = {"vllm": "vLLM", "sglang": "SGLang", "llama_cpp": "llama-server (GGUF)"}.get(engine, engine)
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
            exec_timeout = 900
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
            exec_timeout = 600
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
            exec_timeout = 600

        cp = self._run_colab(["exec", "-s", sess_name, "--timeout", str(exec_timeout)], stdin_text=code, timeout=exec_timeout + 20)
        out = strip_ansi((cp.stdout + "\n" + cp.stderr)).strip()
        if cp.returncode != 0:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            concise = " | ".join(lines[-3:]) if lines else f"exit code {cp.returncode}"
            if len(concise) > 320:
                concise = concise[-320:]
            self.log(f"{engine_label} launch failed: {concise}", "error")
            with self.lock:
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
            self._consecutive_deploy_failures = 0
            self.state["next_retry_ts"] = None
            self.state["last_error"] = None
        self.log(f"{engine_label} active as '{served_name}' ({out.splitlines()[-1] if out else 'ok'}).")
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
                return "blocked", candidates[0]

        with self.lock:
            self.state["sessions"] = list(candidates)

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

        status_code, active_sess = self._reconcile_single_runtime(sess_name)
        with self.lock:
            balance = self.state["usage"].get("balance_cu")

        if balance is not None and balance < cfg["min_cu_floor"]:
            if active_sess and active_sess.get("name") == sess_name and cfg["auto_stop_on_floor"]:
                self.stop_remote_session(sess_name)
            with self.lock:
                self.state["auto_enabled"] = False
                self.state["phase"] = "paused_low_cu"
            return

        if status_code in ("error", "blocked"):
            with self.lock:
                self.state["phase"] = "single_vm_guard_hold"
                self.state["next_retry_ts"] = int(time.time() + cfg["retry_interval_sec"])
            return

        if status_code == "adopt" and active_sess is not None:
            with self.lock:
                vllm_alive = self.state["remote"].get("vllm_alive", False)
            if not vllm_alive:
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
                if not self.state["auto_enabled"]:
                    return

            recheck, late_sess = self._reconcile_single_runtime(sess_name)
            if recheck == "adopt" and late_sess is not None:
                if self.deploy_vllm_on_active_session():
                    with self.lock:
                        self.state["next_retry_ts"] = None
                    return
                continue
            if recheck != "none":
                return

            use_high_mem = bool(cfg["high_mem"] or gpu == "A100" or cfg.get("enable_ram_offload"))
            gpu_label = f"{gpu} (High-RAM)" if use_high_mem else gpu
            with self.lock:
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
                if post_code == "adopt" and self.deploy_vllm_on_active_session():
                    with self.lock:
                        self.state["next_retry_ts"] = None
                    return
            else:
                assign_err = "\n".join(p for p in (cp.stdout, cp.stderr) if p).strip()
                if _is_tos_error(assign_err):
                    self._mark_tos_required(assign_err)
                    return
                if _GENERIC_503_CAPACITY_RE.search(assign_err):
                    self.log(f"{gpu_label} temporarily unavailable (HTTP 503), checking next option.", "warn")
                else:
                    self.log(f"{gpu_label} slot busy, checking next option.", "warn")
                post_fail, late_sess = self._reconcile_single_runtime(sess_name)
                if post_fail == "adopt" and late_sess is not None:
                    self._clear_tos_required()
                    if self.deploy_vllm_on_active_session():
                        with self.lock:
                            self.state["next_retry_ts"] = None
                        return

        with self.lock:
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
            elif self.state["phase"].startswith(("assigning", "waiting")):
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
                auto_on = self.state["auto_enabled"]
                next_retry = self.state["next_retry_ts"]
                ping_on = self.config["auto_ping_enabled"]
                ping_interval = self.config["auto_ping_interval_sec"]
                sess_name = self.config["session_name"]
                has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])
                vllm_alive = bool(self.state["remote"].get("vllm_alive"))
                auto_tun = bool(self.config["auto_tunnel"])
                tun_alive = bool(self.state["tunnel"].get("running"))
                served_name = str(self.config["served_model_name"])
                loaded_models = list(self.state["remote"].get("models") or [])

            try:
                if now >= next_status_ts:
                    self.refresh_colab_status(include_probe=has_active_target and ping_on)
                    next_status_ts = time.time() + min(30, max(15, ping_interval))
                    next_ping_ts = time.time() + ping_interval
                    with self.lock:
                        has_active_target = any(s.get("name") == sess_name for s in self.state["sessions"])
                        vllm_alive = bool(self.state["remote"].get("vllm_alive"))
                        tun_alive = bool(self.state["tunnel"].get("running"))
                        loaded_models = list(self.state["remote"].get("models") or [])
                elif has_active_target and ping_on and now >= next_ping_ts:
                    self._probe_and_keepalive(sess_name)
                    next_ping_ts = time.time() + ping_interval

                if has_active_target:
                    if self.evaluate_cost_guard():
                        has_active_target = False
                        auto_on = False

                if has_active_target and auto_tun and not tun_alive:
                    self.start_tunnel()

                # Auto-upgrade running engine only when auto-provisioner is active and not in retry backoff
                with self.lock:
                    user_stopped_engine = bool(self.state.get("engine_stopped_by_user"))
                    cur_next_retry = self.state.get("next_retry_ts")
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
                    self.deploy_vllm_on_active_session(force_restart=True)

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
                    and (next_retry is None or time.time() >= next_retry)
                ):
                    self._attempt_assign_and_run()
            except Exception as exc:
                self.log(f"Worker error: {exc}", "error")

            self.wake_event.wait(timeout=2.0)
            self.wake_event.clear()
