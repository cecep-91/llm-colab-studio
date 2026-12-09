"""Parsers for colab-cli output, GPU eligibility payloads, regions, and .env files."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

ALLOWED_GPUS = ("G4", "H100", "A100")
ALL_COLAB_GPUS = ("G4", "H100", "A100", "L4", "T4")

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

COLAB_ESTIMATED_CU_PER_HR: dict[str, float] = {
    "T4": 1.96,
    "L4": 2.73,
    "G4": 9.0,
    "A100": 13.10,
    "H100": 18.0,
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


def load_dotenv_file(path: Path) -> dict[str, str]:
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
