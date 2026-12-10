"""HuggingFace Hub model inspector for bit-width, multi-quant GGUF, and KV/MoE architecture.

Security guarantees:
- Strict ``org/repo`` regex validation before any network call (zero SSRF).
- Hardcoded ``https://huggingface.co`` origin with ``follow_redirects=False``.
- Strict timeout and bounded HTTP response byte limits.
- Never echoes ``hf_token`` into return payloads, warnings, or errors.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
import re
import threading
import time
from typing import Any

import httpx

from backend.launch_args import validate_gguf_file, validate_model_id, validate_model_subpath

HF_BASE_URL = "https://huggingface.co"
MAX_API_RESPONSE_BYTES = 5 * 1024 * 1024     # 5 MiB cap for /api/models/{id}?blobs=true
MAX_CONFIG_RESPONSE_BYTES = 1 * 1024 * 1024  # 1 MiB cap for config.json
MAX_GGUF_QUANTS = 64
MAX_SAFETENSORS_VARIANTS = 32
MAX_VARIANT_CONFIG_FETCHES = 6
HF_INSPECT_CACHE_MAX_ENTRIES = 128
HF_INSPECT_CACHE_TTL_SECONDS = 300.0         # 5 minutes

_inspect_cache_lock = threading.Lock()
_inspect_cache: OrderedDict[tuple[str, str, str], tuple[float, dict[str, Any]]] = OrderedDict()


def clear_hf_inspect_cache() -> None:
    """Clear the bounded in-memory HuggingFace inspection TTL cache."""
    with _inspect_cache_lock:
        _inspect_cache.clear()


def _make_cache_key(clean_id: str, clean_subpath: str, clean_token: str) -> tuple[str, str, str]:
    token_hash = hashlib.sha256(clean_token.encode("utf-8")).hexdigest()
    return (clean_id, clean_subpath.lower(), token_hash)


def _cache_get(key: tuple[str, str, str]) -> dict[str, Any] | None:
    now = time.monotonic()
    with _inspect_cache_lock:
        entry = _inspect_cache.get(key)
        if entry is None:
            return None
        ts, payload = entry
        if now - ts > HF_INSPECT_CACHE_TTL_SECONDS:
            _inspect_cache.pop(key, None)
            return None
        _inspect_cache.move_to_end(key)
        return copy.deepcopy(payload)


def _cache_set(key: tuple[str, str, str], payload: dict[str, Any]) -> None:
    if not payload.get("verified"):
        return
    now = time.monotonic()
    snapshot = copy.deepcopy(payload)
    with _inspect_cache_lock:
        # Opportunistically evict expired entries before enforcing max capacity
        if len(_inspect_cache) >= HF_INSPECT_CACHE_MAX_ENTRIES:
            expired = [k for k, (ts, _) in _inspect_cache.items() if now - ts > HF_INSPECT_CACHE_TTL_SECONDS]
            for k in expired:
                _inspect_cache.pop(k, None)
        _inspect_cache[key] = (now, snapshot)
        _inspect_cache.move_to_end(key)
        while len(_inspect_cache) > HF_INSPECT_CACHE_MAX_ENTRIES:
            _inspect_cache.popitem(last=False)

_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_ST_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.safetensors$", re.IGNORECASE)
_LORA_GGUF_RE = re.compile(
    r"(?:^|/)(?:lora|loras|adapter|adapters)/|(?:^|[-_.])lora(?:[-_.]|\.gguf$)",
    re.IGNORECASE,
)
_ADAPTER_ST_RE = re.compile(
    r"(?:^|/)(?:lora|loras|adapter|adapters)/|(?:^|/)adapter_model\.safetensors$",
    re.IGNORECASE,
)
_MTP_GGUF_RE = re.compile(r"(?:^|/)mtp[-_.]", re.IGNORECASE)
_LEGACY_SUBDIR_RE = re.compile(r"^(?:v1|old|legacy|archive)/", re.IGNORECASE)

# Ordered from most specific to least specific so UD-Q4_K_XL matches before Q4_K, etc.
_GGUF_QUANT_SPECS: tuple[tuple[str, float], ...] = (
    ("UD-IQ1_S", 1.60),
    ("UD-IQ1_M", 1.80),
    ("UD-IQ2_XXS", 2.10),
    ("UD-IQ2_XS", 2.40),
    ("UD-IQ2_S", 2.60),
    ("UD-IQ2_M", 2.80),
    ("UD-Q2_K_XL", 2.95),
    ("UD-IQ3_XXS", 3.15),
    ("UD-Q3_K_XL", 3.75),
    ("UD-Q4_K_XL", 4.75),
    ("UD-Q5_K_XL", 5.80),
    ("UD-Q6_K_XL", 6.80),
    ("UD-Q8_K_XL", 8.50),
    ("IQ1_S", 1.56),
    ("IQ1_M", 1.75),
    ("IQ2_XXS", 2.06),
    ("IQ2_XS", 2.31),
    ("IQ2_S", 2.50),
    ("IQ2_M", 2.70),
    ("IQ3_XXS", 3.06),
    ("IQ3_XS", 3.30),
    ("IQ3_S", 3.44),
    ("IQ3_M", 3.66),
    ("IQ4_XS", 4.25),
    ("IQ4_NL", 4.50),
    ("Q2_K_XL", 2.95),
    ("Q2_K_L", 2.80),
    ("Q2_K_S", 2.50),
    ("Q2_K", 2.63),
    ("Q3_K_XL", 3.90),
    ("Q3_K_L", 3.75),
    ("Q3_K_M", 3.44),
    ("Q3_K_S", 3.13),
    ("Q3_K", 3.40),
    ("Q4_K_XL", 4.90),
    ("Q4_K_L", 4.85),
    ("Q4_K_M", 4.85),
    ("Q4_K_S", 4.58),
    ("Q4_K", 4.70),
    ("Q4_1", 5.00),
    ("Q4_0", 4.50),
    ("Q5_K_XL", 5.80),
    ("Q5_K_L", 5.75),
    ("Q5_K_M", 5.69),
    ("Q5_K_S", 5.54),
    ("Q5_K", 5.60),
    ("Q5_1", 6.00),
    ("Q5_0", 5.50),
    ("Q6_K_XL", 6.80),
    ("Q6_K_L", 6.65),
    ("Q6_K", 6.56),
    ("Q8_K_XL", 8.50),
    ("Q8_0", 8.50),
    ("MXFP4_MOE", 4.25),
    ("MXFP4", 4.25),
    ("TQ1_0", 1.69),
    ("TQ2_0", 2.06),
    ("BF16", 16.0),
    ("FP16", 16.0),
    ("F16", 16.0),
    ("FP32", 32.0),
    ("F32", 32.0),
)

_GGUF_QUANT_PATTERNS: tuple[tuple[re.Pattern[str], str, float], ...] = tuple(
    (re.compile(rf"(?:^|[^A-Za-z0-9]){re.escape(tag)}(?:$|[^A-Za-z0-9])", re.IGNORECASE), tag, bpw)
    for tag, bpw in _GGUF_QUANT_SPECS
)

_PREFERRED_GGUF_ORDER: tuple[str, ...] = (
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_S",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "IQ4_XS",
    "IQ4_NL",
    "Q4_0",
)

_SAFETENSORS_DTYPE_BYTES: dict[str, float] = {
    "F64": 8.0,
    "I64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "BF16": 2.0,
    "F16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "F4": 0.5,
    "I4": 0.5,
    "U4": 0.5,
}


def _extract_gguf_quant(filename: str) -> tuple[str, float | None]:
    for pat, tag, bpw in _GGUF_QUANT_PATTERNS:
        if pat.search(filename):
            return tag, bpw
    return "GGUF", None


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        iv = int(val)
        return iv if iv > 0 else None
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
        return fv if fv > 0 else None
    except (TypeError, ValueError):
        return None


def _stream_bounded_json_any(
    url: str,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    *,
    client: httpx.Client | None = None,
) -> tuple[int, Any | None]:
    """GET a JSON document via streaming, aborting immediately if bytes exceed ``max_bytes``."""
    stream_ctx = (
        client.stream("GET", url, headers=headers, timeout=timeout)
        if client is not None
        else httpx.stream("GET", url, headers=headers, timeout=timeout, follow_redirects=False)
    )
    with stream_ctx as resp:
        status_code = int(resp.status_code)
        if status_code != 200:
            return status_code, None
        cl_raw = (resp.headers or {}).get("content-length")
        if cl_raw is not None:
            try:
                if int(cl_raw) > max_bytes:
                    return 200, None
            except (TypeError, ValueError):
                pass
        buf = bytearray()
        for chunk in resp.iter_bytes(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                return 200, None
    try:
        data = json.loads(buf.decode("utf-8", errors="replace"))
    except Exception:
        return 200, None
    return 200, (data if isinstance(data, (dict, list)) else None)


def _stream_bounded_json(
    url: str,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    *,
    client: httpx.Client | None = None,
) -> tuple[int, dict[str, Any] | None]:
    """GET a JSON object via streaming, aborting immediately if bytes exceed ``max_bytes``."""
    status_code, data = _stream_bounded_json_any(url, headers, timeout, max_bytes, client=client)
    return status_code, (data if isinstance(data, dict) else None)


def _fetch_hf_tree_recursive(
    model_id: str,
    subpath: str,
    headers: dict[str, str],
    timeout: float,
    *,
    client: httpx.Client | None = None,
) -> tuple[int, list[dict[str, Any]] | None]:
    """Fetch recursive file listing for a HuggingFace repo or subfolder from fixed origin."""
    clean_id = validate_model_id(model_id)
    clean_sub = validate_model_subpath(subpath) if subpath else ""
    url = (
        f"{HF_BASE_URL}/api/models/{clean_id}/tree/main/{clean_sub}?recursive=true"
        if clean_sub
        else f"{HF_BASE_URL}/api/models/{clean_id}/tree/main?recursive=true"
    )
    try:
        status_code, data = _stream_bounded_json_any(
            url,
            headers,
            timeout,
            MAX_API_RESPONSE_BYTES,
            client=client,
        )
    except Exception:
        return 0, None
    if status_code != 200 or not isinstance(data, list):
        return status_code, None
    normalized: list[dict[str, Any]] = []
    for entry in data:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "").strip()
        if not path:
            continue
        normalized.append({"rfilename": path, "size": entry.get("size"), "lfs": entry.get("lfs")})
    return 200, normalized


def _infer_precision_from_subpath(subpath: str) -> tuple[float | None, str | None, str | None]:
    """Fallback dtype/precision label from a safetensors folder name when config.json omits it."""
    low = subpath.lower()
    hints: tuple[tuple[str, float, str, str | None], ...] = (
        ("nvfp4", 4.0, "NVFP4 (4-bit)", "nvfp4"),
        ("mxfp4", 4.0, "MXFP4 (4-bit)", "mxfp4"),
        ("fp4", 4.0, "FP4 (4-bit)", "fp4"),
        ("fp8", 8.0, "FP8 (8-bit)", "fp8"),
        ("awq", 4.0, "AWQ (4-bit)", "awq"),
        ("gptq", 4.0, "GPTQ (4-bit)", "gptq"),
        ("int4", 4.0, "INT4 (4-bit)", "int4"),
        ("int8", 8.0, "INT8 (8-bit)", "int8"),
        ("bf16", 16.0, "BF16 (16-bit)", None),
        ("bfloat16", 16.0, "BF16 (16-bit)", None),
        ("fp16", 16.0, "FP16 (16-bit)", None),
        ("f16", 16.0, "FP16 (16-bit)", None),
        ("float16", 16.0, "FP16 (16-bit)", None),
        ("fp32", 32.0, "FP32 (32-bit)", None),
    )
    for token, bits, label, method in hints:
        if re.search(rf"(?:^|[^a-z0-9]){re.escape(token)}(?:$|[^a-z0-9])", low):
            return bits, label, method
    return None, None, None


def _collect_safetensors_variants(
    siblings: list[Any],
    model_id: str,
    headers: dict[str, str],
    timeout: float,
    *,
    preferred_subpath: str,
    api_data: dict[str, Any],
    all_config_dirs: set[str],
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Group ``.safetensors`` files recursively by parent directory into deployable variants."""
    raw_groups: dict[str, dict[str, Any]] = {}
    adapter_groups: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for item in siblings:
        if not isinstance(item, dict):
            continue
        rfilename = str(item.get("rfilename") or "").strip()
        if not rfilename.lower().endswith(".safetensors"):
            continue
        parent = rfilename.rsplit("/", 1)[0] if "/" in rfilename else ""
        if parent:
            try:
                parent = validate_model_subpath(parent)
            except ValueError:
                continue
        bucket = adapter_groups if _ADAPTER_ST_RE.search(rfilename) else raw_groups
        entry = bucket.get(parent)
        if entry is None:
            entry = {"path": parent, "shard_count": 0, "size_bytes": 0, "declared_totals": {}}
            bucket[parent] = entry
        entry["shard_count"] += 1
        entry["size_bytes"] += _extract_sibling_size(item)
        sm = _ST_SHARD_RE.match(rfilename)
        if sm:
            base_k = sm.group("base").lower()
            declared = int(sm.group("total"))
            prev_count, prev_tot = entry["declared_totals"].get(base_k, (0, 0))
            entry["declared_totals"][base_k] = (prev_count + 1, max(prev_tot, declared))

    groups = raw_groups or adapter_groups
    if not groups:
        return [], warnings

    variants: list[dict[str, Any]] = []
    for parent, entry in groups.items():
        for found_n, decl_n in entry["declared_totals"].values():
            if decl_n > 1 and found_n < decl_n:
                where = f"'{parent}'" if parent else "repository root"
                warnings.append(
                    f"Safetensors in {where} appears incomplete ({found_n}/{decl_n} shards found)."
                )
        size_bytes = entry["size_bytes"]
        size_gib = round(size_bytes / (1024.0 ** 3), 2) if size_bytes > 0 else None
        has_config = parent in all_config_dirs
        fb_bits, fb_label, fb_method = _infer_precision_from_subpath(parent) if parent else (None, None, None)
        variants.append(
            {
                "path": parent,
                "label": parent if parent else "root",
                "shard_count": entry["shard_count"],
                "size_gib": size_gib,
                "has_config": has_config,
                "detected_bits": fb_bits,
                "precision_label": fb_label,
                "quant_method": fb_method,
                "fp8_kv_calibrated": False,
                "arch_known": False,
                "arch_summary": None,
                "kv_params": None,
                "max_position_embeddings": None,
            }
        )

    variants.sort(
        key=lambda v: (
            0 if v["path"] == "" else 1,
            v["size_gib"] if v["size_gib"] is not None else 999999.0,
            v["path"].lower(),
        )
    )
    variants = variants[:MAX_SAFETENSORS_VARIANTS]

    pref_low = preferred_subpath.lower()
    fetch_order = sorted(
        [v for v in variants if v["has_config"] or (v["path"] == "" and len(variants) == 1)],
        key=lambda v: (
            0 if (pref_low and v["path"].lower() == pref_low) else 1,
            0 if "fp8" in v["path"].lower() else 1,
            0 if v["path"] == "" else 1,
            v["size_gib"] if v["size_gib"] is not None else 999999.0,
        ),
    )[:MAX_VARIANT_CONFIG_FETCHES]

    for v in fetch_order:
        v_cfg = _fetch_hf_config_json(
            model_id,
            headers,
            min(timeout, 6.0),
            subpath=v["path"],
            client=client,
        )
        if not v_cfg:
            continue
        v["has_config"] = True
        scope_api = api_data if (v["path"] == "" and len(variants) == 1) else {}
        label_hint = f"{model_id}/{v['path']}" if v["path"] else model_id
        d_bits, p_label, fp8_kv, q_method = _detect_safetensors_quant_and_dtype(v_cfg, scope_api, label_hint)
        if d_bits is None and v["detected_bits"] is not None:
            d_bits, p_label, q_method = v["detected_bits"], v["precision_label"], v["quant_method"]
        a_known, a_summary, kv_p, m_pos = _extract_architecture_kv_params(
            v_cfg,
            fp8_kv_calibrated=fp8_kv,
            quant_method=q_method,
        )
        v["detected_bits"] = d_bits
        v["precision_label"] = p_label
        v["quant_method"] = q_method
        v["fp8_kv_calibrated"] = fp8_kv
        v["arch_known"] = a_known
        v["arch_summary"] = a_summary
        v["kv_params"] = kv_p
        v["max_position_embeddings"] = m_pos

    # If single root variant had no byte sizes on siblings, reuse aggregate HF safetensors parameter total
    if len(variants) == 1 and variants[0]["path"] == "" and variants[0]["size_gib"] is None:
        variants[0]["size_gib"] = _compute_safetensors_weights_gib(siblings, api_data, variants[0]["detected_bits"])

    return variants, warnings


def _extract_sibling_size(sibling: dict[str, Any]) -> int:
    sz = sibling.get("size")
    if isinstance(sz, int) and sz > 0:
        return sz
    lfs = sibling.get("lfs")
    if isinstance(lfs, dict):
        lfs_sz = lfs.get("size")
        if isinstance(lfs_sz, int) and lfs_sz > 0:
            return lfs_sz
    return 0


def _collect_gguf_quants(siblings: list[Any]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Scan repo siblings for GGUF weight files, grouping split shards cleanly.

    Returns ``(gguf_quants, mmproj_files, warnings)``.
    """
    groups: dict[str, dict[str, Any]] = {}
    mmproj_files: list[str] = []
    warnings: list[str] = []

    for item in siblings:
        if not isinstance(item, dict):
            continue
        rfilename = str(item.get("rfilename") or "").strip()
        if not rfilename.lower().endswith(".gguf"):
            continue
        basename = rfilename.rsplit("/", 1)[-1]
        if "mmproj" in basename.lower():
            try:
                mmproj_files.append(validate_gguf_file(rfilename))
            except ValueError:
                pass
            continue
        if _LORA_GGUF_RE.search(rfilename):
            continue
        try:
            safe_name = validate_gguf_file(rfilename)
        except ValueError:
            continue

        size_bytes = _extract_sibling_size(item)
        m = _SHARD_RE.match(safe_name)
        if m:
            group_key = m.group("base").lower()
            shard_idx = int(m.group("idx"))
            declared_total = int(m.group("total"))
        else:
            group_key = safe_name[:-5].lower()
            shard_idx = 1
            declared_total = 1

        entry = groups.get(group_key)
        if entry is None:
            tag, bpw = _extract_gguf_quant(safe_name)
            entry = {
                "quant": tag,
                "bits_per_weight": bpw,
                "shards": [],
                "size_bytes": 0,
                "declared_total": declared_total,
            }
            groups[group_key] = entry
        entry["shards"].append((shard_idx, safe_name))
        entry["size_bytes"] += size_bytes
        if declared_total > entry["declared_total"]:
            entry["declared_total"] = declared_total

    quants: list[dict[str, Any]] = []
    for entry in groups.values():
        shards_sorted = sorted(entry["shards"], key=lambda pair: (pair[0], pair[1]))
        primary_file = shards_sorted[0][1]
        shard_count = len(shards_sorted)
        if entry["declared_total"] > 1 and shard_count < entry["declared_total"]:
            warnings.append(
                f"GGUF quant {entry['quant']} appears incomplete ({shard_count}/{entry['declared_total']} shards found)."
            )
        size_bytes = entry["size_bytes"]
        size_gib = round(size_bytes / (1024.0 ** 3), 2) if size_bytes > 0 else None
        quants.append(
            {
                "quant": entry["quant"],
                "filename": primary_file,
                "primary_file": primary_file,
                "shard_count": shard_count,
                "size_gib": size_gib,
                "bits_per_weight": entry["bits_per_weight"],
            }
        )

    # Drop auxiliary MTP sidecar GGUF draft heads when full model GGUF checkpoints are present
    non_mtp = [q for q in quants if not _MTP_GGUF_RE.search(str(q["primary_file"]))]
    if non_mtp and len(non_mtp) < len(quants):
        excluded_mtp = len(quants) - len(non_mtp)
        warnings.append(f"Excluded {excluded_mtp} auxiliary MTP sidecar file(s) from quant list.")
        quants = non_mtp

    # Drop legacy v1/archive duplicate quants when a current non-legacy build with the same quant tag exists
    modern_tags = {
        str(q["quant"]).upper()
        for q in quants
        if not _LEGACY_SUBDIR_RE.match(str(q["primary_file"]))
    }
    if modern_tags:
        quants = [
            q
            for q in quants
            if not (
                _LEGACY_SUBDIR_RE.match(str(q["primary_file"]))
                and str(q["quant"]).upper() in modern_tags
            )
        ]

    quants.sort(
        key=lambda q: (
            q["bits_per_weight"] if q["bits_per_weight"] is not None else 999.0,
            q["size_gib"] if q["size_gib"] is not None else 999999.0,
            q["filename"],
        )
    )
    def _mmproj_rank(path: str) -> tuple[int, int, str]:
        low = path.rsplit("/", 1)[-1].lower()
        for idx, tok in enumerate(("bf16", "f16", "fp16", "q8_0", "f32")):
            if tok in low:
                return (idx, path.count("/"), path.lower())
        return (99, path.count("/"), path.lower())

    mmproj_files = sorted(dict.fromkeys(mmproj_files), key=_mmproj_rank)[:16]
    return quants[:MAX_GGUF_QUANTS], mmproj_files, warnings


def _select_default_gguf_quant(quants: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not quants:
        return None
    by_tag = {str(q["quant"]).upper(): q for q in quants}
    for pref in _PREFERRED_GGUF_ORDER:
        if pref.upper() in by_tag:
            return by_tag[pref.upper()]
    return quants[0]


def _detect_safetensors_quant_and_dtype(
    cfg: dict[str, Any],
    api_data: dict[str, Any],
    model_id: str,
) -> tuple[float | None, str | None, bool, str | None]:
    """Return ``(detected_bits, precision_label, fp8_kv_calibrated, quant_method)``."""
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        qcfg = text_cfg.get("quantization_config") if isinstance(text_cfg, dict) else None
    if not isinstance(qcfg, dict):
        qcfg = {}

    low_id = model_id.lower()
    fp8_kv_calibrated = ("fp8-kv" in low_id) or ("kv-calibrated" in low_id)

    kv_scheme = qcfg.get("kv_cache_scheme")
    if isinstance(kv_scheme, dict):
        if kv_scheme.get("num_bits") == 8 or "fp8" in str(kv_scheme.get("type", "")).lower():
            fp8_kv_calibrated = True
    elif isinstance(kv_scheme, str) and ("fp8" in kv_scheme.lower() or "dynamic" in kv_scheme.lower()):
        fp8_kv_calibrated = True

    if "fp8" in str(qcfg.get("kv_cache_dtype") or "").lower():
        fp8_kv_calibrated = True

    quant_method = str(qcfg.get("quant_method") or qcfg.get("quant_type") or "").strip().lower() or None
    if not quant_method and isinstance(qcfg.get("config_groups"), dict):
        quant_method = "compressed-tensors"
    detected_bits: float | None = None
    precision_label: str | None = None

    if quant_method:
        if "fp8" in quant_method:
            detected_bits = 8.0
            precision_label = "FP8 + Calibrated FP8 KV" if fp8_kv_calibrated else "FP8 (8-bit)"
        elif quant_method in ("awq", "gptq", "awq_marlin", "gptq_marlin", "marlin"):
            bits = _safe_int(qcfg.get("bits")) or 4
            detected_bits = float(bits)
            precision_label = f"{quant_method.upper()} ({bits}-bit)"
        elif quant_method == "bitsandbytes":
            if qcfg.get("load_in_4bit"):
                detected_bits = 4.0
                precision_label = "BitsAndBytes (4-bit)"
            elif qcfg.get("load_in_8bit"):
                detected_bits = 8.0
                precision_label = "BitsAndBytes (8-bit)"
            else:
                bits = _safe_int(qcfg.get("bits")) or 4
                detected_bits = float(bits)
                precision_label = f"BitsAndBytes ({bits}-bit)"
        elif quant_method in ("compressed-tensors", "modelopt"):
            bits_found: int | None = None
            w_type = ""
            groups = qcfg.get("config_groups")
            if isinstance(groups, dict):
                for grp in groups.values():
                    if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
                        b = _safe_int(grp["weights"].get("num_bits"))
                        if b:
                            bits_found = b
                            w_type = str(grp["weights"].get("type") or "").strip().lower()
                            break
            bits_val = bits_found or _safe_int(qcfg.get("bits"))
            if bits_val:
                detected_bits = float(bits_val)
                if bits_val == 8:
                    precision_label = "FP8 + Calibrated FP8 KV" if fp8_kv_calibrated else "FP8 / W8 (8-bit)"
                elif bits_val == 4 and "nvfp4" in low_id:
                    precision_label = "NVFP4 (4-bit)"
                elif bits_val == 4 and "mxfp4" in low_id:
                    precision_label = "MXFP4 (4-bit)"
                elif bits_val == 4 and w_type == "float":
                    precision_label = "FP4 (4-bit)"
                else:
                    precision_label = f"Compressed ({bits_val}-bit)"
        elif "mxfp4" in quant_method or "fp4" in quant_method:
            detected_bits = 4.0
            precision_label = f"{quant_method.upper()} (4-bit)"
        else:
            bits = _safe_int(qcfg.get("bits"))
            if bits:
                detected_bits = float(bits)
                precision_label = f"{quant_method.upper()} ({bits}-bit)"

    # Inspect HF safetensors parameter dtype breakdown if no explicit quantization_config matched
    if detected_bits is None:
        st_info = api_data.get("safetensors")
        params_map = st_info.get("parameters") if isinstance(st_info, dict) else None
        if isinstance(params_map, dict) and params_map:
            dominant_dtype = max(
                ((str(k).upper(), int(v)) for k, v in params_map.items() if isinstance(v, (int, float)) and v > 0),
                key=lambda kv: kv[1],
                default=(None, 0),
            )[0]
            if dominant_dtype in ("F8_E4M3", "F8_E5M2"):
                detected_bits = 8.0
                precision_label = "FP8 + Calibrated FP8 KV" if fp8_kv_calibrated else "FP8 (8-bit)"
                quant_method = quant_method or "fp8"
            elif dominant_dtype in ("I4", "U4", "F4"):
                detected_bits = 4.0
                precision_label = "INT4 / FP4 (4-bit)"
            elif dominant_dtype == "BF16":
                detected_bits = 16.0
                precision_label = "BF16 (16-bit)"
            elif dominant_dtype == "F16":
                detected_bits = 16.0
                precision_label = "FP16 (16-bit)"
            elif dominant_dtype == "F32":
                detected_bits = 32.0
                precision_label = "FP32 (32-bit)"

    # Fallback to torch_dtype / dtype in config.json
    if detected_bits is None:
        raw_dtype = str(text_cfg.get("torch_dtype") or cfg.get("torch_dtype") or text_cfg.get("dtype") or "").lower()
        if "bfloat16" in raw_dtype or raw_dtype == "bf16":
            detected_bits = 16.0
            precision_label = "BF16 (16-bit)"
        elif "float16" in raw_dtype or raw_dtype in ("fp16", "half"):
            detected_bits = 16.0
            precision_label = "FP16 (16-bit)"
        elif "float32" in raw_dtype or raw_dtype == "fp32":
            detected_bits = 32.0
            precision_label = "FP32 (32-bit)"
        elif "fp8" in raw_dtype or "float8" in raw_dtype:
            detected_bits = 8.0
            precision_label = "FP8 (8-bit)"

    return detected_bits, precision_label, fp8_kv_calibrated, quant_method


def _extract_architecture_kv_params(
    cfg: dict[str, Any],
    *,
    fp8_kv_calibrated: bool,
    quant_method: str | None,
) -> tuple[bool, str | None, dict[str, Any] | None, int | None]:
    """Extract KV geometry, hybrid attention ratios, and MoE metadata from config.json."""
    if not isinstance(cfg, dict) or not cfg:
        return False, None, None, None

    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    num_layers = _safe_int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layer"))
    num_attn_heads = _safe_int(text_cfg.get("num_attention_heads") or text_cfg.get("n_head"))
    num_kv_heads = _safe_int(text_cfg.get("num_key_value_heads") or text_cfg.get("num_kv_heads")) or num_attn_heads
    hidden_size = _safe_int(text_cfg.get("hidden_size") or text_cfg.get("n_embd"))

    head_dim = _safe_int(text_cfg.get("head_dim"))
    if head_dim is None and hidden_size and num_attn_heads and hidden_size % num_attn_heads == 0:
        head_dim = hidden_size // num_attn_heads

    max_pos = _safe_int(
        text_cfg.get("max_position_embeddings")
        or cfg.get("max_position_embeddings")
        or text_cfg.get("n_positions")
    )

    # Hybrid attention detection (e.g. Gated DeltaNet / Linear Attention + Full / Sparse Attention)
    full_attn_layers: int | None = num_layers
    linear_attn_layers = 0
    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        full_count = sum(
            1
            for lt in layer_types
            if isinstance(lt, str)
            and (
                "full_attention" in lt.lower()
                or "sparse_attention" in lt.lower()
                or lt.lower() == "attention"
            )
        )
        if full_count > 0:
            full_attn_layers = full_count
            linear_attn_layers = max(0, len(layer_types) - full_count)
            if num_layers is None:
                num_layers = len(layer_types)
    else:
        interval = _safe_int(text_cfg.get("full_attention_interval"))
        if interval and interval > 1 and num_layers:
            full_attn_layers = max(1, num_layers // interval)
            linear_attn_layers = max(0, num_layers - full_attn_layers)

    # Multi-head Latent Attention (MLA, e.g. DeepSeek-V3/V4, GLM-5.3-Flash) stores a single compressed
    # latent KV vector (kv_lora_rank + qk_rope_head_dim + optional sparse indexer dim) per full/sparse layer.
    kv_lora_rank = _safe_int(text_cfg.get("kv_lora_rank"))
    qk_rope_head_dim = _safe_int(text_cfg.get("qk_rope_head_dim")) or 0
    index_head_dim = _safe_int(text_cfg.get("index_head_dim")) or 0
    is_mla = bool(kv_lora_rank and kv_lora_rank > 0)
    mla_kv_dim = (kv_lora_rank + qk_rope_head_dim + index_head_dim) if (is_mla and kv_lora_rank) else None

    linear_state_gib_per_seq = 0.0
    if linear_attn_layers > 0:
        lin_v_heads = _safe_int(text_cfg.get("linear_num_value_heads"))
        lin_k_dim = _safe_int(text_cfg.get("linear_key_head_dim"))
        lin_v_dim = _safe_int(text_cfg.get("linear_value_head_dim"))
        if lin_v_heads and lin_k_dim and lin_v_dim:
            linear_state_gib_per_seq = (
                linear_attn_layers * lin_v_heads * lin_k_dim * lin_v_dim * 4.0
            ) / (1024.0 ** 3)
        else:
            linear_state_gib_per_seq = linear_attn_layers * 0.003

    # MoE detection
    num_local_experts = _safe_int(
        text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_experts")
    )
    num_experts_per_tok = _safe_int(
        text_cfg.get("num_experts_per_tok")
        or text_cfg.get("num_selected_experts")
    )
    num_shared_experts = _safe_int(
        text_cfg.get("n_shared_experts")
        or text_cfg.get("num_shared_experts")
    ) or 0

    is_moe = bool(
        num_local_experts
        and num_experts_per_tok
        and num_local_experts > 1
        and num_experts_per_tok < num_local_experts
    )
    if is_moe:
        assert num_local_experts is not None and num_experts_per_tok is not None
        routed_ratio = (num_experts_per_tok + num_shared_experts) / float(num_local_experts + num_shared_experts)
        active_param_ratio = round(min(1.0, max(0.05, 0.06 + 0.94 * routed_ratio)), 4)
    else:
        active_param_ratio = 1.0

    arch_names = cfg.get("architectures")
    arch_label = str(arch_names[0]) if isinstance(arch_names, list) and arch_names else str(
        text_cfg.get("model_type") or cfg.get("model_type") or ""
    )

    arch_known = bool(
        num_layers
        and full_attn_layers
        and ((num_kv_heads and head_dim) or (is_mla and mla_kv_dim))
    )
    if not arch_known:
        summary = arch_label or None
        return False, summary, None, max_pos

    assert num_layers is not None and full_attn_layers is not None
    kv_heads_val = int(num_kv_heads or 1)
    head_dim_val = int(head_dim or mla_kv_dim or 1)

    parts: list[str] = []
    if arch_label:
        parts.append(arch_label)
    if linear_attn_layers > 0:
        parts.append(f"{num_layers}L ({full_attn_layers} full / {linear_attn_layers} linear)")
    else:
        parts.append(f"{num_layers}L")
    if is_mla and mla_kv_dim:
        parts.append(f"MLA {mla_kv_dim}d")
    else:
        parts.append(f"{kv_heads_val} KV heads x {head_dim_val}d")
    if is_moe:
        parts.append(f"MoE {num_experts_per_tok}/{num_local_experts}")
    arch_summary = " · ".join(parts)

    kv_params: dict[str, Any] = {
        "num_hidden_layers": num_layers,
        "full_attention_layers": full_attn_layers,
        "linear_attention_layers": linear_attn_layers,
        "num_key_value_heads": kv_heads_val,
        "head_dim": head_dim_val,
        "is_mla": is_mla,
        "mla_kv_dim": mla_kv_dim,
        "fp8_kv_calibrated": bool(fp8_kv_calibrated),
        "linear_state_gib_per_seq": round(linear_state_gib_per_seq, 4),
        "quant_method": quant_method,
        "is_moe": is_moe,
        "active_param_ratio": active_param_ratio,
        "num_experts_per_tok": num_experts_per_tok if is_moe else None,
        "num_local_experts": num_local_experts if is_moe else None,
    }
    return True, arch_summary, kv_params, max_pos


def _fetch_hf_config_json(
    model_id: str,
    headers: dict[str, str],
    timeout: float,
    *,
    subpath: str = "",
    client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Best-effort bounded fetch of ``config.json`` from fixed huggingface.co origin."""
    clean_id = validate_model_id(model_id)
    clean_sub = validate_model_subpath(subpath) if subpath else ""
    rel_cfg = f"{clean_sub}/config.json" if clean_sub else "config.json"
    url = f"{HF_BASE_URL}/{clean_id}/raw/main/{rel_cfg}"
    try:
        status_code, data = _stream_bounded_json(
            url,
            headers,
            timeout,
            MAX_CONFIG_RESPONSE_BYTES,
            client=client,
        )
        if status_code == 200:
            return data
    except Exception:
        return None
    return None


def _compute_safetensors_weights_gib(siblings: list[Any], api_data: dict[str, Any], detected_bits: float | None) -> float | None:
    total_bytes = 0
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rfilename = str(item.get("rfilename") or "").strip().lower()
        if rfilename.endswith(".safetensors"):
            total_bytes += _extract_sibling_size(item)
    if total_bytes > 0:
        return round(total_bytes / (1024.0 ** 3), 2)

    st_info = api_data.get("safetensors")
    if isinstance(st_info, dict):
        params_map = st_info.get("parameters")
        if isinstance(params_map, dict) and params_map:
            est_bytes = 0.0
            for dtype_key, count in params_map.items():
                if isinstance(count, (int, float)) and count > 0:
                    bpe = _SAFETENSORS_DTYPE_BYTES.get(str(dtype_key).upper(), 2.0)
                    est_bytes += float(count) * bpe
            if est_bytes > 0:
                return round(est_bytes / (1024.0 ** 3), 2)
        total_params = st_info.get("total")
        if isinstance(total_params, (int, float)) and total_params > 0 and detected_bits:
            return round((float(total_params) * (detected_bits / 8.0)) / (1024.0 ** 3), 2)
    return None


def _base_error_result(
    model_id: str,
    *,
    exists: bool,
    gated: bool,
    error: str,
    subpath: str = "",
) -> dict[str, Any]:
    return {
        "verified": False,
        "exists": exists,
        "gated": gated,
        "model_id": model_id,
        "subpath": subpath,
        "subpath_found": None,
        "format": "unknown",
        "has_gguf": False,
        "has_safetensors": False,
        "recommended_engine": "vllm",
        "detected_bits": None,
        "precision_label": None,
        "weights_gib": None,
        "has_multiple_quants": False,
        "gguf_quants": [],
        "gguf_folders": [],
        "selected_gguf_quant": None,
        "safetensors_variants": [],
        "selected_safetensors_path": None,
        "arch_known": False,
        "arch_summary": None,
        "kv_params": None,
        "max_position_embeddings": None,
        "warnings": [],
        "error": error,
    }


def _scope_siblings_to_subpath(siblings: list[Any], subpath: str) -> tuple[list[dict[str, Any]], str]:
    """Filter sibling items to ``subpath`` (exact file or recursive directory prefix), returning canonical case."""
    sub_low = subpath.lower()
    prefix_low = sub_low + "/"
    canonical_sub = subpath
    dir_scope_low: str | None = None
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rf = str(item.get("rfilename") or "").strip()
        rf_low = rf.lower()
        if rf_low == sub_low:
            canonical_sub = rf
            if rf_low.endswith(".safetensors") and "/" in rf:
                canonical_sub = rf.rsplit("/", 1)[0]
                dir_scope_low = canonical_sub.lower() + "/"
            break
        if rf_low.startswith(prefix_low):
            canonical_sub = rf[: len(subpath)]
            break

    matched: list[dict[str, Any]] = []
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rf = str(item.get("rfilename") or "").strip()
        rf_low = rf.lower()
        if dir_scope_low is not None:
            if rf_low.startswith(dir_scope_low):
                matched.append(item)
        elif rf_low == sub_low or rf_low.startswith(prefix_low):
            matched.append(item)
    return matched, canonical_sub


def inspect_hf_model(
    model_id: str,
    hf_token: str = "",
    timeout: float = 10.0,
    subpath: str = "",
) -> dict[str, Any]:
    """Inspect a HuggingFace repository (or nested subpath recursively) for GGUF & safetensors weights.

    Raises ``ValueError`` if ``model_id`` or ``subpath`` fails strict validation.
    Network errors, 404s, and 401/403 gated errors return a structured dict without crashing.
    """
    clean_id = validate_model_id(model_id)
    clean_subpath = validate_model_subpath(subpath) if subpath else ""
    clamped_timeout = max(1.0, min(30.0, float(timeout)))

    headers = {
        "Accept": "application/json",
        "User-Agent": "llm-colab-studio-hf-inspector/1.0",
    }
    clean_token = (hf_token or "").strip()
    if clean_token:
        headers["Authorization"] = f"Bearer {clean_token}"

    cache_key = _make_cache_key(clean_id, clean_subpath, clean_token)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    api_url = f"{HF_BASE_URL}/api/models/{clean_id}?blobs=true"
    with httpx.Client(follow_redirects=False, timeout=clamped_timeout) as http_client:
        try:
            status_code, api_data = _stream_bounded_json(
                api_url,
                headers,
                clamped_timeout,
                MAX_API_RESPONSE_BYTES,
                client=http_client,
            )
        except httpx.TimeoutException:
            return _base_error_result(
                clean_id,
                exists=False,
                gated=False,
                error="Timed out while contacting HuggingFace Hub. Please retry.",
            )
        except httpx.HTTPError:
            return _base_error_result(
                clean_id,
                exists=False,
                gated=False,
                error="Unable to reach HuggingFace Hub.",
            )

        if status_code == 404:
            return _base_error_result(
                clean_id,
                exists=False,
                gated=False,
                error=f"Repository '{clean_id}' was not found on HuggingFace Hub.",
            )
        if status_code in (401, 403):
            return _base_error_result(
                clean_id,
                exists=True,
                gated=True,
                error=f"Repository '{clean_id}' is private or gated. Configure HF_TOKEN with access to inspect it.",
            )
        if status_code != 200:
            return _base_error_result(
                clean_id,
                exists=False,
                gated=False,
                error=f"HuggingFace Hub returned HTTP {status_code}.",
            )

        if api_data is None:
            return _base_error_result(
                clean_id,
                exists=True,
                gated=False,
                error="HuggingFace metadata response was invalid or exceeded size limits.",
            )

        warnings: list[str] = []
        gated_raw = api_data.get("gated")
        gated = bool(gated_raw) and str(gated_raw).lower() != "false"
        if gated:
            warnings.append("Repository is gated on HuggingFace; ensure HF_TOKEN has accepted access terms.")

        siblings = list(api_data.get("siblings")) if isinstance(api_data.get("siblings"), list) else []
        subpath_found: bool | None = None
        resolved_subpath = clean_subpath

        if clean_subpath:
            scoped_siblings, resolved_subpath = _scope_siblings_to_subpath(siblings, clean_subpath)
            has_scoped_weights = any(
                str(s.get("rfilename") or "").lower().endswith((".gguf", ".safetensors"))
                for s in scoped_siblings
            )
            if not has_scoped_weights:
                tree_status, tree_items = _fetch_hf_tree_recursive(
                    clean_id,
                    clean_subpath,
                    headers,
                    min(clamped_timeout, 10.0),
                    client=http_client,
                )
                if tree_status == 200 and tree_items:
                    seen_paths = {str(s.get("rfilename") or "") for s in siblings if isinstance(s, dict)}
                    for item in tree_items:
                        if item["rfilename"] not in seen_paths:
                            siblings.append(item)
                            seen_paths.add(item["rfilename"])
                    scoped_siblings, resolved_subpath = _scope_siblings_to_subpath(siblings, clean_subpath)
            subpath_found = bool(scoped_siblings)
        else:
            if len(siblings) >= 1000:
                tree_status, tree_items = _fetch_hf_tree_recursive(
                    clean_id,
                    "",
                    headers,
                    min(clamped_timeout, 10.0),
                    client=http_client,
                )
                if tree_status == 200 and tree_items:
                    seen_paths = {str(s.get("rfilename") or "") for s in siblings if isinstance(s, dict)}
                    for item in tree_items:
                        if item["rfilename"] not in seen_paths:
                            siblings.append(item)
                            seen_paths.add(item["rfilename"])
            scoped_siblings = siblings

        all_config_dirs: set[str] = set()
        for item in siblings:
            if not isinstance(item, dict):
                continue
            rf = str(item.get("rfilename") or "").strip()
            if rf == "config.json":
                all_config_dirs.add("")
            elif rf.endswith("/config.json"):
                all_config_dirs.add(rf[: -len("/config.json")])

        gguf_quants, mmproj_files, gguf_warnings = _collect_gguf_quants(scoped_siblings)
        if clean_subpath and not mmproj_files:
            _, root_mmproj, _ = _collect_gguf_quants(siblings)
            mmproj_files = root_mmproj
        warnings.extend(gguf_warnings)
        gguf_folders = sorted(
            {(q["primary_file"].rsplit("/", 1)[0] if "/" in q["primary_file"] else "") for q in gguf_quants},
            key=lambda p: (0 if p == "" else 1, p.lower()),
        )

        safetensors_variants, st_warnings = _collect_safetensors_variants(
            scoped_siblings,
            clean_id,
            headers,
            min(clamped_timeout, 8.0),
            preferred_subpath=resolved_subpath,
            api_data=api_data,
            all_config_dirs=all_config_dirs,
            client=http_client,
        )
        warnings.extend(st_warnings)

        has_gguf = bool(gguf_quants)
        has_safetensors = bool(safetensors_variants) or (not clean_subpath and bool(api_data.get("safetensors")))
        selected_st: dict[str, Any] | None = None
        if safetensors_variants:
            if resolved_subpath:
                selected_st = next(
                    (v for v in safetensors_variants if v["path"].lower() == resolved_subpath.lower()),
                    safetensors_variants[0],
                )
            else:
                selected_st = safetensors_variants[0]

        if has_gguf and not has_safetensors:
            fmt = "gguf"
            recommended_engine = "llama_cpp"
        elif has_safetensors and not has_gguf:
            fmt = "safetensors"
            recommended_engine = "vllm"
        elif has_gguf and has_safetensors:
            hint_str = f"{resolved_subpath} {clean_id}".lower() if resolved_subpath else clean_id.lower()
            if "gguf" in hint_str:
                fmt = "gguf"
                recommended_engine = "llama_cpp"
            else:
                fmt = "safetensors"
                recommended_engine = "vllm"
        else:
            fmt = "unknown"
            recommended_engine = "vllm"

        # Best-effort fetch of config.json (preferring an already-parsed variant config, then root, then base_model)
        cfg_json: dict[str, Any] = {}
        variant_with_arch = next((v for v in safetensors_variants if v.get("arch_known")), None)
        if not variant_with_arch and ("" in all_config_dirs or (fmt == "safetensors" and not clean_subpath)):
            fetched_cfg = _fetch_hf_config_json(
                clean_id,
                headers,
                min(clamped_timeout, 8.0),
                client=http_client,
            )
            if fetched_cfg:
                cfg_json = fetched_cfg

        if not cfg_json and not variant_with_arch and fmt == "gguf":
            card_data = api_data.get("cardData") if isinstance(api_data.get("cardData"), dict) else {}
            raw_base = card_data.get("base_model")
            base_candidate: str | None = None
            if isinstance(raw_base, str):
                base_candidate = raw_base.strip()
            elif isinstance(raw_base, list) and raw_base and isinstance(raw_base[0], str):
                base_candidate = raw_base[0].strip()
            if base_candidate:
                try:
                    valid_base = validate_model_id(base_candidate)
                    if valid_base != clean_id:
                        fetched_base = _fetch_hf_config_json(
                            valid_base,
                            headers,
                            min(clamped_timeout, 6.0),
                            client=http_client,
                        )
                        if fetched_base:
                            cfg_json = fetched_base
                except ValueError:
                    pass

    if fmt == "gguf":
        selected = _select_default_gguf_quant(gguf_quants)
        selected_tag = str(selected["quant"]) if selected else None
        weights_gib = selected["size_gib"] if selected else None
        detected_bits = selected["bits_per_weight"] if selected else None
        if selected_tag and detected_bits:
            precision_label: str | None = f"{selected_tag} (~{detected_bits:g}-bit)"
        elif selected_tag:
            precision_label = selected_tag
        else:
            precision_label = "GGUF"

        if variant_with_arch and not cfg_json:
            arch_known = True
            arch_summary = variant_with_arch["arch_summary"]
            kv_base = copy.deepcopy(variant_with_arch["kv_params"])
            if isinstance(kv_base, dict):
                kv_base["fp8_kv_calibrated"] = False
                kv_base["quant_method"] = "gguf"
            kv_params = kv_base
            max_pos = variant_with_arch["max_position_embeddings"]
        else:
            arch_known, arch_summary, kv_params, max_pos = _extract_architecture_kv_params(
                cfg_json,
                fp8_kv_calibrated=False,
                quant_method="gguf",
            )
        gguf_meta = api_data.get("gguf") if isinstance(api_data.get("gguf"), dict) else {}
        if max_pos is None:
            max_pos = _safe_int(gguf_meta.get("context_length"))
        if not arch_summary and gguf_meta.get("architecture"):
            arch_summary = f"GGUF ({gguf_meta['architecture']})"
        if mmproj_files:
            warnings.append(f"Excluded {len(mmproj_files)} vision projector file(s) (mmproj) from quant list.")
    else:
        if selected_st is not None:
            detected_bits = selected_st["detected_bits"]
            precision_label = selected_st["precision_label"]
            weights_gib = selected_st["size_gib"]
            arch_known = bool(selected_st["arch_known"])
            arch_summary = selected_st["arch_summary"]
            kv_params = copy.deepcopy(selected_st["kv_params"])
            max_pos = selected_st["max_position_embeddings"]
        else:
            detected_bits, precision_label, fp8_kv_calibrated, quant_method = _detect_safetensors_quant_and_dtype(
                cfg_json,
                api_data,
                clean_id,
            )
            weights_gib = _compute_safetensors_weights_gib(scoped_siblings, api_data, detected_bits)
            arch_known, arch_summary, kv_params, max_pos = _extract_architecture_kv_params(
                cfg_json,
                fp8_kv_calibrated=fp8_kv_calibrated,
                quant_method=quant_method,
            )
        if not arch_known and variant_with_arch is not None:
            arch_known = True
            arch_summary = variant_with_arch["arch_summary"]
            kv_params = copy.deepcopy(variant_with_arch["kv_params"])
            max_pos = variant_with_arch["max_position_embeddings"]
        selected_tag = str(_select_default_gguf_quant(gguf_quants)["quant"]) if gguf_quants else None
        if mmproj_files:
            warnings.append(f"Excluded {len(mmproj_files)} vision projector file(s) (mmproj) from quant list.")
        if fmt == "unknown":
            if clean_subpath:
                if subpath_found:
                    warnings.append(
                        f"Path '{resolved_subpath}' exists ({len(scoped_siblings)} file(s)) but contains no .gguf or .safetensors weight files."
                    )
                else:
                    warnings.append(f"Path '{clean_subpath}' was not found in repository '{clean_id}'.")
            else:
                warnings.append("No .gguf or .safetensors weight files were detected in this repository.")

    if not arch_known and fmt != "unknown":
        warnings.append(
            "Architecture KV-cache geometry (layers/heads) could not be verified from config.json."
        )

    result = {
        "verified": True,
        "exists": True,
        "gated": gated,
        "model_id": clean_id,
        "subpath": resolved_subpath,
        "subpath_found": subpath_found,
        "format": fmt,
        "has_gguf": has_gguf,
        "has_safetensors": has_safetensors,
        "recommended_engine": recommended_engine,
        "detected_bits": detected_bits,
        "precision_label": precision_label,
        "weights_gib": weights_gib,
        "has_multiple_quants": len(gguf_quants) > 1,
        "gguf_quants": gguf_quants,
        "gguf_folders": gguf_folders,
        "mmproj_files": mmproj_files,
        "selected_gguf_quant": selected_tag,
        "safetensors_variants": safetensors_variants,
        "selected_safetensors_path": selected_st["path"] if selected_st is not None else None,
        "arch_known": arch_known,
        "arch_summary": arch_summary,
        "kv_params": kv_params,
        "max_position_embeddings": max_pos,
        "warnings": warnings,
        "error": None,
    }
    _cache_set(cache_key, result)
    return result


def _sanitize_kv_params(raw_kv: Any) -> dict[str, Any] | None:
    if not isinstance(raw_kv, dict):
        return None
    n_layers = _safe_int(raw_kv.get("num_hidden_layers"))
    full_layers = _safe_int(raw_kv.get("full_attention_layers")) or n_layers
    kv_heads = _safe_int(raw_kv.get("num_key_value_heads"))
    head_dim = _safe_int(raw_kv.get("head_dim"))
    is_mla = bool(raw_kv.get("is_mla", False))
    mla_kv_dim = _safe_int(raw_kv.get("mla_kv_dim")) if is_mla else None
    if not (n_layers and full_layers and ((kv_heads and head_dim) or (is_mla and mla_kv_dim))):
        return None
    lin_layers = max(0, int(raw_kv.get("linear_attention_layers") or 0))
    lin_state = float(raw_kv.get("linear_state_gib_per_seq") or 0.0)
    lin_state = round(max(0.0, min(16.0, lin_state)), 4)
    is_moe = bool(raw_kv.get("is_moe", False))
    active_ratio_raw = _safe_float(raw_kv.get("active_param_ratio"))
    active_ratio = round(min(1.0, max(0.05, active_ratio_raw)), 4) if (is_moe and active_ratio_raw) else 1.0
    return {
        "num_hidden_layers": min(512, n_layers),
        "full_attention_layers": min(512, full_layers),
        "linear_attention_layers": min(512, lin_layers),
        "num_key_value_heads": min(512, kv_heads or 1),
        "head_dim": min(4096, head_dim or mla_kv_dim or 1),
        "is_mla": is_mla,
        "mla_kv_dim": min(8192, mla_kv_dim) if mla_kv_dim else None,
        "fp8_kv_calibrated": bool(raw_kv.get("fp8_kv_calibrated", False)),
        "linear_state_gib_per_seq": lin_state,
        "quant_method": str(raw_kv.get("quant_method") or "").strip()[:32] or None,
        "is_moe": is_moe,
        "active_param_ratio": active_ratio,
        "num_experts_per_tok": _safe_int(raw_kv.get("num_experts_per_tok")) if is_moe else None,
        "num_local_experts": _safe_int(raw_kv.get("num_local_experts")) if is_moe else None,
    }


def sanitize_model_meta(raw: Any) -> dict[str, Any] | None:
    """Validate and bound a ``model_meta`` payload before persisting to config/DB."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("model_meta must be a JSON object or null.")

    raw_model_id = str(raw.get("model_id") or "").strip()
    if not raw_model_id:
        raise ValueError("model_meta.model_id is required.")
    clean_model_id = validate_model_id(raw_model_id)

    fmt = str(raw.get("format") or "unknown").strip().lower()
    if fmt not in ("gguf", "safetensors", "unknown"):
        fmt = "unknown"

    rec_engine = str(raw.get("recommended_engine") or "vllm").strip().lower()
    if rec_engine not in ("vllm", "sglang", "llama_cpp"):
        rec_engine = "llama_cpp" if fmt == "gguf" else "vllm"

    weights_gib = _safe_float(raw.get("weights_gib"))
    if weights_gib is not None:
        weights_gib = round(min(2000.0, weights_gib), 2)

    detected_bits = _safe_float(raw.get("detected_bits"))
    if detected_bits is not None:
        detected_bits = round(min(64.0, detected_bits), 2)

    precision_label = str(raw.get("precision_label") or "").strip()[:80] or None
    arch_summary = str(raw.get("arch_summary") or "").strip()[:160] or None
    selected_gguf_quant = str(raw.get("selected_gguf_quant") or "").strip()[:40] or None
    max_pos = _safe_int(raw.get("max_position_embeddings"))
    if max_pos is not None:
        max_pos = min(10_000_000, max_pos)

    clean_quants: list[dict[str, Any]] = []
    raw_quants = raw.get("gguf_quants")
    if isinstance(raw_quants, list):
        for item in raw_quants[:MAX_GGUF_QUANTS]:
            if not isinstance(item, dict):
                continue
            fname_raw = str(item.get("primary_file") or item.get("filename") or "").strip()
            if _LORA_GGUF_RE.search(fname_raw):
                continue
            try:
                safe_fname = validate_gguf_file(fname_raw)
            except ValueError:
                continue
            q_tag = str(item.get("quant") or "GGUF").strip()[:32]
            q_size = _safe_float(item.get("size_gib"))
            q_bpw = _safe_float(item.get("bits_per_weight"))
            q_shards = _safe_int(item.get("shard_count")) or 1
            clean_quants.append(
                {
                    "quant": q_tag,
                    "filename": safe_fname,
                    "primary_file": safe_fname,
                    "shard_count": min(256, q_shards),
                    "size_gib": round(min(2000.0, q_size), 2) if q_size is not None else None,
                    "bits_per_weight": round(min(64.0, q_bpw), 2) if q_bpw is not None else None,
                }
            )
        modern_tags = {
            str(q["quant"]).upper()
            for q in clean_quants
            if not _LEGACY_SUBDIR_RE.match(str(q["primary_file"]))
        }
        if modern_tags:
            clean_quants = [
                q
                for q in clean_quants
                if not (
                    _LEGACY_SUBDIR_RE.match(str(q["primary_file"]))
                    and str(q["quant"]).upper() in modern_tags
                )
            ]

    clean_kv = _sanitize_kv_params(raw.get("kv_params"))
    raw_subpath = str(raw.get("subpath") or "").strip()
    try:
        clean_subpath = validate_model_subpath(raw_subpath) if raw_subpath else ""
    except ValueError:
        clean_subpath = ""
    raw_sub_found = raw.get("subpath_found")
    clean_sub_found = bool(raw_sub_found) if isinstance(raw_sub_found, bool) else None

    clean_variants: list[dict[str, Any]] = []
    raw_variants = raw.get("safetensors_variants")
    if isinstance(raw_variants, list):
        for item in raw_variants[:MAX_SAFETENSORS_VARIANTS]:
            if not isinstance(item, dict):
                continue
            v_path_raw = str(item.get("path") or "").strip()
            try:
                v_path = validate_model_subpath(v_path_raw) if v_path_raw else ""
            except ValueError:
                continue
            v_size = _safe_float(item.get("size_gib"))
            v_bits = _safe_float(item.get("detected_bits"))
            v_shards = _safe_int(item.get("shard_count")) or 1
            v_kv = _sanitize_kv_params(item.get("kv_params"))
            v_max_pos = _safe_int(item.get("max_position_embeddings"))
            clean_variants.append(
                {
                    "path": v_path,
                    "label": v_path if v_path else "root",
                    "shard_count": min(1024, v_shards),
                    "size_gib": round(min(4000.0, v_size), 2) if v_size is not None else None,
                    "has_config": bool(item.get("has_config", False)),
                    "detected_bits": round(min(64.0, v_bits), 2) if v_bits is not None else None,
                    "precision_label": str(item.get("precision_label") or "").strip()[:80] or None,
                    "quant_method": str(item.get("quant_method") or "").strip()[:32] or None,
                    "fp8_kv_calibrated": bool(item.get("fp8_kv_calibrated", False)),
                    "arch_known": bool(v_kv is not None),
                    "arch_summary": str(item.get("arch_summary") or "").strip()[:160] or None,
                    "kv_params": v_kv,
                    "max_position_embeddings": min(10_000_000, v_max_pos) if v_max_pos is not None else None,
                }
            )

    raw_sel_st = raw.get("selected_safetensors_path")
    sel_st_path: str | None = None
    if isinstance(raw_sel_st, str):
        try:
            sel_st_path = validate_model_subpath(raw_sel_st) if raw_sel_st.strip() else ""
        except ValueError:
            sel_st_path = None
    elif clean_variants:
        sel_st_path = clean_variants[0]["path"]

    clean_gguf_folders = sorted(
        {(q["primary_file"].rsplit("/", 1)[0] if "/" in q["primary_file"] else "") for q in clean_quants},
        key=lambda p: (0 if p == "" else 1, p.lower()),
    )

    clean_mmproj_files: list[str] = []
    if isinstance(raw.get("mmproj_files"), list):
        for raw_mp in raw["mmproj_files"][:16]:
            mp_s = str(raw_mp or "").strip()
            if not mp_s or "mmproj" not in mp_s.rsplit("/", 1)[-1].lower():
                continue
            try:
                safe_mp = validate_gguf_file(mp_s)
            except ValueError:
                continue
            if safe_mp not in clean_mmproj_files:
                clean_mmproj_files.append(safe_mp)

    clean_warnings = [
        str(w).strip()[:200]
        for w in (raw.get("warnings") if isinstance(raw.get("warnings"), list) else [])[:10]
        if str(w).strip()
    ]

    return {
        "verified": bool(raw.get("verified", False)),
        "exists": bool(raw.get("exists", False)),
        "gated": bool(raw.get("gated", False)),
        "model_id": clean_model_id,
        "subpath": clean_subpath,
        "subpath_found": clean_sub_found,
        "format": fmt,
        "has_gguf": bool(raw.get("has_gguf")) or bool(clean_quants),
        "has_safetensors": bool(raw.get("has_safetensors")) or bool(clean_variants) or fmt == "safetensors",
        "recommended_engine": rec_engine,
        "detected_bits": detected_bits,
        "precision_label": precision_label,
        "weights_gib": weights_gib,
        "has_multiple_quants": len(clean_quants) > 1,
        "gguf_quants": clean_quants,
        "gguf_folders": clean_gguf_folders,
        "mmproj_files": clean_mmproj_files,
        "selected_gguf_quant": selected_gguf_quant,
        "safetensors_variants": clean_variants,
        "selected_safetensors_path": sel_st_path,
        "arch_known": bool(clean_kv is not None),
        "arch_summary": arch_summary,
        "kv_params": clean_kv,
        "max_position_embeddings": max_pos,
        "warnings": clean_warnings,
        "error": None,
    }
