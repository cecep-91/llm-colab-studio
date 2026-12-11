"""Dynamic VRAM, KV-Cache, Host RAM Offload, and Experimental Token Speed Calculator."""

from __future__ import annotations

import math
from typing import Any

# Expected usable VRAM (GiB) per Colab accelerator before gpu_memory_utilization
GPU_TOTAL_VRAM_GIB: dict[str, float] = {
    "G4": 95.6,     # NVIDIA RTX PRO 6000 Blackwell 96GB (ECC on ~97,887 MiB)
    "H100": 79.65,  # NVIDIA H100 80GB HBM3 (~81,559 MiB)
    "A100": 80.0,   # NVIDIA A100-SXM4-80GB High-RAM (81,920 MiB)
    "L4": 22.5,     # NVIDIA L4 24GB (~23,034 MiB)
    "T4": 15.0,     # NVIDIA Tesla T4 16GB (~15,360 MiB)
}

# Approximate HBM / GDDR peak memory bandwidth (GB/s) for experimental decode roofline
GPU_BANDWIDTH_GBS: dict[str, float] = {
    "H100": 3350.0,
    "A100": 2039.0,
    "G4": 1792.0,
    "L4": 300.0,
    "T4": 320.0,
}
CPU_OFFLOAD_BANDWIDTH_GBS = 45.0  # Effective DDR / PCIe streaming bandwidth during offload

# Typical Colab High-RAM host memory per GPU tier when live VM telemetry isn't available yet
DEFAULT_COLAB_HOST_RAM_GIB: dict[str, float] = {
    "G4": 167.0,
    "H100": 167.0,
    "A100": 83.5,
    "L4": 53.0,
    "T4": 51.0,
}

# Standard (non-High-RAM) Colab host memory fallback (free-tier T4 ships with ~12.7 GiB RAM)
DEFAULT_COLAB_STANDARD_HOST_RAM_GIB: dict[str, float] = {
    **DEFAULT_COLAB_HOST_RAM_GIB,
    "T4": 12.7,
}


def _default_host_ram_gib(tier: str, *, high_mem: bool = True) -> float:
    table = DEFAULT_COLAB_HOST_RAM_GIB if high_mem else DEFAULT_COLAB_STANDARD_HOST_RAM_GIB
    return table.get(tier, 83.5 if high_mem else 12.7)

# Known open-weight model profiles (verified against HuggingFace config.json & safetensors sizes)
CURATED_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen/qwen4-35b-a3b-fp8": {
        "weights_gib": 56.03,
        "overhead_gib": 4.2,
        "total_layers": 40,
        "full_attn_layers": 10,
        "kv_heads": 2,
        "head_dim": 256,
        "linear_state_gib": 0.09,
        "fp8_kv_calibrated": False,
        "is_moe": True,
        "active_param_ratio": 0.0894,
    },
    "cbert33/qwen3.8-27b-turbo-fable-cold-fusion-735-882-heretic-uncensored-fp8-kv-calibrated": {
        "weights_gib": 33.6,
        "overhead_gib": 4.2,
        "total_layers": 64,
        "full_attn_layers": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "linear_state_gib": 0.145,
        "fp8_kv_calibrated": True,
        "is_moe": False,
        "active_param_ratio": 1.0,
    },
    "jaython/qwen4-35b-a3b-fp8-uncensored": {
        "weights_gib": 56.16,
        "overhead_gib": 4.2,
        "total_layers": 40,
        "full_attn_layers": 10,
        "kv_heads": 2,
        "head_dim": 256,
        "linear_state_gib": 0.09,
        "fp8_kv_calibrated": False,
        "is_moe": True,
        "active_param_ratio": 0.0894,
    },
    "nousresearch/arete-27b": {
        "weights_gib": 33.6,
        "overhead_gib": 4.2,
        "total_layers": 64,
        "full_attn_layers": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "linear_state_gib": 0.145,
        "fp8_kv_calibrated": False,
        "is_moe": False,
        "active_param_ratio": 1.0,
    },
    "orcarouter/qwen3.8-27b-uncensored-fp8": {
        "weights_gib": 28.75,
        "overhead_gib": 4.0,
        "total_layers": 64,
        "full_attn_layers": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "linear_state_gib": 0.145,
        "fp8_kv_calibrated": False,
        "is_moe": False,
        "active_param_ratio": 1.0,
    },
    "qwen/qwen3-32b-fp8": {
        "weights_gib": 31.97,
        "overhead_gib": 4.2,
        "total_layers": 64,
        "full_attn_layers": 64,
        "kv_heads": 8,
        "head_dim": 128,
        "linear_state_gib": 0.0,
        "fp8_kv_calibrated": False,
        "is_moe": False,
        "active_param_ratio": 1.0,
    },
    "qwen/qwen3-30b-a3b-fp8": {
        "weights_gib": 30.22,
        "overhead_gib": 4.0,
        "total_layers": 48,
        "full_attn_layers": 48,
        "kv_heads": 4,
        "head_dim": 128,
        "linear_state_gib": 0.0,
        "fp8_kv_calibrated": False,
        "is_moe": True,
        "active_param_ratio": 0.1187,
    },
    "qwen/qwen3-14b-fp8": {
        "weights_gib": 15.21,
        "overhead_gib": 2.7,
        "total_layers": 40,
        "full_attn_layers": 40,
        "kv_heads": 8,
        "head_dim": 128,
        "linear_state_gib": 0.0,
        "fp8_kv_calibrated": False,
        "is_moe": False,
        "active_param_ratio": 1.0,
    },
}

_LLAMA_KV_BYTES_PER_ELEM: dict[str, tuple[float, str]] = {
    "f16": (2.0, "F16 KV (16-bit)"),
    "bf16": (2.0, "BF16 KV (16-bit)"),
    "q8_0": (1.0625, "Q8_0 KV (8-bit)"),
    "q4_0": (0.5625, "Q4_0 KV (4-bit)"),
    "q4_1": (0.625, "Q4_1 KV (4-bit)"),
    "iq4_nl": (0.5625, "IQ4_NL KV (4-bit)"),
}

_POLY_KV_BYTES_PER_ELEM: dict[str, tuple[float, str]] = {
    "fp16": (2.0, "FP16 KV (16-bit)"),
    "q8_0": (1.0625, "Q8_0 KV (8-bit)"),
    "int8": (1.0, "INT8 KV (8-bit)"),
    "int8k": (1.5, "INT8-K KV"),
    "fp8": (1.0, "FP8 KV (8-bit)"),
    "q4_0": (0.5625, "Q4_0 KV (4-bit)"),
    "nvfp4": (0.5, "NVFP4 KV (4-bit)"),
}


def model_uses_calibrated_fp8_kv(model_id: str) -> bool:
    """True when checkpoint ships calibrated FP8 kv_cache_scheme scales honored by --kv-cache-dtype auto."""
    low = (model_id or "").lower()
    return "fp8-kv" in low or "kv-calibrated" in low


def _curated_profile(model_id: str) -> dict[str, Any] | None:
    return CURATED_MODEL_PROFILES.get((model_id or "").strip().lower())


def _resolve_gpu_tier(gpu_name_or_tier: str | None, gpu_chain: list[str] | None) -> str:
    if gpu_name_or_tier:
        up = gpu_name_or_tier.upper()
        if "6000" in up or "BLACKWELL" in up or up == "G4":
            return "G4"
        if "H100" in up:
            return "H100"
        if "A100" in up:
            return "A100"
        if "L4" in up:
            return "L4"
        if "T4" in up:
            return "T4"
    if gpu_chain:
        for candidate in gpu_chain:
            cand_up = str(candidate).strip().upper()
            if cand_up in GPU_TOTAL_VRAM_GIB:
                return cand_up
    return "A100"


def _resolve_kv_bytes_and_label(
    engine: str,
    model_id: str,
    kv_cache_dtype: str | None,
    fp8_kv_calibrated: bool,
) -> tuple[float, str]:
    raw = (kv_cache_dtype or "").strip().lower()
    if engine == "llama_cpp":
        if "/" in raw:
            k_part, v_part = (p.strip() for p in raw.split("/", 1))
            k_bpe, _ = _LLAMA_KV_BYTES_PER_ELEM.get(k_part, (2.0, "F16 KV (16-bit)"))
            v_bpe, _ = _LLAMA_KV_BYTES_PER_ELEM.get(v_part, (2.0, "F16 KV (16-bit)"))
            if k_part == v_part and k_part in _LLAMA_KV_BYTES_PER_ELEM:
                return _LLAMA_KV_BYTES_PER_ELEM[k_part]
            return (k_bpe + v_bpe) / 2.0, f"{k_part.upper()}/{v_part.upper()} KV"
        if raw in _LLAMA_KV_BYTES_PER_ELEM:
            return _LLAMA_KV_BYTES_PER_ELEM[raw]
        return 2.0, "F16 KV (16-bit)"

    if engine == "polystrata":
        if raw in _POLY_KV_BYTES_PER_ELEM:
            return _POLY_KV_BYTES_PER_ELEM[raw]
        return 2.0, "FP16 KV (16-bit)"

    # vllm or sglang
    if raw == "nvfp4":
        return 0.5, "NVFP4 KV (4-bit)"
    if raw in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        return 1.0, f"FP8 KV ({raw})"
    if raw in ("bf16", "bfloat16", "f16", "float16"):
        return 2.0, "Unquantized BF16 KV (16-bit)"
    # "auto" or unspecified
    is_fp8_kv = bool(fp8_kv_calibrated or model_uses_calibrated_fp8_kv(model_id))
    if is_fp8_kv:
        return 1.0, "Calibrated FP8 KV (8-bit)"
    return 2.0, "Unquantized BF16 KV (16-bit)"


def _select_safetensors_variant(
    model_meta: dict[str, Any] | None,
    model_subpath: str | None,
) -> dict[str, Any] | None:
    if not isinstance(model_meta, dict):
        return None
    variants = model_meta.get("safetensors_variants")
    if not isinstance(variants, list) or not variants:
        return None
    target = (
        model_subpath.strip().rstrip("/").lower()
        if model_subpath is not None and model_subpath.strip()
        else (
            str(model_meta.get("selected_safetensors_path")).strip().rstrip("/").lower()
            if isinstance(model_meta.get("selected_safetensors_path"), str)
            else None
        )
    )
    if target is not None:
        for v in variants:
            if isinstance(v, dict) and str(v.get("path") or "").strip().rstrip("/").lower() == target:
                return v
    return variants[0] if isinstance(variants[0], dict) else None


def _resolve_meta_weights_gib(
    engine: str,
    model_meta: dict[str, Any] | None,
    gguf_quant: str | None,
    model_subpath: str | None = None,
) -> float | None:
    if not isinstance(model_meta, dict):
        return None

    if engine in ("vllm", "sglang"):
        variant = _select_safetensors_variant(model_meta, model_subpath)
        if variant is not None:
            vsz = variant.get("size_gib")
            if isinstance(vsz, (int, float)) and vsz > 0:
                return round(float(vsz), 2)

    if engine in ("llama_cpp", "polystrata") or model_meta.get("format") == "gguf":
        quants = model_meta.get("gguf_quants")
        if isinstance(quants, list) and quants:
            target = (gguf_quant or model_meta.get("selected_gguf_quant") or "").strip().lower()
            matched: dict[str, Any] | None = None
            if target:
                for q in quants:
                    if not isinstance(q, dict):
                        continue
                    q_file = str(q.get("filename") or "").strip().lower()
                    q_primary = str(q.get("primary_file") or "").strip().lower()
                    if target in (q_file, q_primary):
                        matched = q
                        break
                if matched is None:
                    for q in quants:
                        if not isinstance(q, dict):
                            continue
                        if target == str(q.get("quant") or "").strip().lower():
                            matched = q
                            break
            if matched is None:
                matched = quants[0] if isinstance(quants[0], dict) else None
            if matched is not None:
                sz = matched.get("size_gib")
                if isinstance(sz, (int, float)) and sz > 0:
                    return round(float(sz), 2)

    w = model_meta.get("weights_gib")
    if isinstance(w, (int, float)) and w > 0:
        return round(float(w), 2)
    return None


def _compute_ram_offload(
    *,
    engine: str,
    tier: str,
    usable_vram_gib: float,
    weights_gib: float,
    overhead_gib: float,
    kv_per_seq_gib: float,
    total_layers: int | None,
    host_ram_gib: float,
    enable_ram_offload: bool,
) -> dict[str, Any]:
    ram_budget_gib = round(host_ram_gib * 0.75, 2)
    min_required_vram = weights_gib + overhead_gib + kv_per_seq_gib

    if engine == "llama_cpp":
        if not total_layers or total_layers <= 0:
            return {
                "supported": "unknown",
                "mode": None,
                "needed": min_required_vram > usable_vram_gib,
                "offload_gib": None,
                "recommended_gpu_layers": None,
                "recommended_flag": None,
                "host_ram_gib": host_ram_gib,
                "fits_with_offload": None,
                "reason": "Layer count unknown; verify model architecture to calculate GPU layer offload (-ngl).",
            }

        needed = min_required_vram > usable_vram_gib
        if not needed:
            return {
                "supported": True,
                "mode": "weight_layers",
                "needed": False,
                "offload_gib": 0.0,
                "recommended_gpu_layers": total_layers,
                "recommended_flag": None,
                "host_ram_gib": host_ram_gib,
                "fits_with_offload": True,
                "reason": f"All {total_layers} layers fit in {tier} GPU VRAM; host RAM layer offload is not required.",
            }

        avail_for_weights = max(0.0, usable_vram_gib - overhead_gib - kv_per_seq_gib)
        gpu_frac = min(1.0, max(0.0, avail_for_weights / max(0.01, weights_gib)))
        rec_gpu_layers = max(0, min(total_layers - 1, int(math.floor(total_layers * gpu_frac))))
        gpu_weights = weights_gib * (rec_gpu_layers / float(total_layers))
        offload_gib = round(max(0.1, weights_gib - gpu_weights), 2)
        kv_fits_on_gpu = (usable_vram_gib - gpu_weights - overhead_gib) >= kv_per_seq_gib
        fits = bool(offload_gib <= ram_budget_gib and kv_fits_on_gpu)
        offloaded_layers = total_layers - rec_gpu_layers
        if not kv_fits_on_gpu:
            reason = (
                f"KV cache ({kv_per_seq_gib} GiB) + workspace ({overhead_gib} GiB) alone exceed "
                f"{tier} usable VRAM ({usable_vram_gib} GiB); lower context length or KV precision."
            )
        elif fits:
            reason = (
                f"Offloads {offloaded_layers}/{total_layers} layers (~{offload_gib} GiB) to host RAM "
                f"via --n-gpu-layers {rec_gpu_layers}."
            )
        else:
            reason = (
                f"Requires ~{offload_gib} GiB host RAM offload ({offloaded_layers}/{total_layers} layers), "
                f"exceeding 75% of host RAM ({ram_budget_gib} GiB of {host_ram_gib} GiB)."
            )
        return {
            "supported": True,
            "mode": "weight_layers",
            "needed": True,
            "offload_gib": offload_gib,
            "recommended_gpu_layers": rec_gpu_layers,
            "recommended_flag": f"--n-gpu-layers {rec_gpu_layers}" if fits else None,
            "host_ram_gib": host_ram_gib,
            "fits_with_offload": fits,
            "reason": reason,
        }

    if engine == "polystrata":
        needed = min_required_vram > usable_vram_gib
        if not needed:
            return {
                "supported": True,
                "mode": "expert_tier",
                "needed": False,
                "offload_gib": 0.0,
                "recommended_gpu_layers": None,
                "recommended_flag": None,
                "host_ram_gib": host_ram_gib,
                "fits_with_offload": True,
                "reason": (
                    f"Weights and KV cache fit in {tier} GPU VRAM; PolyStrata can pin all hot experts on GPU."
                ),
            }

        deficit_gib = min_required_vram - usable_vram_gib
        offload_gib = round(min(weights_gib, max(1.0, deficit_gib + 1.0)), 2)
        remaining_vram_for_kv = usable_vram_gib - max(0.0, weights_gib - offload_gib) - overhead_gib
        kv_fits_on_gpu = remaining_vram_for_kv >= kv_per_seq_gib
        fits = bool(offload_gib <= ram_budget_gib and kv_fits_on_gpu)
        ram_mib = max(256, min(262144, int(math.ceil(offload_gib * 1024.0))))
        if not kv_fits_on_gpu:
            reason = (
                f"KV cache ({kv_per_seq_gib} GiB) + dense workspace ({overhead_gib} GiB) exceed "
                f"{tier} usable VRAM ({usable_vram_gib} GiB); lower context length or use --kv q8_0 / --basinkv."
            )
        elif fits:
            reason = (
                f"PolyStrata caches hot experts in {tier} VRAM and streams ~{offload_gib} GiB of cold experts "
                f"from host RAM via --ram-experts-mib {ram_mib}."
            )
        else:
            reason = (
                f"Requires ~{offload_gib} GiB cold-expert RAM tier, exceeding 75% of host RAM "
                f"({ram_budget_gib} GiB of {host_ram_gib} GiB)."
            )
        return {
            "supported": True,
            "mode": "expert_tier",
            "needed": True,
            "offload_gib": offload_gib,
            "recommended_gpu_layers": None,
            "recommended_flag": f"--ram-experts-mib {ram_mib}" if fits else None,
            "host_ram_gib": host_ram_gib,
            "fits_with_offload": fits,
            "reason": reason,
        }

    if engine == "vllm":
        needed = min_required_vram > usable_vram_gib
        if not needed:
            return {
                "supported": True,
                "mode": "cpu_offload_gb",
                "needed": False,
                "offload_gib": 0.0,
                "recommended_gpu_layers": None,
                "recommended_flag": None,
                "host_ram_gib": host_ram_gib,
                "fits_with_offload": True,
                "reason": f"Weights and KV cache fit in {tier} GPU VRAM; vLLM CPU weight offload is not required.",
            }

        deficit = min_required_vram - usable_vram_gib
        offload_int = max(1, int(math.ceil(min(weights_gib, deficit + 1.0))))
        offload_gib = round(float(offload_int), 2)
        remaining_vram_for_kv = usable_vram_gib - max(0.0, weights_gib - offload_gib) - overhead_gib
        kv_fits_on_gpu = remaining_vram_for_kv >= kv_per_seq_gib
        fits = bool(offload_gib <= min(256.0, ram_budget_gib) and kv_fits_on_gpu)
        flag = f"--cpu-offload-gb {offload_int}" if (fits and offload_int <= 256) else None
        if not kv_fits_on_gpu:
            reason = (
                f"KV cache ({kv_per_seq_gib} GiB) + workspace ({overhead_gib} GiB) exceed "
                f"{tier} usable VRAM ({usable_vram_gib} GiB) even after offloading weights; lower context length."
            )
        elif fits:
            reason = f"Offloads ~{offload_int} GiB of model weights to host RAM via --cpu-offload-gb {offload_int}."
        else:
            reason = (
                f"Requires ~{offload_int} GiB CPU offload, exceeding safe host RAM limit "
                f"({min(256.0, ram_budget_gib):.1f} GiB)."
            )
        return {
            "supported": True,
            "mode": "cpu_offload_gb",
            "needed": True,
            "offload_gib": offload_gib,
            "recommended_gpu_layers": None,
            "recommended_flag": flag,
            "host_ram_gib": host_ram_gib,
            "fits_with_offload": fits,
            "reason": reason,
        }

    # sglang: supports KV HiCache offload when weights fit in VRAM; does NOT support CPU weight offload
    if weights_gib + overhead_gib >= usable_vram_gib:
        return {
            "supported": False,
            "mode": None,
            "needed": True,
            "offload_gib": None,
            "recommended_gpu_layers": None,
            "recommended_flag": None,
            "host_ram_gib": host_ram_gib,
            "fits_with_offload": False,
            "reason": (
                f"Model weights ({weights_gib} GiB + {overhead_gib} GiB workspace) exceed {tier} usable VRAM "
                f"({usable_vram_gib} GiB). SGLang supports KV HiCache only, not CPU weight offloading; "
                "use vLLM or llama.cpp for weight offload."
            ),
        }

    gpu_kv_pool = max(0.0, usable_vram_gib - (weights_gib + overhead_gib))
    kv_needed = kv_per_seq_gib > gpu_kv_pool
    if kv_needed:
        kv_deficit = max(1.0, kv_per_seq_gib - gpu_kv_pool)
        hicache_int = max(4, int(math.ceil(kv_deficit * 1.5)))
    else:
        default_hi = max(8, int(math.ceil(min(gpu_kv_pool, kv_per_seq_gib * 2.0))))
        hicache_int = min(default_hi, max(4, int(math.floor(ram_budget_gib)))) if ram_budget_gib >= 4 else default_hi

    offload_gib = round(float(hicache_int), 2)
    fits = bool(hicache_int <= 256 and offload_gib <= ram_budget_gib)
    flag = f"--enable-hierarchical-cache --hicache-size {hicache_int}" if hicache_int <= 256 else None
    if kv_needed:
        reason = (
            f"KV cache exceeds GPU pool ({gpu_kv_pool:.1f} GiB); SGLang HiCache offloads KV pages "
            f"to host RAM ({hicache_int} GiB)."
            if fits
            else (
                f"KV HiCache requires ~{hicache_int} GiB host RAM, exceeding 75% of host RAM ({ram_budget_gib} GiB)."
            )
        )
    else:
        reason = (
            f"SGLang HiCache can optionally extend RadixAttention KV caching into {hicache_int} GiB of host RAM."
            if enable_ram_offload
            else f"Weights and KV fit in {tier} VRAM; SGLang HiCache ({hicache_int} GiB host RAM) is available for extra KV caching."
        )

    return {
        "supported": True,
        "mode": "kv_hicache",
        "needed": kv_needed,
        "offload_gib": offload_gib if (kv_needed or enable_ram_offload) else 0.0,
        "recommended_gpu_layers": None,
        "recommended_flag": flag if (kv_needed or enable_ram_offload) else None,
        "host_ram_gib": host_ram_gib,
        "fits_with_offload": fits,
        "reason": reason,
    }


def _estimate_token_speed(
    *,
    engine: str = "vllm",
    tier: str,
    weights_gib: float,
    active_param_ratio: float,
    is_moe: bool,
    ram_offload: dict[str, Any],
    enable_ram_offload: bool,
    fits_on_gpu: bool,
) -> dict[str, Any]:
    """Experimental memory-bandwidth roofline single-stream decode speed estimator."""
    gpu_bw = GPU_BANDWIDTH_GBS.get(tier, 2039.0)
    gib_to_gb = 1.073741824

    # Real-world MoE decode reads routed experts PLUS dense backbone (shared expert, attention, lm_head, KV)
    # and incurs per-layer kernel launch overhead across 40-64 hybrid layers.
    effective_ratio = max(active_param_ratio, 0.14) if is_moe else 1.0
    if is_moe:
        eff_low = 0.22 if engine in ("llama_cpp", "polystrata") else 0.26
        eff_high = 0.34 if engine in ("llama_cpp", "polystrata") else 0.38
        launch_floor_sec = 0.0075 if engine in ("llama_cpp", "polystrata") else 0.0060
    else:
        eff_low = 0.45 if engine in ("llama_cpp", "polystrata") else 0.50
        eff_high = 0.62 if engine in ("llama_cpp", "polystrata") else 0.68
        launch_floor_sec = 0.0035 if engine in ("llama_cpp", "polystrata") else 0.0030

    offload_mode = ram_offload.get("mode")
    offload_gib_val = float(ram_offload.get("offload_gib") or 0.0)
    offload_active = bool(
        enable_ram_offload
        and ram_offload.get("supported") is True
        and ram_offload.get("fits_with_offload") is True
        and offload_gib_val > 0.0
    )

    if offload_active and offload_mode in ("weight_layers", "cpu_offload_gb", "expert_tier"):
        cpu_weights_gib = min(weights_gib, offload_gib_val)
        gpu_weights_gib = max(0.0, weights_gib - cpu_weights_gib)
        gpu_active_gb = gpu_weights_gib * effective_ratio * gib_to_gb
        cpu_active_gb = cpu_weights_gib * effective_ratio * gib_to_gb

        t_low_sec = (
            (gpu_active_gb / (gpu_bw * eff_low))
            + (cpu_active_gb / (CPU_OFFLOAD_BANDWIDTH_GBS * 0.50))
            + launch_floor_sec
        )
        t_high_sec = (
            (gpu_active_gb / (gpu_bw * eff_high))
            + (cpu_active_gb / (CPU_OFFLOAD_BANDWIDTH_GBS * 0.70))
            + launch_floor_sec
        )
        tps_low = round(1.0 / max(0.001, t_low_sec), 1)
        tps_high = round(1.0 / max(0.001, t_high_sec), 1)
        return {
            "experimental": True,
            "known": True,
            "decode_tps_low": tps_low,
            "decode_tps_high": tps_high,
            "bottleneck": "ram_offload_pcie",
            "note": (
                f"Estimated single-stream decode on {tier} with ~{cpu_weights_gib:.1f} GiB offloaded "
                "to host RAM (~45 GB/s PCIe/DDR bottleneck)."
            ),
        }

    if offload_active and offload_mode == "kv_hicache" and ram_offload.get("needed"):
        # Weights stay on HBM, but paging active KV cache over PCIe reduces sustained throughput.
        eff_low *= 0.72
        eff_high *= 0.80
        active_gb = weights_gib * effective_ratio * gib_to_gb
        tps_low = round(1.0 / ((active_gb / (gpu_bw * eff_low)) + launch_floor_sec), 1)
        tps_high = round(1.0 / ((active_gb / (gpu_bw * eff_high)) + launch_floor_sec), 1)
        return {
            "experimental": True,
            "known": True,
            "decode_tps_low": tps_low,
            "decode_tps_high": tps_high,
            "bottleneck": "ram_offload_pcie",
            "note": f"Estimated single-stream decode on {tier} with SGLang HiCache paging KV cache across PCIe.",
        }

    if not fits_on_gpu and not offload_active:
        return {
            "experimental": True,
            "known": True,
            "decode_tps_low": 0.0,
            "decode_tps_high": 0.0,
            "bottleneck": "hbm_bandwidth",
            "note": f"Model exceeds {tier} usable VRAM without RAM offload; enable RAM offload or pick a smaller quant/context.",
        }

    active_gb = weights_gib * effective_ratio * gib_to_gb
    tps_low = round(1.0 / ((active_gb / (gpu_bw * eff_low)) + launch_floor_sec), 1)
    tps_high = round(1.0 / ((active_gb / (gpu_bw * eff_high)) + launch_floor_sec), 1)
    moe_suffix = f" (MoE active + dense backbone ~{int(round(effective_ratio * 100))}%)" if is_moe else ""
    return {
        "experimental": True,
        "known": True,
        "decode_tps_low": tps_low,
        "decode_tps_high": tps_high,
        "bottleneck": "hbm_bandwidth",
        "note": f"Calibrated single-stream decode estimate on {tier} ({int(gpu_bw)} GB/s){moe_suffix}. Actual speed varies with batch size and context depth.",
    }


def _unknown_result(
    *,
    engine: str,
    tier: str,
    total_vram_gib: float,
    usable_vram_gib: float,
    host_ram_gib: float,
    weights_gib: float | None,
    unknown_reason: str,
) -> dict[str, Any]:
    return {
        "known": False,
        "estimate_source": "unknown",
        "unknown_reason": unknown_reason,
        "engine": engine,
        "gpu_tier": tier,
        "total_vram_gib": total_vram_gib,
        "usable_vram_gib": usable_vram_gib,
        "weights_gib": weights_gib,
        "overhead_gib": None,
        "kv_pool_gib": None,
        "kv_dtype_label": "Unknown (verify model on HuggingFace)",
        "kv_per_session_gib": None,
        "recommended_seqs": None,
        "used_kv_gib": None,
        "spare_usable_gib": None,
        "fits_on_gpu": None,
        "by_gpu": {},
        "ram_offload": {
            "supported": "unknown",
            "mode": None,
            "needed": False,
            "offload_gib": None,
            "recommended_gpu_layers": None,
            "recommended_flag": None,
            "host_ram_gib": host_ram_gib,
            "fits_with_offload": None,
            "reason": "Verify this custom model on HuggingFace to determine whether host RAM offload is supported.",
        },
        "token_speed_estimate": {
            "experimental": True,
            "known": False,
            "decode_tps_low": None,
            "decode_tps_high": None,
            "bottleneck": "unknown",
            "note": "Verify model on HuggingFace to estimate decode token speed.",
        },
    }


def calculate_concurrency(
    model_id: str,
    max_model_len: int,
    gpu_name_or_tier: str | None = None,
    detected_vram_mib: float | None = None,
    gpu_chain: list[str] | None = None,
    gpu_mem_util: float = 0.92,
    engine: str = "vllm",
    model_meta: dict[str, Any] | None = None,
    gguf_quant: str | None = None,
    model_subpath: str | None = None,
    kv_cache_dtype: str | None = None,
    detected_ram_gib: float | None = None,
    enable_ram_offload: bool = False,
    assume_high_mem: bool = True,
) -> dict[str, Any]:
    """Compute exact safe concurrent full-context users, RAM offload plan, and experimental tok/s.

    Returns ``known: False`` with ``recommended_seqs: None`` whenever a custom model's
    weights or KV-cache architecture have not been verified (never fakes Qwen-27B numbers).
    """
    eng = (engine or "vllm").strip().lower()
    if eng not in ("vllm", "sglang", "llama_cpp", "polystrata"):
        eng = "vllm"

    tier = _resolve_gpu_tier(gpu_name_or_tier, gpu_chain)

    if detected_vram_mib and detected_vram_mib > 1024:
        total_vram_gib = round(detected_vram_mib / 1024.0, 2)
    else:
        total_vram_gib = GPU_TOTAL_VRAM_GIB.get(tier, 80.0)

    usable_vram_gib = round(total_vram_gib * gpu_mem_util, 2)
    host_ram_gib = (
        round(float(detected_ram_gib), 2)
        if (detected_ram_gib is not None and detected_ram_gib > 1.0)
        else _default_host_ram_gib(tier, high_mem=assume_high_mem)
    )

    clean_model_id = (model_id or "").strip()
    meta_matches = (
        isinstance(model_meta, dict)
        and bool(model_meta.get("verified"))
        and (
            not model_meta.get("model_id")
            or str(model_meta.get("model_id")).strip().lower() == clean_model_id.lower()
        )
    )

    curated_prof = _curated_profile(clean_model_id) if eng in ("vllm", "sglang") else None

    # Determine model weights, KV geometry, MoE metadata, and estimation source
    is_mla = False
    mla_kv_dim: int | None = None
    if curated_prof is not None and not (meta_matches and model_meta and model_meta.get("format") == "gguf"):
        estimate_source = "curated"
        total_weights_gib = float(curated_prof["weights_gib"])
        overhead_gib = float(curated_prof["overhead_gib"])
        total_layers: int | None = int(curated_prof["total_layers"])
        full_attn_layers = int(curated_prof["full_attn_layers"])
        kv_heads = int(curated_prof["kv_heads"])
        head_dim = int(curated_prof["head_dim"])
        linear_state_gib = float(curated_prof["linear_state_gib"])
        fp8_kv_cal = bool(curated_prof["fp8_kv_calibrated"]) or model_uses_calibrated_fp8_kv(clean_model_id)
        is_moe = bool(curated_prof["is_moe"])
        active_param_ratio = float(curated_prof["active_param_ratio"])
        min_kv_denom = 0.25
    elif meta_matches and model_meta is not None:
        selected_variant = _select_safetensors_variant(model_meta, model_subpath) if eng in ("vllm", "sglang") else None
        resolved_weights = _resolve_meta_weights_gib(eng, model_meta, gguf_quant, model_subpath=model_subpath)
        kv_params = (
            selected_variant.get("kv_params")
            if isinstance(selected_variant, dict) and isinstance(selected_variant.get("kv_params"), dict)
            else (model_meta.get("kv_params") if isinstance(model_meta.get("kv_params"), dict) else None)
        )
        full_attn_layers_raw = (kv_params or {}).get("full_attention_layers")
        kv_heads_raw = (kv_params or {}).get("num_key_value_heads")
        head_dim_raw = (kv_params or {}).get("head_dim")
        is_mla = bool((kv_params or {}).get("is_mla", False))
        mla_kv_dim_raw = (kv_params or {}).get("mla_kv_dim") if is_mla else None
        arch_ok = bool(
            isinstance(full_attn_layers_raw, int)
            and full_attn_layers_raw > 0
            and (
                (
                    isinstance(kv_heads_raw, int)
                    and kv_heads_raw > 0
                    and isinstance(head_dim_raw, int)
                    and head_dim_raw > 0
                )
                or (isinstance(mla_kv_dim_raw, int) and mla_kv_dim_raw > 0)
            )
        )

        if resolved_weights is None or not arch_ok:
            if resolved_weights is not None and not arch_ok:
                reason = (
                    "Model weights were verified, but KV-cache architecture parameters (layers/heads) "
                    "could not be determined from HuggingFace; set concurrency manually."
                )
            elif resolved_weights is None and arch_ok:
                reason = (
                    "Model architecture was verified, but exact weight size could not be determined "
                    "from HuggingFace; set concurrency manually."
                )
            else:
                reason = (
                    "Verify this custom model on HuggingFace to compute its VRAM & KV cache budget "
                    "(weights or architecture unknown)."
                )
            return _unknown_result(
                engine=eng,
                tier=tier,
                total_vram_gib=total_vram_gib,
                usable_vram_gib=usable_vram_gib,
                host_ram_gib=host_ram_gib,
                weights_gib=resolved_weights,
                unknown_reason=reason,
            )

        assert kv_params is not None
        estimate_source = "hf_gguf" if eng in ("llama_cpp", "polystrata") else "hf_safetensors"
        total_weights_gib = resolved_weights
        if eng in ("llama_cpp", "polystrata"):
            ctx_buf = 1.6 if max_model_len >= 131072 else (0.8 if max_model_len >= 65536 else 0.0)
            overhead_gib = round(max(1.2, min(6.5, 0.8 + total_weights_gib * 0.05 + ctx_buf)), 2)
        else:
            overhead_gib = round(max(1.5, min(5.0, 1.5 + total_weights_gib * 0.08)), 2)
        total_layers = int(kv_params.get("num_hidden_layers") or full_attn_layers_raw)
        full_attn_layers = int(full_attn_layers_raw)
        kv_heads = int(kv_heads_raw or 1)
        head_dim = int(head_dim_raw or mla_kv_dim_raw or 1)
        mla_kv_dim = int(mla_kv_dim_raw) if (is_mla and isinstance(mla_kv_dim_raw, int) and mla_kv_dim_raw > 0) else None
        linear_state_gib = float(kv_params.get("linear_state_gib_per_seq") or 0.0)
        fp8_kv_cal = bool(kv_params.get("fp8_kv_calibrated", False))
        is_moe = bool(kv_params.get("is_moe", False))
        raw_ratio = kv_params.get("active_param_ratio")
        active_param_ratio = float(raw_ratio) if (is_moe and isinstance(raw_ratio, (int, float)) and 0 < raw_ratio <= 1.0) else 1.0
        min_kv_denom = 0.05
    else:
        reason = (
            f"Verify a HuggingFace GGUF repository to compute VRAM & KV cache budget for {'PolyStrata' if eng == 'polystrata' else 'llama.cpp'}."
            if eng in ("llama_cpp", "polystrata")
            else "Verify this custom model on HuggingFace to compute its VRAM & KV cache budget (weights or architecture unknown)."
        )
        return _unknown_result(
            engine=eng,
            tier=tier,
            total_vram_gib=total_vram_gib,
            usable_vram_gib=usable_vram_gib,
            host_ram_gib=host_ram_gib,
            weights_gib=None,
            unknown_reason=reason,
        )

    bytes_per_elem, kv_label = _resolve_kv_bytes_and_label(
        engine=eng,
        model_id=clean_model_id,
        kv_cache_dtype=kv_cache_dtype,
        fp8_kv_calibrated=fp8_kv_cal,
    )

    if is_mla and mla_kv_dim:
        # MLA stores one compressed latent KV (+ RoPE / indexer dim) vector per full/sparse layer
        kv_bytes_per_token = full_attn_layers * mla_kv_dim * bytes_per_elem
    else:
        # Full-attention KV bytes per token = 2 (K,V) * full_attn_layers * kv_heads * head_dim * bytes_per_elem
        kv_bytes_per_token = 2 * full_attn_layers * kv_heads * head_dim * bytes_per_elem
    attn_kv_gib_per_seq = (max_model_len * kv_bytes_per_token) / (1024.0 ** 3)
    kv_per_seq_gib = round(attn_kv_gib_per_seq + linear_state_gib, 2)

    ram_offload = _compute_ram_offload(
        engine=eng,
        tier=tier,
        usable_vram_gib=usable_vram_gib,
        weights_gib=total_weights_gib,
        overhead_gib=overhead_gib,
        kv_per_seq_gib=kv_per_seq_gib,
        total_layers=total_layers,
        host_ram_gib=host_ram_gib,
        enable_ram_offload=bool(enable_ram_offload),
    )

    # Apply RAM offload savings into VRAM budget when enabled, supported, and within 75% host RAM
    offload_applied = bool(
        enable_ram_offload
        and ram_offload["supported"] is True
        and ram_offload["fits_with_offload"] is True
        and (ram_offload["offload_gib"] or 0.0) > 0.0
    )

    resident_weights_gib = total_weights_gib
    extra_kv_pool_gib = 0.0
    if offload_applied:
        if ram_offload["mode"] in ("weight_layers", "cpu_offload_gb", "expert_tier"):
            resident_weights_gib = round(max(0.0, total_weights_gib - float(ram_offload["offload_gib"])), 2)
        elif ram_offload["mode"] == "kv_hicache":
            extra_kv_pool_gib = float(ram_offload["offload_gib"])

    fixed_gib = round(resident_weights_gib + overhead_gib, 2)
    kv_pool_gib = max(0.0, round(usable_vram_gib - fixed_gib, 2))
    effective_kv_pool_gib = round(kv_pool_gib + extra_kv_pool_gib, 2)

    denom = max(min_kv_denom, kv_per_seq_gib)
    raw_max = int(effective_kv_pool_gib // denom)
    fits_on_gpu = raw_max >= 1
    # llama-server's --ctx-size is a total shared KV pool (max 1M tokens); strata-poly caps batch slots at 16
    if eng == "polystrata":
        max_seq_cap = 16
    elif eng == "llama_cpp":
        max_seq_cap = max(1, min(32, 1048576 // max(2048, max_model_len)))
    else:
        max_seq_cap = 32
    recommended_seqs = max(1, min(max_seq_cap, raw_max))

    # Build per-tier comparison table (include L4/T4 for GGUF engines or when weights fit)
    tiers_to_report: list[str] = ["G4", "H100", "A100"]
    chain_upper = {str(g).strip().upper() for g in (gpu_chain or [])}
    include_mid_tiers = (
        eng in ("llama_cpp", "polystrata")
        or tier in ("L4", "T4")
        or bool(chain_upper & {"L4", "T4"})
        or (total_weights_gib + overhead_gib) < (GPU_TOTAL_VRAM_GIB["L4"] * gpu_mem_util)
    )
    if include_mid_tiers:
        tiers_to_report.extend(["L4", "T4"])

    base_fixed_no_offload = round(total_weights_gib + overhead_gib, 2)
    by_gpu: dict[str, int] = {}
    for g_tier in tiers_to_report:
        g_vram = GPU_TOTAL_VRAM_GIB[g_tier]
        g_usable = round(g_vram * gpu_mem_util, 2)
        g_pool = max(0.0, g_usable - base_fixed_no_offload)
        g_raw = int(g_pool // denom)
        if g_raw == 0 and enable_ram_offload:
            g_ram = host_ram_gib if g_tier == tier else _default_host_ram_gib(g_tier, high_mem=assume_high_mem)
            g_off = _compute_ram_offload(
                engine=eng,
                tier=g_tier,
                usable_vram_gib=g_usable,
                weights_gib=total_weights_gib,
                overhead_gib=overhead_gib,
                kv_per_seq_gib=kv_per_seq_gib,
                total_layers=total_layers,
                host_ram_gib=g_ram,
                enable_ram_offload=True,
            )
            if g_off["supported"] is True and g_off["fits_with_offload"] is True:
                g_raw = 1
        if estimate_source == "curated" and g_tier in ("G4", "H100", "A100"):
            by_gpu[g_tier] = max(1, min(max_seq_cap, g_raw))
        else:
            by_gpu[g_tier] = max(0, min(max_seq_cap, g_raw))

    used_by_recommended_gib = round(recommended_seqs * kv_per_seq_gib, 2)
    spare_gib = max(0.0, round(usable_vram_gib - fixed_gib - used_by_recommended_gib, 2))

    token_speed_estimate = _estimate_token_speed(
        engine=eng,
        tier=tier,
        weights_gib=total_weights_gib,
        active_param_ratio=active_param_ratio,
        is_moe=is_moe,
        ram_offload=ram_offload,
        enable_ram_offload=bool(enable_ram_offload),
        fits_on_gpu=fits_on_gpu,
    )

    return {
        "known": True,
        "estimate_source": estimate_source,
        "unknown_reason": None,
        "engine": eng,
        "gpu_tier": tier,
        "total_vram_gib": total_vram_gib,
        "usable_vram_gib": usable_vram_gib,
        "weights_gib": resident_weights_gib,
        "total_model_weights_gib": total_weights_gib,
        "overhead_gib": overhead_gib,
        "kv_pool_gib": kv_pool_gib,
        "kv_dtype_label": kv_label,
        "kv_per_session_gib": kv_per_seq_gib,
        "recommended_seqs": recommended_seqs,
        "used_kv_gib": used_by_recommended_gib,
        "spare_usable_gib": spare_gib,
        "fits_on_gpu": fits_on_gpu,
        "by_gpu": by_gpu,
        "ram_offload": ram_offload,
        "token_speed_estimate": token_speed_estimate,
    }
