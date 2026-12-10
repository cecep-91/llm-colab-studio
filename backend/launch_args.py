"""Strict zero-shell-injection launch argument validator and canonical argv builder.

Supports three engines:
- ``vllm`` (``vllm serve <org/repo> ...``)
- ``sglang`` (``python3 -m sglang.launch_server --model-path <org/repo> ...``)
- ``llama_cpp`` (``llama-server --hf-repo <org/repo> ...``)
- ``polystrata`` (``polystrata-server --hf-repo <org/repo> ...``)

Raw inputs are rejected BEFORE parsing if they contain any shell metacharacter,
quote, escape character, newline, tab, null byte, or control/non-ASCII character.
Only strictly allowlisted, typed flags are accepted and converted into a pure
``list[str]`` argv for ``subprocess.Popen(..., shell=False)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import re
from typing import Any

VALID_ENGINES: tuple[str, ...] = ("vllm", "sglang", "llama_cpp", "polystrata")
MAX_RAW_COMMAND_LEN = 4096

MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
SERVED_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,64}$")
GGUF_FILE_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,255}\.gguf$", re.IGNORECASE)
MODEL_SUBPATH_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,239}$")
_HF_URL_PREFIX = "https://huggingface.co/"
STRICT_INT_RE = re.compile(r"^-?[0-9]+$")
STRICT_FLOAT_RE = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?$")

# Checked in order so named control chars and multi-char operators produce specific errors.
_NAMED_CONTROL_CHARS: tuple[tuple[str, str], ...] = (
    ("\x00", "\\0"),
    ("\n", "\\n"),
    ("\r", "\\r"),
    ("\t", "\\t"),
)
_FORBIDDEN_MULTI_SEQS: tuple[str, ...] = ("&&", "||")
_FORBIDDEN_SINGLE_CHARS: tuple[str, ...] = (
    ";",
    "|",
    "`",
    "$",
    "(",
    ")",
    "{",
    "}",
    "<",
    ">",
    "\\",
    "'",
    '"',
    "&",
    "!",
    "*",
    "?",
    "~",
)

# Flags that are ALWAYS forbidden in both extra_args and full command editing.
ALWAYS_PROTECTED_FLAGS: frozenset[str] = frozenset(
    {
        "--host",
        "--port",
        "--api-key",
        "--model",
        "-m",
        "--chat-template",
        "--lora-modules",
    }
)


@dataclass(frozen=True, slots=True)
class FlagSpec:
    canonical: str
    value_type: str  # "bool" | "int" | "float" | "enum" | "model" | "gguf_file" | "served_name"
    aliases: tuple[str, ...] = ()
    min_value: int | float | None = None
    max_value: int | float | None = None
    choices: tuple[str, ...] | None = None
    managed: bool = False
    description: str = ""


VLLM_FLAG_SPECS: tuple[FlagSpec, ...] = (
    FlagSpec(
        "--served-model-name",
        "served_name",
        managed=True,
        description="OpenAI-compatible served model alias (2-64 safe chars).",
    ),
    FlagSpec(
        "--gpu-memory-utilization",
        "float",
        min_value=0.50,
        max_value=0.98,
        description="Fraction of GPU memory reserved by vLLM (0.50 to 0.98).",
    ),
    FlagSpec(
        "--max-model-len",
        "int",
        min_value=2048,
        max_value=1048576,
        managed=True,
        description="Maximum context window length in tokens (2048 to 1048576).",
    ),
    FlagSpec(
        "--max-num-seqs",
        "int",
        min_value=1,
        max_value=64,
        managed=True,
        description="Maximum number of concurrent sequences (1 to 64).",
    ),
    FlagSpec(
        "--max-num-batched-tokens",
        "int",
        min_value=512,
        max_value=131072,
        description="Maximum tokens batched per scheduling step (512 to 131072).",
    ),
    FlagSpec(
        "--enable-chunked-prefill",
        "bool",
        description="Enable chunked prefill scheduling.",
    ),
    FlagSpec(
        "--no-enable-chunked-prefill",
        "bool",
        description="Disable chunked prefill scheduling.",
    ),
    FlagSpec(
        "--enable-prefix-caching",
        "bool",
        description="Enable automatic prefix KV caching.",
    ),
    FlagSpec(
        "--no-enable-prefix-caching",
        "bool",
        description="Disable automatic prefix KV caching.",
    ),
    FlagSpec(
        "--kv-cache-dtype",
        "enum",
        choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"),
        description="KV cache data type (nvfp4 for Qwen4 on Hopper/Blackwell).",
    ),
    FlagSpec(
        "--quantization",
        "enum",
        choices=("fp8", "awq", "gptq", "awq_marlin", "gptq_marlin", "bitsandbytes"),
        description="Weight quantization method.",
    ),
    FlagSpec(
        "--dtype",
        "enum",
        choices=("auto", "bfloat16", "float16", "half"),
        description="Compute weight dtype.",
    ),
    FlagSpec(
        "--enforce-eager",
        "bool",
        description="Disable CUDA graphs and run PyTorch in eager mode.",
    ),
    FlagSpec(
        "--swap-space",
        "float",
        min_value=0.0,
        max_value=64.0,
        description="CPU swap space per GPU in GiB (0 to 64).",
    ),
    FlagSpec(
        "--cpu-offload-gb",
        "float",
        min_value=0.0,
        max_value=256.0,
        description="CPU RAM weight offload per GPU in GiB (0 to 256).",
    ),
    FlagSpec(
        "--enable-auto-tool-choice",
        "bool",
        description="Enable automatic OpenAI tool calling.",
    ),
    FlagSpec(
        "--tool-call-parser",
        "enum",
        choices=("qwen4", "qwen3_coder", "hermes", "llama3_json", "mistral", "deepseek_v3", "pythonic"),
        description="Tool call output parser.",
    ),
    FlagSpec(
        "--reasoning-parser",
        "enum",
        choices=("qwen4", "qwen3", "deepseek_r1", "granite"),
        description="Reasoning/thinking content parser.",
    ),
    FlagSpec(
        "--trust-remote-code",
        "bool",
        description="Allow custom model/tokenizer code from HuggingFace (required by Qwen4).",
    ),
    FlagSpec(
        "--disable-flashinfer-autotune",
        "bool",
        description="Skip FlashInfer kernel autotune at startup.",
    ),
    FlagSpec(
        "--tensor-parallel-size",
        "int",
        min_value=1,
        max_value=8,
        description="Tensor parallel GPU count (1 to 8).",
    ),
    FlagSpec(
        "--attention-backend",
        "enum",
        choices=("FLASH_ATTN", "FLASHINFER", "TRITON_ATTN", "XFORMERS"),
        description="Attention kernel implementation.",
    ),
    FlagSpec(
        "--mm-encoder-attn-backend",
        "enum",
        choices=("TORCH_SDPA", "FLASH_ATTN", "FLASHINFER", "TRITON_ATTN"),
        description="Vision/multimodal encoder attention backend (use TORCH_SDPA if FA2 PTX mismatches host CUDA driver).",
    ),
    FlagSpec(
        "--language-model-only",
        "bool",
        description="Skip vision/multimodal encoder and load only the language model backbone.",
    ),
)

SGLANG_FLAG_SPECS: tuple[FlagSpec, ...] = (
    FlagSpec(
        "--model-path",
        "model",
        managed=True,
        description="HuggingFace model repository in org/repo format.",
    ),
    FlagSpec(
        "--served-model-name",
        "served_name",
        managed=True,
        description="OpenAI-compatible served model alias (2-64 safe chars).",
    ),
    FlagSpec(
        "--context-length",
        "int",
        min_value=2048,
        max_value=1048576,
        managed=True,
        description="Maximum context window length in tokens (2048 to 1048576).",
    ),
    FlagSpec(
        "--max-running-requests",
        "int",
        min_value=1,
        max_value=64,
        managed=True,
        description="Maximum concurrent running requests (1 to 64).",
    ),
    FlagSpec(
        "--mem-fraction-static",
        "float",
        min_value=0.50,
        max_value=0.95,
        description="Fraction of GPU memory allocated to static weights + KV pool (0.50 to 0.95).",
    ),
    FlagSpec(
        "--kv-cache-dtype",
        "enum",
        choices=("auto", "fp8_e5m2", "fp8_e4m3", "bf16"),
        description="KV cache storage dtype.",
    ),
    FlagSpec(
        "--quantization",
        "enum",
        choices=("fp8", "awq", "gptq", "awq_marlin", "gptq_marlin", "bitsandbytes", "w8a8_fp8", "w8a8_int8"),
        description="Weight quantization method.",
    ),
    FlagSpec(
        "--dtype",
        "enum",
        choices=("auto", "bfloat16", "float16", "half"),
        description="Compute weight dtype.",
    ),
    FlagSpec(
        "--attention-backend",
        "enum",
        choices=("flashinfer", "fa3", "triton", "torch_native", "qsa"),
        description="SGLang attention kernel backend (omit for auto-selection).",
    ),
    FlagSpec(
        "--tool-call-parser",
        "enum",
        choices=("auto", "qwen4", "qwen3_coder", "qwen25", "llama3", "mistral", "deepseekv3", "pythonic"),
        description="Tool call output parser.",
    ),
    FlagSpec(
        "--reasoning-parser",
        "enum",
        choices=("auto", "qwen4", "qwen3", "qwen3-thinking", "deepseek-r1"),
        description="Reasoning/thinking content parser.",
    ),
    FlagSpec(
        "--trust-remote-code",
        "bool",
        description="Allow custom model/tokenizer code from HuggingFace (required by Qwen4).",
    ),
    FlagSpec(
        "--ple-offload-embedding",
        "bool",
        description="Offload Qwen4 PLE n-gram embedding table to host CPU RAM.",
    ),
    FlagSpec(
        "--no-ple-offload-embedding",
        "bool",
        description="Keep Qwen4 PLE n-gram embedding table resident in GPU VRAM.",
    ),
    FlagSpec(
        "--chunked-prefill-size",
        "int",
        min_value=512,
        max_value=65536,
        description="Maximum tokens per chunked prefill step (512 to 65536).",
    ),
    FlagSpec(
        "--tp-size",
        "int",
        min_value=1,
        max_value=8,
        description="Tensor parallel GPU count (1 to 8).",
    ),
    FlagSpec(
        "--enable-mixed-chunk",
        "bool",
        description="Mix prefill and decode batches in a single step.",
    ),
    FlagSpec(
        "--disable-radix-cache",
        "bool",
        description="Disable RadixAttention automatic prefix caching.",
    ),
    FlagSpec(
        "--disable-cuda-graph",
        "bool",
        description="Disable CUDA graph capture (legacy flag; auto-translated for SGLang 1.0+).",
    ),
    FlagSpec(
        "--disable-decode-cuda-graph",
        "bool",
        description="Disable decode CUDA graph capture (SGLang 1.0+).",
    ),
    FlagSpec(
        "--disable-prefill-cuda-graph",
        "bool",
        description="Disable prefill CUDA graph capture (SGLang 1.0+).",
    ),
    FlagSpec(
        "--schedule-policy",
        "enum",
        choices=("lpm", "fcfs", "random", "dfs-weight"),
        description="Request scheduling policy.",
    ),
    FlagSpec(
        "--enable-hierarchical-cache",
        "bool",
        description="Enable SGLang HiCache KV offloading to host CPU RAM.",
    ),
    FlagSpec(
        "--hicache-ratio",
        "float",
        min_value=1.0,
        max_value=8.0,
        description="Ratio of host RAM KV cache to GPU KV pool (1.0 to 8.0).",
    ),
    FlagSpec(
        "--hicache-size",
        "int",
        min_value=1,
        max_value=256,
        description="Host RAM size reserved for HiCache KV offload in GiB (1 to 256).",
    ),
)

LLAMA_CPP_FLAG_SPECS: tuple[FlagSpec, ...] = (
    FlagSpec(
        "--hf-repo",
        "model",
        aliases=("-hf",),
        managed=True,
        description="HuggingFace GGUF repository in org/repo format.",
    ),
    FlagSpec(
        "--hf-file",
        "gguf_file",
        aliases=("-hff",),
        managed=True,
        description="Specific .gguf file (or first shard) inside the HuggingFace repo.",
    ),
    FlagSpec(
        "--alias",
        "served_name",
        aliases=("-a",),
        managed=True,
        description="OpenAI-compatible served model alias (2-64 safe chars).",
    ),
    FlagSpec(
        "--ctx-size",
        "int",
        aliases=("-c",),
        min_value=2048,
        max_value=1048576,
        managed=True,
        description="Total shared KV context pool across all parallel slots in tokens (2048 to 1048576).",
    ),
    FlagSpec(
        "--parallel",
        "int",
        aliases=("-np",),
        min_value=1,
        max_value=32,
        managed=True,
        description="Number of concurrent decoding slots (1 to 32).",
    ),
    FlagSpec(
        "--n-gpu-layers",
        "int",
        aliases=("-ngl",),
        min_value=0,
        max_value=999,
        description="Number of transformer layers offloaded to GPU (0 to 999).",
    ),
    FlagSpec(
        "--batch-size",
        "int",
        aliases=("-b",),
        min_value=128,
        max_value=16384,
        description="Logical maximum prompt batch size (128 to 16384).",
    ),
    FlagSpec(
        "--ubatch-size",
        "int",
        aliases=("-ub",),
        min_value=64,
        max_value=8192,
        description="Physical micro-batch size (64 to 8192).",
    ),
    FlagSpec(
        "--flash-attn",
        "enum",
        aliases=("-fa",),
        choices=("on", "off", "auto"),
        description="FlashAttention mode.",
    ),
    FlagSpec(
        "--cache-type-k",
        "enum",
        aliases=("-ctk",),
        choices=("f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl"),
        description="KV cache quantization type for K.",
    ),
    FlagSpec(
        "--cache-type-v",
        "enum",
        aliases=("-ctv",),
        choices=("f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl"),
        description="KV cache quantization type for V.",
    ),
    FlagSpec(
        "--jinja",
        "bool",
        description="Enable Jinja chat template processing.",
    ),
    FlagSpec(
        "--reasoning-format",
        "enum",
        choices=("deepseek", "none", "auto"),
        description="Reasoning tag extraction format.",
    ),
    FlagSpec(
        "--reasoning-budget",
        "int",
        min_value=-1,
        max_value=32768,
        description="Maximum reasoning tokens (-1 for unlimited, 0 to disable, up to 32768).",
    ),
    FlagSpec(
        "--cont-batching",
        "bool",
        aliases=("-cb",),
        description="Enable continuous batching.",
    ),
    FlagSpec(
        "--mlock",
        "bool",
        description="Lock model memory pages in RAM.",
    ),
    FlagSpec(
        "--no-mmap",
        "bool",
        description="Disable memory-mapped model loading.",
    ),
    FlagSpec(
        "--threads",
        "int",
        aliases=("-t",),
        min_value=1,
        max_value=64,
        description="CPU worker thread count (1 to 64).",
    ),
    FlagSpec(
        "--temp",
        "float",
        min_value=0.0,
        max_value=2.0,
        description="Default sampling temperature (0.0 to 2.0).",
    ),
    FlagSpec(
        "--top-p",
        "float",
        min_value=0.0,
        max_value=1.0,
        description="Default nucleus sampling top-p (0.0 to 1.0).",
    ),
    FlagSpec(
        "--top-k",
        "int",
        min_value=0,
        max_value=200,
        description="Default top-k sampling limit (0 to 200).",
    ),
    FlagSpec(
        "--min-p",
        "float",
        min_value=0.0,
        max_value=1.0,
        description="Default min-p sampling threshold (0.0 to 1.0).",
    ),
    FlagSpec(
        "--repeat-penalty",
        "float",
        min_value=0.8,
        max_value=2.0,
        description="Default repetition penalty (0.8 to 2.0).",
    ),
    FlagSpec(
        "--cpu-moe",
        "bool",
        description="Keep all Mixture-of-Experts weights in host CPU RAM.",
    ),
    FlagSpec(
        "--n-cpu-moe",
        "int",
        min_value=0,
        max_value=256,
        description="Number of MoE layers kept in host CPU RAM (0 to 256).",
    ),
    FlagSpec(
        "--moe-cache-mib",
        "int",
        min_value=0,
        max_value=65536,
        description="GPU VRAM MiB reserved for hot MoE expert caching (0 to 65536).",
    ),
)

POLYSTRATA_FLAG_SPECS: tuple[FlagSpec, ...] = (
    FlagSpec(
        "--hf-repo",
        "model",
        managed=True,
        description="HuggingFace GGUF repository in org/repo format.",
    ),
    FlagSpec(
        "--hf-file",
        "gguf_file",
        managed=True,
        description="Specific .gguf file (or first shard) inside the HuggingFace repo.",
    ),
    FlagSpec(
        "--alias",
        "served_name",
        managed=True,
        description="OpenAI-compatible served model alias (2-64 safe chars).",
    ),
    FlagSpec(
        "--max-context",
        "int",
        aliases=("--ctx-size",),
        min_value=2048,
        max_value=1048576,
        managed=True,
        description="Context window length in tokens (2048 to 1048576).",
    ),
    FlagSpec(
        "--parallel",
        "int",
        min_value=1,
        max_value=16,
        managed=True,
        description="Number of concurrent decoding batch slots (1 to 16).",
    ),
    FlagSpec(
        "--kv",
        "enum",
        choices=("fp16", "q8_0", "q4_0", "nvfp4", "int8", "int8k", "fp8"),
        description="KV cache storage format (architecture-dependent; omit for model default).",
    ),
    FlagSpec(
        "--basinkv",
        "bool",
        description="Enable BasinKV sparse KV cache offload to host RAM.",
    ),
    FlagSpec(
        "--kv-resident",
        "int",
        min_value=0,
        max_value=1048576,
        description="Keep only N attention KV cells resident in GPU VRAM (0 = all resident).",
    ),
    FlagSpec(
        "--kv-whole",
        "bool",
        description="Allocate the entire KV cache up front in VRAM.",
    ),
    FlagSpec(
        "--ram-experts-mib",
        "int",
        min_value=-1,
        max_value=262144,
        description="Host RAM budget in MiB for cold MoE experts outside VRAM (-1 = hold all in RAM).",
    ),
    FlagSpec(
        "--vram-reserve-mib",
        "int",
        min_value=0,
        max_value=32768,
        description="VRAM headroom reserve in MiB kept free on GPU (0 to 32768).",
    ),
    FlagSpec(
        "--threads",
        "int",
        min_value=1,
        max_value=64,
        description="CPU worker threads for experts executing outside VRAM (1 to 64).",
    ),
    FlagSpec(
        "--tail-skip",
        "int",
        min_value=0,
        max_value=16,
        description="Skip low-weight tail cold experts outside VRAM (0 to 16).",
    ),
    FlagSpec(
        "--no-draft",
        "bool",
        description="Disable embedded MTP speculative draft guessing.",
    ),
    FlagSpec(
        "--no-graphs",
        "bool",
        description="Disable CUDA graph capture in strata-poly.",
    ),
    FlagSpec(
        "--no-gpu-experts",
        "bool",
        description="Keep routed MoE experts in host RAM / SSD instead of caching hot experts in VRAM.",
    ),
    FlagSpec(
        "--cold-lut",
        "bool",
        description="Enable T-MAC LUT repacking for cold CPU experts to reduce RAM footprint.",
    ),
    FlagSpec(
        "--lock-experts",
        "bool",
        description="Lock cold MoE experts in host RAM (mlock).",
    ),
    FlagSpec(
        "--ple-direct",
        "bool",
        description="Stream Qwen4 PLE n-gram embedding table directly instead of pinning in RAM.",
    ),
)

_CONFLICTING_FLAG_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "vllm": (
        ("--enable-chunked-prefill", "--no-enable-chunked-prefill"),
        ("--enable-prefix-caching", "--no-enable-prefix-caching"),
    ),
    "sglang": (
        ("--ple-offload-embedding", "--no-ple-offload-embedding"),
    ),
    "llama_cpp": (),
    "polystrata": (
        ("--kv-whole", "--kv-resident"),
    ),
}


def _build_flag_lookup(specs: tuple[FlagSpec, ...]) -> dict[str, FlagSpec]:
    lookup: dict[str, FlagSpec] = {}
    for spec in specs:
        lookup[spec.canonical] = spec
        for alias in spec.aliases:
            lookup[alias] = spec
    return lookup


_SPECS_BY_ENGINE: dict[str, tuple[FlagSpec, ...]] = {
    "vllm": VLLM_FLAG_SPECS,
    "sglang": SGLANG_FLAG_SPECS,
    "llama_cpp": LLAMA_CPP_FLAG_SPECS,
    "polystrata": POLYSTRATA_FLAG_SPECS,
}
_LOOKUP_BY_ENGINE: dict[str, dict[str, FlagSpec]] = {
    eng: _build_flag_lookup(specs) for eng, specs in _SPECS_BY_ENGINE.items()
}
_ALL_MANAGED_FLAGS: frozenset[str] = frozenset(
    name
    for specs in _SPECS_BY_ENGINE.values()
    for spec in specs
    if spec.managed
    for name in (spec.canonical, *spec.aliases)
)


def normalize_engine(engine: str) -> str:
    """Validate and normalize engine identifier to 'vllm', 'sglang', 'llama_cpp', or 'polystrata'."""
    if not isinstance(engine, str):
        raise ValueError("engine must be a string ('vllm', 'sglang', 'llama_cpp', or 'polystrata').")
    norm = engine.strip().lower()
    if norm not in VALID_ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}. Must be one of: {', '.join(VALID_ENGINES)}.")
    return norm


def assert_safe_raw_string(raw: str, *, field_name: str = "command") -> str:
    """Reject any shell metacharacter, quote, escape, or control/non-ASCII char BEFORE parsing."""
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string.")
    if len(raw) > MAX_RAW_COMMAND_LEN:
        raise ValueError(f"{field_name} exceeds maximum length of {MAX_RAW_COMMAND_LEN} characters.")

    for ch, label in _NAMED_CONTROL_CHARS:
        if ch in raw:
            raise ValueError(f"Forbidden control character '{label}' is not allowed in {field_name}.")

    for seq in _FORBIDDEN_MULTI_SEQS:
        if seq in raw:
            raise ValueError(f"Forbidden shell operator '{seq}' is not allowed in {field_name}.")

    for ch in _FORBIDDEN_SINGLE_CHARS:
        if ch in raw:
            raise ValueError(f"Forbidden character {ch!r} is not allowed in {field_name}.")

    for ch in raw:
        code = ord(ch)
        if code < 0x20 or code >= 0x7F:
            raise ValueError(
                f"Forbidden control or non-ASCII character (U+{code:04X}) is not allowed in {field_name}."
            )

    return raw


def _split_ascii_spaces(raw: str) -> list[str]:
    """Split a pre-validated safe ASCII string strictly on space characters (no shell parsing)."""
    return [tok for tok in raw.split(" ") if tok]


def validate_model_id(model_id: str) -> str:
    """Validate a HuggingFace repository ID strictly against org/repo."""
    assert_safe_raw_string(model_id, field_name="model")
    cleaned = model_id.strip()
    if (
        not MODEL_ID_RE.match(cleaned)
        or ".." in cleaned
        or cleaned.startswith("-")
        or "/-" in cleaned
    ):
        raise ValueError("model must match HuggingFace org/repo format (A-Z, a-z, 0-9, ., _, -).")
    org, repo = cleaned.split("/", 1)
    if org in (".", "..") or repo in (".", ".."):
        raise ValueError("model must match HuggingFace org/repo format ('.' and '..' segments are not allowed).")
    return cleaned


def validate_served_model_name(name: str) -> str:
    """Validate client-facing OpenAI served model alias."""
    assert_safe_raw_string(name, field_name="served_model_name")
    cleaned = name.strip()
    if not SERVED_NAME_RE.match(cleaned) or cleaned.startswith("-"):
        raise ValueError(
            "served_model_name must be 2-64 characters of A-Z, a-z, 0-9, ., _, - and cannot start with '-'."
        )
    return cleaned


def validate_gguf_file(filename: str) -> str:
    """Validate a relative GGUF filename within a HuggingFace repository."""
    assert_safe_raw_string(filename, field_name="gguf_file")
    cleaned = filename.strip()
    if (
        not cleaned
        or not GGUF_FILE_RE.match(cleaned)
        or cleaned.startswith("/")
        or cleaned.startswith("-")
        or ".." in cleaned
        or "//" in cleaned
    ):
        raise ValueError(
            "gguf_file must be a safe relative .gguf filename (no leading '/', '-', or '..')."
        )
    parts = cleaned.split("/")
    if any(p in ("", ".", "..") for p in parts) or parts[-1].lower() == ".gguf":
        raise ValueError("gguf_file contains an invalid path segment.")
    return cleaned


def validate_model_subpath(subpath: str) -> str:
    """Validate an optional safe relative subfolder or file path inside a HuggingFace repo."""
    assert_safe_raw_string(subpath, field_name="model_subpath")
    cleaned = subpath.strip().rstrip("/")
    if not cleaned:
        return ""
    if (
        not MODEL_SUBPATH_RE.match(cleaned)
        or cleaned.startswith("/")
        or cleaned.startswith("-")
        or ".." in cleaned
        or "//" in cleaned
    ):
        raise ValueError(
            "model_subpath must be a safe relative path (no leading '/', '-', '..', or spaces)."
        )
    parts = cleaned.split("/")
    if any(p in ("", ".", "..") or p.startswith("-") for p in parts):
        raise ValueError("model_subpath contains an invalid path segment.")
    return cleaned


def parse_hf_model_input(raw_input: str, explicit_subpath: str | None = None) -> tuple[str, str]:
    """Parse ``org/repo`` or a ``https://huggingface.co/org/repo(/tree|blob/main/<path>)`` URL.

    Explicit ``explicit_subpath``, when non-empty, overrides any subpath parsed from ``raw_input``.
    """
    assert_safe_raw_string(raw_input, field_name="model")
    cleaned = raw_input.strip().split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if cleaned.startswith(_HF_URL_PREFIX):
        cleaned = cleaned[len(_HF_URL_PREFIX):].strip("/")
    elif "://" in cleaned:
        raise ValueError("Only https://huggingface.co/ repository URLs or org/repo identifiers are supported.")

    parts = [p for p in cleaned.split("/") if p]
    derived_subpath = ""
    if len(parts) == 2:
        repo_candidate = f"{parts[0]}/{parts[1]}"
    elif len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        if parts[3] != "main":
            raise ValueError("Only the default 'main' branch is supported for HuggingFace paths.")
        repo_candidate = f"{parts[0]}/{parts[1]}"
        derived_subpath = "/".join(parts[4:])
    elif len(parts) > 2:
        raise ValueError(
            "Enter org/repo (with optional path in the Subfolder field) or a https://huggingface.co/org/repo/tree/main/<path> URL."
        )
    else:
        repo_candidate = cleaned

    clean_model = validate_model_id(repo_candidate)
    raw_sub = explicit_subpath.strip() if (explicit_subpath is not None and explicit_subpath.strip()) else derived_subpath
    clean_sub = validate_model_subpath(raw_sub) if raw_sub else ""
    return clean_model, clean_sub


def _parse_typed_value(spec: FlagSpec, raw_val: str, used_flag: str) -> tuple[Any, str]:
    if not raw_val:
        raise ValueError(f"Flag '{used_flag}' requires a non-empty value.")

    vtype = spec.value_type
    if vtype == "int":
        if not STRICT_INT_RE.match(raw_val):
            raise ValueError(f"Flag '{used_flag}' expects an integer value, got {raw_val!r}.")
        val_int = int(raw_val)
        assert spec.min_value is not None and spec.max_value is not None
        if not (int(spec.min_value) <= val_int <= int(spec.max_value)):
            raise ValueError(
                f"Flag '{used_flag}' must be between {int(spec.min_value)} and {int(spec.max_value)} (got {val_int})."
            )
        return val_int, str(val_int)

    if vtype == "float":
        if not STRICT_FLOAT_RE.match(raw_val):
            raise ValueError(f"Flag '{used_flag}' expects a decimal number, got {raw_val!r}.")
        val_f = float(raw_val)
        assert spec.min_value is not None and spec.max_value is not None
        if float(spec.min_value) >= 0.0 and raw_val.startswith("-"):
            raise ValueError(f"Flag '{used_flag}' cannot be negative (got {raw_val!r}).")
        if not math.isfinite(val_f) or not (float(spec.min_value) <= val_f <= float(spec.max_value)):
            raise ValueError(
                f"Flag '{used_flag}' must be between {spec.min_value:g} and {spec.max_value:g} (got {raw_val})."
            )
        canonical_str = f"{val_f:g}" if "." in f"{val_f:g}" else f"{val_f:.1f}"
        if len(raw_val) <= 12 and not raw_val.startswith("-0"):
            canonical_str = raw_val
        return val_f, canonical_str

    if vtype == "enum":
        assert spec.choices is not None
        if raw_val not in spec.choices:
            allowed = ", ".join(spec.choices)
            raise ValueError(f"Flag '{used_flag}' must be one of [{allowed}], got {raw_val!r}.")
        return raw_val, raw_val

    if vtype == "model":
        validated = validate_model_id(raw_val)
        return validated, validated

    if vtype == "gguf_file":
        validated = validate_gguf_file(raw_val)
        return validated, validated

    if vtype == "served_name":
        validated = validate_served_model_name(raw_val)
        return validated, validated

    raise ValueError(f"Unsupported flag type for '{used_flag}'.")


def _parse_flag_tokens(
    engine: str,
    tokens: list[str],
    *,
    allow_managed: bool,
) -> tuple[dict[str, Any], list[tuple[str, str | None]]]:
    """Parse and validate a list of CLI flag tokens for ``engine``.

    Returns ``(parsed_values_by_canonical_flag, extra_items)`` where each item in
    ``extra_items`` is ``(canonical_flag, canonical_value_str_or_None)``.
    """
    lookup = _LOOKUP_BY_ENGINE[engine]
    parsed_values: dict[str, Any] = {}
    extra_items: list[tuple[str, str | None]] = []
    seen_canonical: set[str] = set()

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not tok.startswith("-"):
            raise ValueError(f"Unexpected positional argument {tok!r}; only allowlisted flags are permitted.")

        if "=" in tok:
            flag_name, inline_val = tok.split("=", 1)
            has_inline = True
        else:
            flag_name, inline_val = tok, None
            has_inline = False

        if flag_name in ALWAYS_PROTECTED_FLAGS:
            if flag_name in ("--model", "-m"):
                hint = {
                    "vllm": "vllm serve <org/repo>",
                    "sglang": "--model-path <org/repo>",
                    "llama_cpp": "--hf-repo <org/repo> and --hf-file <file.gguf>",
                    "polystrata": "--hf-repo <org/repo> and --hf-file <file.gguf>",
                }[engine]
                raise ValueError(f"Protected flag '{flag_name}' is not allowed; specify a HuggingFace repo via {hint}.")
            raise ValueError(
                f"Protected flag '{flag_name}' is managed automatically by the runtime and cannot be overridden."
            )

        spec = lookup.get(flag_name)
        if spec is None:
            if flag_name in _ALL_MANAGED_FLAGS:
                raise ValueError(f"Flag '{flag_name}' is not valid for engine '{engine}'.")
            raise ValueError(f"Unknown or non-allowlisted flag '{flag_name}' for engine '{engine}'.")

        if spec.managed and not allow_managed:
            raise ValueError(
                f"Managed flag '{flag_name}' cannot be set in extra args; configure it in dedicated settings "
                "or the full launch command editor."
            )

        if spec.canonical in seen_canonical:
            raise ValueError(f"Duplicate flag '{spec.canonical}' is not allowed.")
        seen_canonical.add(spec.canonical)

        if spec.value_type == "bool":
            if has_inline:
                raise ValueError(f"Boolean flag '{flag_name}' does not take an '=value' argument.")
            parsed_values[spec.canonical] = True
            if not spec.managed:
                extra_items.append((spec.canonical, None))
            i += 1
            continue

        if has_inline:
            assert inline_val is not None
            raw_val = inline_val
            i += 1
        else:
            if i + 1 >= n:
                raise ValueError(f"Flag '{flag_name}' is missing its required value.")
            raw_val = tokens[i + 1]
            # Allow negative integers only for flags whose min_value < 0 (e.g. --reasoning-budget -1)
            if raw_val.startswith("-") and not (
                spec.value_type == "int"
                and spec.min_value is not None
                and spec.min_value < 0
                and STRICT_INT_RE.match(raw_val)
            ):
                raise ValueError(f"Flag '{flag_name}' requires a value before '{raw_val}'.")
            i += 2

        typed_val, canonical_val_str = _parse_typed_value(spec, raw_val, flag_name)
        parsed_values[spec.canonical] = typed_val
        if not spec.managed:
            extra_items.append((spec.canonical, canonical_val_str))

    for flag_a, flag_b in _CONFLICTING_FLAG_PAIRS.get(engine, ()):
        if flag_a in seen_canonical and flag_b in seen_canonical:
            raise ValueError(f"Conflicting flags '{flag_a}' and '{flag_b}' cannot be used together.")

    return parsed_values, extra_items


def _flatten_items(items: list[tuple[str, str | None]]) -> list[str]:
    argv: list[str] = []
    for flag, val in items:
        argv.append(flag)
        if val is not None:
            argv.append(val)
    return argv


def validate_extra_args(engine: str, raw_args: str) -> list[str]:
    """Validate an engine's extra arguments string and return canonical allowlisted argv tokens.

    Rejects all forbidden shell/escape/control characters, all protected flags
    (``--host``, ``--port``, ``--api-key``, ``--model``, ``-m``, ``--chat-template``,
    ``--lora-modules``), all managed flags (``--served-model-name``, ``--model-path``,
    ``--alias``, ``--hf-repo``, ``--hf-file``, ``--max-model-len``, ``--max-num-seqs``,
    ``--context-length``, ``--max-running-requests``, ``--ctx-size``, ``--parallel``),
    and any unknown or out-of-range option.
    """
    eng = normalize_engine(engine)
    assert_safe_raw_string(raw_args, field_name=f"extra_{eng}_args")
    tokens = _split_ascii_spaces(raw_args)
    if not tokens:
        return []
    _, extra_items = _parse_flag_tokens(eng, tokens, allow_managed=False)
    return _flatten_items(extra_items)


def extract_extra_arg_values(engine: str, raw_args: str) -> dict[str, Any]:
    """Validate ``raw_args`` and return a mapping of canonical flag -> typed Python value."""
    eng = normalize_engine(engine)
    assert_safe_raw_string(raw_args, field_name=f"extra_{eng}_args")
    tokens = _split_ascii_spaces(raw_args)
    if not tokens:
        return {}
    parsed, _ = _parse_flag_tokens(eng, tokens, allow_managed=False)
    return parsed


def merge_extra_args(engine: str, base_extra_args: str, override_extra_args: str) -> str:
    """Safely validate and merge ``override_extra_args`` onto ``base_extra_args``.

    Overlapping canonical flags (e.g. ``--n-gpu-layers``, ``--cpu-offload-gb``,
    ``--enable-hierarchical-cache``, ``--hicache-size``) are cleanly replaced
    without creating duplicate flags. Returns canonical space-joined string.
    """
    eng = normalize_engine(engine)
    assert_safe_raw_string(base_extra_args or "", field_name=f"extra_{eng}_args")
    assert_safe_raw_string(override_extra_args or "", field_name=f"override_{eng}_args")

    base_tokens = _split_ascii_spaces(base_extra_args or "")
    over_tokens = _split_ascii_spaces(override_extra_args or "")

    _, base_items = _parse_flag_tokens(eng, base_tokens, allow_managed=False) if base_tokens else ({}, [])
    _, over_items = _parse_flag_tokens(eng, over_tokens, allow_managed=False) if over_tokens else ({}, [])

    over_flags = {flag for flag, _ in over_items}
    merged: list[tuple[str, str | None]] = [
        (flag, val) for flag, val in base_items if flag not in over_flags
    ]
    merged.extend(over_items)
    # Re-validate the merged argv to enforce conflicting-pair checks.
    merged_argv = _flatten_items(merged)
    if merged_argv:
        _parse_flag_tokens(eng, merged_argv, allow_managed=False)
    return " ".join(merged_argv)


def llama_total_ctx_size(max_model_len: int, max_num_seqs: int) -> int:
    """Compute llama-server's total shared KV context pool across all parallel slots."""
    return min(1048576, max(2048, int(max_model_len) * max(1, int(max_num_seqs))))


def build_canonical_launch_argv(
    engine: str,
    model: str,
    served_model_name: str,
    max_model_len: int,
    max_num_seqs: int,
    extra_args: str = "",
    *,
    gguf_file: str | None = None,
    include_runtime_bind: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
    local_model_path: str | None = None,
) -> list[str]:
    """Build a strictly allowlisted launch argv list (zero shell execution).

    By default (``include_runtime_bind=False``), omits protected runtime flags
    (``--host``, ``--port``, ``--api-key``) so the output round-trips cleanly
    through ``parse_and_validate_full_command``.
    """
    eng = normalize_engine(engine)
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_model_name)
    clean_gguf = validate_gguf_file(gguf_file) if (gguf_file and str(gguf_file).strip()) else None

    if not isinstance(max_model_len, int) or isinstance(max_model_len, bool):
        raise ValueError("max_model_len must be an integer.")
    if not (2048 <= max_model_len <= 1048576):
        raise ValueError("max_model_len must be between 2048 and 1048576.")

    max_seqs_hi = 16 if eng == "polystrata" else (32 if eng == "llama_cpp" else 64)
    if not isinstance(max_num_seqs, int) or isinstance(max_num_seqs, bool):
        raise ValueError("max_num_seqs must be an integer.")
    if not (1 <= max_num_seqs <= max_seqs_hi):
        raise ValueError(f"max_num_seqs must be between 1 and {max_seqs_hi} for engine '{eng}'.")

    extra_tokens = validate_extra_args(eng, extra_args or "")

    if eng == "vllm":
        argv = [
            "vllm",
            "serve",
            clean_model,
            "--served-model-name",
            clean_alias,
            "--max-model-len",
            str(max_model_len),
            "--max-num-seqs",
            str(max_num_seqs),
        ]
        if include_runtime_bind:
            _validate_runtime_bind(host, port)
            argv.extend(["--host", host, "--port", str(port)])
        argv.extend(extra_tokens)
        return argv

    if eng == "sglang":
        argv = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            clean_model,
            "--served-model-name",
            clean_alias,
            "--context-length",
            str(max_model_len),
            "--max-running-requests",
            str(max_num_seqs),
        ]
        if include_runtime_bind:
            _validate_runtime_bind(host, port)
            argv.extend(["--host", host, "--port", str(port)])
        argv.extend(extra_tokens)
        return argv

    if eng == "polystrata":
        argv = ["polystrata-server"]
        if include_runtime_bind and local_model_path:
            clean_local = _validate_local_model_path(local_model_path)
            argv.extend(["--model", clean_local])
        else:
            argv.extend(["--hf-repo", clean_model])
            if clean_gguf:
                argv.extend(["--hf-file", clean_gguf])
        argv.extend(
            [
                "--alias",
                clean_alias,
                "--max-context",
                str(max_model_len),
                "--parallel",
                str(max_num_seqs),
            ]
        )
        if include_runtime_bind:
            _validate_runtime_bind(host, port)
            argv.extend(["--host", host, "--port", str(port)])
        argv.extend(extra_tokens)
        return argv

    # llama_cpp
    argv = ["llama-server"]
    if include_runtime_bind and local_model_path:
        clean_local = _validate_local_model_path(local_model_path)
        argv.extend(["-m", clean_local])
    else:
        argv.extend(["--hf-repo", clean_model])
        if clean_gguf:
            argv.extend(["--hf-file", clean_gguf])
    argv.extend(
        [
            "--alias",
            clean_alias,
            "--ctx-size",
            str(llama_total_ctx_size(max_model_len, max_num_seqs)),
            "--parallel",
            str(max_num_seqs),
        ]
    )
    if include_runtime_bind:
        _validate_runtime_bind(host, port)
        argv.extend(["--host", host, "--port", str(port)])
    argv.extend(extra_tokens)
    return argv


def build_canonical_launch_command(
    engine: str,
    model: str,
    served_model_name: str,
    max_model_len: int,
    max_num_seqs: int,
    extra_args: str = "",
    *,
    gguf_file: str | None = None,
) -> str:
    """Return the canonical space-separated launch command string for UI display/editing."""
    argv = build_canonical_launch_argv(
        engine=engine,
        model=model,
        served_model_name=served_model_name,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        extra_args=extra_args,
        gguf_file=gguf_file,
        include_runtime_bind=False,
    )
    return " ".join(argv)


def _validate_runtime_bind(host: str, port: int) -> None:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Runtime host binding is restricted to loopback (127.0.0.1 or localhost).")
    if not isinstance(port, int) or isinstance(port, bool) or not (1024 <= port <= 65535):
        raise ValueError("Runtime port must be an integer between 1024 and 65535.")


def _validate_local_model_path(path: str) -> str:
    assert_safe_raw_string(path, field_name="local_model_path")
    cleaned = path.strip()
    if (
        not cleaned.startswith(("/content/", "/tmp/"))
        or ".." in cleaned
        or "//" in cleaned
        or not cleaned.lower().endswith(".gguf")
    ):
        raise ValueError("local_model_path must be a safe .gguf path inside /content/ or /tmp/.")
    return cleaned


def parse_and_validate_full_command(
    raw_command: str,
    expected_engine: str | None = None,
) -> dict[str, Any]:
    """Strictly parse and validate a full launch command for vLLM, SGLang, llama.cpp, or PolyStrata.

    - Performs forbidden character/operator/control-char check BEFORE splitting.
    - Splits strictly on ASCII spaces (NO shell parsing).
    - Verifies binary prefix is strictly one of:
      * ``vllm serve <org/repo> ...``
      * ``python3 -m sglang.launch_server --model-path <org/repo> ...``
      * ``llama-server --hf-repo <org/repo> ...``
      * ``polystrata-server --hf-repo <org/repo> ...``
    - Rejects protected flags (``--host``, ``--port``, ``--api-key``, ``--model``, ``-m``,
      ``--chat-template``, ``--lora-modules``) and any non-allowlisted flag or out-of-range value.
    - Returns a structured dict suitable for persisting config fields + extra_args + canonical argv.
    """
    assert_safe_raw_string(raw_command, field_name="launch_command")
    tokens = _split_ascii_spaces(raw_command)
    if not tokens:
        raise ValueError("Launch command cannot be empty.")

    exp_eng = normalize_engine(expected_engine) if expected_engine is not None else None

    if tokens[0] == "vllm":
        if len(tokens) < 3 or tokens[1] != "serve":
            raise ValueError("vLLM command must start with 'vllm serve <org/repo>'.")
        engine = "vllm"
        if exp_eng and exp_eng != engine:
            raise ValueError(f"Expected a '{exp_eng}' command, but got 'vllm serve'.")
        model = validate_model_id(tokens[2])
        flag_tokens = tokens[3:]
        parsed, extra_items = _parse_flag_tokens(engine, flag_tokens, allow_managed=True)
        extra_argv = _flatten_items(extra_items)

        served_name: str | None = parsed.get("--served-model-name")
        max_model_len: int | None = parsed.get("--max-model-len")
        max_num_seqs: int | None = parsed.get("--max-num-seqs")
        gguf_file: str | None = None

        argv = ["vllm", "serve", model]
        if served_name is not None:
            argv.extend(["--served-model-name", served_name])
        if max_model_len is not None:
            argv.extend(["--max-model-len", str(max_model_len)])
        if max_num_seqs is not None:
            argv.extend(["--max-num-seqs", str(max_num_seqs)])
        argv.extend(extra_argv)

    elif tokens[0] == "python3":
        if len(tokens) < 4 or tokens[1] != "-m" or tokens[2] != "sglang.launch_server":
            raise ValueError(
                "SGLang command must start with 'python3 -m sglang.launch_server --model-path <org/repo>'."
            )
        engine = "sglang"
        if exp_eng and exp_eng != engine:
            raise ValueError(f"Expected a '{exp_eng}' command, but got 'python3 -m sglang.launch_server'.")
        flag_tokens = tokens[3:]
        parsed, extra_items = _parse_flag_tokens(engine, flag_tokens, allow_managed=True)
        extra_argv = _flatten_items(extra_items)

        model_val = parsed.get("--model-path")
        if not model_val:
            raise ValueError("SGLang command must include '--model-path <org/repo>'.")
        model = str(model_val)
        gguf_file = None
        served_name = parsed.get("--served-model-name")
        max_model_len = parsed.get("--context-length")
        max_num_seqs = parsed.get("--max-running-requests")

        argv = ["python3", "-m", "sglang.launch_server", "--model-path", model]
        if served_name is not None:
            argv.extend(["--served-model-name", served_name])
        if max_model_len is not None:
            argv.extend(["--context-length", str(max_model_len)])
        if max_num_seqs is not None:
            argv.extend(["--max-running-requests", str(max_num_seqs)])
        argv.extend(extra_argv)

    elif tokens[0] == "llama-server":
        engine = "llama_cpp"
        if exp_eng and exp_eng != engine:
            raise ValueError(f"Expected a '{exp_eng}' command, but got 'llama-server'.")
        flag_tokens = tokens[1:]
        parsed, extra_items = _parse_flag_tokens(engine, flag_tokens, allow_managed=True)
        extra_argv = _flatten_items(extra_items)

        model_val = parsed.get("--hf-repo")
        if not model_val:
            raise ValueError("llama-server command must include '--hf-repo <org/repo>'.")
        model = str(model_val)
        gguf_file = parsed.get("--hf-file")
        served_name = parsed.get("--alias")
        raw_ctx_size = parsed.get("--ctx-size")
        max_num_seqs = parsed.get("--parallel")
        if raw_ctx_size is not None:
            slots = max(1, int(max_num_seqs)) if max_num_seqs is not None else 1
            per_slot_len = int(raw_ctx_size) // slots
            if per_slot_len < 2048:
                raise ValueError(
                    f"--ctx-size ({raw_ctx_size}) divided by --parallel ({slots}) yields {per_slot_len} "
                    "tokens per slot, which is below the minimum 2048."
                )
            max_model_len = per_slot_len
        else:
            max_model_len = None

        argv = ["llama-server", "--hf-repo", model]
        if gguf_file is not None:
            argv.extend(["--hf-file", gguf_file])
        if served_name is not None:
            argv.extend(["--alias", served_name])
        if raw_ctx_size is not None:
            argv.extend(["--ctx-size", str(raw_ctx_size)])
        if max_num_seqs is not None:
            argv.extend(["--parallel", str(max_num_seqs)])
        argv.extend(extra_argv)

    elif tokens[0] == "polystrata-server":
        engine = "polystrata"
        if exp_eng and exp_eng != engine:
            raise ValueError(f"Expected a '{exp_eng}' command, but got 'polystrata-server'.")
        flag_tokens = tokens[1:]
        parsed, extra_items = _parse_flag_tokens(engine, flag_tokens, allow_managed=True)
        extra_argv = _flatten_items(extra_items)

        model_val = parsed.get("--hf-repo")
        if not model_val:
            raise ValueError("polystrata-server command must include '--hf-repo <org/repo>'.")
        model = str(model_val)
        gguf_file = parsed.get("--hf-file")
        served_name = parsed.get("--alias")
        max_model_len = parsed.get("--max-context")
        max_num_seqs = parsed.get("--parallel")

        argv = ["polystrata-server", "--hf-repo", model]
        if gguf_file is not None:
            argv.extend(["--hf-file", gguf_file])
        if served_name is not None:
            argv.extend(["--alias", served_name])
        if max_model_len is not None:
            argv.extend(["--max-context", str(max_model_len)])
        if max_num_seqs is not None:
            argv.extend(["--parallel", str(max_num_seqs)])
        argv.extend(extra_argv)

    else:
        raise ValueError(
            f"Unsupported launch binary {tokens[0]!r}. Command must start with "
            "'vllm serve <org/repo>', 'python3 -m sglang.launch_server --model-path <org/repo>', "
            "'llama-server --hf-repo <org/repo>', or 'polystrata-server --hf-repo <org/repo>'."
        )

    return {
        "valid": True,
        "engine": engine,
        "model": model,
        "gguf_file": gguf_file,
        "served_model_name": served_name,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "extra_args": " ".join(extra_argv),
        "extra_argv": extra_argv,
        "argv": argv,
        "canonical_command": " ".join(argv),
    }


def _spec_to_dict(spec: FlagSpec) -> dict[str, Any]:
    return {
        "flag": spec.canonical,
        "aliases": list(spec.aliases),
        "type": spec.value_type,
        "min": spec.min_value,
        "max": spec.max_value,
        "choices": list(spec.choices) if spec.choices is not None else None,
        "managed": spec.managed,
        "description": spec.description,
    }


@lru_cache(maxsize=1)
def get_allowed_args_schema() -> dict[str, Any]:
    """Return a JSON-serializable schema of all allowlisted flags, bounds, and forbidden rules."""
    protected_sorted = sorted(ALWAYS_PROTECTED_FLAGS)
    return {
        "engines": {
            "vllm": {
                "binary": ["vllm", "serve"],
                "flags": [_spec_to_dict(s) for s in VLLM_FLAG_SPECS],
                "managed_flags": [s.canonical for s in VLLM_FLAG_SPECS if s.managed],
                "protected_flags": protected_sorted,
            },
            "sglang": {
                "binary": ["python3", "-m", "sglang.launch_server"],
                "flags": [_spec_to_dict(s) for s in SGLANG_FLAG_SPECS],
                "managed_flags": [s.canonical for s in SGLANG_FLAG_SPECS if s.managed],
                "protected_flags": protected_sorted,
            },
            "llama_cpp": {
                "binary": ["llama-server"],
                "flags": [_spec_to_dict(s) for s in LLAMA_CPP_FLAG_SPECS],
                "managed_flags": [s.canonical for s in LLAMA_CPP_FLAG_SPECS if s.managed],
                "protected_flags": protected_sorted,
            },
            "polystrata": {
                "binary": ["polystrata-server"],
                "flags": [_spec_to_dict(s) for s in POLYSTRATA_FLAG_SPECS],
                "managed_flags": [s.canonical for s in POLYSTRATA_FLAG_SPECS if s.managed],
                "protected_flags": protected_sorted,
            },
        },
        "protected_flags": protected_sorted,
        "forbidden_operators": list(_FORBIDDEN_MULTI_SEQS) + list(_FORBIDDEN_SINGLE_CHARS),
    }
