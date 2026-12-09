import type { EngineId, GpuTier, LaunchFlagSpec } from "../types";

export const CONTEXT_PRESETS = [
  { label: "16K", value: 16384 },
  { label: "32K", value: 32768 },
  { label: "64K", value: 65536 },
  { label: "128K", value: 131072 },
  { label: "256K", value: 262144 },
];

export const ENGINE_OPTIONS: Array<{
  id: EngineId;
  title: string;
  subtitle: string;
  badge: string;
}> = [
  {
    id: "vllm",
    title: "vLLM",
    subtitle: "FP8 / Safetensors high-throughput OpenAI serving",
    badge: "FP8 / Safetensors",
  },
  {
    id: "sglang",
    title: "SGLang",
    subtitle: "RadixAttention prefix caching for FP8 / Safetensors",
    badge: "RadixAttention",
  },
  {
    id: "llama_cpp",
    title: "llama.cpp",
    subtitle: "Quantized GGUF weights with flexible GPU/RAM offload",
    badge: "GGUF",
  },
];

export const CURATED_GGUF_EXAMPLES: Array<{
  id: string;
  name: string;
  badge: string;
  summary: string;
  gated?: boolean;
}> = [
  {
    id: "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF",
    name: "Cold-Fusion 27B NEO-Coder",
    badge: "Recommended",
    summary:
      "Multi-step Cold-Fusion Heretic GGUF tuned for coding, reasoning, and agentic tool use (25 quants from Q4_K_M ~17 GiB to Q8_0).",
  },
  {
    id: "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
    name: "Qwen4 35B-A3B Heretic v2",
    badge: "Fast MoE",
    summary:
      "Multi-step Heretic v2 GGUF of Qwen4 35B MoE (3B active params) with Unsloth & GSQ-RCO quants and smooth GPU/RAM layer offload.",
  },
  {
    id: "bartowski/NousResearch_Arete-27B-GGUF",
    name: "Nous Arete 27B (GGUF)",
    badge: "Full SFT",
    summary:
      "Imatrix GGUF conversion of Nous Research's 1,202-step full SFT for coding & security research (26 quants; Q4_K_M ~16 GiB fits L4 24GB).",
  },
  {
    id: "orcarouter/Qwen3.8-27B-Uncensored-GGUF",
    name: "OrcaRouter 27B (GGUF)",
    badge: "HF Token Required",
    summary:
      "Gated OrcaRouter 27B GGUF for unrestricted coding and cybersecurity workflows (16 quants, ~15.7 GiB at Q4_K_M). Accept HF model page & set HF_TOKEN.",
    gated: true,
  },
];

export const HIGH_VRAM_GPU_SPECS: Array<{ tier: GpuTier; label: string }> = [
  { tier: "G4", label: "G4 (96GB)" },
  { tier: "H100", label: "H100 (80GB)" },
  { tier: "A100", label: "A100 (80GB)" },
];

export const ALL_GPU_SPECS: Array<{ tier: GpuTier; label: string }> = [
  ...HIGH_VRAM_GPU_SPECS,
  { tier: "L4", label: "L4 (24GB)" },
  { tier: "T4", label: "T4 (16GB)" },
];

// Matches backend/colab_engine.py defaults exactly
export const DEFAULT_EXTRA_VLLM_ARGS =
  "--gpu-memory-utilization 0.92 --max-num-batched-tokens 16384 --enable-chunked-prefill --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder";
export const DEFAULT_EXTRA_SGLANG_ARGS =
  "--mem-fraction-static 0.88 --reasoning-parser auto --tool-call-parser auto";
export const DEFAULT_EXTRA_LLAMA_ARGS =
  "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --n-gpu-layers 999";

const BOOL_FLAGS_BY_ENGINE: Record<EngineId, Set<string>> = {
  vllm: new Set([
    "--enable-chunked-prefill",
    "--no-enable-chunked-prefill",
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
    "--enforce-eager",
    "--enable-auto-tool-choice",
    "--trust-remote-code",
    "--disable-flashinfer-autotune",
  ]),
  sglang: new Set([
    "--enable-mixed-chunk",
    "--disable-radix-cache",
    "--disable-cuda-graph",
    "--enable-hierarchical-cache",
    "--trust-remote-code",
    "--ple-offload-embedding",
    "--no-ple-offload-embedding",
  ]),
  llama_cpp: new Set(["--jinja", "--cont-batching", "-cb", "--mlock", "--no-mmap", "--cpu-moe"]),
};

const LLAMA_FLAG_ALIASES: Record<string, string> = {
  "-ngl": "--n-gpu-layers",
  "-b": "--batch-size",
  "-ub": "--ubatch-size",
  "-fa": "--flash-attn",
  "-ctk": "--cache-type-k",
  "-ctv": "--cache-type-v",
  "-cb": "--cont-batching",
  "-t": "--threads",
};

interface ParsedExtraToken {
  flag: string;
  value: string | null;
}

function canonicalizeFlag(engine: EngineId, flag: string): string {
  if (engine === "llama_cpp" && LLAMA_FLAG_ALIASES[flag]) {
    return LLAMA_FLAG_ALIASES[flag];
  }
  return flag;
}

function parseExtraTokens(engine: EngineId, raw: string): ParsedExtraToken[] {
  const tokens = raw
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  const boolFlags = BOOL_FLAGS_BY_ENGINE[engine];
  const out: ParsedExtraToken[] = [];

  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (!tok.startsWith("-")) continue;
    if (tok.includes("=")) {
      const idx = tok.indexOf("=");
      const f = canonicalizeFlag(engine, tok.slice(0, idx));
      const v = tok.slice(idx + 1);
      out.push({ flag: f, value: v });
      continue;
    }
    const f = canonicalizeFlag(engine, tok);
    if (boolFlags.has(f) || boolFlags.has(tok)) {
      out.push({ flag: f, value: null });
      continue;
    }
    const next = tokens[i + 1];
    if (next !== undefined && (!next.startsWith("-") || /^-[0-9]+$/.test(next))) {
      out.push({ flag: f, value: next });
      i += 1;
    } else {
      out.push({ flag: f, value: "" });
    }
  }
  return out;
}

function serializeExtraTokens(items: ParsedExtraToken[]): string {
  const parts: string[] = [];
  for (const item of items) {
    parts.push(item.flag);
    if (item.value !== null && item.value !== "") {
      parts.push(item.value);
    }
  }
  return parts.join(" ");
}

export function getExtraFlagValue(engine: EngineId, raw: string, flag: string): string {
  const items = parseExtraTokens(engine, raw);
  const found = items.find((it) => it.flag === flag);
  return found?.value ?? "";
}

export function hasExtraBoolFlag(engine: EngineId, raw: string, flag: string): boolean {
  const items = parseExtraTokens(engine, raw);
  return items.some((it) => it.flag === flag);
}

export function updateExtraValueFlag(engine: EngineId, raw: string, flag: string, value: string): string {
  const trimmed = value.trim();
  const filtered = parseExtraTokens(engine, raw).filter((it) => it.flag !== flag);
  if (trimmed !== "") {
    filtered.push({ flag, value: trimmed });
  }
  return serializeExtraTokens(filtered);
}

export function updateExtraBoolFlag(
  engine: EngineId,
  raw: string,
  flag: string,
  enabled: boolean,
  oppositeFlag?: string
): string {
  const filtered = parseExtraTokens(engine, raw).filter(
    (it) => it.flag !== flag && (!oppositeFlag || it.flag !== oppositeFlag)
  );
  if (enabled) {
    filtered.push({ flag, value: null });
  }
  return serializeExtraTokens(filtered);
}

function mergeExtraFlagString(engine: EngineId, baseRaw: string, overrideRaw: string): string {
  const baseItems = parseExtraTokens(engine, baseRaw);
  const overItems = parseExtraTokens(engine, overrideRaw);
  if (overItems.length === 0) return serializeExtraTokens(baseItems);
  const overSet = new Set(overItems.map((it) => it.flag));
  const merged = baseItems.filter((it) => !overSet.has(it.flag));
  merged.push(...overItems);
  return serializeExtraTokens(merged);
}

export function buildGeneratedCommand({
  engine,
  model,
  ggufFile,
  servedName,
  maxLen,
  seqs,
  extraArgs,
  ramOffloadFlag,
}: {
  engine: EngineId;
  model: string;
  ggufFile: string;
  servedName: string;
  maxLen: number;
  seqs: number;
  extraArgs: string;
  ramOffloadFlag: string | null;
}): string {
  const cleanModel = model.trim() || "org/repo";
  const cleanAlias = servedName.trim() || "qwen3.8-27b";
  const mergedExtra = ramOffloadFlag
    ? mergeExtraFlagString(engine, extraArgs, ramOffloadFlag)
    : extraArgs.trim();
  const suffix = mergedExtra ? ` ${mergedExtra}` : "";

  if (engine === "sglang") {
    return `python3 -m sglang.launch_server --model-path ${cleanModel} --served-model-name ${cleanAlias} --context-length ${maxLen} --max-running-requests ${seqs}${suffix}`;
  }
  if (engine === "llama_cpp") {
    const filePart = ggufFile.trim() ? ` --hf-file ${ggufFile.trim()}` : "";
    const totalCtxSize = Math.min(1048576, maxLen * Math.max(1, seqs));
    return `llama-server --hf-repo ${cleanModel}${filePart} --alias ${cleanAlias} --ctx-size ${totalCtxSize} --parallel ${seqs}${suffix}`;
  }
  return `vllm serve ${cleanModel} --served-model-name ${cleanAlias} --max-model-len ${maxLen} --max-num-seqs ${seqs}${suffix}`;
}

export function formatTpsRange(low: number, high: number): string {
  const fmt = (n: number) => (n < 10 ? n.toFixed(1) : String(Math.round(n)));
  return `~${fmt(low)}–${fmt(high)} tok/s`;
}

export function formatFlagConstraint(spec: LaunchFlagSpec): string {
  if (spec.type === "bool") return "flag";
  if (spec.type === "enum" && spec.choices) return spec.choices.join(" | ");
  if ((spec.type === "int" || spec.type === "float") && spec.min != null && spec.max != null) {
    return `${spec.type} ${spec.min}..${spec.max}`;
  }
  return spec.type;
}
