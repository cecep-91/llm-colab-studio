import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Calculator,
  Check,
  ChevronDown,
  ChevronUp,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  Link2,
  Loader2,
  Lock,
  RotateCcw,
  Save,
  Search,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
} from "lucide-react";
import type {
  AppSnapshot,
  ConcurrencyResult,
  EngineId,
  GgufQuantOption,
  GpuTier,
  LaunchCommandSchema,
  LaunchCommandValidateResponse,
  LaunchFlagSpec,
  ModelInspectResponse,
  ModelInspection,
  ParsedLaunchCommand,
} from "../types";
import { apiRequest } from "../lib/api";
import { ColabOAuthDialog } from "./ColabSecurityTab";
import {
  ActionTooltip,
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Input,
  Label,
  Switch,
} from "./ui";

const CONTEXT_PRESETS = [
  { label: "16K", value: 16384 },
  { label: "32K", value: 32768 },
  { label: "64K", value: 65536 },
  { label: "128K", value: 131072 },
  { label: "256K", value: 262144 },
];

const ENGINE_OPTIONS: Array<{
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

const CURATED_GGUF_EXAMPLES: Array<{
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
    summary: "Multi-step Cold-Fusion Heretic GGUF tuned for coding, reasoning, and agentic tool use (25 quants from Q4_K_M ~17 GiB to Q8_0).",
  },
  {
    id: "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
    name: "Qwen4 35B-A3B Heretic v2",
    badge: "Fast MoE",
    summary: "Multi-step Heretic v2 GGUF of Qwen4 35B MoE (3B active params) with Unsloth & GSQ-RCO quants and smooth GPU/RAM layer offload.",
  },
  {
    id: "bartowski/NousResearch_Arete-27B-GGUF",
    name: "Nous Arete 27B (GGUF)",
    badge: "Full SFT",
    summary: "Imatrix GGUF conversion of Nous Research's 1,202-step full SFT for coding & security research (26 quants; Q4_K_M ~16 GiB fits L4 24GB).",
  },
  {
    id: "orcarouter/Qwen3.8-27B-Uncensored-GGUF",
    name: "OrcaRouter 27B (GGUF)",
    badge: "HF Token Required",
    summary: "Gated OrcaRouter 27B GGUF for unrestricted coding and cybersecurity workflows (16 quants, ~15.7 GiB at Q4_K_M). Accept HF model page & set HF_TOKEN.",
    gated: true,
  },
];

const HIGH_VRAM_GPU_SPECS: Array<{ tier: GpuTier; label: string }> = [
  { tier: "G4", label: "G4 (96GB)" },
  { tier: "H100", label: "H100 (80GB)" },
  { tier: "A100", label: "A100 (80GB)" },
];

const ALL_GPU_SPECS: Array<{ tier: GpuTier; label: string }> = [
  ...HIGH_VRAM_GPU_SPECS,
  { tier: "L4", label: "L4 (24GB)" },
  { tier: "T4", label: "T4 (16GB)" },
];

const DEFAULT_EXTRA_VLLM_ARGS =
  "--gpu-memory-utilization 0.92 --kv-cache-dtype auto --enable-chunked-prefill --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3";
const DEFAULT_EXTRA_SGLANG_ARGS =
  "--mem-fraction-static 0.88 --reasoning-parser auto --tool-call-parser auto";
const DEFAULT_EXTRA_LLAMA_ARGS =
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

function getExtraFlagValue(engine: EngineId, raw: string, flag: string): string {
  const items = parseExtraTokens(engine, raw);
  const found = items.find((it) => it.flag === flag);
  return found?.value ?? "";
}

function hasExtraBoolFlag(engine: EngineId, raw: string, flag: string): boolean {
  const items = parseExtraTokens(engine, raw);
  return items.some((it) => it.flag === flag);
}

function updateExtraValueFlag(engine: EngineId, raw: string, flag: string, value: string): string {
  const trimmed = value.trim();
  const filtered = parseExtraTokens(engine, raw).filter((it) => it.flag !== flag);
  if (trimmed !== "") {
    filtered.push({ flag, value: trimmed });
  }
  return serializeExtraTokens(filtered);
}

function updateExtraBoolFlag(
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

function buildGeneratedCommand({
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
    return `llama-server --hf-repo ${cleanModel}${filePart} --alias ${cleanAlias} --ctx-size ${maxLen} --parallel ${seqs}${suffix}`;
  }
  return `vllm serve ${cleanModel} --served-model-name ${cleanAlias} --max-model-len ${maxLen} --max-num-seqs ${seqs}${suffix}`;
}

function formatTierBadge(
  tier: string,
  canLaunch: boolean,
  connected: boolean
): { label: string; variant: "success" | "warning" | "outline" | "default" } {
  const norm = (tier || "").toUpperCase();
  if (!connected || norm === "UNLINKED") {
    return { label: "Not Connected", variant: "outline" };
  }
  if (norm === "PRO_PLUS") {
    return { label: "Colab Pro+", variant: canLaunch ? "success" : "warning" };
  }
  if (norm === "PRO") {
    return { label: "Colab Pro", variant: canLaunch ? "success" : "warning" };
  }
  if (norm === "PAID" || norm === "PAYG") {
    return { label: "Colab Paid", variant: canLaunch ? "success" : "warning" };
  }
  if (norm === "FREE") {
    return { label: "Colab Free", variant: "warning" };
  }
  return { label: canLaunch ? "Connected" : "Checking Tier...", variant: canLaunch ? "default" : "outline" };
}

function formatTpsRange(low: number, high: number): string {
  const fmt = (n: number) => (n < 10 ? n.toFixed(1) : String(Math.round(n)));
  return `~${fmt(low)}–${fmt(high)} tok/s`;
}

function formatFlagConstraint(spec: LaunchFlagSpec): string {
  if (spec.type === "bool") return "flag";
  if (spec.type === "enum" && spec.choices) return spec.choices.join(" | ");
  if ((spec.type === "int" || spec.type === "float") && spec.min != null && spec.max != null) {
    return `${spec.type} ${spec.min}..${spec.max}`;
  }
  return spec.type;
}

const selectClassName =
  "flex h-9 w-full rounded-lg border border-input bg-background px-2.5 py-1.5 text-xs text-foreground shadow-2xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50";

export function ModelScalingTab({
  snapshot,
  onSaved,
  onRestartEngine,
  onToast,
}: {
  snapshot: AppSnapshot;
  onSaved: () => void;
  onRestartEngine: () => void;
  onToast: (msg: string) => void;
}) {
  const { config, curated_models, state } = snapshot;
  const connectedEmail = state.account.email || "";
  const gpuAvail = state.gpu_availability;
  const canLaunch = Boolean(gpuAvail?.can_launch);
  const hasLiveSession = state.sessions.length > 0;
  const canApplyLive = canLaunch && hasLiveSession;
  const costGuard = state.cost_guard;
  const detectedRamGib = state.remote.vm?.ram_total_gib ?? null;
  const liveGpuName = state.remote.gpu?.name ?? state.sessions[0]?.hardware ?? "";
  const liveVramMib = state.remote.gpu?.mem_total_mib ?? null;

  const [oauthOpen, setOauthOpen] = useState(false);

  // Core engine & model state
  const [engine, setEngine] = useState<EngineId>(config.engine || "vllm");
  const [model, setModel] = useState(config.model);
  const [ggufFile, setGgufFile] = useState(config.gguf_file || "");
  const [ggufQuant, setGgufQuant] = useState(config.gguf_quant || "");
  const [servedName, setServedName] = useState(config.served_model_name);
  const [maxLen, setMaxLen] = useState(config.max_model_len);
  const [autoConcurrency, setAutoConcurrency] = useState(config.auto_concurrency);
  const [manualSeqs, setManualSeqs] = useState(config.max_num_seqs);
  const [enableRamOffload, setEnableRamOffload] = useState(Boolean(config.enable_ram_offload));
  const [gpuChain, setGpuChain] = useState<GpuTier[]>(() => {
    const valid = (config.gpu_chain || ["G4", "H100", "A100"]).filter((g): g is GpuTier =>
      ["G4", "H100", "A100", "L4", "T4"].includes(g)
    );
    return valid.length > 0 ? valid : ["G4", "H100", "A100"];
  });

  // Engine extra args state
  const [extraVllmArgs, setExtraVllmArgs] = useState(config.extra_vllm_args ?? DEFAULT_EXTRA_VLLM_ARGS);
  const [extraSglangArgs, setExtraSglangArgs] = useState(
    config.extra_sglang_args ?? DEFAULT_EXTRA_SGLANG_ARGS
  );
  const [extraLlamaArgs, setExtraLlamaArgs] = useState(config.extra_llama_args ?? DEFAULT_EXTRA_LLAMA_ARGS);

  // HF model verification state
  const [modelMeta, setModelMeta] = useState<ModelInspection | null>(config.model_meta ?? null);
  const [inspecting, setInspecting] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);

  // Automation & Cost Guard state
  const [autostart, setAutostart] = useState(config.autostart);
  const [autoPing, setAutoPing] = useState(config.auto_ping_enabled);
  const [autoStopFloor, setAutoStopFloor] = useState(config.auto_stop_on_floor);
  const [minCuFloor, setMinCuFloor] = useState(config.min_cu_floor);
  const [idleStopEnabled, setIdleStopEnabled] = useState(Boolean(config.idle_stop_enabled));
  const [idleStopMinutes, setIdleStopMinutes] = useState(config.idle_stop_minutes ?? 30);
  const [maxSessionHours, setMaxSessionHours] = useState(config.max_session_hours ?? 0);
  const [maxSessionCuSpend, setMaxSessionCuSpend] = useState(config.max_session_cu_spend ?? 0);

  // Dynamic concurrency preview
  const [preview, setPreview] = useState<ConcurrencyResult>(snapshot.concurrency);
  const [saving, setSaving] = useState(false);

  // Collapsible Advanced Configurator & Safe Launch Command Editor state
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [flagsRefOpen, setFlagsRefOpen] = useState(false);
  const [schema, setSchema] = useState<LaunchCommandSchema | null>(snapshot.allowed_launch_args ?? null);
  const [schemaLoading, setSchemaLoading] = useState(false);
  const schemaFetchStartedRef = useRef(false);
  const [commandDirty, setCommandDirty] = useState(false);
  const [launchCommandText, setLaunchCommandText] = useState(snapshot.launch_command_preview || "");
  const [commandValidating, setCommandValidating] = useState(false);
  const [commandStatus, setCommandStatus] = useState<"idle" | "unvalidated" | "valid" | "invalid">("idle");
  const [commandError, setCommandError] = useState<string | null>(null);

  const launchBlockReason =
    gpuAvail?.reason ||
    (engine === "llama_cpp"
      ? "Requires a Google Colab account with eligible GPU access."
      : "Requires a Google Colab account with G4, H100, or A100 GPU access (80GB+ VRAM).");

  const tierBadge = formatTierBadge(
    gpuAvail?.subscription_tier || "UNLINKED",
    canLaunch,
    Boolean(connectedEmail)
  );

  // Only treat modelMeta as active when it matches the currently entered repo ID
  const activeModelMeta = useMemo(() => {
    if (!modelMeta) return null;
    if (modelMeta.model_id.trim().toLowerCase() !== model.trim().toLowerCase()) {
      return null;
    }
    return modelMeta;
  }, [modelMeta, model]);

  const activeExtraArgs =
    engine === "sglang" ? extraSglangArgs : engine === "llama_cpp" ? extraLlamaArgs : extraVllmArgs;

  const kvDtypeForPreview = useMemo(() => {
    if (engine === "llama_cpp") {
      const ctk = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-k") || "f16";
      const ctv = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-v") || "f16";
      return `${ctk}/${ctv}`;
    }
    if (engine === "sglang") {
      return getExtraFlagValue("sglang", extraSglangArgs, "--kv-cache-dtype") || "auto";
    }
    return getExtraFlagValue("vllm", extraVllmArgs, "--kv-cache-dtype") || "auto";
  }, [engine, extraLlamaArgs, extraSglangArgs, extraVllmArgs]);

  const gpuMemUtilForPreview = useMemo(() => {
    if (engine === "sglang") {
      const raw = Number(getExtraFlagValue("sglang", extraSglangArgs, "--mem-fraction-static"));
      return Number.isFinite(raw) && raw >= 0.5 && raw <= 0.95 ? raw : 0.88;
    }
    if (engine === "vllm") {
      const raw = Number(getExtraFlagValue("vllm", extraVllmArgs, "--gpu-memory-utilization"));
      return Number.isFinite(raw) && raw >= 0.5 && raw <= 0.98 ? raw : 0.92;
    }
    return 0.92;
  }, [engine, extraSglangArgs, extraVllmArgs]);

  // Refs for stable access inside async callbacks without cancelling in-flight requests
  const activeModelMetaRef = useRef<ModelInspection | null>(activeModelMeta);
  activeModelMetaRef.current = activeModelMeta;
  const autoConcurrencyRef = useRef<boolean>(autoConcurrency);
  autoConcurrencyRef.current = autoConcurrency;

  const modelMetaKey = activeModelMeta
    ? `${activeModelMeta.model_id}|${activeModelMeta.verified}|${activeModelMeta.weights_gib ?? ""}|${activeModelMeta.selected_gguf_quant ?? ""}|${activeModelMeta.arch_known}`
    : "";
  const gpuChainKey = gpuChain.join(",");
  const lastPreviewReqKeyRef = useRef<string>("");

  // Debounced dynamic VRAM & concurrency recalculation (strictly primitive deps -> zero runaway loops)
  useEffect(() => {
    const cleanModel = model.trim();
    if (!cleanModel) return;

    const reqKey = JSON.stringify({
      engine,
      model: cleanModel,
      ggufQuant,
      maxLen,
      kvDtypeForPreview,
      gpuMemUtilForPreview,
      enableRamOffload,
      gpuChainKey,
      modelMetaKey,
      detectedRamGib,
      liveGpuName,
      liveVramMib,
    });
    if (reqKey === lastPreviewReqKeyRef.current) return;

    let cancelled = false;
    const timer = window.setTimeout(() => {
      const payload: Record<string, unknown> = {
        engine,
        model: cleanModel,
        max_model_len: maxLen,
        gguf_quant: engine === "llama_cpp" ? ggufQuant || undefined : undefined,
        kv_cache_dtype: kvDtypeForPreview,
        gpu_mem_util: gpuMemUtilForPreview,
        enable_ram_offload: enableRamOffload,
        gpu_chain: gpuChainKey ? gpuChainKey.split(",") : ["G4", "H100", "A100"],
        model_meta: activeModelMetaRef.current,
      };
      apiRequest<ConcurrencyResult>("/api/concurrency/preview", {
        method: "POST",
        body: JSON.stringify(payload),
      })
        .then((res) => {
          if (cancelled) return;
          lastPreviewReqKeyRef.current = reqKey;
          setPreview(res);
          if (res.known && res.recommended_seqs != null && autoConcurrencyRef.current) {
            setManualSeqs(res.recommended_seqs);
          }
        })
        .catch(() => {
          // Keep previous preview silently on transient errors
        });
    }, 250);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    engine,
    model,
    ggufQuant,
    maxLen,
    kvDtypeForPreview,
    gpuMemUtilForPreview,
    enableRamOffload,
    gpuChainKey,
    modelMetaKey,
    detectedRamGib,
    liveGpuName,
    liveVramMib,
  ]);

  // Lazily fetch Allowed Flags Schema ONCE from GET /api/launch-command/schema when Advanced Configurator opens
  useEffect(() => {
    if (!advancedOpen || schemaFetchStartedRef.current) return;
    schemaFetchStartedRef.current = true;
    setSchemaLoading(true);
    apiRequest<LaunchCommandSchema>("/api/launch-command/schema")
      .then((res) => {
        setSchema(res);
      })
      .catch(() => {
        schemaFetchStartedRef.current = false;
      })
      .finally(() => {
        setSchemaLoading(false);
      });
  }, [advancedOpen]);

  const maxSeqsLimit = engine === "llama_cpp" ? 32 : 64;
  const isPreviewKnown = preview.known !== false;
  const effectiveSeqs =
    isPreviewKnown && autoConcurrency && preview.recommended_seqs != null
      ? preview.recommended_seqs
      : Math.max(1, Math.min(maxSeqsLimit, manualSeqs));

  const appliedRamOffloadFlag =
    enableRamOffload &&
    preview.ram_offload?.supported === true &&
    preview.ram_offload.fits_with_offload === true &&
    preview.ram_offload.recommended_flag
      ? preview.ram_offload.recommended_flag
      : null;

  const generatedCommand = useMemo(
    () =>
      buildGeneratedCommand({
        engine,
        model,
        ggufFile,
        servedName,
        maxLen,
        seqs: effectiveSeqs,
        extraArgs: activeExtraArgs,
        ramOffloadFlag: appliedRamOffloadFlag,
      }),
    [engine, model, ggufFile, servedName, maxLen, effectiveSeqs, activeExtraArgs, appliedRamOffloadFlag]
  );

  // Keep textarea synchronized with structured settings unless user has manually edited the command
  useEffect(() => {
    if (!commandDirty) {
      setLaunchCommandText(generatedCommand);
    }
  }, [generatedCommand, commandDirty]);

  // VRAM bar math (only rendered when isPreviewKnown === true)
  const weightsGib = preview.weights_gib ?? 0;
  const overheadGib = preview.overhead_gib ?? 0;
  const kvPoolGib = preview.kv_pool_gib ?? 0;
  const kvPerSessionGib = preview.kv_per_session_gib ?? 0;
  const totalBarBase = Math.max(preview.usable_vram_gib, 1);
  const weightsPct = Math.min(100, (weightsGib / totalBarBase) * 100);
  const overheadPct = Math.min(100 - weightsPct, (overheadGib / totalBarBase) * 100);
  const kvUsedGib = +(effectiveSeqs * kvPerSessionGib).toFixed(2);
  const kvPct = Math.min(100 - weightsPct - overheadPct, (kvUsedGib / totalBarBase) * 100);
  const overSubscribed = preview.fits_on_gpu === false || kvUsedGib > kvPoolGib + 0.1;

  const showMidGpuTiers =
    engine === "llama_cpp" ||
    gpuChain.some((g) => g === "L4" || g === "T4") ||
    "L4" in (preview.by_gpu || {}) ||
    "T4" in (preview.by_gpu || {});
  const visibleGpuSpecs = showMidGpuTiers ? ALL_GPU_SPECS : HIGH_VRAM_GPU_SPECS;

  const selectedGgufOption: GgufQuantOption | null = useMemo(() => {
    if (!activeModelMeta || activeModelMeta.gguf_quants.length === 0) return null;
    const byQuant = activeModelMeta.gguf_quants.find(
      (q) =>
        (ggufQuant && q.quant.toLowerCase() === ggufQuant.toLowerCase()) ||
        (ggufFile && q.primary_file.toLowerCase() === ggufFile.toLowerCase())
    );
    return byQuant || activeModelMeta.gguf_quants[0];
  }, [activeModelMeta, ggufQuant, ggufFile]);

  const displayedVerifiedWeightsGib =
    selectedGgufOption?.size_gib ?? activeModelMeta?.weights_gib ?? null;

  async function handleVerifyModel(overrideRepo?: string) {
    const targetRepo = (overrideRepo ?? model).trim();
    if (!targetRepo) {
      setInspectError("Enter a HuggingFace repository in org/repo format first.");
      return;
    }
    setInspecting(true);
    setInspectError(null);
    try {
      const res = await apiRequest<ModelInspectResponse>("/api/model/inspect", {
        method: "POST",
        body: JSON.stringify({
          model: targetRepo,
          gguf_quant: overrideRepo ? undefined : ggufQuant || undefined,
          max_model_len: maxLen,
          enable_ram_offload: enableRamOffload,
        }),
      });

      const insp = res.inspection;
      setModelMeta(insp);
      if (!insp.verified) {
        setInspectError(insp.error || "Unable to verify repository on HuggingFace Hub.");
        if (res.concurrency) {
          setPreview(res.concurrency);
        }
        return;
      }

      if (insp.format === "gguf") {
        setEngine("llama_cpp");
        const chosen =
          insp.gguf_quants.find((q) => q.quant === insp.selected_gguf_quant) ||
          insp.gguf_quants[0] ||
          null;
        if (chosen) {
          setGgufQuant(chosen.quant);
          setGgufFile(chosen.primary_file);
        }
        setCommandDirty(false);
        setCommandStatus("idle");
        setCommandError(null);
      } else if (insp.format === "safetensors") {
        setGgufQuant("");
        setGgufFile("");
        if (engine === "llama_cpp") {
          setEngine("vllm");
        }
        setCommandDirty(false);
        setCommandStatus("idle");
        setCommandError(null);
      }

      if (res.concurrency) {
        setPreview(res.concurrency);
        if (res.concurrency.known && autoConcurrency && res.concurrency.recommended_seqs != null) {
          setManualSeqs(res.concurrency.recommended_seqs);
        }
      }
      onToast(
        insp.format === "gguf"
          ? `Verified GGUF repository (${insp.gguf_quants.length} quant${insp.gguf_quants.length === 1 ? "" : "s"} detected).`
          : `Verified ${insp.precision_label || insp.format} repository on HuggingFace.`
      );
    } catch (err) {
      setInspectError(err instanceof Error ? err.message : "Model inspection failed.");
    } finally {
      setInspecting(false);
    }
  }

  function handleSelectGgufQuant(q: GgufQuantOption) {
    setEngine("llama_cpp");
    setGgufQuant(q.quant);
    setGgufFile(q.primary_file);
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
  }

  function handleEngineChange(nextEngine: EngineId) {
    setEngine(nextEngine);
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
    if (nextEngine !== "llama_cpp") {
      setGpuChain((prev) => {
        const highOnly = prev.filter((g) => g === "G4" || g === "H100" || g === "A100");
        return highOnly.length > 0 ? highOnly : ["G4", "H100", "A100"];
      });
    }
  }

  function toggleGpuInChain(tier: GpuTier) {
    setGpuChain((prev) => {
      if (prev.includes(tier)) {
        if (prev.length <= 1) return prev;
        return prev.filter((g) => g !== tier);
      }
      return [...prev, tier];
    });
  }

  function moveGpuInChain(tier: GpuTier, delta: -1 | 1) {
    setGpuChain((prev) => {
      const idx = prev.indexOf(tier);
      const nextIdx = idx + delta;
      if (idx < 0 || nextIdx < 0 || nextIdx >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(nextIdx, 0, item);
      return copy;
    });
  }

  function updateEngineExtraArgs(targetEngine: EngineId, nextRaw: string) {
    if (targetEngine === "sglang") setExtraSglangArgs(nextRaw);
    else if (targetEngine === "llama_cpp") setExtraLlamaArgs(nextRaw);
    else setExtraVllmArgs(nextRaw);
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
  }

  async function handleValidateCommand(): Promise<LaunchCommandValidateResponse | null> {
    const raw = launchCommandText.trim();
    if (!raw) {
      setCommandStatus("invalid");
      setCommandError("Launch command cannot be empty.");
      return null;
    }
    setCommandValidating(true);
    setCommandError(null);
    try {
      const res = await apiRequest<LaunchCommandValidateResponse>("/api/launch-command/validate", {
        method: "POST",
        body: JSON.stringify({ command: raw }),
      });
      setCommandStatus("valid");
      setCommandError(null);

      // Sync structured UI controls to the validated parsed command cleanly
      const p = res.parsed;
      if (p) {
        setEngine(p.engine);
        setModel(p.model);
        if (p.engine === "llama_cpp") {
          setGgufFile(p.gguf_file || "");
          if (p.gguf_file && activeModelMeta?.gguf_quants?.length) {
            const matchedQuant = activeModelMeta.gguf_quants.find(
              (q) => q.primary_file.toLowerCase() === p.gguf_file!.toLowerCase()
            );
            if (matchedQuant) setGgufQuant(matchedQuant.quant);
          }
          setExtraLlamaArgs(p.extra_args || "");
        } else if (p.engine === "sglang") {
          setExtraSglangArgs(p.extra_args || "");
        } else {
          setExtraVllmArgs(p.extra_args || "");
        }
        if (p.served_model_name) setServedName(p.served_model_name);
        if (typeof p.max_model_len === "number") setMaxLen(p.max_model_len);
        if (typeof p.max_num_seqs === "number") {
          setAutoConcurrency(false);
          setManualSeqs(p.max_num_seqs);
        }
        if (p.canonical_command) {
          setLaunchCommandText(p.canonical_command);
        }
      }
      return res;
    } catch (err) {
      setCommandStatus("invalid");
      setCommandError(err instanceof Error ? err.message : "Launch command validation failed.");
      return null;
    } finally {
      setCommandValidating(false);
    }
  }

  function handleResetCommand() {
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
    setLaunchCommandText(generatedCommand);
  }

  async function handleSave(andRestart: boolean) {
    if (commandStatus === "invalid") {
      onToast("Fix or reset the invalid launch command before saving.");
      return;
    }

    let validatedCommandToSave: string | undefined;
    let parsedOverride: ParsedLaunchCommand | null = null;
    if (commandDirty) {
      if (commandStatus !== "valid") {
        const check = await handleValidateCommand();
        if (!check?.valid) {
          onToast("Launch command failed security validation.");
          return;
        }
        validatedCommandToSave = check.parsed.canonical_command;
        parsedOverride = check.parsed;
      } else {
        validatedCommandToSave = launchCommandText.trim();
      }
    }

    const finalEngine: EngineId = parsedOverride?.engine ?? engine;
    const finalModel = (parsedOverride?.model ?? model).trim();
    const finalGgufFile =
      finalEngine === "llama_cpp"
        ? (parsedOverride ? parsedOverride.gguf_file || "" : ggufFile).trim()
        : "";
    const finalModelMeta =
      activeModelMeta && activeModelMeta.model_id.trim().toLowerCase() === finalModel.toLowerCase()
        ? activeModelMeta
        : null;
    let finalGgufQuant = finalEngine === "llama_cpp" ? ggufQuant.trim() : "";
    if (parsedOverride && finalEngine === "llama_cpp") {
      const matchedQuant = finalGgufFile
        ? finalModelMeta?.gguf_quants?.find(
            (q) => q.primary_file.toLowerCase() === finalGgufFile.toLowerCase()
          )
        : null;
      finalGgufQuant =
        matchedQuant?.quant ??
        (finalModel.toLowerCase() === model.trim().toLowerCase() ? ggufQuant.trim() : "");
    }
    const finalServedName = (parsedOverride?.served_model_name ?? servedName).trim();
    const finalMaxLen = parsedOverride?.max_model_len ?? maxLen;
    const finalSeqs = parsedOverride?.max_num_seqs ?? effectiveSeqs;
    const finalAutoConcurrency =
      parsedOverride?.max_num_seqs != null
        ? false
        : isPreviewKnown
        ? autoConcurrency
        : false;
    const finalExtraVllm =
      parsedOverride?.engine === "vllm" ? parsedOverride.extra_args.trim() : extraVllmArgs.trim();
    const finalExtraSglang =
      parsedOverride?.engine === "sglang" ? parsedOverride.extra_args.trim() : extraSglangArgs.trim();
    const finalExtraLlama =
      parsedOverride?.engine === "llama_cpp" ? parsedOverride.extra_args.trim() : extraLlamaArgs.trim();
    const finalGpuChain: GpuTier[] =
      finalEngine === "llama_cpp" || showMidGpuTiers
        ? gpuChain
        : (() => {
            const highOnly = gpuChain.filter((g) => g === "G4" || g === "H100" || g === "A100");
            return highOnly.length > 0 ? highOnly : (["G4", "H100", "A100"] as GpuTier[]);
          })();

    setSaving(true);
    try {
      const payload: Record<string, unknown> = {
        engine: finalEngine,
        model: finalModel,
        gguf_file: finalGgufFile,
        gguf_quant: finalGgufQuant,
        served_model_name: finalServedName,
        max_model_len: finalMaxLen,
        auto_concurrency: finalAutoConcurrency,
        max_num_seqs: finalSeqs,
        enable_ram_offload: enableRamOffload,
        gpu_chain: finalGpuChain,
        extra_vllm_args: finalExtraVllm,
        extra_sglang_args: finalExtraSglang,
        extra_llama_args: finalExtraLlama,
        model_meta: finalModelMeta,
        autostart,
        auto_ping_enabled: autoPing,
        auto_stop_on_floor: autoStopFloor,
        min_cu_floor: Number(minCuFloor),
        idle_stop_enabled: idleStopEnabled,
        idle_stop_minutes: Math.max(5, Math.min(720, Math.round(Number(idleStopMinutes) || 30))),
        max_session_hours: Math.max(0, Math.min(24, Number(maxSessionHours) || 0)),
        max_session_cu_spend: Math.max(0, Math.min(1000, Number(maxSessionCuSpend) || 0)),
      };
      if (validatedCommandToSave) {
        payload.launch_command = validatedCommandToSave;
      }

      await apiRequest("/api/config", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setCommandDirty(false);
      onSaved();
      if (andRestart) {
        onRestartEngine();
      } else {
        onToast(
          `Saved settings (${finalEngine === "llama_cpp" ? "llama.cpp" : finalEngine === "sglang" ? "SGLang" : "vLLM"}, alias '${finalServedName}', ${finalSeqs} concurrent users).`
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to save configuration";
      if (commandDirty) {
        setCommandStatus("invalid");
        setCommandError(msg);
      }
      onToast(msg);
    } finally {
      setSaving(false);
    }
  }

  const engineDisplayShort =
    engine === "llama_cpp" ? "llama.cpp" : engine === "sglang" ? "SGLang" : "vLLM";
  const engineAliasFlag = engine === "llama_cpp" ? "--alias" : "--served-model-name";
  const engineSchema = schema?.engines?.[engine] ?? null;

  // Structured tuning field values for current engine
  const vllmGpuUtil = getExtraFlagValue("vllm", extraVllmArgs, "--gpu-memory-utilization") || "0.92";
  const vllmKvDtype = getExtraFlagValue("vllm", extraVllmArgs, "--kv-cache-dtype") || "auto";
  const vllmBatchedTokens = getExtraFlagValue("vllm", extraVllmArgs, "--max-num-batched-tokens");
  const vllmToolParser = getExtraFlagValue("vllm", extraVllmArgs, "--tool-call-parser");
  const vllmReasoningParser = getExtraFlagValue("vllm", extraVllmArgs, "--reasoning-parser");
  const vllmChunkedPrefill = hasExtraBoolFlag("vllm", extraVllmArgs, "--enable-chunked-prefill");
  const vllmEnforceEager = hasExtraBoolFlag("vllm", extraVllmArgs, "--enforce-eager");
  const vllmTrustRemote = hasExtraBoolFlag("vllm", extraVllmArgs, "--trust-remote-code");

  const sglangMemFrac = getExtraFlagValue("sglang", extraSglangArgs, "--mem-fraction-static") || "0.88";
  const sglangKvDtype = getExtraFlagValue("sglang", extraSglangArgs, "--kv-cache-dtype") || "auto";
  const sglangAttnBackend = getExtraFlagValue("sglang", extraSglangArgs, "--attention-backend");
  const sglangToolParser = getExtraFlagValue("sglang", extraSglangArgs, "--tool-call-parser");
  const sglangReasoningParser = getExtraFlagValue("sglang", extraSglangArgs, "--reasoning-parser");
  const sglangSchedulePolicy = getExtraFlagValue("sglang", extraSglangArgs, "--schedule-policy") || "lpm";
  const sglangDisableRadix = hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-radix-cache");
  const sglangDisableCudaGraph = hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-cuda-graph");
  const sglangTrustRemote = hasExtraBoolFlag("sglang", extraSglangArgs, "--trust-remote-code");

  const llamaGpuLayers = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--n-gpu-layers") || "999";
  const llamaFlashAttn = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--flash-attn") || "on";
  const llamaCacheK = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-k") || "q8_0";
  const llamaCacheV = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-v") || "q8_0";
  const llamaReasoningFmt = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--reasoning-format") || "auto";
  const llamaJinja = hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--jinja");

  const ramOffload = preview.ram_offload;
  const tokenSpeed = preview.token_speed_estimate;

  return (
    <div className="space-y-6">
      {!canLaunch ? (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-xl border border-amber-500/30 bg-amber-500/8 px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-amber-500/25 bg-amber-500/10 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-4 w-4" />
            </div>
            <div className="space-y-0.5">
              <h3 className="text-sm font-semibold text-foreground">
                {connectedEmail
                  ? engine === "llama_cpp"
                    ? "Eligible GPU Access Unavailable on This Account"
                    : "80GB+ GPU Access Unavailable on This Account"
                  : "Google Colab Account Required"}
              </h3>
              <p className="text-xs text-muted-foreground leading-relaxed">{launchBlockReason}</p>
            </div>
          </div>
          <div className="shrink-0">
            <ActionTooltip
              content={
                connectedEmail
                  ? "Switch to another Google Colab account with eligible GPU access"
                  : "Connect your Google Colab account via OAuth2 PKCE"
              }
            >
              <Button size="sm" variant={connectedEmail ? "secondary" : "default"} onClick={() => setOauthOpen(true)}>
                <Link2 className="h-3.5 w-3.5" />
                {connectedEmail ? "Switch Google Account" : "Connect Google Account"}
              </Button>
            </ActionTooltip>
          </div>
        </div>
      ) : null}

      <ColabOAuthDialog
        open={oauthOpen}
        onOpenChange={setOauthOpen}
        connectedEmail={connectedEmail || undefined}
        hasActiveRuntime={state.sessions.length > 0 || state.usage.active_assignments > 0}
        onSuccess={() => onSaved()}
        onToast={onToast}
      />

      {/* Engine Mode Selector, Served Alias & Custom HuggingFace Verifier */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Inference Engine &amp; Model Checkpoint</CardTitle>
              <CardDescription>
                Choose your serving engine, set the OpenAI model alias exposed by{" "}
                <code className="font-mono">/v1/models</code>, and verify custom HuggingFace repositories.
              </CardDescription>
            </div>
            <Badge variant="outline" className="font-mono">
              {engineAliasFlag} {servedName || "qwen3.8-27b"}
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-5">
          {/* 3-Engine Selector Toggle */}
          <div className="space-y-2">
            <Label>Inference Engine</Label>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3" role="radiogroup" aria-label="Inference Engine">
              {ENGINE_OPTIONS.map((opt) => {
                const active = engine === opt.id;
                const engineHint =
                  opt.id === "vllm"
                    ? "Serve FP8 / Safetensors checkpoints with vLLM (supports --cpu-offload-gb and Qwen4 nightly)"
                    : opt.id === "sglang"
                    ? "Serve FP8 / Safetensors with SGLang RadixAttention prefix caching in an isolated Python 3.12 venv (supports HiCache KV offload)"
                    : "Serve quantized GGUF models with llama-server CUDA and flexible GPU/RAM layer offload (-ngl)";
                return (
                  <ActionTooltip key={opt.id} content={engineHint}>
                    <button
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => handleEngineChange(opt.id)}
                      className={`text-left rounded-xl border p-3.5 transition-all cursor-pointer ${
                        active
                          ? "border-emerald-500/60 bg-emerald-500/6 ring-1 ring-emerald-500/30"
                          : "border-border bg-muted/20 hover:bg-muted/45"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-foreground">{opt.title}</span>
                        <div className="flex items-center gap-1.5">
                          <Badge variant={active ? "success" : "outline"} className="text-[10px]">
                            {opt.badge}
                          </Badge>
                          {active ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : null}
                        </div>
                      </div>
                      <p className="mt-1.5 text-[11px] text-muted-foreground leading-relaxed">{opt.subtitle}</p>
                    </button>
                  </ActionTooltip>
                );
              })}
            </div>
          </div>

          {/* Served Alias + HuggingFace Repository + Verify Model */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="space-y-1.5 lg:col-span-5">
              <Label htmlFor="served-name-input">Client-Facing Model Alias</Label>
              <Input
                id="served-name-input"
                className="font-mono"
                value={servedName}
                onChange={(e) => {
                  setServedName(e.target.value);
                  setCommandDirty(false);
                }}
                placeholder="qwen3.8-27b"
              />
            </div>

            <div className="space-y-1.5 lg:col-span-7">
              <Label htmlFor="custom-hf-input">HuggingFace Repository (org/repo)</Label>
              <div className="flex flex-col gap-2 sm:flex-row">
                <Input
                  id="custom-hf-input"
                  className="font-mono text-xs flex-1"
                  value={model}
                  onChange={(e) => {
                    setModel(e.target.value);
                    setInspectError(null);
                    setCommandDirty(false);
                  }}
                  placeholder={engine === "llama_cpp" ? "unsloth/Qwen3-32B-GGUF" : "org/model-repo"}
                />
                <ActionTooltip
                  content="Inspect this HuggingFace repo to verify weights, precision, GGUF quants, and KV cache architecture"
                  wrap
                >
                  <Button
                    type="button"
                    variant="secondary"
                    disabled={inspecting || !model.trim()}
                    onClick={() => void handleVerifyModel()}
                    className="shrink-0"
                  >
                    {inspecting ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Search className="h-3.5 w-3.5" />
                    )}
                    Verify Model
                  </Button>
                </ActionTooltip>
              </div>
            </div>
          </div>

          {/* Verification Error Alert */}
          {inspectError ? (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-red-500/30 bg-red-500/8 px-3.5 py-3 text-xs text-red-600 dark:text-red-400"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <div className="space-y-0.5">
                <div className="font-medium text-foreground">Model Verification Failed</div>
                <p className="leading-relaxed">{inspectError}</p>
              </div>
            </div>
          ) : null}

          {/* Crisp Verification Result Badges & Multi-Quant Selector */}
          {activeModelMeta && activeModelMeta.verified ? (
            <div className="rounded-xl border border-border bg-muted/25 p-4 space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <Badge variant="success">
                    <ShieldCheck className="h-3 w-3" />
                    Verified
                  </Badge>
                  <Badge variant="default" className="uppercase">
                    {activeModelMeta.format === "gguf"
                      ? "GGUF"
                      : activeModelMeta.format === "safetensors"
                      ? "Safetensors"
                      : "Unknown Format"}
                  </Badge>
                  {selectedGgufOption ? (
                    <Badge variant="outline" className="font-mono">
                      {selectedGgufOption.quant}
                      {selectedGgufOption.bits_per_weight != null
                        ? ` (~${selectedGgufOption.bits_per_weight}-bit)`
                        : ""}
                    </Badge>
                  ) : activeModelMeta.precision_label ? (
                    <Badge variant="outline" className="font-mono">
                      {activeModelMeta.precision_label}
                    </Badge>
                  ) : null}
                  {displayedVerifiedWeightsGib != null ? (
                    <Badge variant="outline" className="font-mono">
                      {displayedVerifiedWeightsGib} GiB weights
                    </Badge>
                  ) : null}
                  {activeModelMeta.gated ? (
                    <Badge variant="warning">
                      <Lock className="h-3 w-3" />
                      Gated Repo (HF_TOKEN)
                    </Badge>
                  ) : null}
                </div>
                {activeModelMeta.max_position_embeddings ? (
                  <span className="font-mono text-[11px] text-muted-foreground">
                    Native ctx: {activeModelMeta.max_position_embeddings.toLocaleString()}
                  </span>
                ) : null}
              </div>

              {activeModelMeta.arch_summary ? (
                <div className="text-xs text-muted-foreground">
                  Architecture: <span className="font-mono text-foreground">{activeModelMeta.arch_summary}</span>
                </div>
              ) : null}

              {activeModelMeta.warnings.length > 0 ? (
                <div className="space-y-1">
                  {activeModelMeta.warnings.map((w, idx) => (
                    <div
                      key={idx}
                      className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400"
                    >
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              ) : null}

              {/* Multi-Quant GGUF Picker */}
              {activeModelMeta.format === "gguf" && activeModelMeta.gguf_quants.length > 0 ? (
                <div className="pt-2 border-t border-border/70 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-xs font-medium text-foreground">
                      <Layers className="h-3.5 w-3.5 text-emerald-500" />
                      {activeModelMeta.has_multiple_quants
                        ? `Select GGUF Quantization (${activeModelMeta.gguf_quants.length} available)`
                        : "Detected GGUF Quantization"}
                    </div>
                    {ggufFile ? (
                      <span className="font-mono text-[11px] text-muted-foreground truncate max-w-xs">
                        {ggufFile}
                      </span>
                    ) : null}
                  </div>

                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {activeModelMeta.gguf_quants.map((q) => {
                      const active =
                        (ggufFile && q.primary_file === ggufFile) ||
                        (!ggufFile && ggufQuant === q.quant);
                      return (
                        <button
                          key={q.primary_file}
                          type="button"
                          onClick={() => handleSelectGgufQuant(q)}
                          className={`text-left rounded-lg border px-3 py-2.5 transition-all cursor-pointer ${
                            active
                              ? "border-emerald-500/60 bg-emerald-500/8 ring-1 ring-emerald-500/30"
                              : "border-border bg-card hover:bg-muted/45"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-xs font-semibold text-foreground">{q.quant}</span>
                            <div className="flex items-center gap-1">
                              {q.shard_count > 1 ? (
                                <Badge variant="outline" className="text-[10px] px-1.5 py-0">
                                  {q.shard_count} shards
                                </Badge>
                              ) : null}
                              {active ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : null}
                            </div>
                          </div>
                          <div className="mt-1 flex items-center justify-between text-[11px] text-muted-foreground font-mono">
                            <span>{q.size_gib != null ? `${q.size_gib} GiB` : "Size unknown"}</span>
                            <span>{q.bits_per_weight != null ? `~${q.bits_per_weight} bpw` : ""}</span>
                          </div>
                          <div className="mt-1 truncate font-mono text-[10px] text-muted-foreground" title={q.primary_file}>
                            {q.primary_file}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : null}
            </div>
          ) : engine === "llama_cpp" && (ggufFile || ggufQuant) ? (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-muted/25 px-3.5 py-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Badge variant="outline" className="font-mono">
                  {ggufQuant || "GGUF"}
                </Badge>
                <span className="font-mono text-muted-foreground truncate">{ggufFile}</span>
              </div>
              <span className="text-[11px] text-muted-foreground">Use Verify Model above to inspect other quants</span>
            </div>
          ) : null}
        </CardContent>
      </Card>

      {/* Engine-Aware Model Presets / GGUF Quick Start */}
      {engine === "llama_cpp" ? (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>Curated GGUF Models (Coding &amp; Security Research)</CardTitle>
                <CardDescription>
                  Multi-step Heretic &amp; full SFT GGUF repositories for llama.cpp. Click any card or paste a custom HuggingFace GGUF repo above to inspect quants &amp; layer offload.
                </CardDescription>
              </div>
              <Badge variant="default">llama-server · CUDA GGUF</Badge>
            </div>
          </CardHeader>
          <CardContent className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {CURATED_GGUF_EXAMPLES.map((item) => {
              const active = model.trim().toLowerCase() === item.id.toLowerCase();
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setModel(item.id);
                    setGgufQuant("");
                    setGgufFile("");
                    setCommandDirty(false);
                    void handleVerifyModel(item.id);
                  }}
                  className={`text-left rounded-xl border p-4 transition-all cursor-pointer ${
                    active
                      ? "border-emerald-500/60 bg-emerald-500/6 ring-1 ring-emerald-500/30"
                      : "border-border bg-muted/20 hover:bg-muted/45"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold">{item.name}</span>
                    <div className="flex items-center gap-1.5">
                      <Badge variant={item.gated ? "warning" : active ? "success" : "outline"}>
                        {item.badge}
                      </Badge>
                      {active ? <Check className="h-4 w-4 text-emerald-500" /> : null}
                    </div>
                  </div>
                  <p className="mt-1.5 text-xs text-muted-foreground leading-relaxed">{item.summary}</p>
                  <div className="mt-2.5 flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-muted-foreground truncate">{item.id}</span>
                    {item.gated ? (
                      <a
                        href={`https://huggingface.co/${item.id}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="shrink-0 text-[11px] font-medium text-amber-500 hover:underline"
                      >
                        Accept on HF
                      </a>
                    ) : null}
                  </div>
                </button>
              );
            })}
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>Curated Open-Weight Models (Coding &amp; Security Research)</CardTitle>
                <CardDescription>
                  Multi-step Heretic &amp; full SFT builds ready for{" "}
                  {engine === "sglang" ? "SGLang RadixAttention" : "vLLM"}, or enter any custom HuggingFace repository above.
                </CardDescription>
              </div>
              <Badge variant="default">
                <Lock className="h-3 w-3" />
                FP8 Weights · Auto/BF16 KV
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {curated_models.map((item) => {
              const active = model === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setModel(item.id);
                    setGgufFile("");
                    setGgufQuant("");
                    setInspectError(null);
                    setCommandDirty(false);
                    const isQwen4 = item.id.toLowerCase().includes("qwen4");
                    if (isQwen4) {
                      setExtraVllmArgs((prev) => {
                        let next = updateExtraBoolFlag("vllm", prev, "--trust-remote-code", true);
                        next = updateExtraValueFlag("vllm", next, "--reasoning-parser", "qwen4");
                        next = updateExtraValueFlag("vllm", next, "--tool-call-parser", "qwen4");
                        next = updateExtraBoolFlag("vllm", next, "--enable-auto-tool-choice", true);
                        return next;
                      });
                      setExtraSglangArgs((prev) => {
                        let next = updateExtraBoolFlag("sglang", prev, "--trust-remote-code", true);
                        next = updateExtraValueFlag("sglang", next, "--attention-backend", "");
                        next = updateExtraValueFlag("sglang", next, "--reasoning-parser", "qwen4");
                        next = updateExtraValueFlag("sglang", next, "--tool-call-parser", "qwen4");
                        return next;
                      });
                    }
                    setGpuChain((prev) => {
                      const highOnly = prev.filter((g) => g === "G4" || g === "H100" || g === "A100");
                      return highOnly.length > 0 ? highOnly : ["G4", "H100", "A100"];
                    });
                  }}
                  className={`text-left rounded-xl border p-4 transition-all cursor-pointer ${
                    active
                      ? "border-emerald-500/60 bg-emerald-500/6 ring-1 ring-emerald-500/30"
                      : "border-border bg-muted/20 hover:bg-muted/45"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold">{item.name}</span>
                    <div className="flex items-center gap-1.5">
                      <Badge variant={item.gated ? "warning" : active ? "success" : "outline"}>
                        {item.badge}
                      </Badge>
                      {active ? <Check className="h-4 w-4 text-emerald-500" /> : null}
                    </div>
                  </div>
                  <p className="mt-1.5 text-xs text-muted-foreground leading-relaxed">{item.summary}</p>
                  <div className="mt-2.5 flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-muted-foreground truncate">{item.id}</span>
                    {item.gated ? (
                      <a
                        href={`https://huggingface.co/${item.id}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="shrink-0 text-[11px] font-medium text-amber-500 hover:underline"
                      >
                        Accept on HF
                      </a>
                    ) : null}
                  </div>
                </button>
              );
            })}
          </CardContent>
        </Card>
      )}

      {/* Dynamic VRAM, Host RAM Offload & Concurrency Calculator */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <Calculator className="h-4 w-4 text-emerald-500" />
                <CardTitle>Dynamic VRAM &amp; Concurrency Calculator</CardTitle>
              </div>
              <CardDescription>
                {isPreviewKnown
                  ? `Calculates safe full-context concurrency for ${engineDisplayShort} on ${preview.gpu_tier} (${preview.total_vram_gib} GiB) with ${preview.kv_dtype_label}.`
                  : "Verify your custom model on HuggingFace to compute exact VRAM, KV cache, and concurrency."}
              </CardDescription>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {/* Experimental Token Speed Estimate Pill (hidden when unknown) */}
              {tokenSpeed?.known && tokenSpeed.decode_tps_low != null && tokenSpeed.decode_tps_high != null ? (
                <ActionTooltip content={tokenSpeed.note}>
                  <Badge
                    variant={
                      tokenSpeed.decode_tps_high <= 0
                        ? "danger"
                        : tokenSpeed.bottleneck === "ram_offload_pcie"
                        ? "warning"
                        : "default"
                    }
                    className="text-xs px-2.5 py-1 font-mono"
                  >
                    <Gauge className="h-3.5 w-3.5" />
                    Est. Speed (Experimental):{" "}
                    {tokenSpeed.decode_tps_high <= 0
                      ? "Exceeds VRAM"
                      : `${formatTpsRange(tokenSpeed.decode_tps_low, tokenSpeed.decode_tps_high)} · ${
                          tokenSpeed.bottleneck === "ram_offload_pcie"
                            ? "RAM offload bottleneck"
                            : "HBM bandwidth"
                        }`}
                  </Badge>
                </ActionTooltip>
              ) : null}

              {isPreviewKnown && preview.recommended_seqs != null ? (
                <Badge variant="success" className="text-xs px-2.5 py-1">
                  Recommended: {preview.recommended_seqs} concurrent users
                </Badge>
              ) : (
                <Badge variant="outline" className="text-xs px-2.5 py-1">
                  Manual Sizing
                </Badge>
              )}
            </div>
          </div>
        </CardHeader>

        <CardContent className="space-y-5">
          {/* Context Length Selector */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-xs font-medium">Context Window per Session</div>
              <div className="text-xs text-muted-foreground">
                {isPreviewKnown && preview.kv_per_session_gib != null
                  ? engine === "llama_cpp"
                    ? `llama-server shares --ctx-size across --parallel slots via Unified KV Cache (~${preview.kv_per_session_gib} GiB per full-length slot; 1M total token cap).`
                    : `Each session reserves ${preview.kv_per_session_gib} GiB of KV cache at full length.`
                  : "Per-session KV size will appear once the model architecture is verified on HuggingFace."}
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {CONTEXT_PRESETS.map((p) => (
                <ActionTooltip
                  key={p.value}
                  content={`Set max context length per session to ${p.value.toLocaleString()} tokens`}
                >
                  <Button
                    type="button"
                    size="sm"
                    variant={maxLen === p.value ? "default" : "secondary"}
                    onClick={() => {
                      setMaxLen(p.value);
                      setCommandDirty(false);
                    }}
                  >
                    {p.label}
                  </Button>
                </ActionTooltip>
              ))}
            </div>
          </div>

          {/* CRITICAL: Completely hide stacked VRAM bar when preview.known === false */}
          {!isPreviewKnown ? (
            <div className="rounded-xl border border-dashed border-border bg-muted/25 p-5 space-y-1">
              <div className="text-xs font-semibold text-foreground">VRAM Breakdown Unavailable</div>
              <p className="text-xs text-muted-foreground leading-relaxed max-w-2xl">
                {preview.unknown_reason ||
                  "Click Verify Model next to the repository field above to compute exact VRAM, KV cache, and concurrency."}
              </p>
            </div>
          ) : (
            <div className="rounded-xl border border-border bg-muted/25 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium">
                  {preview.gpu_tier} VRAM Budget ({preview.usable_vram_gib} GiB usable of {preview.total_vram_gib} GiB)
                </span>
                <span className="font-mono text-muted-foreground">
                  KV Pool: {kvPoolGib} GiB
                </span>
              </div>

              <div className="h-3.5 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800 flex">
                <div
                  style={{ width: `${weightsPct}%` }}
                  className="bg-zinc-500 transition-all"
                  title={`Model Weights in VRAM: ${weightsGib} GiB`}
                />
                <div
                  style={{ width: `${overheadPct}%` }}
                  className="bg-amber-500/80 transition-all"
                  title={`CUDA / Engine Workspace: ${overheadGib} GiB`}
                />
                <div
                  style={{ width: `${kvPct}%` }}
                  className={`${overSubscribed ? "bg-red-500" : "bg-emerald-500"} transition-all`}
                  title={`KV Cache (${effectiveSeqs} users): ${kvUsedGib} GiB`}
                />
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-xs bg-zinc-500" />
                  <span className="text-muted-foreground">
                    Weights: <strong className="text-foreground">{weightsGib} GiB</strong>
                    {preview.total_model_weights_gib != null && preview.total_model_weights_gib > weightsGib + 0.05
                      ? ` / ${preview.total_model_weights_gib}`
                      : ""}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-xs bg-amber-500/80" />
                  <span className="text-muted-foreground">
                    Workspace: <strong className="text-foreground">{overheadGib} GiB</strong>
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className={`h-2.5 w-2.5 shrink-0 rounded-xs ${overSubscribed ? "bg-red-500" : "bg-emerald-500"}`} />
                  <span className="text-muted-foreground">
                    KV ({effectiveSeqs}×): <strong className="text-foreground">{kvUsedGib} GiB</strong>
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-xs bg-zinc-300 dark:bg-zinc-700" />
                  <span className="text-muted-foreground">
                    Headroom: <strong className="text-foreground">{Math.max(0, +(kvPoolGib - kvUsedGib).toFixed(2))} GiB</strong>
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Always-Visible Interactive ON/OFF GPU Assignment & Priority Selector */}
          <div className="rounded-xl border border-border bg-muted/20 p-4 space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-0.5">
                <div className="flex items-center gap-1.5 font-medium text-foreground">
                  <Cpu className="h-3.5 w-3.5 text-muted-foreground" />
                  GPU Assignment &amp; Eligibility
                </div>
                <p className="text-[11px] text-muted-foreground">
                  Toggle which Colab GPUs can be assigned and reorder fallback priority (left-to-right).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-md border border-border bg-card px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                  Order: {gpuChain.join(" → ")}
                </span>
                <Badge variant={tierBadge.variant}>{tierBadge.label}</Badge>
              </div>
            </div>

            <div
              className={`grid grid-cols-1 gap-2 ${
                visibleGpuSpecs.length > 3 ? "sm:grid-cols-2 lg:grid-cols-5" : "sm:grid-cols-3"
              }`}
            >
              {visibleGpuSpecs.map((spec) => {
                const idx = gpuChain.indexOf(spec.tier);
                const isEnabled = idx >= 0;
                const isLastEnabled = isEnabled && gpuChain.length <= 1;
                const verifiedAvailable = Boolean(
                  gpuAvail?.checked && (gpuAvail.all_gpus?.[spec.tier] ?? gpuAvail.supported_gpus?.[spec.tier])
                );
                const unverifiedReady = Boolean(!gpuAvail?.checked && canLaunch);
                const count = isPreviewKnown ? preview.by_gpu?.[spec.tier] : undefined;
                const vramShort = spec.label.match(/\(([^)]+)\)/)?.[1] ?? "";

                return (
                  <div
                    key={spec.tier}
                    data-gpu-tier={spec.tier}
                    className={`flex flex-col justify-between gap-2 rounded-lg border px-3 py-2.5 transition-colors ${
                      isEnabled
                        ? "border-emerald-500/40 bg-emerald-500/8 text-foreground"
                        : "border-border bg-muted/35 text-muted-foreground opacity-75"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`rounded px-1 py-0.5 font-mono text-[10px] font-semibold ${
                            isEnabled
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : "bg-muted text-muted-foreground"
                          }`}
                        >
                          {isEnabled ? `#${idx + 1}` : "OFF"}
                        </span>
                        <span className="font-mono font-semibold text-xs truncate">{spec.tier}</span>
                        {vramShort ? (
                          <span className="font-mono text-[10px] text-muted-foreground">{vramShort}</span>
                        ) : null}
                      </div>
                      <ActionTooltip
                        content={
                          isLastEnabled
                            ? "At least one GPU must stay enabled for assignment"
                            : isEnabled
                            ? `Turn OFF ${spec.tier} so the provisioner will not assign it`
                            : `Turn ON ${spec.tier} for automatic GPU assignment`
                        }
                        wrap
                      >
                        <Switch
                          aria-label={`Assign ${spec.tier} GPU`}
                          checked={isEnabled}
                          disabled={isLastEnabled}
                          onCheckedChange={() => toggleGpuInChain(spec.tier)}
                        />
                      </ActionTooltip>
                    </div>

                    <div className="flex items-center justify-between gap-1.5 text-[11px]">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`h-2 w-2 shrink-0 rounded-full ${
                            verifiedAvailable
                              ? "bg-emerald-500"
                              : unverifiedReady
                              ? "bg-emerald-500/70"
                              : "bg-zinc-400 dark:bg-zinc-600"
                          }`}
                        />
                        <span className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                          {verifiedAvailable ? "Avail" : unverifiedReady ? "Ready" : "No"}
                        </span>
                        {typeof count === "number" ? (
                          <span
                            className={`font-mono text-[11px] ${
                              count > 0 ? "text-foreground font-medium" : "text-amber-600 dark:text-amber-400"
                            }`}
                          >
                            · {count > 0 ? `${count}u` : "Won't fit"}
                          </span>
                        ) : null}
                      </div>

                      {isEnabled && gpuChain.length > 1 ? (
                        <div className="flex items-center gap-0.5 shrink-0">
                          <ActionTooltip content={`Try ${spec.tier} earlier in fallback order`} wrap>
                            <button
                              type="button"
                              disabled={idx === 0}
                              onClick={() => moveGpuInChain(spec.tier, -1)}
                              aria-label={`Move ${spec.tier} earlier`}
                              className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-30 cursor-pointer"
                            >
                              <ArrowLeft className="h-3 w-3" />
                            </button>
                          </ActionTooltip>
                          <ActionTooltip content={`Try ${spec.tier} later in fallback order`} wrap>
                            <button
                              type="button"
                              disabled={idx === gpuChain.length - 1}
                              onClick={() => moveGpuInChain(spec.tier, 1)}
                              aria-label={`Move ${spec.tier} later`}
                              className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-30 cursor-pointer"
                            >
                              <ArrowRight className="h-3 w-3" />
                            </button>
                          </ActionTooltip>
                        </div>
                      ) : null}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Auto-Detected Host RAM Offload Control */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between rounded-xl border border-border p-4">
            <div className="space-y-1 min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <HardDrive className="h-3.5 w-3.5 text-muted-foreground" />
                <span className="text-sm font-medium">
                  {!ramOffload || ramOffload.supported === "unknown"
                    ? "RAM Offload: Unknown (verify model first)"
                    : ramOffload.supported === false
                    ? "Host RAM Offload: Not Supported"
                    : "Host RAM Offload"}
                </span>
                {ramOffload?.supported === true && ramOffload.mode ? (
                  <Badge variant={ramOffload.needed ? "warning" : "outline"} className="font-mono text-[10px]">
                    {ramOffload.mode === "weight_layers"
                      ? `Layer Offload (${ramOffload.recommended_gpu_layers != null ? `-ngl ${ramOffload.recommended_gpu_layers}` : "-ngl"})`
                      : ramOffload.mode === "cpu_offload_gb"
                      ? `CPU Weight Offload (${ramOffload.recommended_flag || "--cpu-offload-gb"})`
                      : `KV HiCache (${ramOffload.recommended_flag ? ramOffload.recommended_flag.replace("--enable-hierarchical-cache ", "") : "--hicache-size"})`}
                  </Badge>
                ) : null}
                {ramOffload?.supported === true && ramOffload.offload_gib != null && ramOffload.offload_gib > 0 ? (
                  <Badge variant="outline" className="font-mono text-[10px]">
                    ~{ramOffload.offload_gib} / {ramOffload.host_ram_gib ?? "?"} GiB RAM
                  </Badge>
                ) : null}
              </div>
              <p className="text-xs text-muted-foreground leading-relaxed">
                {ramOffload?.reason ||
                  "Verify this custom model on HuggingFace to determine whether host RAM offload is supported."}
              </p>
              {enableRamOffload && ramOffload?.supported === true && ramOffload.needed && ramOffload.fits_with_offload === false ? (
                <p className="text-[11px] text-amber-600 dark:text-amber-400">
                  Required offload exceeds 75% of detected host RAM; lower context length or choose a smaller quant.
                </p>
              ) : null}
            </div>
            <div className="shrink-0">
              <ActionTooltip
                content={
                  ramOffload?.supported === true
                    ? "Enable dynamic host RAM offload calculation for this engine and model"
                    : ramOffload?.reason || "Verify model first to check whether host RAM offload is supported"
                }
                wrap
              >
                <Switch
                  checked={ramOffload?.supported === true ? enableRamOffload : false}
                  disabled={ramOffload?.supported !== true}
                  onCheckedChange={(checked) => {
                    setEnableRamOffload(checked);
                    setCommandDirty(false);
                  }}
                />
              </ActionTooltip>
            </div>
          </div>

          {/* Auto-Concurrency Switch + Manual Override */}
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between rounded-xl border border-border p-4">
            <div className="space-y-0.5">
              <div className="text-sm font-medium">
                {isPreviewKnown && preview.recommended_seqs != null
                  ? `Auto-calculate max concurrent users (${preview.recommended_seqs} default on ${preview.gpu_tier})`
                  : "Manual max concurrent users"}
              </div>
              <div className="text-xs text-muted-foreground">
                {isPreviewKnown
                  ? `Automatically tunes ${
                      engine === "llama_cpp"
                        ? "--parallel"
                        : engine === "sglang"
                        ? "--max-running-requests"
                        : "--max-num-seqs"
                    } for the assigned Colab GPU.`
                  : "Model VRAM budget is unverified. Set concurrency manually or verify the model on HuggingFace above."}
              </div>
            </div>
            <div className="flex items-center gap-3">
              {!autoConcurrency || !isPreviewKnown ? (
                <div className="flex items-center gap-2">
                  <Label htmlFor="manual-seqs">Users:</Label>
                  <Input
                    id="manual-seqs"
                    type="number"
                    min={1}
                    max={maxSeqsLimit}
                    className="w-20 font-mono"
                    value={manualSeqs}
                    onChange={(e) => {
                      setManualSeqs(Math.max(1, Math.min(maxSeqsLimit, Number(e.target.value) || 1)));
                      setCommandDirty(false);
                    }}
                  />
                </div>
              ) : null}
              <Switch
                checked={isPreviewKnown ? autoConcurrency : false}
                disabled={!isPreviewKnown}
                onCheckedChange={(checked) => {
                  setAutoConcurrency(checked);
                  setCommandDirty(false);
                }}
              />
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Collapsible Advanced Configurator & Safe Full Launch Command Editor */}
      <Card>
        <CardHeader className="flex-row items-center justify-between gap-3 space-y-0">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-muted-foreground" />
              <CardTitle>Advanced Configurator &amp; Full Launch Command Editor</CardTitle>
              <Badge variant={commandStatus === "invalid" ? "danger" : commandDirty ? "warning" : "outline"} className="text-[10px]">
                {commandStatus === "invalid"
                  ? "Validation Error"
                  : commandDirty
                  ? "Custom Command"
                  : "Safe Allowlist"}
              </Badge>
            </div>
            <CardDescription>
              Fine-tune engine flags or directly edit the allowlisted launch command (zero shell execution).
            </CardDescription>
          </div>
          <ActionTooltip content={advancedOpen ? "Collapse advanced engine tuning and command editor" : "Open engine flags and safe full launch command editor"}>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              onClick={() => setAdvancedOpen((v) => !v)}
              aria-expanded={advancedOpen}
            >
              {advancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              {advancedOpen ? "Hide Advanced" : "Configure"}
            </Button>
          </ActionTooltip>
        </CardHeader>

        {advancedOpen ? (
          <CardContent className="space-y-6 border-t border-border pt-5">
            {/* Structured Engine-Specific Tuning Controls */}
            <div className="space-y-3">
              <div className="text-xs font-semibold text-foreground">
                {engineDisplayShort} Tuning Parameters
              </div>

              {engine === "vllm" ? (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    <div className="space-y-1.5">
                      <Label htmlFor="vllm-gpu-util">GPU Memory Utilization (0.50–0.98)</Label>
                      <Input
                        id="vllm-gpu-util"
                        type="number"
                        step={0.01}
                        min={0.5}
                        max={0.98}
                        className="font-mono text-xs"
                        value={vllmGpuUtil}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraValueFlag("vllm", extraVllmArgs, "--gpu-memory-utilization", e.target.value)
                          )
                        }
                      />
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="vllm-kv-dtype">KV Cache Dtype</Label>
                      <select
                        id="vllm-kv-dtype"
                        className={selectClassName}
                        value={vllmKvDtype}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraValueFlag("vllm", extraVllmArgs, "--kv-cache-dtype", e.target.value)
                          )
                        }
                      >
                        <option value="auto">auto</option>
                        <option value="fp8">fp8</option>
                        <option value="fp8_e4m3">fp8_e4m3</option>
                        <option value="fp8_e5m2">fp8_e5m2</option>
                        <option value="nvfp4">nvfp4</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="vllm-batched-tokens">Max Batched Tokens (optional)</Label>
                      <Input
                        id="vllm-batched-tokens"
                        type="number"
                        min={512}
                        max={131072}
                        step={512}
                        placeholder="Default"
                        className="font-mono text-xs"
                        value={vllmBatchedTokens}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraValueFlag("vllm", extraVllmArgs, "--max-num-batched-tokens", e.target.value)
                          )
                        }
                      />
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="vllm-tool-parser">Tool Call Parser</Label>
                      <select
                        id="vllm-tool-parser"
                        className={selectClassName}
                        value={vllmToolParser}
                        onChange={(e) => {
                          let next = updateExtraValueFlag("vllm", extraVllmArgs, "--tool-call-parser", e.target.value);
                          next = updateExtraBoolFlag("vllm", next, "--enable-auto-tool-choice", Boolean(e.target.value));
                          updateEngineExtraArgs("vllm", next);
                        }}
                      >
                        <option value="">None</option>
                        <option value="qwen4">qwen4</option>
                        <option value="qwen3_coder">qwen3_coder</option>
                        <option value="hermes">hermes</option>
                        <option value="llama3_json">llama3_json</option>
                        <option value="mistral">mistral</option>
                        <option value="deepseek_v3">deepseek_v3</option>
                        <option value="pythonic">pythonic</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="vllm-reasoning-parser">Reasoning Parser</Label>
                      <select
                        id="vllm-reasoning-parser"
                        className={selectClassName}
                        value={vllmReasoningParser}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraValueFlag("vllm", extraVllmArgs, "--reasoning-parser", e.target.value)
                          )
                        }
                      >
                        <option value="">None</option>
                        <option value="qwen4">qwen4</option>
                        <option value="qwen3">qwen3</option>
                        <option value="deepseek_r1">deepseek_r1</option>
                        <option value="granite">granite</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-medium">Chunked Prefill</div>
                        <div className="text-[11px] text-muted-foreground font-mono">--enable-chunked-prefill</div>
                      </div>
                      <Switch
                        checked={vllmChunkedPrefill}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraBoolFlag(
                              "vllm",
                              extraVllmArgs,
                              "--enable-chunked-prefill",
                              checked,
                              "--no-enable-chunked-prefill"
                            )
                          )
                        }
                      />
                    </div>
                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-medium">Enforce Eager</div>
                        <div className="text-[11px] text-muted-foreground font-mono">--enforce-eager</div>
                      </div>
                      <Switch
                        checked={vllmEnforceEager}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraBoolFlag("vllm", extraVllmArgs, "--enforce-eager", checked)
                          )
                        }
                      />
                    </div>
                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-medium">Trust Remote Code</div>
                        <div className="text-[11px] text-muted-foreground font-mono">--trust-remote-code</div>
                      </div>
                      <Switch
                        checked={vllmTrustRemote}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "vllm",
                            updateExtraBoolFlag("vllm", extraVllmArgs, "--trust-remote-code", checked)
                          )
                        }
                      />
                    </div>
                  </div>
                </div>
              ) : engine === "sglang" ? (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    <div className="space-y-1.5">
                      <Label htmlFor="sglang-mem-frac">Static Memory Fraction (0.50–0.95)</Label>
                      <Input
                        id="sglang-mem-frac"
                        type="number"
                        step={0.01}
                        min={0.5}
                        max={0.95}
                        className="font-mono text-xs"
                        value={sglangMemFrac}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag("sglang", extraSglangArgs, "--mem-fraction-static", e.target.value)
                          )
                        }
                      />
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="sglang-kv-dtype">KV Cache Dtype</Label>
                      <select
                        id="sglang-kv-dtype"
                        className={selectClassName}
                        value={sglangKvDtype}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag("sglang", extraSglangArgs, "--kv-cache-dtype", e.target.value)
                          )
                        }
                      >
                        <option value="auto">auto</option>
                        <option value="fp8_e4m3">fp8_e4m3</option>
                        <option value="fp8_e5m2">fp8_e5m2</option>
                        <option value="bf16">bf16</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="sglang-attn">Attention Backend</Label>
                      <select
                        id="sglang-attn"
                        className={selectClassName}
                        value={sglangAttnBackend}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag("sglang", extraSglangArgs, "--attention-backend", e.target.value)
                          )
                        }
                      >
                        <option value="">Auto (Recommended)</option>
                        <option value="flashinfer">flashinfer</option>
                        <option value="fa3">fa3</option>
                        <option value="triton">triton</option>
                        <option value="torch_native">torch_native</option>
                        <option value="qsa">qsa</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="sglang-tool-parser">Tool Call Parser</Label>
                      <select
                        id="sglang-tool-parser"
                        className={selectClassName}
                        value={sglangToolParser}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag("sglang", extraSglangArgs, "--tool-call-parser", e.target.value)
                          )
                        }
                      >
                        <option value="">None</option>
                        <option value="auto">auto</option>
                        <option value="qwen4">qwen4</option>
                        <option value="qwen3_coder">qwen3_coder</option>
                        <option value="qwen25">qwen25</option>
                        <option value="llama3">llama3</option>
                        <option value="mistral">mistral</option>
                        <option value="deepseekv3">deepseekv3</option>
                        <option value="pythonic">pythonic</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="sglang-reasoning-parser">Reasoning Parser</Label>
                      <select
                        id="sglang-reasoning-parser"
                        className={selectClassName}
                        value={sglangReasoningParser}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag("sglang", extraSglangArgs, "--reasoning-parser", e.target.value)
                          )
                        }
                      >
                        <option value="">None</option>
                        <option value="auto">auto</option>
                        <option value="qwen4">qwen4</option>
                        <option value="qwen3">qwen3</option>
                        <option value="qwen3-thinking">qwen3-thinking</option>
                        <option value="deepseek-r1">deepseek-r1</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="sglang-schedule">Schedule Policy</Label>
                      <select
                        id="sglang-schedule"
                        className={selectClassName}
                        value={sglangSchedulePolicy}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag("sglang", extraSglangArgs, "--schedule-policy", e.target.value)
                          )
                        }
                      >
                        <option value="lpm">lpm (longest prefix)</option>
                        <option value="fcfs">fcfs</option>
                        <option value="random">random</option>
                        <option value="dfs-weight">dfs-weight</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-medium">Disable Radix Cache</div>
                        <div className="text-[11px] text-muted-foreground font-mono">--disable-radix-cache</div>
                      </div>
                      <Switch
                        checked={sglangDisableRadix}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraBoolFlag("sglang", extraSglangArgs, "--disable-radix-cache", checked)
                          )
                        }
                      />
                    </div>
                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-medium">Disable CUDA Graph</div>
                        <div className="text-[11px] text-muted-foreground font-mono">--disable-cuda-graph</div>
                      </div>
                      <Switch
                        checked={sglangDisableCudaGraph}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraBoolFlag("sglang", extraSglangArgs, "--disable-cuda-graph", checked)
                          )
                        }
                      />
                    </div>
                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-medium">Trust Remote Code</div>
                        <div className="text-[11px] text-muted-foreground font-mono">--trust-remote-code</div>
                      </div>
                      <Switch
                        checked={sglangTrustRemote}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "sglang",
                            updateExtraBoolFlag("sglang", extraSglangArgs, "--trust-remote-code", checked)
                          )
                        }
                      />
                    </div>
                  </div>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    <div className="space-y-1.5">
                      <Label htmlFor="llama-ngl">GPU Layers (--n-gpu-layers / -ngl)</Label>
                      <Input
                        id="llama-ngl"
                        type="number"
                        min={0}
                        max={999}
                        className="font-mono text-xs"
                        value={llamaGpuLayers}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "llama_cpp",
                            updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--n-gpu-layers", e.target.value)
                          )
                        }
                      />
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="llama-fa">FlashAttention (--flash-attn)</Label>
                      <select
                        id="llama-fa"
                        className={selectClassName}
                        value={llamaFlashAttn}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "llama_cpp",
                            updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--flash-attn", e.target.value)
                          )
                        }
                      >
                        <option value="on">on</option>
                        <option value="auto">auto</option>
                        <option value="off">off</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="llama-ctk">K Cache Quantization (--cache-type-k)</Label>
                      <select
                        id="llama-ctk"
                        className={selectClassName}
                        value={llamaCacheK}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "llama_cpp",
                            updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-type-k", e.target.value)
                          )
                        }
                      >
                        <option value="q8_0">q8_0</option>
                        <option value="f16">f16</option>
                        <option value="bf16">bf16</option>
                        <option value="q4_0">q4_0</option>
                        <option value="q4_1">q4_1</option>
                        <option value="iq4_nl">iq4_nl</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="llama-ctv">V Cache Quantization (--cache-type-v)</Label>
                      <select
                        id="llama-ctv"
                        className={selectClassName}
                        value={llamaCacheV}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "llama_cpp",
                            updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-type-v", e.target.value)
                          )
                        }
                      >
                        <option value="q8_0">q8_0</option>
                        <option value="f16">f16</option>
                        <option value="bf16">bf16</option>
                        <option value="q4_0">q4_0</option>
                        <option value="q4_1">q4_1</option>
                        <option value="iq4_nl">iq4_nl</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <Label htmlFor="llama-reasoning">Reasoning Format (--reasoning-format)</Label>
                      <select
                        id="llama-reasoning"
                        className={selectClassName}
                        value={llamaReasoningFmt}
                        onChange={(e) =>
                          updateEngineExtraArgs(
                            "llama_cpp",
                            updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--reasoning-format", e.target.value)
                          )
                        }
                      >
                        <option value="auto">auto</option>
                        <option value="deepseek">deepseek</option>
                        <option value="none">none</option>
                      </select>
                    </div>

                    <div className="flex items-center justify-between rounded-lg border border-border bg-muted/20 px-3.5 py-2.5 self-end h-9">
                      <div>
                        <span className="text-xs font-medium">Jinja Templates</span>
                        <span className="ml-1.5 text-[11px] text-muted-foreground font-mono">--jinja</span>
                      </div>
                      <Switch
                        checked={llamaJinja}
                        onCheckedChange={(checked) =>
                          updateEngineExtraArgs(
                            "llama_cpp",
                            updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--jinja", checked)
                          )
                        }
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Full Launch Command Editor */}
            <div className="space-y-3 border-t border-border pt-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Terminal className="h-4 w-4 text-muted-foreground" />
                  <div>
                    <div className="text-xs font-semibold text-foreground">Full Launch Command Editor</div>
                    <p className="text-[11px] text-muted-foreground">
                      Executed as a strict <code className="font-mono">argv</code> array with no shell. Shell operators, quotes, escapes, and unknown flags are blocked.
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <ActionTooltip
                    content="Check this command against the server's strict allowlist (blocks shell operators and unknown flags) and sync UI fields"
                    wrap
                  >
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      disabled={commandValidating || !launchCommandText.trim()}
                      onClick={() => void handleValidateCommand()}
                    >
                      {commandValidating ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <ShieldCheck className="h-3.5 w-3.5" />
                      )}
                      Validate Command
                    </Button>
                  </ActionTooltip>
                  <ActionTooltip content="Discard manual edits and regenerate the launch command from the structured fields above">
                    <Button type="button" size="sm" variant="ghost" onClick={handleResetCommand}>
                      <RotateCcw className="h-3.5 w-3.5" />
                      Reset to Generated
                    </Button>
                  </ActionTooltip>
                </div>
              </div>

              <textarea
                aria-label="Full launch command"
                rows={4}
                spellCheck={false}
                value={launchCommandText}
                onChange={(e) => {
                  setLaunchCommandText(e.target.value);
                  setCommandDirty(true);
                  setCommandStatus("unvalidated");
                  setCommandError(null);
                }}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-3.5 font-mono text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />

              {/* Inline Security Status */}
              {commandStatus === "valid" ? (
                <div
                  role="status"
                  className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300"
                >
                  <ShieldCheck className="h-4 w-4 shrink-0" />
                  <span>Validated: safe allowlisted arguments only (no shell execution)</span>
                </div>
              ) : commandStatus === "invalid" && commandError ? (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400"
                >
                  <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5" />
                  <div className="space-y-0.5">
                    <div className="font-medium">Command Rejected by Security Allowlist</div>
                    <p className="font-mono text-[11px] leading-relaxed break-words">{commandError}</p>
                  </div>
                </div>
              ) : commandStatus === "unvalidated" ? (
                <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/8 px-3 py-2 text-xs text-amber-700 dark:text-amber-300">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  <span>Command edited. Click Validate Command to verify allowlisted flags before saving.</span>
                </div>
              ) : null}

              {/* Collapsible Allowed Flags Reference Pill Table */}
              <div className="rounded-xl border border-border bg-muted/20">
                <ActionTooltip content="Show or hide the full list of allowlisted flags, value bounds, and blocked operators">
                  <button
                    type="button"
                    onClick={() => setFlagsRefOpen((v) => !v)}
                    className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-foreground hover:bg-muted/35 transition-colors cursor-pointer rounded-xl"
                  >
                    <span>
                      Allowed Flags Reference ({engineDisplayShort}
                      {engineSchema ? ` · ${engineSchema.flags.length} flags` : ""})
                    </span>
                    {flagsRefOpen ? (
                      <ChevronUp className="h-3.5 w-3.5 text-muted-foreground" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" />
                    )}
                  </button>
                </ActionTooltip>

                {flagsRefOpen ? (
                  <div className="border-t border-border p-3.5 space-y-3">
                    {schemaLoading ? (
                      <div className="flex items-center gap-2 text-xs text-muted-foreground">
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        Loading allowlisted flags schema...
                      </div>
                    ) : schema && engineSchema ? (
                      <>
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                          {engineSchema.flags.map((spec) => (
                            <div
                              key={spec.flag}
                              className="rounded-lg border border-border bg-card px-3 py-2 space-y-1"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-1.5">
                                <div className="flex flex-wrap items-center gap-1">
                                  <code className="font-mono text-[11px] font-semibold text-foreground">
                                    {spec.flag}
                                  </code>
                                  {spec.aliases.map((al) => (
                                    <code
                                      key={al}
                                      className="rounded bg-muted px-1 py-0.5 font-mono text-[10px] text-muted-foreground"
                                    >
                                      {al}
                                    </code>
                                  ))}
                                </div>
                                <div className="flex items-center gap-1">
                                  {spec.managed ? (
                                    <Badge variant="outline" className="text-[9px] px-1.5 py-0">
                                      managed
                                    </Badge>
                                  ) : null}
                                  <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                                    {formatFlagConstraint(spec)}
                                  </span>
                                </div>
                              </div>
                              <p className="text-[11px] text-muted-foreground leading-snug">{spec.description}</p>
                            </div>
                          ))}
                        </div>

                        <div className="pt-2 border-t border-border/70 space-y-1.5 text-[11px] text-muted-foreground">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-medium text-foreground">Protected (auto-managed, always blocked):</span>
                            {schema.protected_flags.map((pf) => (
                              <code key={pf} className="rounded bg-red-500/10 px-1.5 py-0.5 font-mono text-[10px] text-red-600 dark:text-red-400">
                                {pf}
                              </code>
                            ))}
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-medium text-foreground">Blocked operators &amp; escapes:</span>
                            <code className="font-mono text-[10px] text-muted-foreground">
                              {schema.forbidden_operators.join(" ")} \n \r \t \0
                            </code>
                          </div>
                        </div>
                      </>
                    ) : (
                      <p className="text-xs text-muted-foreground">
                        Allowed flags reference unavailable right now.
                      </p>
                    )}
                  </div>
                ) : null}
              </div>
            </div>
          </CardContent>
        ) : null}
      </Card>

      {/* Automation & Cost Guard */}
      <Card>
        <CardHeader>
          <CardTitle>Automation &amp; Cost Guard</CardTitle>
          <CardDescription>Keep your runtime warm and automatically release GPUs on idle, duration, or Compute Unit caps.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className={`text-sm font-medium ${!canLaunch ? "text-muted-foreground" : ""}`}>
                Auto-recover on startup
              </div>
              <div className="text-xs text-muted-foreground">
                Resume or provision a GPU automatically when the container starts.
              </div>
              {!canLaunch ? (
                <div className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">{launchBlockReason}</div>
              ) : null}
            </div>
            <ActionTooltip content={!canLaunch ? launchBlockReason : "Automatically resume GPU provisioning when the dashboard container starts"} wrap>
              <Switch
                checked={canLaunch ? autostart : false}
                disabled={!canLaunch}
                onCheckedChange={setAutostart}
              />
            </ActionTooltip>
          </div>

          <div className="flex items-center justify-between border-t border-border pt-4">
            <div>
              <div className="text-sm font-medium">Keep-alive heartbeat</div>
              <div className="text-xs text-muted-foreground">Ping the remote runtime every 45 seconds so Colab never idles out.</div>
            </div>
            <Switch checked={autoPing} onCheckedChange={setAutoPing} />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <div>
              <div className="text-sm font-medium">Idle auto-stop</div>
              <div className="text-xs text-muted-foreground">
                Automatically stop the GPU after sustained inactivity (GPU util &lt; 5%).
                {hasLiveSession && costGuard ? ` Currently idle: ${costGuard.idle_minutes.toFixed(1)} min.` : ""}
              </div>
            </div>
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5">
                <Input
                  type="number"
                  min={5}
                  max={720}
                  step={5}
                  className="w-20 font-mono"
                  value={idleStopMinutes}
                  onChange={(e) => setIdleStopMinutes(Number(e.target.value) || 30)}
                />
                <span className="text-xs text-muted-foreground">min</span>
              </div>
              <Switch checked={idleStopEnabled} onCheckedChange={setIdleStopEnabled} />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <div>
              <div className="text-sm font-medium">Max session duration</div>
              <div className="text-xs text-muted-foreground">
                Stop the GPU automatically after this many hours (0 = unlimited).
                {hasLiveSession && costGuard ? ` Elapsed: ${costGuard.session_hours.toFixed(2)} hrs.` : ""}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <Input
                type="number"
                min={0}
                max={24}
                step={0.5}
                className="w-20 font-mono"
                value={maxSessionHours}
                onChange={(e) => setMaxSessionHours(Math.max(0, Math.min(24, Number(e.target.value) || 0)))}
              />
              <span className="text-xs text-muted-foreground">hrs</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <div>
              <div className="text-sm font-medium">Per-session CU spend cap</div>
              <div className="text-xs text-muted-foreground">
                Stop the GPU if a single session spends this many Compute Units (0 = unlimited).
                {hasLiveSession && costGuard ? ` Session spend: ${costGuard.session_cu_spent.toFixed(2)} CU.` : ""}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <Input
                type="number"
                min={0}
                max={1000}
                step={5}
                className="w-20 font-mono"
                value={maxSessionCuSpend}
                onChange={(e) => setMaxSessionCuSpend(Math.max(0, Math.min(1000, Number(e.target.value) || 0)))}
              />
              <span className="text-xs text-muted-foreground">CU</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <div>
              <div className="text-sm font-medium">Stop GPU at low Compute Unit floor</div>
              <div className="text-xs text-muted-foreground">Automatically release the VM when remaining credits fall below threshold.</div>
            </div>
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5">
                <Input
                  type="number"
                  min={0}
                  step={5}
                  className="w-20 font-mono"
                  value={minCuFloor}
                  onChange={(e) => setMinCuFloor(Number(e.target.value) || 0)}
                />
                <span className="text-xs text-muted-foreground">CU</span>
              </div>
              <Switch checked={autoStopFloor} onCheckedChange={setAutoStopFloor} />
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Sticky Save Action Bar */}
      <div className="flex flex-wrap items-center justify-end gap-3">
        {commandStatus === "invalid" ? (
          <span className="text-xs text-red-600 dark:text-red-400">
            Resolve or reset the invalid launch command before saving.
          </span>
        ) : null}
        <ActionTooltip
          content={
            hasLiveSession
              ? "Save settings to PostgreSQL without restarting the active model server"
              : "Save engine, model, scaling, and cost guard settings to PostgreSQL"
          }
          wrap
        >
          <Button
            variant={hasLiveSession ? "secondary" : "default"}
            disabled={saving || commandStatus === "invalid"}
            onClick={() => void handleSave(false)}
          >
            <Save className="h-3.5 w-3.5" />
            Save Configuration
          </Button>
        </ActionTooltip>
        {hasLiveSession ? (
          <ActionTooltip
            content={
              commandStatus === "invalid"
                ? "Fix or reset the invalid launch command first."
                : !canLaunch
                ? launchBlockReason
                : `Save settings and immediately restart ${engineDisplayShort} on your active Colab GPU VM (keeps the GPU VM allocated)`
            }
            wrap
          >
            <Button
              disabled={saving || !canApplyLive || commandStatus === "invalid"}
              onClick={() => void handleSave(true)}
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Save &amp; Apply to Live {engineDisplayShort}
            </Button>
          </ActionTooltip>
        ) : null}
      </div>
    </div>
  );
}
