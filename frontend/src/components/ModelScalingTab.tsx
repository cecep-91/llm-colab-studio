import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Calculator,
  Check,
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
  ShieldCheck,
  Undo2,
} from "lucide-react";
import type {
  AppSnapshot,
  ConcurrencyResult,
  EngineId,
  GgufQuantOption,
  GpuTier,
  LaunchCommandSchema,
  LaunchCommandValidateResponse,
  ModelInspectResponse,
  ModelInspection,
  ParsedLaunchCommand,
} from "@/types";
import { apiRequest, UnauthorizedError } from "@/lib/api";
import { formatTierBadge, getEngineDisplay, hasActiveSession } from "@/lib/format";
import type { ToastVariant } from "@/lib/toast";
import {
  ALL_GPU_SPECS,
  CONTEXT_PRESETS,
  CURATED_GGUF_EXAMPLES,
  DEFAULT_EXTRA_LLAMA_ARGS,
  DEFAULT_EXTRA_SGLANG_ARGS,
  DEFAULT_EXTRA_VLLM_ARGS,
  ENGINE_OPTIONS,
  HIGH_VRAM_GPU_SPECS,
  buildGeneratedCommand,
  formatTpsRange,
  getExtraFlagValue,
  updateExtraBoolFlag,
  updateExtraValueFlag,
} from "@/lib/launchArgs";
import { cn } from "@/lib/utils";
import { AdvancedCommandEditor } from "@/components/AdvancedCommandEditor";
import { ColabOAuthDialog } from "@/components/ColabOAuthDialog";
import { CostGuardPanel, clampNum } from "@/components/CostGuardPanel";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { DynamicTileRow } from "@/components/ui/dynamic-tile";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ActionTooltip } from "@/components/ui/tooltip";

function parseGpuChain(raw?: string[]): GpuTier[] {
  const valid = (raw || ["G4", "H100", "A100"]).filter((g): g is GpuTier =>
    ["G4", "H100", "A100", "L4", "T4"].includes(g)
  );
  return valid.length > 0 ? valid : ["G4", "H100", "A100"];
}

function computeKvDtypeForPreview(
  engine: EngineId,
  extraVllmArgs: string,
  extraSglangArgs: string,
  extraLlamaArgs: string
): string {
  if (engine === "llama_cpp") {
    const ctk = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-k") || "f16";
    const ctv = getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-v") || "f16";
    return `${ctk}/${ctv}`;
  }
  if (engine === "sglang") {
    return getExtraFlagValue("sglang", extraSglangArgs, "--kv-cache-dtype") || "auto";
  }
  return getExtraFlagValue("vllm", extraVllmArgs, "--kv-cache-dtype") || "auto";
}

function computeGpuMemUtilForPreview(
  engine: EngineId,
  extraVllmArgs: string,
  extraSglangArgs: string
): number {
  if (engine === "sglang") {
    const raw = Number(getExtraFlagValue("sglang", extraSglangArgs, "--mem-fraction-static"));
    return Number.isFinite(raw) && raw >= 0.5 && raw <= 0.95 ? raw : 0.88;
  }
  if (engine === "vllm") {
    const raw = Number(getExtraFlagValue("vllm", extraVllmArgs, "--gpu-memory-utilization"));
    return Number.isFinite(raw) && raw >= 0.5 && raw <= 0.98 ? raw : 0.92;
  }
  return 0.92;
}

function computeModelMetaKey(meta: ModelInspection | null): string {
  return meta
    ? `${meta.model_id}|${meta.verified}|${meta.weights_gib ?? ""}|${meta.selected_gguf_quant ?? ""}|${meta.arch_known}`
    : "";
}

function buildPreviewReqKey(params: {
  engine: EngineId;
  model: string;
  ggufQuant: string;
  maxLen: number;
  kvDtypeForPreview: string;
  gpuMemUtilForPreview: number;
  enableRamOffload: boolean;
  gpuChainKey: string;
  modelMetaKey: string;
  detectedRamGib: number | null;
  liveGpuName: string;
  liveVramMib: number | null;
}): string {
  return JSON.stringify(params);
}

export function ModelScalingTab({
  snapshot,
  onSaved,
  onDirtyChange,
  onRestartEngine,
  onToast,
}: {
  snapshot: AppSnapshot;
  onSaved: () => Promise<void> | void;
  onDirtyChange?: (dirty: boolean) => void;
  onRestartEngine: () => Promise<void> | void;
  onToast: (msg: string, variant?: ToastVariant) => void;
}) {
  const { config, curated_models, state } = snapshot;
  const connectedEmail = state.account.email || "";
  const gpuAvail = state.gpu_availability;
  const canLaunch = Boolean(gpuAvail?.can_launch);
  const hasLiveSession = hasActiveSession(snapshot);
  const canApplyLive = canLaunch && hasLiveSession;
  const costGuard = state.cost_guard;
  const detectedRamGib = state.remote.vm?.ram_total_gib ?? null;
  const liveGpuName = state.remote.gpu?.name ?? state.sessions[0]?.hardware ?? "";
  const liveVramMib = state.remote.gpu?.mem_total_mib ?? null;

  const [oauthOpen, setOauthOpen] = useState(false);
  const [formDirty, setFormDirty] = useState(false);

  // Core engine & model state
  const [engine, setEngine] = useState<EngineId>(config.engine || "vllm");
  const [model, setModel] = useState(config.model);
  const [ggufFile, setGgufFile] = useState(config.gguf_file || "");
  const [ggufQuant, setGgufQuant] = useState(config.gguf_quant || "");
  const [servedName, setServedName] = useState(config.served_model_name);
  const [maxLen, setMaxLen] = useState(config.max_model_len);
  const [autoConcurrency, setAutoConcurrency] = useState(config.auto_concurrency);
  const [manualSeqsText, setManualSeqsText] = useState(String(config.max_num_seqs));
  const [enableRamOffload, setEnableRamOffload] = useState(Boolean(config.enable_ram_offload));
  const [gpuChain, setGpuChain] = useState<GpuTier[]>(() => parseGpuChain(config.gpu_chain));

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

  // Automation & Cost Guard state (string-backed numeric inputs allow Backspace/clearing cleanly)
  const [autostart, setAutostart] = useState(config.autostart);
  const [autoPing, setAutoPing] = useState(config.auto_ping_enabled);
  const [autoStopFloor, setAutoStopFloor] = useState(config.auto_stop_on_floor);
  const [minCuFloorText, setMinCuFloorText] = useState(String(config.min_cu_floor ?? 15));
  const [idleStopEnabled, setIdleStopEnabled] = useState(Boolean(config.idle_stop_enabled));
  const [idleStopMinutesText, setIdleStopMinutesText] = useState(String(config.idle_stop_minutes ?? 30));
  const [maxSessionHoursText, setMaxSessionHoursText] = useState(String(config.max_session_hours ?? 0));
  const [maxSessionCuSpendText, setMaxSessionCuSpendText] = useState(String(config.max_session_cu_spend ?? 0));

  // Dynamic concurrency preview
  const [preview, setPreview] = useState<ConcurrencyResult>(snapshot.concurrency);
  const [saving, setSaving] = useState(false);

  // Collapsible Advanced Configurator & Safe Launch Command Editor state
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [flagsRefOpen, setFlagsRefOpen] = useState(false);
  const [schema, setSchema] = useState<LaunchCommandSchema | null>(snapshot.allowed_launch_args ?? null);
  const [schemaLoading, setSchemaLoading] = useState(false);
  const schemaFetchStartedRef = useRef(Boolean(snapshot.allowed_launch_args));
  const [commandDirty, setCommandDirty] = useState(false);
  const [launchCommandText, setLaunchCommandText] = useState(snapshot.launch_command_preview || "");
  const [commandValidating, setCommandValidating] = useState(false);
  const [commandStatus, setCommandStatus] = useState<"idle" | "unvalidated" | "valid" | "invalid">("idle");
  const [commandError, setCommandError] = useState<string | null>(null);

  // Sync local form fields when server config changes externally (e.g. another tab or auto-concurrency)
  // while never overwriting active unsaved user edits.
  const serverConfigSig = useMemo(
    () =>
      JSON.stringify([
        config.engine || "vllm",
        config.model,
        config.gguf_file || "",
        config.gguf_quant || "",
        config.served_model_name,
        config.max_model_len,
        config.auto_concurrency,
        config.max_num_seqs,
        Boolean(config.enable_ram_offload),
        config.gpu_chain,
        config.extra_vllm_args ?? "",
        config.extra_sglang_args ?? "",
        config.extra_llama_args ?? "",
        config.model_meta?.model_id ?? "",
        config.model_meta?.selected_gguf_quant ?? "",
        config.autostart,
        config.auto_ping_enabled,
        config.auto_stop_on_floor,
        config.min_cu_floor,
        Boolean(config.idle_stop_enabled),
        config.idle_stop_minutes,
        config.max_session_hours,
        config.max_session_cu_spend,
      ]),
    [config]
  );

  const verifyAbortRef = useRef<AbortController | null>(null);
  const verifySeqRef = useRef(0);
  const validateAbortRef = useRef<AbortController | null>(null);
  const validateSeqRef = useRef(0);
  const previewSeqRef = useRef(0);

  useEffect(() => {
    return () => {
      verifySeqRef.current += 1;
      verifyAbortRef.current?.abort();
      verifyAbortRef.current = null;
      validateSeqRef.current += 1;
      validateAbortRef.current?.abort();
      validateAbortRef.current = null;
      previewSeqRef.current += 1;
    };
  }, []);

  const restoreFromConfig = useCallback(() => {
    verifySeqRef.current += 1;
    verifyAbortRef.current?.abort();
    verifyAbortRef.current = null;
    setInspecting(false);
    validateSeqRef.current += 1;
    validateAbortRef.current?.abort();
    validateAbortRef.current = null;
    setCommandValidating(false);
    setEngine(config.engine || "vllm");
    setModel(config.model);
    setGgufFile(config.gguf_file || "");
    setGgufQuant(config.gguf_quant || "");
    setServedName(config.served_model_name);
    setMaxLen(config.max_model_len);
    setAutoConcurrency(config.auto_concurrency);
    setManualSeqsText(String(config.max_num_seqs));
    setEnableRamOffload(Boolean(config.enable_ram_offload));
    setGpuChain(parseGpuChain(config.gpu_chain));
    setExtraVllmArgs(config.extra_vllm_args ?? DEFAULT_EXTRA_VLLM_ARGS);
    setExtraSglangArgs(config.extra_sglang_args ?? DEFAULT_EXTRA_SGLANG_ARGS);
    setExtraLlamaArgs(config.extra_llama_args ?? DEFAULT_EXTRA_LLAMA_ARGS);
    setModelMeta(config.model_meta ?? null);
    setInspectError(null);
    setAutostart(config.autostart);
    setAutoPing(config.auto_ping_enabled);
    setAutoStopFloor(config.auto_stop_on_floor);
    setMinCuFloorText(String(config.min_cu_floor ?? 15));
    setIdleStopEnabled(Boolean(config.idle_stop_enabled));
    setIdleStopMinutesText(String(config.idle_stop_minutes ?? 30));
    setMaxSessionHoursText(String(config.max_session_hours ?? 0));
    setMaxSessionCuSpendText(String(config.max_session_cu_spend ?? 0));
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
    setFormDirty(false);
  }, [config]);

  useEffect(() => {
    onDirtyChange?.(formDirty);
  }, [formDirty, onDirtyChange]);

  useEffect(() => {
    return () => {
      onDirtyChange?.(false);
    };
  }, [onDirtyChange]);

  const lastSyncedSigRef = useRef<string>(serverConfigSig);
  useEffect(() => {
    if (formDirty || saving) return;
    if (serverConfigSig === lastSyncedSigRef.current) return;
    lastSyncedSigRef.current = serverConfigSig;
    restoreFromConfig();
  }, [serverConfigSig, formDirty, saving, restoreFromConfig]);

  useEffect(() => {
    if (snapshot.allowed_launch_args && !schema) {
      setSchema(snapshot.allowed_launch_args);
      schemaFetchStartedRef.current = true;
    }
  }, [snapshot.allowed_launch_args, schema]);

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

  const activeModelMeta = useMemo(() => {
    if (!modelMeta) return null;
    if (modelMeta.model_id.trim().toLowerCase() !== model.trim().toLowerCase()) {
      return null;
    }
    return modelMeta;
  }, [modelMeta, model]);

  const activeExtraArgs =
    engine === "sglang" ? extraSglangArgs : engine === "llama_cpp" ? extraLlamaArgs : extraVllmArgs;

  const kvDtypeForPreview = useMemo(
    () => computeKvDtypeForPreview(engine, extraVllmArgs, extraSglangArgs, extraLlamaArgs),
    [engine, extraLlamaArgs, extraSglangArgs, extraVllmArgs]
  );

  const gpuMemUtilForPreview = useMemo(
    () => computeGpuMemUtilForPreview(engine, extraVllmArgs, extraSglangArgs),
    [engine, extraSglangArgs, extraVllmArgs]
  );

  const activeModelMetaRef = useRef<ModelInspection | null>(activeModelMeta);
  activeModelMetaRef.current = activeModelMeta;
  const autoConcurrencyRef = useRef<boolean>(autoConcurrency);
  autoConcurrencyRef.current = autoConcurrency;
  const engineRef = useRef<EngineId>(engine);
  engineRef.current = engine;
  const launchCommandTextRef = useRef<string>(launchCommandText);
  launchCommandTextRef.current = launchCommandText;
  const extraVllmArgsRef = useRef<string>(extraVllmArgs);
  extraVllmArgsRef.current = extraVllmArgs;
  const extraSglangArgsRef = useRef<string>(extraSglangArgs);
  extraSglangArgsRef.current = extraSglangArgs;
  const extraLlamaArgsRef = useRef<string>(extraLlamaArgs);
  extraLlamaArgsRef.current = extraLlamaArgs;
  const maxLenRef = useRef<number>(maxLen);
  maxLenRef.current = maxLen;
  const enableRamOffloadRef = useRef<boolean>(enableRamOffload);
  enableRamOffloadRef.current = enableRamOffload;

  const modelMetaKey = computeModelMetaKey(activeModelMeta);
  const gpuChainKey = gpuChain.join(",");
  const gpuChainKeyRef = useRef<string>(gpuChainKey);
  gpuChainKeyRef.current = gpuChainKey;

  const currentPreviewReqKey = buildPreviewReqKey({
    engine,
    model: model.trim(),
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
  // Seed on mount from initial snapshot.concurrency to avoid a redundant POST on tab open
  const lastPreviewReqKeyRef = useRef<string>(currentPreviewReqKey);

  // Debounced dynamic VRAM & concurrency recalculation with AbortController & sequence ID
  useEffect(() => {
    const cleanModel = model.trim();
    if (!cleanModel) return;

    const reqKey = buildPreviewReqKey({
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

    const seq = ++previewSeqRef.current;
    const controller = new AbortController();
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
        signal: controller.signal,
      })
        .then((res) => {
          if (controller.signal.aborted || seq !== previewSeqRef.current) return;
          lastPreviewReqKeyRef.current = reqKey;
          setPreview(res);
          if (res.known && res.recommended_seqs != null && autoConcurrencyRef.current) {
            setManualSeqsText(String(res.recommended_seqs));
          }
        })
        .catch(() => {
          // Keep previous preview silently on transient or aborted errors
        });
    }, 250);

    return () => {
      controller.abort();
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

  // Fallback fetch of Allowed Flags Schema only when snapshot didn't already supply it
  useEffect(() => {
    if (!advancedOpen || schema || schemaFetchStartedRef.current) return;
    schemaFetchStartedRef.current = true;
    setSchemaLoading(true);
    apiRequest<LaunchCommandSchema>("/api/launch-command/schema")
      .then((res) => setSchema(res))
      .catch(() => {
        schemaFetchStartedRef.current = false;
      })
      .finally(() => setSchemaLoading(false));
  }, [advancedOpen, schema]);

  const maxSeqsLimit = engine === "llama_cpp" ? 32 : 64;
  const isPreviewKnown = preview.known !== false;
  const manualSeqsNum = clampNum(manualSeqsText, config.max_num_seqs || 1, 1, maxSeqsLimit, true);
  const effectiveSeqs =
    isPreviewKnown && autoConcurrency && preview.recommended_seqs != null
      ? preview.recommended_seqs
      : manualSeqsNum;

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

  useEffect(() => {
    if (!commandDirty) {
      setLaunchCommandText(generatedCommand);
    }
  }, [generatedCommand, commandDirty]);

  // VRAM bar math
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

  const previewAllowsMidGpus =
    (preview.by_gpu?.L4 ?? 0) > 0 || (preview.by_gpu?.T4 ?? 0) > 0;
  const showMidGpuTiers =
    engine === "llama_cpp" ||
    gpuChain.some((g) => g === "L4" || g === "T4") ||
    previewAllowsMidGpus;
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
    const seq = ++verifySeqRef.current;
    verifyAbortRef.current?.abort();
    const controller = new AbortController();
    verifyAbortRef.current = controller;

    setInspecting(true);
    setInspectError(null);
    try {
      const res = await apiRequest<ModelInspectResponse>("/api/model/inspect", {
        method: "POST",
        body: JSON.stringify({
          model: targetRepo,
          gguf_quant: overrideRepo ? undefined : ggufQuant || undefined,
          max_model_len: maxLenRef.current,
          enable_ram_offload: enableRamOffloadRef.current,
        }),
        signal: controller.signal,
      });

      if (controller.signal.aborted || seq !== verifySeqRef.current) return;

      const insp = res.inspection;
      setModelMeta(insp);
      setFormDirty(true);

      let nextEngine: EngineId = engineRef.current;
      let nextGgufQuant = overrideRepo ? "" : ggufQuant;

      if (!insp.verified) {
        setInspectError(insp.error || "Unable to verify repository on HuggingFace Hub.");
        if (res.concurrency) {
          lastPreviewReqKeyRef.current = buildPreviewReqKey({
            engine: nextEngine,
            model: targetRepo,
            ggufQuant: nextGgufQuant,
            maxLen: maxLenRef.current,
            kvDtypeForPreview: computeKvDtypeForPreview(
              nextEngine,
              extraVllmArgsRef.current,
              extraSglangArgsRef.current,
              extraLlamaArgsRef.current
            ),
            gpuMemUtilForPreview: computeGpuMemUtilForPreview(
              nextEngine,
              extraVllmArgsRef.current,
              extraSglangArgsRef.current
            ),
            enableRamOffload: enableRamOffloadRef.current,
            gpuChainKey: gpuChainKeyRef.current,
            modelMetaKey: computeModelMetaKey(insp),
            detectedRamGib,
            liveGpuName,
            liveVramMib,
          });
          setPreview(res.concurrency);
        }
        return;
      }

      if (insp.format === "gguf") {
        nextEngine = "llama_cpp";
        setEngine("llama_cpp");
        const chosen =
          insp.gguf_quants.find((q) => q.quant === insp.selected_gguf_quant) ||
          insp.gguf_quants[0] ||
          null;
        if (chosen) {
          nextGgufQuant = chosen.quant;
          setGgufQuant(chosen.quant);
          setGgufFile(chosen.primary_file);
        }
        setCommandDirty(false);
        setCommandStatus("idle");
        setCommandError(null);
      } else if (insp.format === "safetensors") {
        nextGgufQuant = "";
        setGgufQuant("");
        setGgufFile("");
        if (engineRef.current === "llama_cpp") {
          nextEngine = "vllm";
          setEngine("vllm");
        }
        setCommandDirty(false);
        setCommandStatus("idle");
        setCommandError(null);
      }

      if (res.concurrency) {
        lastPreviewReqKeyRef.current = buildPreviewReqKey({
          engine: nextEngine,
          model: targetRepo,
          ggufQuant: nextGgufQuant,
          maxLen: maxLenRef.current,
          kvDtypeForPreview: computeKvDtypeForPreview(
            nextEngine,
            extraVllmArgsRef.current,
            extraSglangArgsRef.current,
            extraLlamaArgsRef.current
          ),
          gpuMemUtilForPreview: computeGpuMemUtilForPreview(
            nextEngine,
            extraVllmArgsRef.current,
            extraSglangArgsRef.current
          ),
          enableRamOffload: enableRamOffloadRef.current,
          gpuChainKey: gpuChainKeyRef.current,
          modelMetaKey: computeModelMetaKey(insp),
          detectedRamGib,
          liveGpuName,
          liveVramMib,
        });
        setPreview(res.concurrency);
        if (res.concurrency.known && autoConcurrencyRef.current && res.concurrency.recommended_seqs != null) {
          setManualSeqsText(String(res.concurrency.recommended_seqs));
        }
      }
      onToast(
        insp.format === "gguf"
          ? `Verified GGUF repository (${insp.gguf_quants.length} quant${insp.gguf_quants.length === 1 ? "" : "s"} detected).`
          : `Verified ${insp.precision_label || insp.format} repository on HuggingFace.`,
        "success"
      );
    } catch (err) {
      if (controller.signal.aborted || seq !== verifySeqRef.current) return;
      if (err instanceof UnauthorizedError) return;
      setInspectError(err instanceof Error ? err.message : "Model inspection failed.");
    } finally {
      if (seq === verifySeqRef.current) {
        setInspecting(false);
        if (verifyAbortRef.current === controller) {
          verifyAbortRef.current = null;
        }
      }
    }
  }

  function handleSelectGgufQuant(q: GgufQuantOption) {
    setFormDirty(true);
    setEngine("llama_cpp");
    setGgufQuant(q.quant);
    setGgufFile(q.primary_file);
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
  }

  function handleEngineChange(nextEngine: EngineId) {
    setFormDirty(true);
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
    setFormDirty(true);
    setGpuChain((prev) => {
      if (prev.includes(tier)) {
        if (prev.length <= 1) return prev;
        return prev.filter((g) => g !== tier);
      }
      return [...prev, tier];
    });
  }

  function moveGpuInChain(tier: GpuTier, delta: -1 | 1) {
    setFormDirty(true);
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
    setFormDirty(true);
    if (targetEngine === "sglang") setExtraSglangArgs(nextRaw);
    else if (targetEngine === "llama_cpp") setExtraLlamaArgs(nextRaw);
    else setExtraVllmArgs(nextRaw);
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
  }

  async function handleValidateCommand(): Promise<LaunchCommandValidateResponse | null> {
    const raw = launchCommandTextRef.current.trim();
    if (!raw) {
      setCommandStatus("invalid");
      setCommandError("Launch command cannot be empty.");
      return null;
    }
    const seq = ++validateSeqRef.current;
    validateAbortRef.current?.abort();
    const controller = new AbortController();
    validateAbortRef.current = controller;

    setCommandValidating(true);
    setCommandError(null);
    try {
      const res = await apiRequest<LaunchCommandValidateResponse>("/api/launch-command/validate", {
        method: "POST",
        body: JSON.stringify({ command: raw }),
        signal: controller.signal,
      });
      if (
        controller.signal.aborted ||
        seq !== validateSeqRef.current ||
        launchCommandTextRef.current.trim() !== raw
      ) {
        return null;
      }
      setCommandStatus("valid");
      setCommandError(null);

      const p = res.parsed;
      if (p) {
        setFormDirty(true);
        setEngine(p.engine);
        setModel(p.model);
        if (p.engine === "llama_cpp") {
          setGgufFile(p.gguf_file || "");
          if (p.gguf_file && activeModelMetaRef.current?.gguf_quants?.length) {
            const matchedQuant = activeModelMetaRef.current.gguf_quants.find(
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
          setManualSeqsText(String(p.max_num_seqs));
        }
        if (p.canonical_command) setLaunchCommandText(p.canonical_command);
      }
      return res;
    } catch (err) {
      if (
        controller.signal.aborted ||
        seq !== validateSeqRef.current ||
        launchCommandTextRef.current.trim() !== raw
      ) {
        return null;
      }
      if (err instanceof UnauthorizedError) return null;
      setCommandStatus("invalid");
      setCommandError(err instanceof Error ? err.message : "Launch command validation failed.");
      return null;
    } finally {
      if (seq === validateSeqRef.current) {
        setCommandValidating(false);
        if (validateAbortRef.current === controller) {
          validateAbortRef.current = null;
        }
      }
    }
  }

  function handleResetCommand() {
    validateSeqRef.current += 1;
    validateAbortRef.current?.abort();
    validateAbortRef.current = null;
    setCommandValidating(false);
    setCommandDirty(false);
    setCommandStatus("idle");
    setCommandError(null);
    setLaunchCommandText(generatedCommand);
  }

  async function handleSave(andRestart: boolean) {
    if (commandStatus === "invalid") {
      onToast("Fix or reset the invalid launch command before saving.", "error");
      return;
    }

    let validatedCommandToSave: string | undefined;
    let parsedOverride: ParsedLaunchCommand | null = null;
    if (commandDirty) {
      if (commandStatus !== "valid") {
        const check = await handleValidateCommand();
        if (!check?.valid) {
          onToast("Launch command failed security validation.", "error");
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
    const allowMidGpusOnSave = finalEngine === "llama_cpp" || previewAllowsMidGpus;
    const finalGpuChain: GpuTier[] = allowMidGpusOnSave
      ? gpuChain
      : (() => {
          const highOnly = gpuChain.filter((g) => g === "G4" || g === "H100" || g === "A100");
          return highOnly.length > 0 ? highOnly : (["G4", "H100", "A100"] as GpuTier[]);
        })();

    const finalMinCuFloor = clampNum(minCuFloorText, 15, 0, 100000);
    const finalIdleMin = clampNum(idleStopMinutesText, 30, 5, 720, true);
    const finalMaxHours = clampNum(maxSessionHoursText, 0, 0, 24);
    const finalMaxCuSpend = clampNum(maxSessionCuSpendText, 0, 0, 1000);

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
        min_cu_floor: finalMinCuFloor,
        idle_stop_enabled: idleStopEnabled,
        idle_stop_minutes: finalIdleMin,
        max_session_hours: finalMaxHours,
        max_session_cu_spend: finalMaxCuSpend,
      };
      if (validatedCommandToSave) {
        payload.launch_command = validatedCommandToSave;
      }

      await apiRequest("/api/config", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setMinCuFloorText(String(finalMinCuFloor));
      setIdleStopMinutesText(String(finalIdleMin));
      setMaxSessionHoursText(String(finalMaxHours));
      setMaxSessionCuSpendText(String(finalMaxCuSpend));
      setManualSeqsText(String(finalSeqs));
      setCommandDirty(false);
      setFormDirty(false);
      await onSaved();
      if (andRestart) {
        await onRestartEngine();
      } else {
        onToast(
          `Saved settings (${getEngineDisplay(finalEngine).short}, alias '${finalServedName}', ${finalSeqs} concurrent users).`,
          "success"
        );
      }
    } catch (err) {
      if (err instanceof UnauthorizedError) return;
      const msg = err instanceof Error ? err.message : "Failed to save configuration";
      if (commandDirty) {
        setCommandStatus("invalid");
        setCommandError(msg);
      }
      onToast(msg, "error");
    } finally {
      setSaving(false);
    }
  }

  const engineDisplayShort = getEngineDisplay(engine).short;
  const engineAliasFlag = engine === "llama_cpp" ? "--alias" : "--served-model-name";
  const ramOffload = preview.ram_offload;
  const tokenSpeed = preview.token_speed_estimate;

  const modelFormatMismatch: "need_gguf" | "need_safetensors" | null = useMemo(() => {
    const clean = model.trim();
    if (!clean) return null;
    if (engine === "llama_cpp") {
      if (activeModelMeta?.format === "safetensors") return "need_gguf";
      if (!activeModelMeta && !/gguf/i.test(clean)) return "need_gguf";
    } else {
      if (activeModelMeta?.format === "gguf" || /gguf/i.test(clean)) return "need_safetensors";
    }
    return null;
  }, [engine, model, activeModelMeta]);

  return (
    <div className="flex flex-col gap-6 pb-4">
      {!canLaunch ? (
        <Alert variant="warning">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-warning-border bg-warning-soft text-warning">
              <AlertTriangle className="size-4" />
            </div>
            <div className="flex flex-col gap-0.5">
              <AlertTitle>
                {connectedEmail
                  ? engine === "llama_cpp"
                    ? "Eligible GPU Access Unavailable on This Account"
                    : "80GB+ GPU Access Unavailable on This Account"
                  : "Google Colab Account Not Connected"}
              </AlertTitle>
              <AlertDescription>{launchBlockReason}</AlertDescription>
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
              <Button
                size="sm"
                className="w-full sm:w-auto"
                variant={connectedEmail ? "secondary" : "default"}
                onClick={() => setOauthOpen(true)}
              >
                <Link2 className="size-3.5" />
                {connectedEmail ? "Switch Google Account" : "Connect Google Account"}
              </Button>
            </ActionTooltip>
          </div>
        </Alert>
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
        <CardHeader className="pb-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle>Inference Engine &amp; Model Checkpoint</CardTitle>
            <Badge variant="outline" className="font-mono text-[11px]">
              {engineAliasFlag} {servedName || "qwen3.8-27b"}
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-2">
            <Label>Inference Engine</Label>
            <DynamicTileRow
              count={ENGINE_OPTIONS.length}
              expandedWeight={1.85}
              compressedWeight={0.68}
              role="radiogroup"
              aria-label="Inference Engine"
              data-dynamic-tiles="engines"
            >
              {(_active, tileProps) =>
                ENGINE_OPTIONS.map((opt, idx) => {
                  const active = engine === opt.id;
                  const engineDetail =
                    opt.id === "vllm"
                      ? "FP8 / Safetensors · --cpu-offload-gb & Qwen4 nightly"
                      : opt.id === "sglang"
                      ? "RadixAttention (Py3.12 venv) · HiCache KV offload"
                      : "Quantized GGUF CUDA · -ngl & MoE CPU offload";
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      data-tile={`engine-${opt.id}`}
                      {...tileProps(idx)}
                      onClick={() => handleEngineChange(opt.id)}
                      className={`dtile-card text-left rounded-xl border px-3.5 py-2.5 xl:h-[54px] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                        active
                          ? "border-emerald-500/60 bg-emerald-500/8 ring-1 ring-emerald-500/25"
                          : "border-border bg-muted/20 hover:bg-muted/40"
                      }`}
                    >
                      <div className="dtile-split">
                        <div className="dtile-main flex items-center justify-between gap-2">
                          <span className="text-sm font-semibold text-foreground truncate">{opt.title}</span>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <Badge variant={active ? "success" : "outline"} className="whitespace-nowrap text-[10px]">
                              {opt.badge}
                            </Badge>
                            {active ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : null}
                          </div>
                        </div>
                        <div className="dtile-aside text-[11px] text-muted-foreground leading-tight line-clamp-2">
                          {engineDetail}
                        </div>
                      </div>
                    </button>
                  );
                })
              }
            </DynamicTileRow>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="space-y-1.5 lg:col-span-5">
              <Label htmlFor="served-name-input">Client-Facing Model Alias</Label>
              <Input
                id="served-name-input"
                className="font-mono"
                value={servedName}
                onChange={(e) => {
                  setFormDirty(true);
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
                    verifySeqRef.current += 1;
                    verifyAbortRef.current?.abort();
                    verifyAbortRef.current = null;
                    setInspecting(false);
                    setFormDirty(true);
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

          {modelFormatMismatch ? (
            <Alert variant="warning">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="size-4 shrink-0 mt-0.5 text-warning" />
                <div className="flex flex-col gap-0.5">
                  <div className="font-medium text-foreground">
                    {modelFormatMismatch === "need_gguf"
                      ? "Repository may not contain GGUF weights for llama.cpp"
                      : `GGUF repository selected for ${engineDisplayShort}`}
                  </div>
                  <p className="text-muted-foreground leading-relaxed">
                    {modelFormatMismatch === "need_gguf"
                      ? "llama.cpp requires a GGUF repository. Pick a curated GGUF model below or verify a GGUF repo on HuggingFace."
                      : `${engineDisplayShort} expects FP8 / Safetensors weights rather than GGUF. Pick a curated Safetensors model below or update the repo.`}
                  </p>
                </div>
              </div>
              {modelFormatMismatch === "need_gguf" && CURATED_GGUF_EXAMPLES[0] ? (
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  className="shrink-0 w-full sm:w-auto"
                  onClick={() => {
                    const rec = CURATED_GGUF_EXAMPLES[0];
                    setFormDirty(true);
                    setModel(rec.id);
                    setGgufQuant("");
                    setGgufFile("");
                    setCommandDirty(false);
                    void handleVerifyModel(rec.id);
                  }}
                >
                  Use {CURATED_GGUF_EXAMPLES[0].name}
                </Button>
              ) : modelFormatMismatch === "need_safetensors" && curated_models[0] ? (
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  className="shrink-0 w-full sm:w-auto"
                  onClick={() => {
                    const rec = curated_models[0];
                    setFormDirty(true);
                    setModel(rec.id);
                    setGgufQuant("");
                    setGgufFile("");
                    setInspectError(null);
                    setCommandDirty(false);
                  }}
                >
                  Use {curated_models[0].name}
                </Button>
              ) : null}
            </Alert>
          ) : null}

          {inspectError ? (
            <Alert variant="danger">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="size-4 shrink-0 mt-0.5 text-danger" />
                <div className="flex flex-col gap-0.5">
                  <div className="font-medium text-foreground">Model Verification Failed</div>
                  <p className="leading-relaxed text-danger">{inspectError}</p>
                </div>
              </div>
            </Alert>
          ) : null}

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
                          aria-pressed={active}
                          onClick={() => handleSelectGgufQuant(q)}
                          className={cn(
                            "text-left rounded-lg border px-3 py-2.5 transition-all cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                            active
                              ? "border-success-border bg-success-soft ring-1 ring-success-border"
                              : "border-border bg-card hover:bg-muted/45"
                          )}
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

      {/* Engine-Aware Dynamic Tiling Model Presets (accessible sibling button + HF link, zero nested interactive elements) */}
      {engine === "llama_cpp" ? (
        <Card>
          <CardHeader className="pb-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>Curated GGUF Models</CardTitle>
              <Badge variant="default" className="font-mono text-[11px]">llama-server · CUDA GGUF</Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-3" data-dynamic-tiles="curated-gguf">
            {[CURATED_GGUF_EXAMPLES.slice(0, 2), CURATED_GGUF_EXAMPLES.slice(2, 4)].map((pair, rowIdx) => (
              <DynamicTileRow key={rowIdx} count={pair.length} expandedWeight={1.85} compressedWeight={0.72}>
                {(_active, tileProps) =>
                  pair.map((item, idx) => {
                    const active = model.trim().toLowerCase() === item.id.toLowerCase();
                    return (
                      <div
                        key={item.id}
                        {...tileProps(idx)}
                        className={`dtile-card text-left rounded-xl border px-4 py-3 xl:h-[72px] ${
                          active
                            ? "border-emerald-500/60 bg-emerald-500/8 ring-1 ring-emerald-500/25"
                            : "border-border bg-muted/20 hover:bg-muted/40"
                        }`}
                      >
                        <button
                          type="button"
                          aria-label={`Select ${item.name}`}
                          aria-pressed={active}
                          onClick={() => {
                            setFormDirty(true);
                            setModel(item.id);
                            setGgufQuant("");
                            setGgufFile("");
                            setCommandDirty(false);
                            void handleVerifyModel(item.id);
                          }}
                          className="absolute inset-0 z-0 rounded-xl cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                        />
                        <div className="dtile-split relative z-10 pointer-events-none">
                          <div className="dtile-main">
                            <div className="flex items-center justify-between gap-2 min-w-0">
                              <span className="text-sm font-semibold truncate">{item.name}</span>
                              <div className="flex items-center gap-1.5 shrink-0">
                                <Badge variant={item.gated ? "warning" : active ? "success" : "outline"} className="whitespace-nowrap text-[10px]">
                                  {item.badge}
                                </Badge>
                                {active ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : null}
                              </div>
                            </div>
                            <div className="mt-1 flex items-center justify-between gap-2 min-w-0">
                              <span className="font-mono text-[11px] text-muted-foreground truncate">{item.id}</span>
                              {item.gated ? (
                                <a
                                  href={`https://huggingface.co/${item.id}`}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="pointer-events-auto relative z-20 shrink-0 text-[11px] font-medium text-amber-500 hover:underline"
                                >
                                  Accept on HF
                                </a>
                              ) : null}
                            </div>
                          </div>
                          <div className="dtile-aside text-[11px] text-muted-foreground leading-snug line-clamp-2">
                            {item.summary}
                          </div>
                        </div>
                      </div>
                    );
                  })
                }
              </DynamicTileRow>
            ))}
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardHeader className="pb-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>Curated Open-Weight Models</CardTitle>
              <Badge variant="default" className="font-mono text-[11px]">
                <Lock className="h-3 w-3" />
                FP8 Weights · Auto/BF16 KV
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-3" data-dynamic-tiles="curated-fp8">
            {Array.from({ length: Math.ceil(curated_models.length / 2) }, (_, r) =>
              curated_models.slice(r * 2, r * 2 + 2)
            ).map((pair, rowIdx) => (
              <DynamicTileRow key={rowIdx} count={pair.length} expandedWeight={1.85} compressedWeight={0.72}>
                {(_active, tileProps) =>
                  pair.map((item, idx) => {
                    const active = model === item.id;
                    return (
                      <div
                        key={item.id}
                        {...tileProps(idx)}
                        className={`dtile-card text-left rounded-xl border px-4 py-3 xl:h-[72px] ${
                          active
                            ? "border-emerald-500/60 bg-emerald-500/8 ring-1 ring-emerald-500/25"
                            : "border-border bg-muted/20 hover:bg-muted/40"
                        }`}
                      >
                        <button
                          type="button"
                          aria-label={`Select ${item.name}`}
                          aria-pressed={active}
                          onClick={() => {
                            setFormDirty(true);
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
                          className="absolute inset-0 z-0 rounded-xl cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                        />
                        <div className="dtile-split relative z-10 pointer-events-none">
                          <div className="dtile-main">
                            <div className="flex items-center justify-between gap-2 min-w-0">
                              <span className="text-sm font-semibold truncate">{item.name}</span>
                              <div className="flex items-center gap-1.5 shrink-0">
                                <Badge variant={item.gated ? "warning" : active ? "success" : "outline"} className="whitespace-nowrap text-[10px]">
                                  {item.badge}
                                </Badge>
                                {active ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : null}
                              </div>
                            </div>
                            <div className="mt-1 flex items-center justify-between gap-2 min-w-0">
                              <span className="font-mono text-[11px] text-muted-foreground truncate">{item.id}</span>
                              {item.gated ? (
                                <a
                                  href={`https://huggingface.co/${item.id}`}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="pointer-events-auto relative z-20 shrink-0 text-[11px] font-medium text-amber-500 hover:underline"
                                >
                                  Accept on HF
                                </a>
                              ) : null}
                            </div>
                          </div>
                          <div className="dtile-aside text-[11px] text-muted-foreground leading-snug line-clamp-2">
                            {item.summary}
                          </div>
                        </div>
                      </div>
                    );
                  })
                }
              </DynamicTileRow>
            ))}
          </CardContent>
        </Card>
      )}

      {/* Dynamic VRAM, Host RAM Offload & Concurrency Calculator */}
      <Card>
        <CardHeader className="pb-4">
          <div className="flex flex-col gap-2.5 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <Calculator className="size-4 shrink-0 text-success" />
              <CardTitle>Dynamic VRAM &amp; Concurrency Calculator</CardTitle>
              {isPreviewKnown ? (
                <Badge variant="outline" className="hidden sm:inline-flex font-mono text-[10px]">
                  {preview.gpu_tier} · {preview.kv_dtype_label}
                </Badge>
              ) : null}
            </div>
            <div className="flex flex-wrap items-center gap-2">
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
                    className="text-[11px] px-2.5 py-1 font-mono"
                  >
                    <Gauge className="size-3.5" />
                    {tokenSpeed.decode_tps_high <= 0
                      ? "Exceeds VRAM"
                      : `${formatTpsRange(tokenSpeed.decode_tps_low, tokenSpeed.decode_tps_high)} · ${
                          tokenSpeed.bottleneck === "ram_offload_pcie"
                            ? "RAM offload"
                            : "HBM est."
                        }`}
                  </Badge>
                </ActionTooltip>
              ) : null}

              {isPreviewKnown && preview.recommended_seqs != null ? (
                <Badge variant="success" className="text-[11px] px-2.5 py-1">
                  Recommended: {preview.recommended_seqs} users
                </Badge>
              ) : (
                <Badge variant="outline" className="text-[11px] px-2.5 py-1">
                  Manual Sizing
                </Badge>
              )}
            </div>
          </div>
        </CardHeader>

        <CardContent className="flex flex-col gap-5">
          {/* Context Length Selector (Radix ToggleGroup) */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-col gap-0.5">
              <div id="context-window-label" className="text-xs font-medium">
                Context Window per Session
              </div>
              <div className="text-xs text-muted-foreground">
                {isPreviewKnown && preview.kv_per_session_gib != null
                  ? engine === "llama_cpp"
                    ? `llama-server shares --ctx-size across --parallel slots via Unified KV Cache (~${preview.kv_per_session_gib} GiB per full-length slot; 1M total token cap).`
                    : `Each session reserves ${preview.kv_per_session_gib} GiB of KV cache at full length.`
                  : "Per-session KV size will appear once the model architecture is verified on HuggingFace."}
              </div>
            </div>
            <ToggleGroup
              type="single"
              aria-labelledby="context-window-label"
              value={String(maxLen)}
              onValueChange={(val) => {
                if (!val) return;
                const nextLen = Number(val);
                if (!Number.isFinite(nextLen) || nextLen === maxLen) return;
                setFormDirty(true);
                setMaxLen(nextLen);
                setCommandDirty(false);
              }}
            >
              {CONTEXT_PRESETS.map((p) => (
                <ActionTooltip
                  key={p.value}
                  content={`Set max context length per session to ${p.value.toLocaleString()} tokens`}
                >
                  <ToggleGroupItem value={String(p.value)} aria-label={`${p.label} context window`}>
                    {p.label}
                  </ToggleGroupItem>
                </ActionTooltip>
              ))}
            </ToggleGroup>
          </div>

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

          {/* Always-Visible Static ON/OFF GPU Assignment Strip */}
          <div className="rounded-xl border border-border bg-muted/20 p-4 space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-medium text-foreground">
                <Cpu className="h-3.5 w-3.5 text-muted-foreground" />
                GPU Assignment &amp; Eligibility
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-md border border-border bg-card px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                  Order: {gpuChain.join(" → ")}
                </span>
                <Badge variant={tierBadge.variant}>{tierBadge.label}</Badge>
              </div>
            </div>

            <div
              data-gpu-strip="assignment"
              className={cn(
                "grid grid-cols-1 gap-2",
                visibleGpuSpecs.length > 3
                  ? "sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5"
                  : "sm:grid-cols-3"
              )}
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
                    className={cn(
                      "flex flex-col justify-between gap-2 rounded-lg border px-3 py-2.5 transition-colors",
                      isEnabled
                        ? "border-success-border bg-success-soft text-foreground"
                        : "border-border bg-muted/35 text-muted-foreground opacity-80"
                    )}
                  >
                    <div className="flex items-center justify-between gap-2 min-w-0">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={cn(
                            "shrink-0 rounded px-1 py-0.5 font-mono text-[10px] font-semibold",
                            isEnabled
                              ? "bg-success-soft text-success"
                              : "bg-muted text-muted-foreground"
                          )}
                        >
                          {isEnabled ? `#${idx + 1}` : "OFF"}
                        </span>
                        <span className="font-mono font-semibold text-xs truncate">{spec.tier}</span>
                        {vramShort ? (
                          <span className="font-mono text-[10px] text-muted-foreground shrink-0">{vramShort}</span>
                        ) : null}
                      </div>
                      <ActionTooltip
                        content={
                          isLastEnabled
                            ? "At least one GPU tier must remain enabled"
                            : isEnabled
                            ? `Remove ${spec.tier} from GPU priority chain`
                            : `Add ${spec.tier} to GPU priority chain`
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

                    <div className="flex items-center justify-between gap-1.5 text-[11px] min-w-0">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={cn(
                            "size-2 shrink-0 rounded-full",
                            verifiedAvailable
                              ? "bg-success"
                              : unverifiedReady
                              ? "bg-success/70"
                              : "bg-muted-foreground/50"
                          )}
                        />
                        <span className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground shrink-0">
                          {verifiedAvailable ? "Avail" : unverifiedReady ? "Ready" : "No"}
                        </span>
                        {typeof count === "number" ? (
                          <span
                            className={cn(
                              "font-mono text-[11px] truncate",
                              count > 0 ? "text-foreground font-medium" : "text-warning"
                            )}
                          >
                            · {count > 0 ? `${count}u` : "Won't fit"}
                          </span>
                        ) : null}
                      </div>

                      {isEnabled && gpuChain.length > 1 ? (
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            disabled={idx === 0}
                            onClick={() => moveGpuInChain(spec.tier, -1)}
                            aria-label={`Move ${spec.tier} higher priority`}
                            className="inline-flex size-7 items-center justify-center rounded-md border border-transparent text-muted-foreground hover:border-border hover:bg-card hover:text-foreground cursor-pointer disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                          >
                            <ArrowUp className="size-3.5 sm:hidden" />
                            <ArrowLeft className="hidden size-3.5 sm:block" />
                          </button>
                          <button
                            type="button"
                            disabled={idx === gpuChain.length - 1}
                            onClick={() => moveGpuInChain(spec.tier, 1)}
                            aria-label={`Move ${spec.tier} lower priority`}
                            className="inline-flex size-7 items-center justify-center rounded-md border border-transparent text-muted-foreground hover:border-border hover:bg-card hover:text-foreground cursor-pointer disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                          >
                            <ArrowDown className="size-3.5 sm:hidden" />
                            <ArrowRight className="hidden size-3.5 sm:block" />
                          </button>
                        </div>
                      ) : null}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Auto-Detected Host RAM Offload Control */}
          <div className="flex flex-col gap-2 rounded-xl border border-border p-4">
            <div className="flex items-start justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <HardDrive className="size-3.5 shrink-0 text-muted-foreground" />
                <Label htmlFor="ram-offload-switch" className="text-sm font-medium cursor-pointer">
                  {!ramOffload || ramOffload.supported === "unknown"
                    ? "Host RAM Offload (verify model first)"
                    : ramOffload.supported === false
                    ? "Host RAM Offload: Not Supported"
                    : "Host RAM Offload"}
                </Label>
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
                    id="ram-offload-switch"
                    checked={ramOffload?.supported === true ? enableRamOffload : false}
                    disabled={ramOffload?.supported !== true}
                    onCheckedChange={(checked) => {
                      setFormDirty(true);
                      setEnableRamOffload(checked);
                      setCommandDirty(false);
                    }}
                  />
                </ActionTooltip>
              </div>
            </div>
            <p className="text-xs text-muted-foreground leading-relaxed">
              {ramOffload?.reason ||
                "Verify this custom model on HuggingFace to determine whether host RAM offload is supported."}
            </p>
            {enableRamOffload && ramOffload?.supported === true && ramOffload.needed && ramOffload.fits_with_offload === false ? (
              <p className="text-[11px] text-warning">
                Required offload exceeds 75% of detected host RAM; lower context length or choose a smaller quant.
              </p>
            ) : null}
          </div>

          {/* Auto-Concurrency Switch + String-Backed Manual Override */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between rounded-xl border border-border p-4">
            <div className="flex flex-col gap-0.5 min-w-0">
              <Label htmlFor="auto-concurrency-switch" className="text-sm font-medium cursor-pointer">
                {isPreviewKnown && preview.recommended_seqs != null
                  ? `Auto-calculate max concurrent users (${preview.recommended_seqs} default on ${preview.gpu_tier})`
                  : "Manual max concurrent users"}
              </Label>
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
            <div className="flex flex-wrap items-center justify-between sm:justify-end gap-3 shrink-0">
              {!autoConcurrency || !isPreviewKnown ? (
                <div className="flex items-center gap-2">
                  <Label htmlFor="manual-seqs">Users:</Label>
                  <Input
                    id="manual-seqs"
                    type="number"
                    min={1}
                    max={maxSeqsLimit}
                    className="w-20 font-mono"
                    value={manualSeqsText}
                    onChange={(e) => {
                      setFormDirty(true);
                      setManualSeqsText(e.target.value);
                      setCommandDirty(false);
                    }}
                    onBlur={() =>
                      setManualSeqsText(String(clampNum(manualSeqsText, 1, 1, maxSeqsLimit, true)))
                    }
                  />
                </div>
              ) : null}
              <ActionTooltip
                content={
                  isPreviewKnown
                    ? "Automatically compute max concurrent users from GPU VRAM budget"
                    : "Verify the model on HuggingFace first to enable auto-concurrency"
                }
                wrap
              >
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-medium text-muted-foreground">Auto</span>
                  <Switch
                    id="auto-concurrency-switch"
                    checked={isPreviewKnown ? autoConcurrency : false}
                    disabled={!isPreviewKnown}
                    onCheckedChange={(checked) => {
                      setFormDirty(true);
                      setAutoConcurrency(checked);
                      setCommandDirty(false);
                    }}
                  />
                </div>
              </ActionTooltip>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Collapsible Advanced Configurator & Safe Full Launch Command Editor */}
      <AdvancedCommandEditor
        engine={engine}
        engineDisplayShort={engineDisplayShort}
        extraVllmArgs={extraVllmArgs}
        extraSglangArgs={extraSglangArgs}
        extraLlamaArgs={extraLlamaArgs}
        onUpdateEngineExtraArgs={updateEngineExtraArgs}
        advancedOpen={advancedOpen}
        onToggleAdvanced={() => setAdvancedOpen((v) => !v)}
        flagsRefOpen={flagsRefOpen}
        onToggleFlagsRef={() => setFlagsRefOpen((v) => !v)}
        schema={schema}
        schemaLoading={schemaLoading}
        commandDirty={commandDirty}
        commandStatus={commandStatus}
        commandError={commandError}
        commandValidating={commandValidating}
        launchCommandText={launchCommandText}
        onChangeLaunchCommand={(next) => {
          validateSeqRef.current += 1;
          validateAbortRef.current?.abort();
          validateAbortRef.current = null;
          setCommandValidating(false);
          setFormDirty(true);
          setLaunchCommandText(next);
          setCommandDirty(true);
          setCommandStatus("unvalidated");
          setCommandError(null);
        }}
        onValidateCommand={() => void handleValidateCommand()}
        onResetCommand={handleResetCommand}
        onToast={onToast}
      />

      {/* Automation & Cost Guard */}
      <CostGuardPanel
        canLaunch={canLaunch}
        launchBlockReason={launchBlockReason}
        hasLiveSession={hasLiveSession}
        costGuard={costGuard}
        autostart={autostart}
        onAutostartChange={(v) => {
          setFormDirty(true);
          setAutostart(v);
        }}
        autoPing={autoPing}
        onAutoPingChange={(v) => {
          setFormDirty(true);
          setAutoPing(v);
        }}
        idleStopEnabled={idleStopEnabled}
        onIdleStopEnabledChange={(v) => {
          setFormDirty(true);
          setIdleStopEnabled(v);
        }}
        idleStopMinutesText={idleStopMinutesText}
        onIdleStopMinutesChange={(v) => {
          setFormDirty(true);
          setIdleStopMinutesText(v);
        }}
        maxSessionHoursText={maxSessionHoursText}
        onMaxSessionHoursChange={(v) => {
          setFormDirty(true);
          setMaxSessionHoursText(v);
        }}
        maxSessionCuSpendText={maxSessionCuSpendText}
        onMaxSessionCuSpendChange={(v) => {
          setFormDirty(true);
          setMaxSessionCuSpendText(v);
        }}
        autoStopFloor={autoStopFloor}
        onAutoStopFloorChange={(v) => {
          setFormDirty(true);
          setAutoStopFloor(v);
        }}
        minCuFloorText={minCuFloorText}
        onMinCuFloorChange={(v) => {
          setFormDirty(true);
          setMinCuFloorText(v);
        }}
      />

      {/* True Sticky Save Action Bar with Live Dirty State & Discard */}
      <div
        data-sticky-save-bar="true"
        className={cn(
          "sticky bottom-3 z-20 flex flex-col gap-3 rounded-xl border px-4 py-3 backdrop-blur-md shadow-lg transition-colors sm:flex-row sm:items-center sm:justify-between",
          formDirty
            ? "border-warning-border bg-card-elevated/95"
            : "border-border bg-card/90"
        )}
      >
        <div className="flex items-center gap-2 text-xs min-w-0">
          {commandStatus === "invalid" ? (
            <span className="flex items-center gap-1.5 text-danger font-medium">
              <AlertTriangle className="size-3.5 shrink-0" />
              Resolve or reset the invalid launch command before saving.
            </span>
          ) : formDirty ? (
            <span className="flex items-center gap-2 text-warning font-medium">
              <span className="size-2 shrink-0 rounded-full bg-warning animate-pulse motion-reduce:animate-none" />
              Unsaved configuration changes
            </span>
          ) : (
            <span className="text-muted-foreground">Configuration synced with PostgreSQL</span>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2 shrink-0">
          {formDirty ? (
            <Button
              type="button"
              size="sm"
              variant="ghost"
              disabled={saving}
              onClick={() => {
                restoreFromConfig();
                onToast("Discarded unsaved configuration changes.", "warning");
              }}
            >
              <Undo2 className="size-3.5" />
              Discard
            </Button>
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
              size="sm"
              variant={hasLiveSession ? "secondary" : "default"}
              disabled={saving || commandStatus === "invalid"}
              onClick={() => void handleSave(false)}
            >
              {saving ? <Loader2 className="size-3.5 animate-spin" /> : <Save className="size-3.5" />}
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
                size="sm"
                disabled={saving || !canApplyLive || commandStatus === "invalid"}
                onClick={() => void handleSave(true)}
              >
                <RotateCcw className="size-3.5" />
                Save &amp; Apply to Live {engineDisplayShort}
              </Button>
            </ActionTooltip>
          ) : null}
        </div>
      </div>
    </div>
  );
}
