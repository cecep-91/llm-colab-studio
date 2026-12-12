import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Loader2,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
} from "lucide-react";
import type { EngineId, LaunchCommandSchema } from "@/types";
import {
  formatFlagConstraint,
  getExtraFlagValue,
  hasExtraBoolFlag,
  updateExtraBoolFlag,
  updateExtraValueFlag,
} from "@/lib/launchArgs";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { clampNum } from "@/components/CostGuardPanel";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardIcon, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { ActionTooltip } from "@/components/ui/tooltip";

const SENTINEL_NONE = "__none__";
const SENTINEL_AUTO = "__auto__";

function FlagSelect({
  id,
  label,
  value,
  emptySentinel,
  options,
  onChange,
}: {
  id: string;
  label: string;
  value: string;
  emptySentinel?: string;
  options: Array<{ value: string; label: string }>;
  onChange: (nextVal: string) => void;
}) {
  const selectVal = value === "" && emptySentinel ? emptySentinel : value;
  return (
    <div className="flex flex-col gap-1.5">
      <FieldLabel htmlFor={id} label={label} />
      <Select
        value={selectVal}
        onValueChange={(v) => onChange(emptySentinel && v === emptySentinel ? "" : v)}
      >
        <SelectTrigger id={id} className="font-mono">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectGroup>
            {options.map((opt) => (
              <SelectItem key={opt.value} value={opt.value} className="font-mono">
                {opt.label}
              </SelectItem>
            ))}
          </SelectGroup>
        </SelectContent>
      </Select>
    </div>
  );
}

/**
 * Two-line field label: title on top, the trailing "(…)" part (flag, range or hint) in mono underneath.
 * Every field gets both lines, so inputs in a row stay aligned however long a label is.
 */
function FieldLabel({ htmlFor, label }: { htmlFor: string; label: string }) {
  const m = label.match(/^(.*?)\s*\(([^()]*)\)\s*$/);
  const title = m ? m[1] : label;
  const hint = m ? m[2] : "";
  return (
    <Label htmlFor={htmlFor} className="flex min-w-0 flex-col items-start gap-0.5" title={label}>
      <span className="w-full truncate text-xs font-medium text-foreground">{title}</span>
      <span className="w-full truncate font-mono text-[11px] font-normal text-muted-foreground">
        {hint || "\u00a0"}
      </span>
    </Label>
  );
}

function FlagSwitchCard({
  id,
  title,
  flag,
  checked,
  onCheckedChange,
}: {
  id: string;
  title: string;
  flag: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
      <Label htmlFor={id} className="flex flex-col gap-0.5 cursor-pointer min-w-0">
        <span className="text-xs font-medium text-foreground">{title}</span>
        <span className="text-[11px] font-normal text-muted-foreground font-mono truncate">{flag}</span>
      </Label>
      <Switch id={id} checked={checked} onCheckedChange={onCheckedChange} />
    </div>
  );
}

function NumericFlagInput({
  id,
  label,
  value,
  fallback,
  min,
  max,
  step,
  roundInt = false,
  onCommit,
}: {
  id: string;
  label: string;
  value: string;
  fallback: number;
  min: number;
  max: number;
  step?: number;
  roundInt?: boolean;
  onCommit: (nextValue: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  const focusedRef = useRef(false);

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(value);
    }
  }, [value]);

  return (
    <div className="flex flex-col gap-1.5">
      <FieldLabel htmlFor={id} label={label} />
      <Input
        id={id}
        type="number"
        step={step}
        min={min}
        max={max}
        className="font-mono text-xs"
        value={draft}
        onFocus={() => {
          focusedRef.current = true;
        }}
        onChange={(e) => {
          const next = e.target.value;
          setDraft(next);
          const trimmed = next.trim();
          if (trimmed === "") return;
          const num = Number(trimmed);
          if (Number.isFinite(num) && num >= min && num <= max && (!roundInt || Number.isInteger(num))) {
            onCommit(trimmed);
          }
        }}
        onBlur={() => {
          focusedRef.current = false;
          const clamped = clampNum(draft, fallback, min, max, roundInt);
          const clampedStr = String(clamped);
          setDraft(clampedStr);
          if (clampedStr !== value) {
            onCommit(clampedStr);
          }
        }}
      />
    </div>
  );
}

interface AdvancedCommandEditorBodyProps {
  engine: EngineId;
  engineDisplayShort: string;
  extraVllmArgs: string;
  extraSglangArgs: string;
  extraLlamaArgs: string;
  extraPolystrataArgs?: string;
  onUpdateEngineExtraArgs: (targetEngine: EngineId, nextRaw: string) => void;
  flagsRefOpen: boolean;
  onToggleFlagsRef: () => void;
  schema: LaunchCommandSchema | null;
  schemaLoading: boolean;
  commandStatus: "idle" | "unvalidated" | "valid" | "invalid";
  commandError: string | null;
  commandValidating: boolean;
  launchCommandText: string;
  onChangeLaunchCommand: (next: string) => void;
  onValidateCommand: () => void;
  onResetCommand: () => void;
  onToast?: (msg: string, variant?: ToastVariant) => void;
}

function AdvancedCommandEditorBody({
  engine,
  engineDisplayShort,
  extraVllmArgs,
  extraSglangArgs,
  extraLlamaArgs,
  extraPolystrataArgs = "",
  onUpdateEngineExtraArgs,
  flagsRefOpen,
  onToggleFlagsRef,
  schema,
  schemaLoading,
  commandStatus,
  commandError,
  commandValidating,
  launchCommandText,
  onChangeLaunchCommand,
  onValidateCommand,
  onResetCommand,
  onToast,
}: AdvancedCommandEditorBodyProps) {
  const { copiedKey, copy: copyWithFeedback } = useCopyFeedback<string>();
  const copiedCmd = copiedKey === "launch-cmd";
  const engineSchema = schema?.engines?.[engine] ?? null;

  // Only parse flags for the currently active engine, memoized on its args string
  const parsedFlags = useMemo(() => {
    if (engine === "vllm") {
      return {
        engine: "vllm" as const,
        vllmGpuUtil: getExtraFlagValue("vllm", extraVllmArgs, "--gpu-memory-utilization") || "0.92",
        vllmKvDtype: getExtraFlagValue("vllm", extraVllmArgs, "--kv-cache-dtype") || "auto",
        vllmBatchedTokens: getExtraFlagValue("vllm", extraVllmArgs, "--max-num-batched-tokens"),
        vllmToolParser: getExtraFlagValue("vllm", extraVllmArgs, "--tool-call-parser"),
        vllmReasoningParser: getExtraFlagValue("vllm", extraVllmArgs, "--reasoning-parser"),
        vllmChunkedPrefill: hasExtraBoolFlag("vllm", extraVllmArgs, "--enable-chunked-prefill"),
        vllmEnforceEager: hasExtraBoolFlag("vllm", extraVllmArgs, "--enforce-eager"),
        vllmTrustRemote: hasExtraBoolFlag("vllm", extraVllmArgs, "--trust-remote-code"),
      };
    }
    if (engine === "sglang") {
      return {
        engine: "sglang" as const,
        sglangMemFrac: getExtraFlagValue("sglang", extraSglangArgs, "--mem-fraction-static") || "0.88",
        sglangKvDtype: getExtraFlagValue("sglang", extraSglangArgs, "--kv-cache-dtype") || "auto",
        sglangAttnBackend: getExtraFlagValue("sglang", extraSglangArgs, "--attention-backend"),
        sglangToolParser: getExtraFlagValue("sglang", extraSglangArgs, "--tool-call-parser"),
        sglangReasoningParser: getExtraFlagValue("sglang", extraSglangArgs, "--reasoning-parser"),
        sglangSchedulePolicy: getExtraFlagValue("sglang", extraSglangArgs, "--schedule-policy") || "lpm",
        sglangDisableRadix: hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-radix-cache"),
        sglangDisableCudaGraph:
          hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-cuda-graph") ||
          (hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-decode-cuda-graph") &&
            hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-prefill-cuda-graph")),
        sglangTrustRemote: hasExtraBoolFlag("sglang", extraSglangArgs, "--trust-remote-code"),
      };
    }
    if (engine === "polystrata") {
      return {
        engine: "polystrata" as const,
        polyKv: getExtraFlagValue("polystrata", extraPolystrataArgs, "--kv"),
        polyRamExpertsMib: getExtraFlagValue("polystrata", extraPolystrataArgs, "--ram-experts-mib"),
        polyVramReserveMib: getExtraFlagValue("polystrata", extraPolystrataArgs, "--vram-reserve-mib"),
        polyThreads: getExtraFlagValue("polystrata", extraPolystrataArgs, "--threads"),
        polyBasinKv: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--basinkv"),
        polyColdLut: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--cold-lut"),
        polyNoDraft: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-draft"),
        polyNoGraphs: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-graphs"),
        polyNoGpuExperts: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-gpu-experts"),
        polyLockExperts: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--lock-experts"),
      };
    }
    return {
      engine: "llama_cpp" as const,
      llamaGpuLayers: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--n-gpu-layers") || "999",
      llamaFlashAttn: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--flash-attn") || "on",
      llamaCacheK: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-k") || "q8_0",
      llamaCacheV: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-v") || "q8_0",
      llamaReasoningFmt: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--reasoning-format") || "auto",
      llamaJinja: hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--jinja"),
    };
  }, [engine, extraVllmArgs, extraSglangArgs, extraLlamaArgs, extraPolystrataArgs]);

  async function handleCopyCommand() {
    if (!launchCommandText.trim()) return;
    const ok = await copyWithFeedback("launch-cmd", launchCommandText);
    if (!ok) {
      onToast?.("Could not copy launch command.", "error");
      return;
    }
    onToast?.("Copied launch command", "success");
  }

  return (
    <CardContent className="flex flex-col gap-6 border-t border-border pt-5">
      {/* Structured Engine-Specific Tuning Controls */}
      <div className="flex flex-col gap-3">
        <div className="text-xs font-semibold text-foreground">
          {engineDisplayShort} Tuning Parameters
        </div>

        {parsedFlags.engine === "vllm" ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <NumericFlagInput
                id="vllm-gpu-util"
                label="GPU Memory Utilization (0.50–0.98)"
                value={parsedFlags.vllmGpuUtil}
                fallback={0.92}
                min={0.5}
                max={0.98}
                step={0.01}
                onCommit={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--gpu-memory-utilization", val)
                  )
                }
              />

              <FlagSelect
                id="vllm-kv-dtype"
                label="KV Cache Dtype"
                value={parsedFlags.vllmKvDtype}
                options={[
                  { value: "auto", label: "auto" },
                  { value: "fp8", label: "fp8" },
                  { value: "fp8_e4m3", label: "fp8_e4m3" },
                  { value: "fp8_e5m2", label: "fp8_e5m2" },
                  { value: "nvfp4", label: "nvfp4" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--kv-cache-dtype", val)
                  )
                }
              />

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="vllm-batched-tokens" label="Max Batched Tokens (optional)" />
                <Input
                  id="vllm-batched-tokens"
                  type="number"
                  min={512}
                  max={131072}
                  step={512}
                  placeholder="Default"
                  className="font-mono text-xs"
                  value={parsedFlags.vllmBatchedTokens}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "vllm",
                      updateExtraValueFlag("vllm", extraVllmArgs, "--max-num-batched-tokens", e.target.value)
                    )
                  }
                />
              </div>

              <FlagSelect
                id="vllm-tool-parser"
                label="Tool Call Parser"
                value={parsedFlags.vllmToolParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3_coder", label: "qwen3_coder" },
                  { value: "hermes", label: "hermes" },
                  { value: "llama3_json", label: "llama3_json" },
                  { value: "mistral", label: "mistral" },
                  { value: "deepseek_v3", label: "deepseek_v3" },
                  { value: "pythonic", label: "pythonic" },
                ]}
                onChange={(val) => {
                  let next = updateExtraValueFlag("vllm", extraVllmArgs, "--tool-call-parser", val);
                  next = updateExtraBoolFlag("vllm", next, "--enable-auto-tool-choice", Boolean(val));
                  onUpdateEngineExtraArgs("vllm", next);
                }}
              />

              <FlagSelect
                id="vllm-reasoning-parser"
                label="Reasoning Parser"
                value={parsedFlags.vllmReasoningParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3", label: "qwen3" },
                  { value: "deepseek_r1", label: "deepseek_r1" },
                  { value: "granite", label: "granite" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--reasoning-parser", val)
                  )
                }
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="vllm-chunked-prefill"
                title="Chunked Prefill"
                flag="--enable-chunked-prefill"
                checked={parsedFlags.vllmChunkedPrefill}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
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
              <FlagSwitchCard
                id="vllm-enforce-eager"
                title="Enforce Eager"
                flag="--enforce-eager"
                checked={parsedFlags.vllmEnforceEager}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraBoolFlag("vllm", extraVllmArgs, "--enforce-eager", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="vllm-trust-remote"
                title="Trust Remote Code"
                flag="--trust-remote-code"
                checked={parsedFlags.vllmTrustRemote}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraBoolFlag("vllm", extraVllmArgs, "--trust-remote-code", checked)
                  )
                }
              />
            </div>
          </div>
        ) : parsedFlags.engine === "sglang" ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <NumericFlagInput
                id="sglang-mem-frac"
                label="Static Memory Fraction (0.50–0.95)"
                value={parsedFlags.sglangMemFrac}
                fallback={0.88}
                min={0.5}
                max={0.95}
                step={0.01}
                onCommit={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--mem-fraction-static", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-kv-dtype"
                label="KV Cache Dtype"
                value={parsedFlags.sglangKvDtype}
                options={[
                  { value: "auto", label: "auto" },
                  { value: "fp8_e4m3", label: "fp8_e4m3" },
                  { value: "fp8_e5m2", label: "fp8_e5m2" },
                  { value: "bf16", label: "bf16" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--kv-cache-dtype", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-attn"
                label="Attention Backend"
                value={parsedFlags.sglangAttnBackend}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Recommended)" },
                  { value: "flashinfer", label: "flashinfer" },
                  { value: "fa3", label: "fa3" },
                  { value: "triton", label: "triton" },
                  { value: "torch_native", label: "torch_native" },
                  { value: "qsa", label: "qsa" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--attention-backend", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-tool-parser"
                label="Tool Call Parser"
                value={parsedFlags.sglangToolParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "auto", label: "auto" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3_coder", label: "qwen3_coder" },
                  { value: "qwen25", label: "qwen25" },
                  { value: "llama3", label: "llama3" },
                  { value: "mistral", label: "mistral" },
                  { value: "deepseekv3", label: "deepseekv3" },
                  { value: "pythonic", label: "pythonic" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--tool-call-parser", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-reasoning-parser"
                label="Reasoning Parser"
                value={parsedFlags.sglangReasoningParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "auto", label: "auto" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3", label: "qwen3" },
                  { value: "qwen3-thinking", label: "qwen3-thinking" },
                  { value: "deepseek-r1", label: "deepseek-r1" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--reasoning-parser", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-schedule"
                label="Schedule Policy"
                value={parsedFlags.sglangSchedulePolicy}
                options={[
                  { value: "lpm", label: "lpm (longest prefix)" },
                  { value: "fcfs", label: "fcfs" },
                  { value: "random", label: "random" },
                  { value: "dfs-weight", label: "dfs-weight" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--schedule-policy", val)
                  )
                }
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="sglang-disable-radix"
                title="Disable Radix Cache"
                flag="--disable-radix-cache"
                checked={parsedFlags.sglangDisableRadix}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraBoolFlag("sglang", extraSglangArgs, "--disable-radix-cache", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="sglang-disable-cudagraph"
                title="Disable CUDA Graph"
                flag="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
                checked={parsedFlags.sglangDisableCudaGraph}
                onCheckedChange={(checked) => {
                  let next = updateExtraBoolFlag("sglang", extraSglangArgs, "--disable-cuda-graph", false);
                  next = updateExtraBoolFlag("sglang", next, "--disable-decode-cuda-graph", checked);
                  next = updateExtraBoolFlag("sglang", next, "--disable-prefill-cuda-graph", checked);
                  onUpdateEngineExtraArgs("sglang", next);
                }}
              />
              <FlagSwitchCard
                id="sglang-trust-remote"
                title="Trust Remote Code"
                flag="--trust-remote-code"
                checked={parsedFlags.sglangTrustRemote}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraBoolFlag("sglang", extraSglangArgs, "--trust-remote-code", checked)
                  )
                }
              />
            </div>
          </div>
        ) : parsedFlags.engine === "polystrata" ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <FlagSelect
                id="poly-kv"
                label="KV Cache Quantization (--kv)"
                value={parsedFlags.polyKv}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Model Default)" },
                  { value: "f16", label: "f16" },
                  { value: "q8_0", label: "q8_0" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraValueFlag("polystrata", extraPolystrataArgs, "--kv", val)
                  )
                }
              />

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="poly-ram-experts" label="RAM Expert Budget MiB (--ram-experts-mib)" />
                <Input
                  id="poly-ram-experts"
                  type="number"
                  min={-1}
                  max={524288}
                  step={512}
                  placeholder="Auto"
                  className="font-mono text-xs"
                  value={parsedFlags.polyRamExpertsMib}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "polystrata",
                      updateExtraValueFlag("polystrata", extraPolystrataArgs, "--ram-experts-mib", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="poly-vram-reserve" label="VRAM Reserve MiB (--vram-reserve-mib)" />
                <Input
                  id="poly-vram-reserve"
                  type="number"
                  min={256}
                  max={65536}
                  step={128}
                  placeholder="Auto"
                  className="font-mono text-xs"
                  value={parsedFlags.polyVramReserveMib}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "polystrata",
                      updateExtraValueFlag("polystrata", extraPolystrataArgs, "--vram-reserve-mib", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="poly-threads" label="CPU Threads (--threads)" />
                <Input
                  id="poly-threads"
                  type="number"
                  min={1}
                  max={128}
                  step={1}
                  placeholder="Auto (70%)"
                  className="font-mono text-xs"
                  value={parsedFlags.polyThreads}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "polystrata",
                      updateExtraValueFlag("polystrata", extraPolystrataArgs, "--threads", e.target.value)
                    )
                  }
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="poly-basinkv"
                title="Basin KV Compression"
                flag="--basinkv"
                checked={parsedFlags.polyBasinKv}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--basinkv", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-cold-lut"
                title="Cold Expert LUT Cache"
                flag="--cold-lut"
                checked={parsedFlags.polyColdLut}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--cold-lut", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-no-draft"
                title="Disable Speculative Draft"
                flag="--no-draft"
                checked={parsedFlags.polyNoDraft}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-draft", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-no-graphs"
                title="Disable CUDA Graphs"
                flag="--no-graphs"
                checked={parsedFlags.polyNoGraphs}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-graphs", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-no-gpu-experts"
                title="CPU-Only Routed Experts"
                flag="--no-gpu-experts"
                checked={parsedFlags.polyNoGpuExperts}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-gpu-experts", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-lock-experts"
                title="Lock Resident Experts (mlock)"
                flag="--lock-experts"
                checked={parsedFlags.polyLockExperts}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--lock-experts", checked)
                  )
                }
              />
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <NumericFlagInput
                id="llama-ngl"
                label="GPU Layers (--n-gpu-layers / -ngl)"
                value={parsedFlags.llamaGpuLayers}
                fallback={999}
                min={0}
                max={999}
                roundInt
                onCommit={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--n-gpu-layers", val)
                  )
                }
              />

              <FlagSelect
                id="llama-fa"
                label="FlashAttention (--flash-attn)"
                value={parsedFlags.llamaFlashAttn}
                options={[
                  { value: "on", label: "on" },
                  { value: "auto", label: "auto" },
                  { value: "off", label: "off" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--flash-attn", val)
                  )
                }
              />

              <FlagSelect
                id="llama-ctk"
                label="K Cache Quantization (--cache-type-k)"
                value={parsedFlags.llamaCacheK}
                options={[
                  { value: "q8_0", label: "q8_0" },
                  { value: "f16", label: "f16" },
                  { value: "bf16", label: "bf16" },
                  { value: "q4_0", label: "q4_0" },
                  { value: "q4_1", label: "q4_1" },
                  { value: "iq4_nl", label: "iq4_nl" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-type-k", val)
                  )
                }
              />

              <FlagSelect
                id="llama-ctv"
                label="V Cache Quantization (--cache-type-v)"
                value={parsedFlags.llamaCacheV}
                options={[
                  { value: "q8_0", label: "q8_0" },
                  { value: "f16", label: "f16" },
                  { value: "bf16", label: "bf16" },
                  { value: "q4_0", label: "q4_0" },
                  { value: "q4_1", label: "q4_1" },
                  { value: "iq4_nl", label: "iq4_nl" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-type-v", val)
                  )
                }
              />

              <FlagSelect
                id="llama-reasoning"
                label="Reasoning Format (--reasoning-format)"
                value={parsedFlags.llamaReasoningFmt}
                options={[
                  { value: "auto", label: "auto" },
                  { value: "deepseek", label: "deepseek" },
                  { value: "none", label: "none" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--reasoning-format", val)
                  )
                }
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="llama-jinja"
                title="Jinja Templates"
                flag="--jinja"
                checked={parsedFlags.llamaJinja}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--jinja", checked)
                  )
                }
              />
            </div>
          </div>
        )}
      </div>

      <Separator />

      {/* Full Launch Command Editor */}
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-start gap-2">
            <Terminal className="size-4 mt-0.5 shrink-0 text-muted-foreground" />
            <div>
              <div className="text-xs font-semibold text-foreground">Full Launch Command Editor</div>
              <p className="text-[11px] text-muted-foreground">
                Executed as a strict <code className="font-mono">argv</code> array with no shell. Shell operators, quotes, escapes, and unknown flags are blocked.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <ActionTooltip content="Copy the full launch command to clipboard">
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={!launchCommandText.trim()}
                onClick={() => void handleCopyCommand()}
              >
                {copiedCmd ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
                {copiedCmd ? "Copied" : "Copy"}
              </Button>
            </ActionTooltip>
            <ActionTooltip
              content="Check this command against the server's strict allowlist (blocks shell operators and unknown flags) and sync UI fields"
              wrap
            >
              <Button
                type="button"
                size="sm"
                variant="secondary"
                disabled={commandValidating || !launchCommandText.trim()}
                onClick={onValidateCommand}
              >
                {commandValidating ? (
                  <Loader2 className="size-3.5 animate-spin" />
                ) : (
                  <ShieldCheck className="size-3.5" />
                )}
                Validate Command
              </Button>
            </ActionTooltip>
            <ActionTooltip content="Discard manual edits and regenerate the launch command from the structured fields above">
              <Button type="button" size="sm" variant="ghost" onClick={onResetCommand}>
                <RotateCcw className="size-3.5" />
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
          onChange={(e) => onChangeLaunchCommand(e.target.value)}
          className="w-full resize-none rounded-lg border border-zinc-800 bg-zinc-950 p-3.5 font-mono text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        />

        {commandStatus === "valid" ? (
          <Alert variant="success" role="status" className="px-3 py-2 sm:flex-row">
            <div className="flex items-center gap-2">
              <ShieldCheck className="size-4 shrink-0 text-success" />
              <span>Validated: safe allowlisted arguments only (no shell execution)</span>
            </div>
          </Alert>
        ) : commandStatus === "invalid" && commandError ? (
          <Alert variant="danger" className="px-3 py-2 sm:flex-row sm:items-start">
            <div className="flex items-start gap-2">
              <ShieldAlert className="size-4 shrink-0 mt-0.5 text-danger" />
              <div className="flex flex-col gap-0.5">
                <div className="font-medium text-foreground">Command Rejected by Security Allowlist</div>
                <p className="font-mono text-[11px] leading-relaxed break-words text-danger">{commandError}</p>
              </div>
            </div>
          </Alert>
        ) : commandStatus === "unvalidated" ? (
          <Alert variant="warning" role="status" className="px-3 py-2 sm:flex-row">
            <div className="flex items-center gap-2">
              <AlertTriangle className="size-3.5 shrink-0 text-warning" />
              <span>Command edited. Click Validate Command to verify allowlisted flags before saving.</span>
            </div>
          </Alert>
        ) : null}

        {/* Collapsible Allowed Flags Reference Pill Table */}
        <div className="rounded-xl border border-border bg-muted/20">
          <ActionTooltip content="Show or hide the full list of allowlisted flags, value bounds, and blocked operators">
            <button
              type="button"
              aria-expanded={flagsRefOpen}
              onClick={onToggleFlagsRef}
              className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-foreground hover:bg-muted/35 transition-colors cursor-pointer rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <span>
                Allowed Flags Reference ({engineDisplayShort}
                {engineSchema ? ` · ${engineSchema.flags.length} flags` : ""})
              </span>
              {flagsRefOpen ? (
                <ChevronUp className="size-3.5 text-muted-foreground" />
              ) : (
                <ChevronDown className="size-3.5 text-muted-foreground" />
              )}
            </button>
          </ActionTooltip>

          {flagsRefOpen ? (
            <div className="border-t border-border p-3.5 flex flex-col gap-3">
              {schemaLoading ? (
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Loader2 className="size-3.5 animate-spin" />
                  Loading allowlisted flags schema...
                </div>
              ) : schema && engineSchema ? (
                <>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {engineSchema.flags.map((spec) => (
                      <div
                        key={spec.flag}
                        className="rounded-lg border border-border bg-card px-3 py-2 flex flex-col gap-1"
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

                  <Separator />

                  <div className="flex flex-col gap-1.5 text-[11px] text-muted-foreground">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-medium text-foreground">Protected (auto-managed, always blocked):</span>
                      {schema.protected_flags.map((pf) => (
                        <code key={pf} className="rounded bg-danger-soft px-1.5 py-0.5 font-mono text-[10px] text-danger">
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
  );
}

export function AdvancedCommandEditor({
  engine,
  engineDisplayShort,
  extraVllmArgs,
  extraSglangArgs,
  extraLlamaArgs,
  extraPolystrataArgs = "",
  onUpdateEngineExtraArgs,
  advancedOpen,
  onToggleAdvanced,
  flagsRefOpen,
  onToggleFlagsRef,
  schema,
  schemaLoading,
  commandDirty,
  commandStatus,
  commandError,
  commandValidating,
  launchCommandText,
  onChangeLaunchCommand,
  onValidateCommand,
  onResetCommand,
  onToast,
}: {
  engine: EngineId;
  engineDisplayShort: string;
  extraVllmArgs: string;
  extraSglangArgs: string;
  extraLlamaArgs: string;
  extraPolystrataArgs?: string;
  onUpdateEngineExtraArgs: (targetEngine: EngineId, nextRaw: string) => void;
  advancedOpen: boolean;
  onToggleAdvanced: () => void;
  flagsRefOpen: boolean;
  onToggleFlagsRef: () => void;
  schema: LaunchCommandSchema | null;
  schemaLoading: boolean;
  commandDirty: boolean;
  commandStatus: "idle" | "unvalidated" | "valid" | "invalid";
  commandError: string | null;
  commandValidating: boolean;
  launchCommandText: string;
  onChangeLaunchCommand: (next: string) => void;
  onValidateCommand: () => void;
  onResetCommand: () => void;
  onToast?: (msg: string, variant?: ToastVariant) => void;
}) {
  return (
    <Card>
      <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-col gap-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle className="flex items-center gap-2.5">
              <CardIcon icon={SlidersHorizontal} />
              Advanced Launch Command
            </CardTitle>
            <Badge
              variant={commandStatus === "invalid" ? "danger" : commandDirty ? "warning" : "outline"}
              className="text-[10px]"
            >
              {commandStatus === "invalid"
                ? "Validation Error"
                : commandDirty
                ? "Custom Command"
                : "Safe Allowlist"}
            </Badge>
          </div>
          <CardDescription className="pl-[38px]">Engine flags and the raw command. No shell.</CardDescription>
        </div>
        <ActionTooltip
          content={
            advancedOpen
              ? "Collapse advanced engine tuning and command editor"
              : "Open engine flags and safe full launch command editor"
          }
        >
          <Button
            type="button"
            size="sm"
            variant="secondary"
            className="self-start sm:self-auto shrink-0"
            onClick={onToggleAdvanced}
            aria-expanded={advancedOpen}
          >
            {advancedOpen ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
            {advancedOpen ? "Hide Advanced" : "Configure"}
          </Button>
        </ActionTooltip>
      </CardHeader>

      {advancedOpen ? (
        <AdvancedCommandEditorBody
          engine={engine}
          engineDisplayShort={engineDisplayShort}
          extraVllmArgs={extraVllmArgs}
          extraSglangArgs={extraSglangArgs}
          extraLlamaArgs={extraLlamaArgs}
          extraPolystrataArgs={extraPolystrataArgs}
          onUpdateEngineExtraArgs={onUpdateEngineExtraArgs}
          flagsRefOpen={flagsRefOpen}
          onToggleFlagsRef={onToggleFlagsRef}
          schema={schema}
          schemaLoading={schemaLoading}
          commandStatus={commandStatus}
          commandError={commandError}
          commandValidating={commandValidating}
          launchCommandText={launchCommandText}
          onChangeLaunchCommand={onChangeLaunchCommand}
          onValidateCommand={onValidateCommand}
          onResetCommand={onResetCommand}
          onToast={onToast}
        />
      ) : null}
    </Card>
  );
}
