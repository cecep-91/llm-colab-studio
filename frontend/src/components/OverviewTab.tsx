import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  ExternalLink,
  Gauge,
  Globe,
  Link2,
  Loader2,
  Pause,
  Play,
  Power,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Square,
  Terminal,
  Users,
  Wallet,
  Zap,
} from "lucide-react";
import type { AppSnapshot, EngineId } from "@/types";
import { apiRequest } from "@/lib/api";
import {
  formatTierBadge,
  getEngineDisplay,
  hasActiveSession,
  posixSingleQuote,
} from "@/lib/format";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { cn } from "@/lib/utils";
import { ColabOAuthDialog } from "@/components/ColabOAuthDialog";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { DynamicTileRow } from "@/components/ui/dynamic-tile";
import { Empty } from "@/components/ui/empty";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ActionTooltip } from "@/components/ui/tooltip";

interface ChatTestResponse {
  reply: string;
  reasoning: string;
  latency_ms: number;
  model: string;
  completion_tokens?: number | null;
  prompt_tokens?: number | null;
  tokens_per_sec?: number | null;
  experimental?: boolean;
}

function formatDuration(sec?: number): string {
  if (!sec || sec <= 0) return "-";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

function humanPhase(
  phase: string,
  vllmReady: boolean,
  autoEnabled: boolean,
  engineShort: string
): {
  title: string;
  subtitle: string;
  tone: "success" | "warning" | "default";
} {
  if (vllmReady || phase === "serving") {
    return {
      title: "Runtime Online",
      subtitle: `Accepting streaming OpenAI-compatible requests via ${engineShort} over encrypted SSH & TLS proxy.`,
      tone: "success",
    };
  }
  if (phase === "loading_model" || phase === "bootstrapping_vllm" || phase === "bootstrapping_engine") {
    return {
      title: `Loading Weights into ${engineShort}`,
      subtitle: "Installing engine dependencies, downloading weights, or loading model layers into memory.",
      tone: "warning",
    };
  }
  if (phase === "stopping_engine") {
    return {
      title: `Stopping ${engineShort}`,
      subtitle: "Terminating the model process and freeing GPU VRAM. Your Colab GPU VM stays allocated.",
      tone: "warning",
    };
  }
  if (phase === "engine_stopped") {
    return {
      title: "Model Server Stopped (GPU Warm)",
      subtitle: "Your Colab GPU VM is still running with 0% VRAM allocated. Deploy a model or switch settings anytime.",
      tone: "default",
    };
  }
  if (phase === "deploy_failed") {
    return {
      title: `${engineShort} Launch Failed`,
      subtitle: "Check the Activity Feed or Telemetry & GPU logs, adjust settings if needed, then deploy again.",
      tone: "warning",
    };
  }
  if (phase.startsWith("assigning_")) {
    const gpu = phase.replace("assigning_", "");
    return {
      title: `Requesting ${gpu} GPU Slot`,
      subtitle: "Negotiating dedicated accelerator allocation with Google Colab.",
      tone: "warning",
    };
  }
  if (phase === "tos_acceptance_required") {
    return {
      title: "Colab ToS Acceptance Required",
      subtitle: "Open Google Colab once in a browser to accept Terms of Service, then check again.",
      tone: "warning",
    };
  }
  if (phase === "stopped_cost_guard") {
    return {
      title: "Stopped by Cost Guard",
      subtitle: "Runtime was automatically released by your idle, duration, or CU spend limit.",
      tone: "default",
    };
  }
  if (phase === "waiting_retry" || autoEnabled) {
    return {
      title: "Auto-Provisioner Armed",
      subtitle: "Monitoring GPU availability and automatically recovering active sessions.",
      tone: "warning",
    };
  }
  return {
    title: "Runtime Standby",
    subtitle: "No active GPU session is billed right now. Launch runtime whenever you are ready.",
    tone: "default",
  };
}

export function OverviewTab({
  snapshot,
  busyAction,
  onToggleAuto,
  onRestartEngine,
  onStopModel,
  onStopInstance,
  onRefresh,
  onToast,
}: {
  snapshot: AppSnapshot;
  busyAction: string | null;
  onToggleAuto: (enabled: boolean) => void;
  onRestartEngine: () => void;
  onStopModel: () => void;
  onStopInstance: () => void;
  onRefresh: () => void;
  onToast: (msg: string, variant?: ToastVariant) => void;
}) {
  const { copiedKey, copy: copyWithFeedback } = useCopyFeedback<string>();
  const [stopOpen, setStopOpen] = useState(false);
  const [oauthOpen, setOauthOpen] = useState(false);
  const [linkedEmail, setLinkedEmail] = useState<string | null>(null);
  const [chatPrompt, setChatPrompt] = useState("Say hello and state your model name in one sentence.");
  const [chatMaxTokens, setChatMaxTokens] = useState(256);
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [chatResult, setChatResult] = useState<ChatTestResponse | null>(null);
  const chatAbortRef = useRef<AbortController | null>(null);
  const chatSeqRef = useRef(0);

  const { config, state, concurrency, env, curated_models } = snapshot;
  const activeEngine: EngineId = config.engine || concurrency.engine || "vllm";
  const engineMeta = getEngineDisplay(activeEngine);
  const colabEmail = state.account.email || linkedEmail || "";

  useEffect(() => {
    if (state.account.email) {
      setLinkedEmail(null);
    }
  }, [state.account.email]);

  const isReady = Boolean(state.remote.vllm_ready);
  const hasSession = hasActiveSession(snapshot);
  const mismatchedSession = hasSession
    ? state.sessions.find((s) => !s.name || s.name !== config.session_name) ?? null
    : null;

  // Unconditionally clear & abort Quick Test whenever configured model or engine changes
  useEffect(() => {
    chatSeqRef.current += 1;
    chatAbortRef.current?.abort();
    chatAbortRef.current = null;
    setChatLoading(false);
    setChatResult(null);
    setChatError(null);
  }, [config.model, activeEngine]);

  // Clear & abort Quick Test whenever runtime stops
  useEffect(() => {
    if (!isReady) {
      chatSeqRef.current += 1;
      chatAbortRef.current?.abort();
      chatAbortRef.current = null;
      setChatLoading(false);
      setChatResult(null);
      setChatError(null);
    }
  }, [isReady]);

  // Abort any in-flight Quick Test on unmount
  useEffect(() => {
    return () => {
      chatSeqRef.current += 1;
      chatAbortRef.current?.abort();
      chatAbortRef.current = null;
    };
  }, []);
  const gpuAvail = state.gpu_availability;
  const canLaunch = Boolean(gpuAvail?.can_launch);
  const isGgufEngine = activeEngine === "llama_cpp" || activeEngine === "polystrata";
  const launchBlockReason =
    gpuAvail?.reason ||
    (isGgufEngine
      ? "Requires a Google Colab account with eligible GPU access."
      : "Requires a Google Colab account with G4, H100, or A100 GPU access (80GB+ VRAM).");
  const tierMeta = formatTierBadge(
    gpuAvail?.subscription_tier || "UNLINKED",
    canLaunch,
    Boolean(colabEmail)
  );
  const showGpuIneligibleBanner = Boolean(colabEmail && !canLaunch);
  const activeRegion = state.region || state.sessions[0]?.region || null;
  const gpuName =
    state.remote.gpu?.name ||
    state.sessions[0]?.hardware ||
    `${concurrency.gpu_tier} (${concurrency.total_vram_gib} GiB)`;

  const curatedMatch = curated_models.find((m) => m.id === config.model);
  const edition = curatedMatch?.name || config.model.split("/").pop() || config.model;
  const heroTitle = curatedMatch
    ? edition
    : config.gguf_quant && isGgufEngine
    ? `${edition} · ${config.gguf_quant}`
    : edition;

  const precisionText =
    isGgufEngine
      ? config.gguf_quant || config.model_meta?.selected_gguf_quant || "GGUF"
      : config.model_meta?.precision_label || (curatedMatch ? "FP8" : "Custom");

  const isConcurrencyAutoKnown = Boolean(config.auto_concurrency && concurrency.known !== false);
  const measuredTps =
    (typeof chatResult?.tokens_per_sec === "number" && chatResult.tokens_per_sec > 0
      ? chatResult.tokens_per_sec
      : null) ??
    (typeof state.token_speed?.measured_tps === "number" && state.token_speed.measured_tps > 0
      ? state.token_speed.measured_tps
      : null);
  const estSpeed = concurrency.token_speed_estimate;

  const baseUrl =
    env.public_url ||
    state.tunnel.local_url ||
    "http://localhost:8000/v1";
  const servedAlias = config.served_model_name || "qwen4-35b-a3b";
  const liveLoadedAlias = state.remote.models?.[0] || servedAlias;
  const phaseMeta = humanPhase(state.phase, isReady, state.auto_enabled, engineMeta.short);

  async function copyValue(key: string, text: string, label: string) {
    const ok = await copyWithFeedback(key, text);
    if (!ok) {
      onToast(`Could not copy ${label}. Select and copy manually.`, "error");
      return;
    }
    onToast(`Copied ${label}`, "success");
  }

  async function handleQuickTestSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = chatPrompt.trim();
    if (!trimmed || !isReady || chatLoading) return;
    const seq = ++chatSeqRef.current;
    chatAbortRef.current?.abort();
    const controller = new AbortController();
    chatAbortRef.current = controller;

    setChatLoading(true);
    setChatError(null);
    try {
      const res = await apiRequest<ChatTestResponse>("/api/chat/test", {
        method: "POST",
        body: JSON.stringify({ prompt: trimmed, max_tokens: chatMaxTokens }),
        signal: controller.signal,
      });
      if (controller.signal.aborted || seq !== chatSeqRef.current) return;
      setChatResult(res);
    } catch (err) {
      if (controller.signal.aborted || seq !== chatSeqRef.current) return;
      setChatError(err instanceof Error ? err.message : "Quick test request failed.");
    } finally {
      if (seq === chatSeqRef.current) {
        setChatLoading(false);
        if (chatAbortRef.current === controller) {
          chatAbortRef.current = null;
        }
      }
    }
  }

  const curlPayload = JSON.stringify(
    {
      model: servedAlias,
      stream: true,
      messages: [{ role: "user", content: "Hello!" }],
    },
    null,
    2
  );
  const curlSnippet = [
    `curl ${posixSingleQuote(`${baseUrl}/chat/completions`)} \\`,
    `  -H 'Content-Type: application/json' \\`,
    `  -H 'Authorization: Bearer <YOUR_VLLM_API_KEY>' \\`,
    `  -d ${posixSingleQuote(curlPayload)}`,
  ].join("\n");

  return (
    <div className="flex flex-col gap-6">
      {/* Alert banner when first-time Google Colab ToS acceptance is required */}
      {state.colab_tos_required ? (
        <Alert variant="warning">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-warning-border bg-warning-soft text-warning">
              <AlertTriangle className="size-4" />
            </div>
            <div className="flex flex-col gap-1">
              <AlertTitle>Google Colab Terms of Service Acceptance Required</AlertTitle>
              <AlertDescription>
                Auto-provisioning has been paused because this Google Colab account appears to require accepting
                Google Colab&apos;s Terms of Service on the web first. Open Google Colab once in your browser, accept
                the prompt, then click Check Again.
              </AlertDescription>
              {state.colab_tos_detail ? (
                <p className="font-mono text-[11px] text-warning break-words">
                  {state.colab_tos_detail}
                </p>
              ) : null}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <ActionTooltip content="Opens Google Colab in a new tab so you can accept Google Colab Terms of Service once">
              <Button asChild size="sm">
                <a
                  href="https://colab.research.google.com/"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Open Google Colab (Accept ToS)
                  <ExternalLink className="size-3.5" />
                </a>
              </Button>
            </ActionTooltip>
            <ActionTooltip content="Re-check Google Colab account status and GPU eligibility" wrap>
              <Button
                size="sm"
                variant="secondary"
                disabled={busyAction !== null}
                onClick={onRefresh}
              >
                <RefreshCw className="size-3.5" />
                Check Again
              </Button>
            </ActionTooltip>
          </div>
        </Alert>
      ) : null}

      {/* Alert banner when Google Colab account is not connected or lacks GPU access */}
      {!colabEmail ? (
        <Alert variant="warning">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-warning-border bg-warning-soft text-warning">
              <AlertTriangle className="size-4" />
            </div>
            <div className="flex flex-col gap-0.5">
              <AlertTitle>Google Colab Account Not Connected</AlertTitle>
              <AlertDescription>
                Sign in with your Google Colab account via OAuth2 PKCE to verify GPU eligibility,
                inspect compute balance, and launch {engineMeta.short} directly from this dashboard.
              </AlertDescription>
            </div>
          </div>
          <div className="shrink-0">
            <ActionTooltip content="Sign in with Google OAuth2 PKCE to connect your Google Colab account">
              <Button size="sm" className="w-full sm:w-auto" onClick={() => setOauthOpen(true)}>
                <Link2 className="size-3.5" />
                Connect Google Account
              </Button>
            </ActionTooltip>
          </div>
        </Alert>
      ) : showGpuIneligibleBanner ? (
        <Alert variant="warning">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-warning-border bg-warning-soft text-warning">
              <AlertTriangle className="size-4" />
            </div>
            <div className="flex flex-col gap-1">
              <AlertTitle>No Eligible GPU on Connected Account</AlertTitle>
              <AlertDescription>
                {launchBlockReason}
                {gpuAvail.eligible_gpus.length > 0
                  ? ` Eligible accelerators on this account: ${gpuAvail.eligible_gpus.join(", ")}.`
                  : ""}
              </AlertDescription>
            </div>
          </div>
          <div className="shrink-0">
            <ActionTooltip content="Switch to a different Google Colab account with eligible GPU access">
              <Button size="sm" variant="secondary" className="w-full sm:w-auto" onClick={() => setOauthOpen(true)}>
                <Link2 className="size-3.5" />
                Switch Google Account
              </Button>
            </ActionTooltip>
          </div>
        </Alert>
      ) : null}

      <ColabOAuthDialog
        open={oauthOpen}
        onOpenChange={setOauthOpen}
        connectedEmail={colabEmail || undefined}
        hasActiveRuntime={state.sessions.length > 0 || state.usage.active_assignments > 0}
        onSuccess={(email) => {
          if (email) setLinkedEmail(email);
          onRefresh();
        }}
        onToast={onToast}
      />

      {/* Elevated Technical Command Hero */}
      <Card
        className={cn(
          "bg-card-elevated shadow-xs overflow-hidden",
          phaseMeta.tone === "success" && "border-t-2 border-t-success",
          phaseMeta.tone === "warning" && "border-t-2 border-t-warning"
        )}
      >
        <div className="flex flex-col gap-3.5 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-1.5 min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge variant={phaseMeta.tone}>
                <span
                  className={cn(
                    "size-1.5 rounded-full",
                    phaseMeta.tone === "success"
                      ? "bg-success"
                      : phaseMeta.tone === "warning"
                      ? "bg-warning animate-pulse motion-reduce:animate-none"
                      : "bg-muted-foreground/70"
                  )}
                />
                {phaseMeta.title}
              </Badge>
              <Badge variant="default" className="font-mono text-[11px]">{engineMeta.badge}</Badge>
              <Badge variant="outline" className="font-mono text-[11px]">{gpuName}</Badge>
              {mismatchedSession ? (
                <Badge
                  variant="warning"
                  className="font-mono text-[11px]"
                  title={`Active Colab session name (${mismatchedSession.name || "?"}) differs from configured session (${config.session_name})`}
                >
                  {mismatchedSession.name && mismatchedSession.name !== "?"
                    ? `Session: ${mismatchedSession.name}`
                    : "Untracked GPU"}
                </Badge>
              ) : null}
              {activeRegion ? (
                <Badge variant="outline" className="gap-1 text-[11px]">
                  <Globe className="size-3 text-muted-foreground" />
                  {activeRegion}
                </Badge>
              ) : null}
              <Badge variant={tierMeta.variant} className="text-[11px]">{tierMeta.label}</Badge>
            </div>
            <h2 className="text-base font-semibold tracking-tight truncate">{heroTitle}</h2>
            {state.phase === "deploy_failed" ||
            state.phase === "tos_acceptance_required" ||
            state.phase === "stopped_cost_guard" ||
            state.phase === "loading_model" ||
            state.phase === "bootstrapping_vllm" ||
            state.phase === "bootstrapping_engine" ? (
              <p className="text-xs text-muted-foreground">{phaseMeta.subtitle}</p>
            ) : null}
          </div>

          {/* State-exclusive runtime lifecycle controls */}
          <div className="flex flex-col sm:flex-row flex-wrap items-stretch sm:items-center gap-2 shrink-0">
            {isReady ? (
              <>
                <ActionTooltip
                  content={
                    !canLaunch
                      ? launchBlockReason
                      : `Restart only the ${engineMeta.short} model server on this GPU VM with your saved settings (keeps your Colab GPU allocated)`
                  }
                  wrap
                >
                  <Button
                    variant="secondary"
                    disabled={busyAction !== null || !canLaunch}
                    onClick={onRestartEngine}
                  >
                    {busyAction === "deploy" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RotateCcw className="h-3.5 w-3.5" />
                    )}
                    {busyAction === "deploy" ? `Restarting ${engineMeta.short}...` : `Restart ${engineMeta.short}`}
                  </Button>
                </ActionTooltip>
                <ActionTooltip
                  content={`Stop only the ${engineMeta.short} model server to free GPU VRAM or switch models. Keeps your Colab GPU VM warm and allocated.`}
                  wrap
                >
                  <Button
                    variant="outline"
                    disabled={busyAction !== null}
                    onClick={onStopModel}
                  >
                    {busyAction === "stop-engine" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Square className="h-3.5 w-3.5" />
                    )}
                    Stop Model
                  </Button>
                </ActionTooltip>
              </>
            ) : (
              <>
                {state.auto_enabled ? (
                  <ActionTooltip
                    content="Pauses automatic GPU search and auto-redeploy retries. Keeps any active Colab GPU VM and running model alive."
                    wrap
                  >
                    <Button
                      variant="secondary"
                      className="w-full sm:w-auto"
                      disabled={busyAction !== null}
                      onClick={() => onToggleAuto(false)}
                    >
                      <Pause className="size-3.5" />
                      Pause Provisioner
                    </Button>
                  </ActionTooltip>
                ) : null}

                {hasSession ? (
                  busyAction === "deploy" ? (
                    <Button disabled>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      Starting {engineMeta.short}...
                    </Button>
                  ) : state.remote.vllm_alive ||
                    state.phase === "bootstrapping_vllm" ||
                    state.phase === "loading_model" ||
                    state.phase === "stopping_engine" ? (
                    <ActionTooltip
                      content={`Cancel active ${engineMeta.short} startup and stop the model process without releasing your Colab GPU VM`}
                      wrap
                    >
                      <Button
                        variant="outline"
                        disabled={busyAction !== null || state.phase === "stopping_engine"}
                        onClick={onStopModel}
                      >
                        {busyAction === "stop-engine" || state.phase === "stopping_engine" ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Square className="h-3.5 w-3.5" />
                        )}
                        Stop Model
                      </Button>
                    </ActionTooltip>
                  ) : !state.auto_enabled ? (
                    <ActionTooltip
                      content={
                        !canLaunch
                          ? launchBlockReason
                          : `Start ${engineMeta.short} on your already-allocated Colab GPU VM using saved settings`
                      }
                      wrap
                    >
                      <Button
                        disabled={busyAction !== null || !canLaunch}
                        onClick={onRestartEngine}
                      >
                        <Play className="h-3.5 w-3.5" />
                        Start {engineMeta.short}
                      </Button>
                    </ActionTooltip>
                  ) : null
                ) : !state.auto_enabled ? (
                  <ActionTooltip
                    content={
                      !canLaunch
                        ? launchBlockReason
                        : `Request an eligible Google Colab GPU VM, start ${engineMeta.short}, and open the encrypted SSH tunnel`
                    }
                    wrap
                  >
                    <Button
                      disabled={busyAction !== null || !canLaunch}
                      onClick={() => onToggleAuto(true)}
                    >
                      {busyAction === "auto" ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      {busyAction === "auto" ? "Launching..." : "Launch Runtime"}
                    </Button>
                  </ActionTooltip>
                ) : null}
              </>
            )}

            {hasSession ? (
              <AlertDialog open={stopOpen} onOpenChange={setStopOpen}>
                <ActionTooltip
                  content="Terminates the entire Google Colab GPU VM immediately and ends Compute Unit billing. Getting a new GPU slot later depends on availability."
                  wrap
                >
                  <AlertDialogTrigger asChild>
                    <Button variant="destructive" className="w-full sm:w-auto" disabled={busyAction !== null}>
                      <Power className="size-3.5" />
                      Stop Instance
                    </Button>
                  </AlertDialogTrigger>
                </ActionTooltip>
                <AlertDialogContent
                  title="Stop GPU instance and end billing?"
                  description="This releases your dedicated Colab GPU VM immediately. Re-provisioning a GPU slot later depends on Colab availability."
                >
                  <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end pt-2">
                    <AlertDialogCancel asChild>
                      <Button variant="secondary">Cancel</Button>
                    </AlertDialogCancel>
                    <Button
                      variant="destructive"
                      onClick={() => {
                        setStopOpen(false);
                        onStopInstance();
                      }}
                    >
                      Stop &amp; Release GPU
                    </Button>
                  </div>
                </AlertDialogContent>
              </AlertDialog>
            ) : null}
          </div>
        </div>

        {/* Provisioning pipeline strip only when actively booting */}
        {!isReady && (state.auto_enabled || hasSession) ? (
          <div className="border-t border-border bg-muted/30 px-5 py-2.5 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {[
              { label: "1. GPU Slot", done: hasSession },
              { label: engineMeta.loadStep, done: state.remote.vllm_alive },
              { label: "3. SSH Bridge", done: state.tunnel.running },
              { label: `4. Serve ${servedAlias}`, done: isReady },
            ].map((step) => (
              <div key={step.label} className="flex items-center gap-2 min-w-0">
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                    step.done ? "bg-emerald-500" : "bg-amber-500/75"
                  }`}
                />
                <span className={`truncate font-mono text-[11px] ${step.done ? "text-foreground font-medium" : "text-muted-foreground"}`}>
                  {step.label}
                </span>
              </div>
            ))}
          </div>
        ) : null}
      </Card>

      {/* 4 Compact Horizontal Dynamic Tiling KPI Cards (zero empty void at rest, side-drawer unfolds on hover at xl+) */}
      <DynamicTileRow count={4} expandedWeight={1.68} compressedWeight={0.77} data-dynamic-tiles="overview-kpis">
        {(_active, tileProps) => (
          <>
            {/* Tile 1: Served Model */}
            <div
              tabIndex={0}
              data-tile="model"
              {...tileProps(0)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Model</span>
                    <Sparkles className="h-3.5 w-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 min-w-0">
                    <span className="text-lg font-semibold font-mono tracking-tight truncate">{servedAlias}</span>
                    <Badge variant="outline" className="shrink-0 whitespace-nowrap font-mono text-[10px] px-1.5 py-0">
                      {precisionText}
                    </Badge>
                  </div>
                </div>
                <div className="dtile-aside space-y-1 text-[11px] text-muted-foreground">
                  <div className="font-mono text-foreground truncate" title={config.model}>
                    {config.model}
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span>{isReady && liveLoadedAlias !== servedAlias ? "Reloading" : "Engine"}</span>
                    <span className="font-mono text-foreground truncate">
                      {isReady && liveLoadedAlias !== servedAlias ? liveLoadedAlias : engineMeta.badge}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Tile 2: Capacity & Context */}
            <div
              tabIndex={0}
              data-tile="capacity"
              {...tileProps(1)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Capacity</span>
                    <Users className="h-3.5 w-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-baseline gap-1.5 min-w-0">
                    <span className="text-xl font-semibold tabular-nums">{config.max_num_seqs}u</span>
                    <span className="font-mono text-xs text-muted-foreground whitespace-nowrap">
                      @ {Math.round(config.max_model_len / 1024)}K
                    </span>
                  </div>
                </div>
                <div className="dtile-aside space-y-1 text-[11px] text-muted-foreground">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate">{isConcurrencyAutoKnown ? "Auto KV" : "Manual KV"}</span>
                    <span className="font-mono text-foreground whitespace-nowrap">
                      {concurrency.known !== false && concurrency.kv_per_session_gib != null
                        ? `${concurrency.kv_per_session_gib} GiB/u`
                        : "Unverified"}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate">KV pool</span>
                    <span className="font-mono text-foreground whitespace-nowrap">
                      {concurrency.known !== false && concurrency.kv_pool_gib != null
                        ? `${concurrency.kv_pool_gib} GiB`
                        : "-"}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Tile 3: Compute Runway */}
            <div
              tabIndex={0}
              data-tile="runway"
              {...tileProps(2)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Runway</span>
                    <Wallet className="h-3.5 w-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-baseline gap-1.5 min-w-0">
                    {hasSession && state.usage.estimated_hours_left != null ? (
                      <span className="text-xl font-semibold tabular-nums truncate">
                        ~{Math.round(state.usage.estimated_hours_left)}h
                      </span>
                    ) : state.usage.balance_cu != null ? (
                      <span className="text-xl font-semibold tabular-nums truncate">
                        {state.usage.balance_cu.toFixed(0)} CU
                      </span>
                    ) : (
                      <span className="text-base font-medium text-muted-foreground truncate">
                        {colabEmail ? "Syncing" : "Not linked"}
                      </span>
                    )}
                    {hasSession && state.usage.usage_rate_hr != null ? (
                      <span className="font-mono text-[11px] text-muted-foreground whitespace-nowrap">
                        {state.usage.rate_estimated ? "~" : ""}
                        {state.usage.usage_rate_hr.toFixed(2)}/hr
                      </span>
                    ) : null}
                  </div>
                </div>
                <div className="dtile-aside space-y-1 text-[11px] text-muted-foreground">
                  <div className="flex items-center justify-between gap-2">
                    <span>Balance</span>
                    <span className="font-mono text-foreground tabular-nums whitespace-nowrap">
                      {state.usage.balance_cu != null ? `${state.usage.balance_cu.toFixed(1)} CU` : "Syncing"}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span>Burn · Floor</span>
                    <span className="font-mono text-foreground tabular-nums truncate">
                      {hasSession && state.usage.usage_rate_hr != null
                        ? `${state.usage.rate_estimated ? "~" : ""}${state.usage.usage_rate_hr.toFixed(2)}/hr`
                        : "Idle"}
                      {config.auto_stop_on_floor ? ` · ${config.min_cu_floor}` : ""}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Tile 4: Runtime & Speed */}
            <div
              tabIndex={0}
              data-tile="runtime"
              {...tileProps(3)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Runtime</span>
                    {hasSession && measuredTps != null ? (
                      <Gauge className="h-3.5 w-3.5 shrink-0 text-emerald-500" />
                    ) : (
                      <Zap className="h-3.5 w-3.5 shrink-0 opacity-70" />
                    )}
                  </div>
                  <div className="mt-1 flex items-center justify-between gap-1.5 min-w-0">
                    <span className="text-xl font-semibold tabular-nums truncate">
                      {hasSession ? formatDuration(state.remote.vm?.uptime_sec) : "Standby"}
                    </span>
                    {hasSession && measuredTps != null ? (
                      <Badge variant="success" className="shrink-0 whitespace-nowrap font-mono text-[10px]">
                        {measuredTps.toFixed(1)} t/s
                      </Badge>
                    ) : estSpeed?.known &&
                      estSpeed.decode_tps_low != null &&
                      estSpeed.decode_tps_high != null &&
                      estSpeed.decode_tps_high > 0 ? (
                      <Badge
                        variant={estSpeed.bottleneck === "ram_offload_pcie" ? "warning" : "outline"}
                        className="shrink-0 whitespace-nowrap font-mono text-[10px]"
                      >
                        ~{Math.round(estSpeed.decode_tps_low)}–{Math.round(estSpeed.decode_tps_high)} t/s
                      </Badge>
                    ) : null}
                  </div>
                </div>
                <div className="dtile-aside space-y-1 text-[11px] text-muted-foreground">
                  <div className="flex items-center justify-between gap-2">
                    <span>Keep-alive</span>
                    <span className="font-mono text-foreground tabular-nums whitespace-nowrap">
                      {!hasSession
                        ? "Standby"
                        : state.keepalive.latency_ms != null
                        ? `${state.keepalive.latency_ms} ms (${state.keepalive.ping_count})`
                        : state.tunnel.running
                        ? "Tunnel up"
                        : "Probing"}
                    </span>
                  </div>
                  {estSpeed?.known && estSpeed.note ? (
                    <div className="truncate text-[10px] text-muted-foreground" title={estSpeed.note}>
                      {estSpeed.note}
                    </div>
                  ) : null}
                </div>
              </div>
            </div>
          </>
        )}
      </DynamicTileRow>

      {/* Stable 7 / 5 Workspace (no heavy text re-wrapping lag during pointer motion) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-3.5">
            <CardTitle>Client Integration</CardTitle>
            {env.has_vllm_api_key ? (
              <Badge variant="success" className="shrink-0 whitespace-nowrap text-[11px]">
                <ShieldCheck className="h-3 w-3" />
                Bearer Key Active
              </Badge>
            ) : null}
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-3">
              <div className="rounded-lg border border-border bg-muted/40 p-3 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-muted-foreground">OpenAI Base URL</div>
                  <div className="mt-0.5 truncate font-mono text-xs text-foreground">{baseUrl}</div>
                </div>
                <ActionTooltip content="Copy OpenAI Base URL to clipboard">
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => copyValue("base-url", baseUrl, "Base URL")}
                  >
                    {copiedKey === "base-url" ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
                    {copiedKey === "base-url" ? "Copied" : "Copy"}
                  </Button>
                </ActionTooltip>
              </div>

              <div className="rounded-lg border border-border bg-muted/40 p-3 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-muted-foreground">Model Name</div>
                  <div className="mt-0.5 font-mono text-xs font-semibold text-foreground">{servedAlias}</div>
                </div>
                <ActionTooltip content="Copy client-facing model alias to clipboard">
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => copyValue("model-id", servedAlias, "Model Name")}
                  >
                    {copiedKey === "model-id" ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
                    {copiedKey === "model-id" ? "Copied" : "Copy"}
                  </Button>
                </ActionTooltip>
              </div>
            </div>

            <Tabs defaultValue="setup">
              <div className="flex flex-wrap items-center gap-2">
                <TabsList className="flex-wrap h-auto">
                  <TabsTrigger value="setup">Setup Guide</TabsTrigger>
                  <TabsTrigger value="curl">cURL</TabsTrigger>
                  <TabsTrigger
                    value="quicktest"
                    disabled={!isReady}
                    title={!isReady ? "Model server must be online before running Quick Test" : undefined}
                  >
                    Quick Test
                  </TabsTrigger>
                </TabsList>
                {!isReady ? (
                  <span className="text-[11px] text-muted-foreground">
                    Quick Test activates once runtime is online
                  </span>
                ) : null}
              </div>

              <TabsContent value="setup">
                <div className="rounded-lg border border-border bg-muted/30 p-3.5 text-xs space-y-2 text-muted-foreground leading-relaxed">
                  <div>
                    <strong className="text-foreground">1. Provider:</strong> OpenAI-Compatible API (Roo Code, Cursor, Continue, Open WebUI, or any OpenAI SDK)
                  </div>
                  <div>
                    <strong className="text-foreground">2. Endpoint &amp; Model:</strong> Paste the Base URL above and set Model ID to{" "}
                    <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-foreground">{servedAlias}</code>.
                  </div>
                  <div>
                    <strong className="text-foreground">3. Auth &amp; Capacity:</strong> Enable{" "}
                    <span className="text-foreground font-medium">Streaming</span>, pass{" "}
                    <code className="font-mono text-foreground">VLLM_API_KEY</code> if set ({config.max_model_len.toLocaleString()} ctx · {config.max_num_seqs} concurrent sessions).
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="curl">
                <div className="relative rounded-lg border border-border bg-zinc-950 p-3.5 font-mono text-[11px] text-zinc-200 overflow-x-auto">
                  <ActionTooltip content="Copy the cURL test command to your clipboard">
                    <button
                      type="button"
                      onClick={() => copyValue("curl", curlSnippet, "cURL command")}
                      className="absolute right-2.5 top-2.5 rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 cursor-pointer"
                    >
                      {copiedKey === "curl" ? "Copied" : "Copy"}
                    </button>
                  </ActionTooltip>
                  <pre className="leading-relaxed pr-14">{curlSnippet}</pre>
                </div>
              </TabsContent>

              <TabsContent value="quicktest">
                <div className="rounded-lg border border-border bg-muted/30 p-3.5 space-y-3 text-xs">
                  <form onSubmit={handleQuickTestSubmit} className="space-y-2.5">
                    <div className="flex flex-col gap-2 sm:flex-row">
                      <Input
                        value={chatPrompt}
                        onChange={(e) => setChatPrompt(e.target.value)}
                        disabled={!isReady || chatLoading}
                        maxLength={2000}
                        placeholder={`Send a test prompt through the server-side ${engineMeta.short} proxy...`}
                        className="text-xs"
                      />
                      <div className="flex items-center gap-2 shrink-0">
                        <Select
                          value={String(chatMaxTokens)}
                          onValueChange={(v) => setChatMaxTokens(Number(v))}
                          disabled={!isReady || chatLoading}
                        >
                          <SelectTrigger aria-label="Max output tokens" className="w-[104px]">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectGroup>
                              <SelectItem value="128">128 tok</SelectItem>
                              <SelectItem value="256">256 tok</SelectItem>
                              <SelectItem value="512">512 tok</SelectItem>
                            </SelectGroup>
                          </SelectContent>
                        </Select>
                        <ActionTooltip
                          content={
                            !isReady
                              ? "Model server must be online before sending a test prompt"
                              : "Send a test chat completion through the server-side proxy and measure decode speed"
                          }
                          wrap
                        >
                          <Button
                            type="submit"
                            size="sm"
                            disabled={!isReady || chatLoading || !chatPrompt.trim()}
                          >
                            {chatLoading ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <Send className="h-3.5 w-3.5" />
                            )}
                            Send
                          </Button>
                        </ActionTooltip>
                      </div>
                    </div>
                  </form>

                  {chatError ? (
                    <Alert variant="danger" className="px-3 py-2">
                      <span>{chatError}</span>
                    </Alert>
                  ) : null}

                  {chatResult ? (
                    <div className="space-y-2 rounded-md border border-border bg-card p-3">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
                        <span className="font-mono text-foreground">{chatResult.model}</span>
                        <div className="flex flex-wrap items-center gap-1.5">
                          {typeof chatResult.tokens_per_sec === "number" && chatResult.tokens_per_sec > 0 ? (
                            <Badge variant="success" className="font-mono text-[10px]">
                              <Gauge className="h-3 w-3" />
                              {chatResult.tokens_per_sec.toFixed(1)} tok/s (Experimental)
                            </Badge>
                          ) : null}
                          {typeof chatResult.completion_tokens === "number" && chatResult.completion_tokens > 0 ? (
                            <Badge variant="outline" className="font-mono text-[10px]">
                              {chatResult.completion_tokens} tok
                            </Badge>
                          ) : null}
                          <Badge variant="outline" className="font-mono text-[10px]">
                            {chatResult.latency_ms} ms
                          </Badge>
                        </div>
                      </div>
                      {chatResult.reasoning ? (
                        <details className="rounded border border-border/70 bg-muted/30 px-2.5 py-1.5 text-[11px] text-muted-foreground">
                          <summary className="cursor-pointer font-medium text-foreground">Reasoning trace</summary>
                          <p className="mt-1.5 whitespace-pre-wrap leading-relaxed">{chatResult.reasoning}</p>
                        </details>
                      ) : null}
                      <p className="whitespace-pre-wrap text-xs text-foreground leading-relaxed">
                        {chatResult.reply || "(Empty reply)"}
                      </p>
                    </div>
                  ) : (
                    <p className="text-[11px] text-muted-foreground">
                      Proxies server-side to your local {engineMeta.short} bridge without exposing API credentials to the browser.
                    </p>
                  )}
                </div>
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>

        <Card className="lg:col-span-5 flex flex-col">
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-3.5">
            <CardTitle>Activity Feed</CardTitle>
            <ActionTooltip content="Force an immediate sync of Colab sessions, Compute Unit balance, and GPU status">
              <Button size="sm" variant="ghost" onClick={onRefresh}>
                <RefreshCw className="h-3.5 w-3.5" />
                Sync
              </Button>
            </ActionTooltip>
          </CardHeader>
          <CardContent className="flex-1 flex flex-col">
            {state.events.length === 0 ? (
              <Empty
                icon={Terminal}
                title="No recent runtime transitions"
                description="Launch a runtime or click Sync to stream live Colab allocation and engine events."
                className="flex-1 min-h-[180px]"
              />
            ) : (
              <div className="flex flex-col gap-2.5 max-h-[310px] overflow-y-auto pr-1">
                {state.events.slice(0, 10).map((ev, idx) => (
                  <div
                    key={`${ev.time}-${idx}`}
                    className="flex items-start gap-2.5 rounded-lg border border-border/70 bg-muted/25 px-3 py-2 text-xs"
                  >
                    <span
                      className={cn(
                        "mt-1.5 size-1.5 shrink-0 rounded-full",
                        ev.level === "error"
                          ? "bg-danger"
                          : ev.level === "warn"
                          ? "bg-warning"
                          : "bg-success"
                      )}
                    />
                    <div className="min-w-0 flex-1">
                      <p className="text-foreground leading-snug break-words">{ev.msg}</p>
                      <span className="font-mono text-[10px] text-muted-foreground">{ev.time}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
