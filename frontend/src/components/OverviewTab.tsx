import { useEffect, useState } from "react";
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
import type { AppSnapshot, EngineId, GpuTier } from "../types";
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
  Dialog,
  DialogClose,
  DialogContent,
  DialogTrigger,
  Input,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "./ui";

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

function getEngineDisplay(engine?: EngineId): { badge: string; short: string; loadStep: string } {
  if (engine === "llama_cpp") {
    return { badge: "GGUF · llama.cpp", short: "llama.cpp", loadStep: "2. Load GGUF" };
  }
  if (engine === "sglang") {
    return { badge: "SGLang", short: "SGLang", loadStep: "2. Load SGLang" };
  }
  return { badge: "vLLM", short: "vLLM", loadStep: "2. Load Weights" };
}

function formatTierMeta(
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
      subtitle: "Installing engine dependencies or loading model weights into GPU memory (~25 to 90 seconds).",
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
  onToast: (msg: string) => void;
}) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [stopOpen, setStopOpen] = useState(false);
  const [oauthOpen, setOauthOpen] = useState(false);
  const [linkedEmail, setLinkedEmail] = useState<string | null>(null);
  const [chatPrompt, setChatPrompt] = useState("Say hello and state your model name in one sentence.");
  const [chatMaxTokens, setChatMaxTokens] = useState(256);
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [chatResult, setChatResult] = useState<ChatTestResponse | null>(null);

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
  const hasSession = state.sessions.some((s) => s.name === config.session_name);
  const gpuAvail = state.gpu_availability;
  const canLaunch = Boolean(gpuAvail?.can_launch);
  const launchBlockReason =
    gpuAvail?.reason ||
    (activeEngine === "llama_cpp"
      ? "Requires a Google Colab account with eligible GPU access."
      : "Requires a Google Colab account with G4, H100, or A100 GPU access (80GB+ VRAM).");
  const tierMeta = formatTierMeta(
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
    : config.gguf_quant && activeEngine === "llama_cpp"
    ? `${edition} · ${config.gguf_quant}`
    : edition;

  const precisionText =
    activeEngine === "llama_cpp"
      ? config.gguf_quant || config.model_meta?.selected_gguf_quant || "GGUF"
      : config.model_meta?.precision_label || (curatedMatch ? "FP8" : "Custom");

  const showMidTiers =
    activeEngine === "llama_cpp" ||
    (config.gpu_chain || []).some((g) => g === "L4" || g === "T4") ||
    "L4" in (concurrency.by_gpu || {}) ||
    "T4" in (concurrency.by_gpu || {});
  const visibleGpuSpecs = showMidTiers ? ALL_GPU_SPECS : HIGH_VRAM_GPU_SPECS;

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
  const servedAlias = config.served_model_name || "qwen3.8-27b";
  const liveLoadedAlias = state.remote.models?.[0] || servedAlias;
  const phaseMeta = humanPhase(state.phase, isReady, state.auto_enabled, engineMeta.short);

  function copyValue(key: string, text: string, label: string) {
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    onToast(`Copied ${label}`);
    setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1800);
  }

  async function handleQuickTestSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = chatPrompt.trim();
    if (!trimmed || !isReady || chatLoading) return;
    setChatLoading(true);
    setChatError(null);
    try {
      const res = await apiRequest<ChatTestResponse>("/api/chat/test", {
        method: "POST",
        body: JSON.stringify({ prompt: trimmed, max_tokens: chatMaxTokens }),
      });
      setChatResult(res);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Quick test request failed.");
    } finally {
      setChatLoading(false);
    }
  }

  const curlSnippet = `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer <YOUR_VLLM_API_KEY>" \\
  -d '{
    "model": "${servedAlias}",
    "stream": true,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'`;

  return (
    <div className="space-y-6">
      {/* Alert banner when first-time Google Colab ToS acceptance is required */}
      {state.colab_tos_required ? (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-amber-500/30 bg-amber-500/15 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-4 w-4" />
            </div>
            <div className="space-y-1">
              <h3 className="text-sm font-semibold text-foreground">
                Google Colab Terms of Service Acceptance Required
              </h3>
              <p className="text-xs text-muted-foreground leading-relaxed">
                Auto-provisioning has been paused because this Google Colab account appears to require accepting
                Google Colab&apos;s Terms of Service on the web first. Open Google Colab once in your browser, accept
                the prompt, then click Check Again.
              </p>
              {state.colab_tos_detail ? (
                <p className="font-mono text-[11px] text-amber-700 dark:text-amber-300 break-words">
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
                  <ExternalLink className="h-3.5 w-3.5" />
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
                <RefreshCw className="h-3.5 w-3.5" />
                Check Again
              </Button>
            </ActionTooltip>
          </div>
        </div>
      ) : null}

      {/* Alert banner when Google Colab account is not connected or lacks GPU access */}
      {!colabEmail ? (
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
                Google Colab Account Not Connected
              </h3>
              <p className="text-xs text-muted-foreground leading-relaxed">
                Sign in with your Google Colab account via OAuth2 PKCE to verify GPU eligibility,
                inspect compute balance, and launch {engineMeta.short} directly from this dashboard.
              </p>
            </div>
          </div>
          <div className="shrink-0">
            <ActionTooltip content="Sign in with Google OAuth2 PKCE to connect your Google Colab account">
              <Button size="sm" onClick={() => setOauthOpen(true)}>
                <Link2 className="h-3.5 w-3.5" />
                Connect Google Account
              </Button>
            </ActionTooltip>
          </div>
        </div>
      ) : showGpuIneligibleBanner ? (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-xl border border-amber-500/30 bg-amber-500/8 px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-amber-500/25 bg-amber-500/10 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-4 w-4" />
            </div>
            <div className="space-y-1">
              <h3 className="text-sm font-semibold text-foreground">
                No Eligible GPU on Connected Account
              </h3>
              <p className="text-xs text-muted-foreground leading-relaxed">
                {launchBlockReason}
                {gpuAvail.eligible_gpus.length > 0
                  ? ` Eligible accelerators on this account: ${gpuAvail.eligible_gpus.join(", ")}.`
                  : ""}
              </p>
            </div>
          </div>
          <div className="shrink-0">
            <ActionTooltip content="Switch to a different Google Colab account with eligible GPU access">
              <Button size="sm" variant="secondary" onClick={() => setOauthOpen(true)}>
                <Link2 className="h-3.5 w-3.5" />
                Switch Google Account
              </Button>
            </ActionTooltip>
          </div>
        </div>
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

      {/* Hero Status & Exclusive Action Bar */}
      <Card>
        <div className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant={phaseMeta.tone}>
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    phaseMeta.tone === "success"
                      ? "bg-emerald-500"
                      : phaseMeta.tone === "warning"
                      ? "bg-amber-500 animate-pulse"
                      : "bg-zinc-400"
                  }`}
                />
                {phaseMeta.title}
              </Badge>
              <Badge variant="default">{engineMeta.badge}</Badge>
              <Badge variant="outline" className="font-mono">
                {servedAlias}
              </Badge>
              <Badge variant="outline">{gpuName}</Badge>
              {activeRegion ? (
                <Badge variant="outline" className="gap-1">
                  <Globe className="h-3 w-3 text-muted-foreground" />
                  {activeRegion}
                </Badge>
              ) : null}
            </div>
            <h2 className="text-lg font-semibold tracking-tight">{heroTitle}</h2>
            <p className="text-xs text-muted-foreground">{phaseMeta.subtitle}</p>
          </div>

          {/* State-exclusive controls with clear hover tooltips explaining each action */}
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {isReady ? (
              <>
                <ActionTooltip content="Copy the OpenAI-compatible API Base URL for Roo Code, Cursor, Continue, or Open WebUI">
                  <Button
                    onClick={() => copyValue("hero-url", baseUrl, "OpenAI Base URL")}
                  >
                    {copiedKey === "hero-url" ? (
                      <Check className="h-4 w-4" />
                    ) : (
                      <Copy className="h-4 w-4" />
                    )}
                    Copy Base URL
                  </Button>
                </ActionTooltip>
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
                    <RotateCcw className="h-3.5 w-3.5" />
                    Restart {engineMeta.short}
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
                      disabled={busyAction !== null}
                      onClick={() => onToggleAuto(false)}
                    >
                      <Pause className="h-3.5 w-3.5" />
                      Pause Provisioner
                    </Button>
                  </ActionTooltip>
                ) : null}

                {hasSession ? (
                  state.remote.vllm_alive ||
                  state.phase === "bootstrapping_vllm" ||
                  state.phase === "loading_model" ||
                  state.phase === "stopping_engine" ||
                  busyAction === "deploy" ? (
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
                      <Play className="h-3.5 w-3.5" />
                      Launch Runtime
                    </Button>
                  </ActionTooltip>
                ) : null}
              </>
            )}

            {hasSession ? (
              <Dialog open={stopOpen} onOpenChange={setStopOpen}>
                <ActionTooltip
                  content="Terminates the entire Google Colab GPU VM immediately and ends Compute Unit billing. Getting a new GPU slot later depends on availability."
                  wrap
                >
                  <DialogTrigger asChild>
                    <Button variant="destructive" disabled={busyAction !== null}>
                      <Power className="h-3.5 w-3.5" />
                      Stop Instance
                    </Button>
                  </DialogTrigger>
                </ActionTooltip>
                <DialogContent
                  title="Stop GPU instance and end billing?"
                  description="This releases your dedicated Colab GPU VM immediately. Re-provisioning a GPU slot later depends on Colab availability."
                >
                  <div className="flex justify-end gap-2 pt-2">
                    <DialogClose asChild>
                      <Button variant="secondary">Cancel</Button>
                    </DialogClose>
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
                </DialogContent>
              </Dialog>
            ) : null}
          </div>
        </div>

        {/* Account GPU Eligibility Indicator Strip */}
        <div className="border-t border-border bg-muted/25 px-5 py-3 flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-muted-foreground">Account GPU Eligibility</span>
            <Badge variant={tierMeta.variant}>{tierMeta.label}</Badge>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {visibleGpuSpecs.map((spec) => {
              const verifiedAvailable = Boolean(
                gpuAvail?.checked && (gpuAvail.all_gpus?.[spec.tier] ?? gpuAvail.supported_gpus?.[spec.tier])
              );
              const unverifiedReady = Boolean(!gpuAvail?.checked && canLaunch);
              const chipTone = verifiedAvailable
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                : unverifiedReady
                ? "border-border bg-card text-foreground"
                : "border-border bg-muted/50 text-muted-foreground opacity-75";
              const dotTone = verifiedAvailable
                ? "bg-emerald-500"
                : unverifiedReady
                ? "bg-emerald-500/70"
                : "bg-zinc-400 dark:bg-zinc-600";
              const statusLabel = verifiedAvailable
                ? "Available"
                : unverifiedReady
                ? "Ready"
                : "Unavailable";
              return (
                <span
                  key={spec.tier}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium ${chipTone}`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${dotTone}`} />
                  <span className="font-mono">{spec.label}</span>
                  <span className="text-[10px] opacity-90">{statusLabel}</span>
                </span>
              );
            })}
          </div>
        </div>

        {/* Provisioning pipeline strip when starting up */}
        {!isReady && (state.auto_enabled || hasSession) ? (
          <div className="border-t border-border bg-muted/40 px-5 py-3 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {[
              { label: "1. GPU Slot", done: hasSession },
              { label: engineMeta.loadStep, done: state.remote.vllm_alive },
              { label: "3. SSH Bridge", done: state.tunnel.running },
              { label: `4. Serve ${servedAlias}`, done: isReady },
            ].map((step) => (
              <div key={step.label} className="flex items-center gap-2">
                <span
                  className={`h-2 w-2 rounded-full ${
                    step.done ? "bg-emerald-500" : "bg-amber-500/70"
                  }`}
                />
                <span className={step.done ? "text-foreground font-medium" : "text-muted-foreground"}>
                  {step.label}
                </span>
              </div>
            ))}
          </div>
        ) : null}
      </Card>

      {/* 4 Crisp SaaS KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Served Model ID</span>
            <Sparkles className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xl font-semibold font-mono tracking-tight truncate">{servedAlias}</span>
              <Badge variant="outline" className="text-[10px] px-1.5 py-0">
                {engineMeta.badge}
              </Badge>
            </div>
            <p className="mt-1 text-xs text-muted-foreground truncate">
              {isReady && liveLoadedAlias !== servedAlias
                ? `Reloading alias from ${liveLoadedAlias.slice(0, 22)}...`
                : `${edition} · ${precisionText}`}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Max Concurrent Users</span>
            <Users className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl font-semibold tabular-nums">{config.max_num_seqs}</span>
              <span className="text-xs text-muted-foreground">
                simultaneous @ {Math.round(config.max_model_len / 1024)}K
              </span>
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              {isConcurrencyAutoKnown ? "Auto-calculated" : "Custom"}
              {concurrency.known !== false && concurrency.kv_per_session_gib != null
                ? ` · ${concurrency.kv_per_session_gib} GiB KV/user`
                : " · Manual VRAM budget"}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Compute Runway</span>
            <Wallet className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-semibold tabular-nums">
              {state.usage.estimated_hours_left != null
                ? `~${Math.round(state.usage.estimated_hours_left)} hrs`
                : state.usage.balance_cu != null
                ? `${state.usage.balance_cu.toFixed(0)} CU`
                : "-"}
            </div>
            <p className="mt-1 text-xs text-muted-foreground tabular-nums">
              {state.usage.balance_cu != null ? `${state.usage.balance_cu.toFixed(1)} CU left` : "Syncing usage"}
              {state.usage.usage_rate_hr != null ? ` · ${state.usage.usage_rate_hr.toFixed(2)} CU/hr` : ""}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Session Uptime &amp; Speed</span>
            {measuredTps != null ? (
              <Gauge className="h-4 w-4 text-emerald-500" />
            ) : (
              <Zap className="h-4 w-4 text-muted-foreground" />
            )}
          </CardHeader>
          <CardContent>
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="text-2xl font-semibold tabular-nums">
                {formatDuration(state.remote.vm?.uptime_sec)}
              </span>
              {measuredTps != null ? (
                <Badge variant="success" className="font-mono text-[10px]">
                  {measuredTps.toFixed(1)} tok/s (Experimental)
                </Badge>
              ) : estSpeed?.known && estSpeed.decode_tps_low != null && estSpeed.decode_tps_high != null && estSpeed.decode_tps_high > 0 ? (
                <Badge
                  variant={estSpeed.bottleneck === "ram_offload_pcie" ? "warning" : "outline"}
                  className="font-mono text-[10px]"
                  title={estSpeed.note}
                >
                  ~{Math.round(estSpeed.decode_tps_low)}–{Math.round(estSpeed.decode_tps_high)} tok/s (Exp.)
                </Badge>
              ) : null}
            </div>
            <p className="mt-1 text-xs text-muted-foreground tabular-nums">
              {state.keepalive.latency_ms != null
                ? `Keep-alive ${state.keepalive.latency_ms} ms (${state.keepalive.ping_count} checks)`
                : state.tunnel.running
                ? "SSH tunnel active"
                : "Keep-alive standby"}
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Balanced 7 / 5 Workspace: Client Integration + Runtime Event Stream */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader className="flex-row items-start justify-between space-y-0">
            <div className="space-y-1">
              <CardTitle>Client Integration</CardTitle>
              <CardDescription>
                Connect any OpenAI-compatible coding agent, IDE plugin, or chat UI using the clean model alias.
              </CardDescription>
            </div>
            {env.has_vllm_api_key ? (
              <Badge variant="success" className="shrink-0 whitespace-nowrap">
                <ShieldCheck className="h-3.5 w-3.5" />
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
                    {copiedKey === "base-url" ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                    Copy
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
                    {copiedKey === "model-id" ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                    Copy
                  </Button>
                </ActionTooltip>
              </div>
            </div>

            <Tabs defaultValue="coding">
              <TabsList className="flex-wrap h-auto">
                <TabsTrigger value="coding">Roo Code / Cursor</TabsTrigger>
                <TabsTrigger value="openwebui">Open WebUI / Continue</TabsTrigger>
                <TabsTrigger value="curl">cURL</TabsTrigger>
                <TabsTrigger
                  value="quicktest"
                  disabled={!isReady}
                  title={!isReady ? "Runtime must be online to run Quick Test" : undefined}
                >
                  Quick Test
                </TabsTrigger>
              </TabsList>

              <TabsContent value="coding">
                <div className="rounded-lg border border-border bg-muted/30 p-3.5 text-xs space-y-2 text-muted-foreground leading-relaxed">
                  <div>
                    <strong className="text-foreground">1. Provider:</strong> OpenAI Compatible
                  </div>
                  <div>
                    <strong className="text-foreground">2. Base URL &amp; Model:</strong> Paste Base URL above and set Model ID to{" "}
                    <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-foreground">{servedAlias}</code>.
                  </div>
                  <div>
                    <strong className="text-foreground">3. Recommended Settings:</strong> Enable{" "}
                    <span className="text-foreground font-medium">Streaming</span> and configure your API key if{" "}
                    <code className="font-mono text-foreground">VLLM_API_KEY</code> is set.
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="openwebui">
                <div className="rounded-lg border border-border bg-muted/30 p-3.5 text-xs space-y-2 text-muted-foreground leading-relaxed">
                  <div>
                    <strong className="text-foreground">1. Connection Type:</strong> OpenAI-Compatible API
                  </div>
                  <div>
                    <strong className="text-foreground">2. Base URL &amp; Model:</strong> Enter the Base URL above and select{" "}
                    <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-foreground">{servedAlias}</code>.
                  </div>
                  <div>
                    <strong className="text-foreground">3. Context &amp; Concurrency:</strong> Supports up to{" "}
                    <code className="font-mono text-foreground">{config.max_model_len.toLocaleString()}</code> tokens across{" "}
                    <strong className="text-foreground">{config.max_num_seqs}</strong> concurrent sessions.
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
                        <select
                          aria-label="Max output tokens"
                          value={chatMaxTokens}
                          onChange={(e) => setChatMaxTokens(Number(e.target.value))}
                          disabled={!isReady || chatLoading}
                          className="h-9 rounded-lg border border-input bg-background px-2.5 text-xs text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
                        >
                          <option value={128}>128 tok</option>
                          <option value={256}>256 tok</option>
                          <option value={512}>512 tok</option>
                        </select>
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
                    <div
                      role="alert"
                      className="rounded-md border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400"
                    >
                      {chatError}
                    </div>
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
          <CardHeader className="flex-row items-center justify-between space-y-0">
            <div className="space-y-1">
              <CardTitle>Activity Feed</CardTitle>
              <CardDescription>Live runtime and tunnel events</CardDescription>
            </div>
            <ActionTooltip content="Force an immediate sync of Colab sessions, Compute Unit balance, and GPU status">
              <Button size="sm" variant="ghost" onClick={onRefresh}>
                <RefreshCw className="h-3.5 w-3.5" />
                Sync
              </Button>
            </ActionTooltip>
          </CardHeader>
          <CardContent className="flex-1">
            {state.events.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-10 text-center text-xs text-muted-foreground">
                <Terminal className="h-5 w-5 mb-2 opacity-50" />
                No recent runtime transitions yet.
              </div>
            ) : (
              <div className="space-y-2.5 max-h-[310px] overflow-y-auto pr-1">
                {state.events.slice(0, 10).map((ev, idx) => (
                  <div
                    key={`${ev.time}-${idx}`}
                    className="flex items-start gap-2.5 rounded-lg border border-border/70 bg-muted/25 px-3 py-2 text-xs"
                  >
                    <span
                      className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${
                        ev.level === "error"
                          ? "bg-red-500"
                          : ev.level === "warn"
                          ? "bg-amber-500"
                          : "bg-emerald-500"
                      }`}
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
