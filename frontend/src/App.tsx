import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import {
  Activity,
  AlertTriangle,
  LayoutDashboard,
  Loader2,
  LogOut,
  Menu,
  Moon,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Terminal,
  X,
} from "lucide-react";
import type { AppSnapshot } from "@/types";
import { apiRequest, logoutSession, setOnUnauthorized, UnauthorizedError } from "@/lib/api";
import { getEngineDisplay, hasActiveSession, NO_PENDING_ACTIONS, resolveStopSessionTarget } from "@/lib/format";
import { safeGetStorage, safeSetStorage } from "@/lib/storage";
import { inferToastVariant, type ToastVariant } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { LoginScreen } from "@/components/LoginScreen";
import { OverviewTab } from "@/components/OverviewTab";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { AlertDialog, AlertDialogCancel, AlertDialogContent } from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { Sheet, SheetClose, SheetContent } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Toaster } from "@/components/ui/sonner";
import { ActionTooltip, TooltipProvider } from "@/components/ui/tooltip";

export { inferToastVariant, type ToastVariant };

const ModelScalingTab = lazy(() =>
  import("@/components/ModelScalingTab").then((m) => ({ default: m.ModelScalingTab }))
);
const TelemetryTab = lazy(() =>
  import("@/components/TelemetryTab").then((m) => ({ default: m.TelemetryTab }))
);
const ColabSecurityTab = lazy(() =>
  import("@/components/ColabSecurityTab").then((m) => ({ default: m.ColabSecurityTab }))
);
const DeveloperTab = lazy(() =>
  import("@/components/DeveloperTab").then((m) => ({ default: m.DeveloperTab }))
);

type NavKey = "overview" | "scaling" | "telemetry" | "developer" | "security";

const NAV_ITEMS: Array<{ key: NavKey; label: string; icon: typeof LayoutDashboard }> = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "scaling", label: "Model & Scaling", icon: SlidersHorizontal },
  { key: "telemetry", label: "Telemetry & GPU", icon: Activity },
  { key: "developer", label: "Developer", icon: Terminal },
  { key: "security", label: "Colab & Security", icon: ShieldCheck },
];

function TabPanelSkeleton() {
  return (
    <div className="flex flex-col gap-5" aria-busy="true" aria-label="Loading panel">
      <Skeleton className="h-32 w-full rounded-xl" />
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
        <Skeleton className="h-[78px] rounded-xl" />
        <Skeleton className="h-[78px] rounded-xl" />
        <Skeleton className="h-[78px] rounded-xl" />
        <Skeleton className="h-[78px] rounded-xl" />
      </div>
      <Skeleton className="h-64 w-full rounded-xl" />
    </div>
  );
}

function BootSkeleton() {
  return (
    <div className="min-h-screen flex bg-background text-foreground" aria-busy="true" aria-label="Loading dashboard">
      <div className="hidden lg:flex lg:w-64 lg:flex-col border-r border-border bg-sidebar p-4 gap-4">
        <div className="flex items-center justify-between h-8">
          <div className="flex items-center gap-2.5">
            <Skeleton className="size-7 rounded-lg" />
            <Skeleton className="h-4 w-28" />
          </div>
          <Skeleton className="h-5 w-14 rounded-md" />
        </div>
        <Separator />
        <div className="flex flex-col gap-2 pt-1">
          <Skeleton className="h-9 w-full rounded-lg" />
          <Skeleton className="h-9 w-full rounded-lg" />
          <Skeleton className="h-9 w-full rounded-lg" />
          <Skeleton className="h-9 w-full rounded-lg" />
        </div>
      </div>
      <div className="flex-1 flex flex-col min-w-0">
        <div className="h-14 border-b border-border px-4 sm:px-6 flex items-center justify-between">
          <Skeleton className="h-4 w-24" />
          <Skeleton className="h-4 w-36" />
        </div>
        <div className="p-4 sm:p-6 max-w-6xl w-full mx-auto flex flex-col gap-5">
          <Skeleton className="h-28 w-full rounded-xl" />
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
            <Skeleton className="h-[78px] rounded-xl" />
            <Skeleton className="h-[78px] rounded-xl" />
            <Skeleton className="h-[78px] rounded-xl" />
            <Skeleton className="h-[78px] rounded-xl" />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <Skeleton className="lg:col-span-7 h-72 rounded-xl" />
            <Skeleton className="lg:col-span-5 h-72 rounded-xl" />
          </div>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [authState, setAuthState] = useState<"checking" | "guest" | "authed">("checking");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<AppSnapshot | null>(null);
  const [activeNav, setActiveNav] = useState<NavKey>("overview");
  const [scalingDirty, setScalingDirty] = useState(false);
  const [pendingNav, setPendingNav] = useState<NavKey | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [signOutOpen, setSignOutOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const [dark, setDark] = useState(() => safeGetStorage("qwen_theme") !== "light");

  const pollAbortRef = useRef<AbortController | null>(null);
  const pollSeqRef = useRef(0);
  const lastSnapshotJsonRef = useRef<string | null>(null);
  const busyActionRef = useRef<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    safeSetStorage("qwen_theme", dark ? "dark" : "light");
  }, [dark]);

  const showToast = useCallback((msg: string, variant?: ToastVariant) => {
    const tone = variant ?? inferToastVariant(msg);
    // Same message replaces the visible toast instead of stacking a copy on every repeat click.
    const opts = { id: msg };
    if (tone === "error") {
      toast.error(msg, opts);
    } else if (tone === "success") {
      toast.success(msg, opts);
    } else if (tone === "warning") {
      toast.warning(msg, opts);
    } else {
      toast(msg, opts);
    }
  }, []);

  const transitionToGuest = useCallback(() => {
    pollSeqRef.current += 1;
    pollAbortRef.current?.abort();
    pollAbortRef.current = null;
    lastSnapshotJsonRef.current = null;
    setSignOutOpen(false);
    setPendingNav(null);
    setScalingDirty(false);
    setSnapshot(null);
    setLoadError(null);
    setAuthState("guest");
  }, []);

  useEffect(() => {
    return setOnUnauthorized(transitionToGuest);
  }, [transitionToGuest]);

  const fetchSnapshot = useCallback(
    async (opts?: { rethrow?: boolean }) => {
      const seq = ++pollSeqRef.current;
      pollAbortRef.current?.abort();
      const controller = new AbortController();
      pollAbortRef.current = controller;

      try {
        const data = await apiRequest<AppSnapshot>("/api/state", {
          signal: controller.signal,
        });
        if (controller.signal.aborted || seq !== pollSeqRef.current) return;
        const rawJson = JSON.stringify(data);
        if (rawJson !== lastSnapshotJsonRef.current) {
          lastSnapshotJsonRef.current = rawJson;
          setSnapshot(data);
        }
        setLoadError(null);
        setAuthState("authed");
      } catch (err) {
        if (controller.signal.aborted || seq !== pollSeqRef.current) return;
        if (err instanceof UnauthorizedError) {
          transitionToGuest();
          if (opts?.rethrow) throw err;
        } else {
          const message =
            err instanceof Error
              ? err.message
              : "Unable to reach dashboard API. Retrying automatically...";
          setLoadError(message);
          if (opts?.rethrow) {
            throw new Error(message);
          }
        }
      } finally {
        if (pollAbortRef.current === controller) {
          pollAbortRef.current = null;
        }
      }
    },
    [transitionToGuest]
  );

  useEffect(() => {
    void fetchSnapshot();
    return () => {
      pollSeqRef.current += 1;
      pollAbortRef.current?.abort();
      pollAbortRef.current = null;
    };
  }, [fetchSnapshot]);

  // Self-scheduling polling loop that pauses when hidden and refreshes on visibilitychange
  useEffect(() => {
    if (authState === "guest") return;
    let cancelled = false;
    let timerId: number | null = null;
    const intervalMs = authState === "authed" ? 4000 : 3000;

    const clearTimer = () => {
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
    };

    const scheduleNext = () => {
      clearTimer();
      if (cancelled || document.hidden) return;
      timerId = window.setTimeout(() => {
        timerId = null;
        if (cancelled || document.hidden) return;
        void fetchSnapshot().finally(() => {
          if (!cancelled && !document.hidden) {
            scheduleNext();
          }
        });
      }, intervalMs);
    };

    const handleVisibilityChange = () => {
      if (cancelled) return;
      if (document.hidden) {
        clearTimer();
        pollAbortRef.current?.abort();
      } else {
        clearTimer();
        void fetchSnapshot().finally(() => {
          if (!cancelled && !document.hidden) {
            scheduleNext();
          }
        });
      }
    };

    document.addEventListener("visibilitychange", handleVisibilityChange);
    if (!document.hidden) {
      scheduleNext();
    }

    return () => {
      cancelled = true;
      clearTimer();
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [authState, fetchSnapshot]);

  // Warn before closing or reloading the browser tab when Model & Scaling has unsaved edits
  useEffect(() => {
    if (!scalingDirty) return;
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [scalingDirty]);

  const navigateTo = useCallback(
    (next: NavKey) => {
      if (next === activeNav) {
        setMobileMenuOpen(false);
        return;
      }
      if (activeNav === "scaling" && scalingDirty) {
        setPendingNav(next);
        setMobileMenuOpen(false);
        return;
      }
      setActiveNav(next);
      setMobileMenuOpen(false);
    },
    [activeNav, scalingDirty]
  );

  async function runAction(label: string, fn: () => Promise<void>) {
    if (busyActionRef.current !== null) return;
    busyActionRef.current = label;
    setBusyAction(label);
    try {
      await fn();
      await fetchSnapshot();
    } catch (err) {
      if (!(err instanceof UnauthorizedError)) {
        showToast(err instanceof Error ? err.message : "Action failed", "error");
      }
    } finally {
      busyActionRef.current = null;
      setBusyAction(null);
    }
  }

  async function performSignOut() {
    setSigningOut(true);
    pollSeqRef.current += 1;
    pollAbortRef.current?.abort();
    pollAbortRef.current = null;
    try {
      await logoutSession();
      transitionToGuest();
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        transitionToGuest();
        return;
      }
      showToast(err instanceof Error ? err.message : "Sign out failed; please retry.", "error");
    } finally {
      setSigningOut(false);
    }
  }

  function handleSignOutClick() {
    const gpuRunning = Boolean(
      snapshot && (hasActiveSession(snapshot) || snapshot.state.remote.vllm_ready)
    );
    if (gpuRunning || scalingDirty) {
      setSignOutOpen(true);
      return;
    }
    void performSignOut();
  }

  const toasterNode = <Toaster theme={dark ? "dark" : "light"} />;

  if (authState === "checking") {
    return (
      <>
        {loadError ? (
          <div className="min-h-screen flex flex-col items-center justify-center bg-background px-4 text-center">
            <div className="max-w-sm w-full flex flex-col items-center gap-3 rounded-xl border border-border bg-card-elevated p-6 text-foreground shadow-sm">
              <div className="flex items-center justify-center gap-2 text-sm font-semibold">
                <AlertTriangle className="size-4 text-warning" />
                Connection Interrupted
              </div>
              <p className="text-xs text-muted-foreground leading-relaxed">{loadError}</p>
              <Button type="button" size="sm" variant="secondary" onClick={() => void fetchSnapshot()}>
                Retry Now
              </Button>
            </div>
          </div>
        ) : (
          <BootSkeleton />
        )}
        {toasterNode}
      </>
    );
  }

  if (authState === "guest" || !snapshot) {
    return (
      <>
        <LoginScreen
          dark={dark}
          onToggleDark={() => setDark((d) => !d)}
          onLoggedIn={() => fetchSnapshot({ rethrow: true })}
        />
        {toasterNode}
      </>
    );
  }

  const isOnline = Boolean(snapshot.state.remote.vllm_ready);
  const gpuRunning = hasActiveSession(snapshot) || isOnline;
  const servedAlias = snapshot.config.served_model_name || "qwen3.8-27b";
  const activeEngineLabel = getEngineDisplay(snapshot.config.engine).short;
  const pendingActions = snapshot.pending_actions ?? NO_PENDING_ACTIONS;
  const probing = busyAction === "ping" || pendingActions.ping;
  const activeNavLabel = NAV_ITEMS.find((n) => n.key === activeNav)?.label ?? "Dashboard";

  const renderSidebarBody = (inSheet: boolean) => (
    <>
      <div className="flex h-14 items-center justify-between gap-1.5 px-3 border-b border-border shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <img
            src="/logo.png"
            alt="LLM Colab Studio"
            className="size-6 shrink-0 rounded-md border border-border object-cover"
          />
          <span className="text-[13px] font-semibold tracking-tight whitespace-nowrap">
            LLM Colab Studio
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <Badge variant={isOnline ? "success" : "outline"} className="px-1.5 py-0.5 text-[10px] whitespace-nowrap">
            <span
              className={cn(
                "size-1.5 rounded-full",
                isOnline ? "bg-success" : "bg-muted-foreground/60"
              )}
            />
            {isOnline ? "Online" : "Standby"}
          </Badge>
          {inSheet ? (
            <SheetClose asChild>
              <Button size="icon" variant="ghost" className="size-7" aria-label="Close navigation">
                <X className="size-4" />
              </Button>
            </SheetClose>
          ) : null}
        </div>
      </div>

      <nav aria-label="Primary navigation" className="flex-1 flex flex-col gap-1 px-3 py-4 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeNav === item.key;
          const showDirtyDot = item.key === "scaling" && scalingDirty;
          return (
            <button
              key={item.key}
              type="button"
              aria-current={active ? "page" : undefined}
              onClick={() => navigateTo(item.key)}
              className={cn(
                "w-full flex items-center justify-between gap-2.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                active
                  ? "bg-sidebar-active text-foreground border-border shadow-2xs"
                  : "border-transparent text-muted-foreground hover:bg-accent hover:text-foreground"
              )}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon className="size-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </span>
              {showDirtyDot ? (
                <span
                  aria-label="Unsaved changes"
                  title="Unsaved configuration changes"
                  className="size-2 shrink-0 rounded-full bg-warning"
                />
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="border-t border-border p-3 flex flex-col gap-2.5 shrink-0">
        <div className="rounded-lg border border-border bg-card px-3 py-2 text-xs">
          <div className="text-[11px] text-muted-foreground">Served Alias</div>
          <div className="font-mono font-medium truncate">{servedAlias}</div>
        </div>

        <div className="flex items-center justify-between gap-1 px-1">
          <span className="truncate text-xs text-muted-foreground" title={snapshot.viewer.email}>
            {snapshot.viewer.email}
          </span>
          <div className="flex items-center gap-1 shrink-0">
            <ActionTooltip content={dark ? "Switch to light theme" : "Switch to dark theme"}>
              <Button
                size="icon"
                variant="ghost"
                className="size-8"
                aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
                onClick={() => setDark((d) => !d)}
              >
                {dark ? <Sun className="size-3.5" /> : <Moon className="size-3.5" />}
              </Button>
            </ActionTooltip>
            <ActionTooltip content="Sign out of the dashboard (keeps any active Colab GPU VM running)">
              <Button
                size="icon"
                variant="ghost"
                className="size-8"
                aria-label="Sign out"
                onClick={handleSignOutClick}
              >
                <LogOut className="size-3.5" />
              </Button>
            </ActionTooltip>
          </div>
        </div>
      </div>
    </>
  );

  return (
    <TooltipProvider delayDuration={160} skipDelayDuration={80} disableHoverableContent>
      <div className="app-backdrop min-h-screen flex bg-background text-foreground">
        {/* Keyboard Skip Link */}
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:border focus:border-border focus:bg-primary focus:px-3 focus:py-2 focus:text-xs focus:font-medium focus:text-primary-foreground focus:shadow-lg"
        >
          Skip to main content
        </a>

        {/* Persistent Desktop Left Sidebar (lg+ so 768px portrait tablets get full content width) */}
        <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 border-r border-border bg-sidebar">
          {renderSidebarBody(false)}
        </aside>

        {/* Mobile / Tablet Radix Sheet Drawer */}
        <Sheet open={mobileMenuOpen} onOpenChange={setMobileMenuOpen}>
          <SheetContent
            side="left"
            title="Navigation menu"
            description="Switch dashboard sections, toggle theme, or sign out."
          >
            {renderSidebarBody(true)}
          </SheetContent>
        </Sheet>

        {/* Main Workspace */}
        <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
          {/* Top Bar */}
          <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-border bg-background/90 backdrop-blur-xs px-4 sm:px-6">
            <div className="flex items-center gap-2.5 min-w-0">
              <Button
                size="icon"
                variant="ghost"
                className="lg:hidden size-8 shrink-0"
                aria-label="Open navigation menu"
                onClick={() => setMobileMenuOpen(true)}
              >
                <Menu className="size-4" />
              </Button>
              <h1 className="text-sm font-semibold truncate">{activeNavLabel}</h1>
              <Badge
                variant={isOnline ? "success" : "outline"}
                className="lg:hidden text-[10px] whitespace-nowrap shrink-0"
              >
                <span
                  className={cn(
                    "size-1.5 rounded-full",
                    isOnline ? "bg-success" : "bg-muted-foreground/60"
                  )}
                />
                {isOnline ? "Online" : "Standby"}
              </Badge>
            </div>

            <div className="flex items-center gap-1.5 text-xs text-muted-foreground shrink-0">
              <span className="hidden sm:inline font-mono">
                {snapshot.config.max_num_seqs} users max · {Math.round(snapshot.config.max_model_len / 1024)}K ctx
              </span>
              <Button
                size="icon"
                variant="ghost"
                className="lg:hidden size-8"
                aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
                onClick={() => setDark((d) => !d)}
              >
                {dark ? <Sun className="size-3.5" /> : <Moon className="size-3.5" />}
              </Button>
              <Button
                size="icon"
                variant="ghost"
                className="lg:hidden size-8"
                aria-label="Sign out"
                onClick={handleSignOutClick}
              >
                <LogOut className="size-3.5" />
              </Button>
            </div>
          </header>

          {/* Page Content */}
          <main id="main-content" tabIndex={-1} className="flex-1 p-4 sm:p-6 max-w-6xl w-full mx-auto focus:outline-none">
            {loadError ? (
              <Alert variant="warning" className="mb-5">
                <div className="flex items-start gap-2.5">
                  <AlertTriangle className="size-4 shrink-0 mt-0.5 text-warning" />
                  <div className="flex flex-col gap-0.5">
                    <AlertTitle>Connection Interrupted — Showing Last Synced State</AlertTitle>
                    <AlertDescription>{loadError}</AlertDescription>
                  </div>
                </div>
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  className="shrink-0"
                  disabled={retrying}
                  onClick={async () => {
                    setRetrying(true);
                    try {
                      await fetchSnapshot();
                    } finally {
                      setRetrying(false);
                    }
                  }}
                >
                  {retrying ? <Loader2 className="size-3.5 animate-spin" /> : null}
                  {retrying ? "Retrying..." : "Retry Now"}
                </Button>
              </Alert>
            ) : null}

            <ErrorBoundary resetKey={activeNav} fallbackTitle={`${activeNavLabel} failed to render`}>
              <Suspense fallback={<TabPanelSkeleton />}>
                {activeNav === "overview" ? (
                  <OverviewTab
                    snapshot={snapshot}
                    busyAction={busyAction}
                    pendingActions={pendingActions}
                    onToggleAuto={(enabled) =>
                      runAction("auto", async () => {
                        await apiRequest("/api/auto", {
                          method: "POST",
                          body: JSON.stringify({ enabled }),
                        });
                        showToast(
                          enabled ? "Runtime auto-provisioner started." : "Auto-provisioner paused.",
                          enabled ? "success" : "warning"
                        );
                      })
                    }
                    onRestartEngine={() =>
                      runAction("deploy", async () => {
                        const res = await apiRequest<{ already_running?: boolean }>("/api/deploy", {
                          method: "POST",
                          body: JSON.stringify({ force_restart: true }),
                        });
                        showToast(
                          res?.already_running
                            ? `${activeEngineLabel} launch is already in progress.`
                            : `Starting ${activeEngineLabel} as '${servedAlias}'...`,
                          "info"
                        );
                      })
                    }
                    onStopModel={() =>
                      runAction("stop-engine", async () => {
                        await apiRequest("/api/stop-engine", {
                          method: "POST",
                          body: JSON.stringify({}),
                        });
                        showToast(
                          `Stopped ${activeEngineLabel} model server (Colab GPU VM kept active).`,
                          "warning"
                        );
                      })
                    }
                    onStopInstance={() =>
                      runAction("stop", async () => {
                        const target = resolveStopSessionTarget(snapshot);
                        const res = await apiRequest<{ already_running?: boolean }>("/api/stop-session", {
                          method: "POST",
                          body: JSON.stringify(target ? { session_name: target } : {}),
                        });
                        showToast(
                          res?.already_running
                            ? "A GPU stop is already in progress."
                            : "Stopping GPU session. Billing ends once Colab confirms.",
                          "warning"
                        );
                      })
                    }
                    onRefresh={() =>
                      runAction("refresh", async () => {
                        const res = await apiRequest<{ already_running?: boolean }>("/api/refresh", { method: "POST" });
                        showToast(
                          res?.already_running ? "A Colab status sync is already running." : "Syncing Colab status...",
                          "info"
                        );
                      })
                    }
                    onToast={showToast}
                  />
                ) : null}

                {activeNav === "scaling" ? (
                  <ModelScalingTab
                    snapshot={snapshot}
                    onSaved={fetchSnapshot}
                    onDirtyChange={setScalingDirty}
                    deploying={busyAction === "deploy" || pendingActions.deploy}
                    onRestartEngine={() =>
                      runAction("deploy", async () => {
                        await apiRequest("/api/deploy", {
                          method: "POST",
                          body: JSON.stringify({ force_restart: true }),
                        });
                        showToast(`Applying settings to live ${activeEngineLabel} ('${servedAlias}')...`, "info");
                      })
                    }
                    onToast={showToast}
                  />
                ) : null}

                {activeNav === "telemetry" ? (
                  <TelemetryTab
                    snapshot={snapshot}
                    probing={probing}
                    onProbe={() =>
                      runAction("ping", async () => {
                        const res = await apiRequest<{ already_running?: boolean }>("/api/ping", { method: "POST" });
                        showToast(res?.already_running ? "A probe is already running." : "Probing GPU telemetry...", "info");
                      })
                    }
                    onToast={showToast}
                  />
                ) : null}

                {activeNav === "developer" ? (
                  <DeveloperTab
                    snapshot={snapshot}
                    probing={probing}
                    onProbe={() =>
                      runAction("ping", async () => {
                        const res = await apiRequest<{ already_running?: boolean }>("/api/ping", { method: "POST" });
                        showToast(res?.already_running ? "A probe is already running." : "Probing Colab VM...", "info");
                      })
                    }
                    onToast={showToast}
                  />
                ) : null}

                {activeNav === "security" ? (
                  <ColabSecurityTab
                    snapshot={snapshot}
                    onReload={fetchSnapshot}
                    onToast={showToast}
                  />
                ) : null}
              </Suspense>
            </ErrorBoundary>
          </main>
        </div>

        {/* Unsaved Configuration Changes Guard (AlertDialog) */}
        <AlertDialog
          open={pendingNav !== null}
          onOpenChange={(open) => {
            if (!open) setPendingNav(null);
          }}
        >
          <AlertDialogContent
            title="Discard unsaved configuration changes?"
            description="You have unsaved edits in Model & Scaling. Switching tabs now will discard them."
          >
            <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
              <AlertDialogCancel asChild>
                <Button type="button" variant="secondary">
                  Keep Editing
                </Button>
              </AlertDialogCancel>
              <Button
                type="button"
                variant="destructive"
                onClick={() => {
                  const target = pendingNav;
                  setPendingNav(null);
                  setScalingDirty(false);
                  if (target) setActiveNav(target);
                }}
              >
                Discard &amp; Switch
              </Button>
            </div>
          </AlertDialogContent>
        </AlertDialog>

        {/* Sign Out Warning AlertDialog when a Colab GPU runtime is active or Model & Scaling has unsaved edits */}
        <AlertDialog
          open={signOutOpen}
          onOpenChange={(nextOpen) => {
            if (!signingOut) setSignOutOpen(nextOpen);
          }}
        >
          <AlertDialogContent
            title={
              gpuRunning
                ? "Sign out while Colab GPU is running?"
                : "Sign out with unsaved configuration changes?"
            }
            description={
              gpuRunning
                ? "Signing out of the web console ends your browser login session only. It does NOT stop your active Colab GPU."
                : "You have unsaved edits in Model & Scaling. Signing out now will discard them."
            }
          >
            <div className="flex flex-col gap-4">
              {gpuRunning ? (
                <Alert variant="warning" className="sm:items-start">
                  <div className="flex items-start gap-2.5">
                    <AlertTriangle className="size-4 shrink-0 mt-0.5 text-warning" />
                    <div className="flex flex-col gap-1 leading-relaxed">
                      <p className="font-medium text-foreground">
                        Your active Colab GPU will keep running and billing Compute Units in the background.
                      </p>
                      <p className="text-muted-foreground">
                        {snapshot.state.sessions[0]
                          ? `Active runtime: ${snapshot.state.sessions[0].hardware || "GPU"} (${snapshot.state.sessions[0].endpoint})`
                          : `Active ${activeEngineLabel} inference runtime detected.`}
                        {snapshot.state.usage.usage_rate_hr != null
                          ? ` · ${snapshot.state.usage.usage_rate_hr.toFixed(2)} CU/hr`
                          : ""}
                      </p>
                    </div>
                  </div>
                </Alert>
              ) : null}

              {scalingDirty ? (
                <Alert variant="warning" className="sm:items-start">
                  <div className="flex items-start gap-2.5">
                    <AlertTriangle className="size-4 shrink-0 mt-0.5 text-warning" />
                    <p className="leading-relaxed text-foreground">
                      Unsaved edits in <strong>Model &amp; Scaling</strong> will be discarded when you sign out.
                    </p>
                  </div>
                </Alert>
              ) : null}

              <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
                <AlertDialogCancel asChild>
                  <Button type="button" variant="secondary" disabled={signingOut}>
                    Cancel
                  </Button>
                </AlertDialogCancel>
                <Button
                  type="button"
                  variant={gpuRunning ? "default" : "destructive"}
                  onClick={() => void performSignOut()}
                  disabled={signingOut}
                >
                  {signingOut ? <Loader2 className="size-3.5 animate-spin" /> : <LogOut className="size-3.5" />}
                  {gpuRunning ? "Sign Out (Keep GPU Running)" : "Discard & Sign Out"}
                </Button>
              </div>
            </div>
          </AlertDialogContent>
        </AlertDialog>

        {toasterNode}
      </div>
    </TooltipProvider>
  );
}
