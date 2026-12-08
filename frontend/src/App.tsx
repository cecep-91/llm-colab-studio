import { useCallback, useEffect, useState } from "react";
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
  X,
} from "lucide-react";
import type { AppSnapshot } from "./types";
import { apiRequest, logoutSession, UnauthorizedError } from "./lib/api";
import { LoginScreen } from "./components/LoginScreen";
import { OverviewTab } from "./components/OverviewTab";
import { ModelScalingTab } from "./components/ModelScalingTab";
import { TelemetryTab } from "./components/TelemetryTab";
import { ColabSecurityTab } from "./components/ColabSecurityTab";
import {
  ActionTooltip,
  Badge,
  Button,
  Dialog,
  DialogClose,
  DialogContent,
  TooltipProvider,
} from "./components/ui";

type NavKey = "overview" | "scaling" | "telemetry" | "security";

const NAV_ITEMS: Array<{ key: NavKey; label: string; icon: typeof LayoutDashboard }> = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "scaling", label: "Model & Scaling", icon: SlidersHorizontal },
  { key: "telemetry", label: "Telemetry & GPU", icon: Activity },
  { key: "security", label: "Colab & Security", icon: ShieldCheck },
];

export default function App() {
  const [authState, setAuthState] = useState<"checking" | "guest" | "authed">("checking");
  const [snapshot, setSnapshot] = useState<AppSnapshot | null>(null);
  const [activeNav, setActiveNav] = useState<NavKey>("overview");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [signOutOpen, setSignOutOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const [dark, setDark] = useState(() => localStorage.getItem("qwen_theme") !== "light");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("qwen_theme", dark ? "dark" : "light");
  }, [dark]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3200);
  }, []);

  const fetchSnapshot = useCallback(async () => {
    try {
      const data = await apiRequest<AppSnapshot>("/api/state");
      setSnapshot(data);
      setAuthState("authed");
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        setSnapshot(null);
        setAuthState("guest");
      }
    }
  }, []);

  useEffect(() => {
    fetchSnapshot();
  }, [fetchSnapshot]);

  useEffect(() => {
    if (authState !== "authed") return;
    const timer = setInterval(fetchSnapshot, 4000);
    return () => clearInterval(timer);
  }, [authState, fetchSnapshot]);

  async function runAction(label: string, fn: () => Promise<void>) {
    setBusyAction(label);
    try {
      await fn();
      await fetchSnapshot();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Action failed");
    } finally {
      setBusyAction(null);
    }
  }

  async function performSignOut() {
    setSigningOut(true);
    try {
      await logoutSession();
      setSignOutOpen(false);
      setSnapshot(null);
      setAuthState("guest");
    } finally {
      setSigningOut(false);
    }
  }

  function handleSignOutClick() {
    const gpuRunning = Boolean(
      snapshot && (snapshot.state.sessions.length > 0 || snapshot.state.remote.vllm_ready)
    );
    if (gpuRunning) {
      setSignOutOpen(true);
      return;
    }
    void performSignOut();
  }

  if (authState === "checking") {
    return (
      <div className="min-h-screen flex items-center justify-center bg-background text-xs text-muted-foreground">
        Loading LLM Colab Studio...
      </div>
    );
  }

  if (authState === "guest" || !snapshot) {
    return <LoginScreen onLoggedIn={fetchSnapshot} />;
  }

  const isOnline = Boolean(snapshot.state.remote.vllm_ready);
  const servedAlias = snapshot.config.served_model_name || "qwen3.8-27b";
  const activeEngineLabel =
    snapshot.config.engine === "sglang"
      ? "SGLang"
      : snapshot.config.engine === "llama_cpp"
      ? "llama.cpp"
      : "vLLM";

  return (
    <TooltipProvider delayDuration={160} skipDelayDuration={80} disableHoverableContent>
    <div className="min-h-screen flex bg-background text-foreground">
      {/* Desktop Left Sidebar */}
      <aside className="hidden md:flex md:w-60 md:flex-col md:fixed md:inset-y-0 border-r border-border bg-sidebar">
        <div className="flex h-14 items-center justify-between px-4 border-b border-border">
          <div className="flex items-center gap-2.5">
            <img
              src="/logo.png"
              alt="LLM Colab Studio"
              className="h-7 w-7 rounded-lg border border-border object-cover"
            />
            <span className="text-sm font-semibold tracking-tight">LLM Colab Studio</span>
          </div>
          <Badge variant={isOnline ? "success" : "outline"} className="text-[11px]">
            {isOnline ? "Online" : "Standby"}
          </Badge>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeNav === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => setActiveNav(item.key)}
                className={`w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? "bg-card text-foreground shadow-2xs border border-border"
                    : "text-muted-foreground hover:bg-accent hover:text-foreground"
                }`}
              >
                <Icon className="h-4 w-4" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-border p-3 space-y-2.5">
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
                  className="h-8 w-8"
                  aria-label="Toggle theme"
                  onClick={() => setDark((d) => !d)}
                >
                  {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
                </Button>
              </ActionTooltip>
              <ActionTooltip content="Sign out of the dashboard (keeps any active Colab GPU VM running)">
                <Button
                  size="icon"
                  variant="ghost"
                  className="h-8 w-8"
                  aria-label="Sign out"
                  onClick={handleSignOutClick}
                >
                  <LogOut className="h-3.5 w-3.5" />
                </Button>
              </ActionTooltip>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Workspace */}
      <div className="flex-1 md:pl-60 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-border bg-background/90 backdrop-blur-xs px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <ActionTooltip content={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}>
              <Button
                size="icon"
                variant="ghost"
                className="md:hidden h-8 w-8"
                aria-label="Toggle navigation"
                onClick={() => setMobileMenuOpen((v) => !v)}
              >
                {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
              </Button>
            </ActionTooltip>
            <h1 className="text-sm font-semibold">
              {NAV_ITEMS.find((n) => n.key === activeNav)?.label}
            </h1>
          </div>

          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <span className="hidden sm:inline font-mono">
              {snapshot.config.max_num_seqs} users max · {Math.round(snapshot.config.max_model_len / 1024)}K ctx
            </span>
            <ActionTooltip content="Sign out of the dashboard (keeps any active Colab GPU VM running)">
              <Button
                size="sm"
                variant="ghost"
                className="md:hidden"
                aria-label="Sign out"
                onClick={handleSignOutClick}
              >
                <LogOut className="h-3.5 w-3.5" />
              </Button>
            </ActionTooltip>
          </div>
        </header>

        {/* Mobile Nav Drawer */}
        {mobileMenuOpen ? (
          <div className="md:hidden border-b border-border bg-sidebar px-3 py-2 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => {
                    setActiveNav(item.key);
                    setMobileMenuOpen(false);
                  }}
                  className={`w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium ${
                    activeNav === item.key ? "bg-card text-foreground" : "text-muted-foreground"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {item.label}
                </button>
              );
            })}
          </div>
        ) : null}

        {/* Page Content */}
        <main className="flex-1 p-4 sm:p-6 max-w-6xl w-full mx-auto">
          {activeNav === "overview" ? (
            <OverviewTab
              snapshot={snapshot}
              busyAction={busyAction}
              onToggleAuto={(enabled) =>
                runAction("auto", async () => {
                  await apiRequest("/api/auto", {
                    method: "POST",
                    body: JSON.stringify({ enabled }),
                  });
                  showToast(enabled ? "Runtime auto-provisioner started." : "Auto-provisioner paused.");
                })
              }
              onRestartEngine={() =>
                runAction("deploy", async () => {
                  await apiRequest("/api/deploy", {
                    method: "POST",
                    body: JSON.stringify({ force_restart: true }),
                  });
                  showToast(`Starting ${activeEngineLabel} as '${servedAlias}'...`);
                })
              }
              onStopModel={() =>
                runAction("stop-engine", async () => {
                  await apiRequest("/api/stop-engine", {
                    method: "POST",
                    body: JSON.stringify({}),
                  });
                  showToast(`Stopped ${activeEngineLabel} model server (Colab GPU VM kept active).`);
                })
              }
              onStopInstance={() =>
                runAction("stop", async () => {
                  await apiRequest("/api/stop-session", {
                    method: "POST",
                    body: JSON.stringify({}),
                  });
                  showToast("Stopping GPU session and ending billing.");
                })
              }
              onRefresh={() =>
                runAction("refresh", async () => {
                  await apiRequest("/api/refresh", { method: "POST" });
                  showToast("Refreshing Colab status...");
                })
              }
              onToast={showToast}
            />
          ) : null}

          {activeNav === "scaling" ? (
            <ModelScalingTab
              snapshot={snapshot}
              onSaved={fetchSnapshot}
              onRestartEngine={() =>
                runAction("deploy", async () => {
                  await apiRequest("/api/deploy", {
                    method: "POST",
                    body: JSON.stringify({ force_restart: true }),
                  });
                  showToast(`Applying settings to live ${activeEngineLabel} ('${servedAlias}')...`);
                })
              }
              onToast={showToast}
            />
          ) : null}

          {activeNav === "telemetry" ? (
            <TelemetryTab
              snapshot={snapshot}
              onProbe={() =>
                runAction("ping", async () => {
                  await apiRequest("/api/ping", { method: "POST" });
                  showToast("Triggered GPU telemetry probe.");
                })
              }
            />
          ) : null}

          {activeNav === "security" ? (
            <ColabSecurityTab
              snapshot={snapshot}
              onReload={fetchSnapshot}
              onToast={showToast}
            />
          ) : null}
        </main>
      </div>

      {/* Sign Out Warning Dialog when a Colab GPU runtime is active */}
      <Dialog
        open={signOutOpen}
        onOpenChange={(nextOpen) => {
          if (!signingOut) setSignOutOpen(nextOpen);
        }}
      >
        <DialogContent
          title="Sign out while Colab GPU is running?"
          description="Signing out of the web console ends your browser login session only. It does NOT stop your active Colab GPU."
        >
          <div className="space-y-4">
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3.5 py-3 text-xs text-amber-700 dark:text-amber-300"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <div className="space-y-1 leading-relaxed">
                <p className="font-medium text-foreground">
                  Your active Colab GPU will keep running and billing Compute Units in the background.
                </p>
                <p className="text-muted-foreground">
                  {snapshot.state.sessions[0]
                    ? `Active runtime: ${snapshot.state.sessions[0].hardware || "GPU"} (${snapshot.state.sessions[0].endpoint})`
                    : "Active vLLM inference runtime detected."}
                  {snapshot.state.usage.usage_rate_hr != null
                    ? ` · ${snapshot.state.usage.usage_rate_hr.toFixed(2)} CU/hr`
                    : ""}
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2">
              <DialogClose asChild>
                <Button type="button" variant="secondary" disabled={signingOut}>
                  Cancel
                </Button>
              </DialogClose>
              <Button type="button" onClick={() => void performSignOut()} disabled={signingOut}>
                {signingOut ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <LogOut className="h-3.5 w-3.5" />}
                Sign Out (Keep GPU Running)
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>

      {/* Crisp Bottom-Right Toast */}
      {toast ? (
        <div
          role="status"
          className="fixed bottom-4 right-4 z-50 rounded-lg border border-border bg-card px-4 py-2.5 text-xs font-medium text-foreground shadow-lg"
        >
          {toast}
        </div>
      ) : null}
    </div>
    </TooltipProvider>
  );
}
