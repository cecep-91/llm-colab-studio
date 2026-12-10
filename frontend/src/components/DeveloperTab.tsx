import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Check,
  Copy,
  Cpu,
  FileText,
  FolderOpen,
  HardDrive,
  Loader2,
  Plug,
  PlugZap,
  RefreshCw,
  ScrollText,
  Send,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import type { AppSnapshot, DevSnapshot } from "@/types";
import { apiRequest, UnauthorizedError } from "@/lib/api";
import { getEngineDisplay, hasActiveSession } from "@/lib/format";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";

const MAX_TERMINAL_LINES = 600;
const ANSI_OSC_RE = /\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g;
const ANSI_CSI_RE = /\x1b\[[0-?]*[ -/]*[@-~]/g;
const ANSI_ESC_RE = /\x1b[@-Z\\-_]/g;

const QUICK_SSH_COMMANDS = [
  { label: "Follow bootstrap log", cmd: "tail -n 60 -f /content/vllm.log" },
  { label: "Follow PolyStrata engine", cmd: "tail -n 60 -f /content/polystrata-engine.log" },
  { label: "GPU (nvidia-smi)", cmd: "nvidia-smi" },
  { label: "Processes", cmd: "ps -eo pid,pcpu,pmem,etime,args --sort=-pcpu | head -n 20" },
  { label: "Disk usage", cmd: "df -h /content && du -sh /content/models/* 2>/dev/null || true" },
  { label: "RAM", cmd: "free -h" },
  { label: "List /content", cmd: "ls -la /content" },
];

export function appendTerminalChunk(prevLines: string[], rawChunk: string): string[] {
  const cleaned = rawChunk
    .replace(ANSI_OSC_RE, "")
    .replace(ANSI_CSI_RE, "")
    .replace(ANSI_ESC_RE, "")
    .replace(/\r\n/g, "\n");
  const lines = prevLines.length > 0 ? [...prevLines] : [""];
  let cur = lines[lines.length - 1];
  for (let i = 0; i < cleaned.length; i += 1) {
    const ch = cleaned[i];
    if (ch === "\n") {
      lines[lines.length - 1] = cur;
      lines.push("");
      cur = "";
    } else if (ch === "\r") {
      cur = "";
    } else if (ch === "\b" || ch === "\x7f") {
      cur = cur.slice(0, -1);
    } else if (ch === "\t" || ch >= " ") {
      cur += ch;
    }
  }
  lines[lines.length - 1] = cur;
  if (lines.length > MAX_TERMINAL_LINES) {
    return lines.slice(lines.length - MAX_TERMINAL_LINES);
  }
  return lines;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatPhaseLabel(phase: string): string {
  return (phase || "standby").replace(/_/g, " ");
}

export function DeveloperTab({
  snapshot,
  onProbe,
  onToast,
}: {
  snapshot: AppSnapshot;
  onProbe: () => void;
  onToast?: (msg: string, variant?: ToastVariant) => void;
}) {
  const [dev, setDev] = useState<DevSnapshot | null>(null);
  const [devError, setDevError] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [logSource, setLogSource] = useState<"bootstrap" | "engine">("bootstrap");
  const [liveStream, setLiveStream] = useState(true);
  const [streamStatus, setStreamStatus] = useState<"off" | "connecting" | "streaming" | "fallback">("off");
  const [streamLines, setStreamLines] = useState<string[] | null>(null);
  const [logAutoScroll, setLogAutoScroll] = useState(true);
  const logPreRef = useRef<HTMLPreElement | null>(null);

  // Interactive Colab SSH terminal state
  const [sshStatus, setSshStatus] = useState<"disconnected" | "connecting" | "connected">("disconnected");
  const [sshDetail, setSshDetail] = useState<string>("");
  const [termLines, setTermLines] = useState<string[]>([
    "Colab SSH Console ready. Click Connect SSH to open a pinned root@colab-runtime PTY.",
    "",
  ]);
  const [cmdInput, setCmdInput] = useState("");
  const historyRef = useRef<string[]>([]);
  const historyIdxRef = useRef<number>(-1);
  const wsRef = useRef<WebSocket | null>(null);
  const termPreRef = useRef<HTMLPreElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const { copiedKey, copy } = useCopyFeedback<string>();
  const activeSession = hasActiveSession(snapshot);
  const engineDisplay = getEngineDisplay(dev?.engine ?? snapshot.config.engine);

  const fetchDevState = useCallback(async (manual = false) => {
    if (manual) setRefreshing(true);
    try {
      const data = await apiRequest<DevSnapshot>("/api/dev/state");
      setDev(data);
      setDevError(null);
    } catch (err) {
      if (err instanceof UnauthorizedError) return;
      setDevError(err instanceof Error ? err.message : "Failed to load developer snapshot.");
    } finally {
      if (manual) setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void fetchDevState(false);
  }, [fetchDevState, snapshot.state.keepalive.last_ping_ts, snapshot.state.phase]);

  useEffect(() => {
    if (!autoRefresh) return;
    const id = window.setInterval(() => {
      void fetchDevState(false);
    }, 3000);
    return () => window.clearInterval(id);
  }, [autoRefresh, fetchDevState]);

  useEffect(() => {
    setStreamLines(null);
    if (!activeSession || !liveStream) {
      setStreamStatus("off");
      return;
    }
    let cancelled = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;

    const connectLogs = () => {
      if (cancelled) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/api/dev/logs?source=${encodeURIComponent(logSource)}`;
      setStreamStatus("connecting");
      ws = new WebSocket(wsUrl);
      ws.onmessage = (event) => {
        if (cancelled) return;
        try {
          const msg = JSON.parse(String(event.data || "{}"));
          if (msg.type === "reset") {
            setStreamLines([""]);
          } else if (msg.type === "chunk" && typeof msg.data === "string") {
            setStreamStatus("streaming");
            setStreamLines((prev) => appendTerminalChunk(prev ?? [""], msg.data));
          } else if (msg.type === "status") {
            if (msg.status === "streaming") setStreamStatus("streaming");
            else if (msg.status === "connecting") setStreamStatus("connecting");
            else if (msg.status === "fallback") setStreamStatus("fallback");
          }
        } catch {
          // Ignore malformed frame
        }
      };
      ws.onerror = () => {
        if (!cancelled) setStreamStatus("fallback");
      };
      ws.onclose = () => {
        if (cancelled) return;
        setStreamStatus("fallback");
        retryTimer = window.setTimeout(connectLogs, 5000);
      };
    };

    connectLogs();
    return () => {
      cancelled = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close();
      }
    };
  }, [activeSession, liveStream, logSource]);

  const activeLogText = useMemo(() => {
    if (streamLines !== null) return streamLines.join("\n");
    if (!dev) return snapshot.state.remote.log_tail || "";
    return logSource === "engine" ? dev.engine_log_tail : dev.log_tail;
  }, [dev, logSource, snapshot.state.remote.log_tail, streamLines]);

  useEffect(() => {
    if (!logAutoScroll || !logPreRef.current) return;
    logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
  }, [activeLogText, logAutoScroll, logSource]);

  useEffect(() => {
    if (!termPreRef.current) return;
    termPreRef.current.scrollTop = termPreRef.current.scrollHeight;
  }, [termLines]);

  const disconnectSsh = useCallback((silent = false) => {
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    setSshStatus("disconnected");
    if (!silent) {
      setTermLines((prev) => appendTerminalChunk(prev, "\r\n[local] Disconnected from Colab SSH.\r\n"));
    }
  }, []);

  useEffect(() => {
    return () => {
      disconnectSsh(true);
    };
  }, [disconnectSsh]);

  const sendResize = useCallback((ws: WebSocket) => {
    const el = termPreRef.current;
    if (!el || ws.readyState !== WebSocket.OPEN) return;
    const cols = Math.max(40, Math.min(240, Math.floor((el.clientWidth - 24) / 7.2)));
    const rows = Math.max(12, Math.min(80, Math.floor((el.clientHeight - 20) / 18)));
    ws.send(JSON.stringify({ type: "resize", cols, rows }));
  }, []);

  useEffect(() => {
    const onResize = () => {
      if (wsRef.current) sendResize(wsRef.current);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [sendResize]);

  function connectSsh() {
    if (!activeSession) {
      onToast?.("No active Colab VM session to connect to.", "warning");
      return;
    }
    disconnectSsh(true);
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/api/dev/ssh`;
    setSshStatus("connecting");
    setSshDetail("Opening pinned SSH ProxyCommand tunnel...");
    setTermLines((prev) => appendTerminalChunk(prev, "\r\n[local] Connecting to root@colab-runtime...\r\n"));
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      sendResize(ws);
    };
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(String(event.data || "{}"));
        if (msg.type === "output" && typeof msg.data === "string") {
          setTermLines((prev) => appendTerminalChunk(prev, msg.data));
        } else if (msg.type === "status") {
          if (msg.status === "connected") {
            setSshStatus("connected");
            setSshDetail(msg.session ? `Session: ${msg.session}` : "Connected");
            sendResize(ws);
            inputRef.current?.focus();
          } else if (msg.status === "connecting") {
            setSshStatus("connecting");
            setSshDetail(String(msg.detail || "Connecting..."));
          } else if (msg.status === "disconnected") {
            setSshStatus("disconnected");
            if (msg.detail) {
              setSshDetail(String(msg.detail));
              setTermLines((prev) => appendTerminalChunk(prev, `\r\n[server] ${msg.detail}\r\n`));
            }
          }
        } else if (msg.type === "error") {
          const detail = String(msg.detail || "SSH session failed.");
          setSshDetail(detail);
          setTermLines((prev) => appendTerminalChunk(prev, `\r\n[error] ${detail}\r\n`));
        }
      } catch {
        // Ignore malformed non-JSON frame
      }
    };
    ws.onerror = () => {
      setSshDetail("WebSocket error while talking to /api/dev/ssh.");
    };
    ws.onclose = (ev) => {
      if (wsRef.current === ws) {
        wsRef.current = null;
        setSshStatus("disconnected");
        const reason = ev.reason ? ` (${ev.reason})` : "";
        setTermLines((prev) => appendTerminalChunk(prev, `\r\n[closed] Connection ended${reason}.\r\n`));
      }
    };
  }

  function sendRawInput(data: string) {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      onToast?.("Connect SSH first.", "warning");
      return;
    }
    ws.send(JSON.stringify({ type: "input", data }));
  }

  function handleSendCommand(raw?: string) {
    const text = raw !== undefined ? raw : cmdInput;
    if (raw === undefined) {
      const trimmed = text.trim();
      if (trimmed && historyRef.current[0] !== trimmed) {
        historyRef.current = [trimmed, ...historyRef.current].slice(0, 50);
      }
      historyIdxRef.current = -1;
      setCmdInput("");
    }
    sendRawInput(`${text}\r`);
    inputRef.current?.focus();
  }

  async function handleCopyText(key: string, text: string, label: string) {
    if (!text) return;
    const ok = await copy(key, text);
    onToast?.(ok ? `Copied ${label}` : `Could not copy ${label}.`, ok ? "success" : "error");
  }

  const phase = dev?.phase ?? snapshot.state.phase;
  const vm = dev?.vm ?? snapshot.state.remote.vm;
  const keepalive = dev?.keepalive ?? snapshot.state.keepalive;
  const session = dev?.session ?? snapshot.state.sessions[0] ?? null;
  const venvEntries = Object.entries(dev?.workspace?.venvs ?? {});
  const processes = dev?.active_processes ?? [];
  const contentEntries = dev?.workspace?.entries ?? [];
  const modelDirs = dev?.workspace?.models ?? [];
  const cliTrace = dev?.cli_trace ?? [];
  const events = dev?.events ?? snapshot.state.events ?? [];
  const launchCommand = dev?.launch_command || snapshot.launch_command_preview || "";

  return (
    <div className="flex flex-col gap-5 pb-4">
      {/* Header Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-foreground">Developer Console &amp; Live Runtime View</h2>
            <Badge variant="outline" className="font-mono text-[10px]">
              {engineDisplay.badge}
            </Badge>
            <Badge
              variant={
                phase === "serving"
                  ? "success"
                  : phase === "deploy_failed"
                  ? "danger"
                  : phase === "loading_model" || phase === "bootstrapping_vllm"
                  ? "warning"
                  : "outline"
              }
              className="capitalize text-[10px]"
            >
              {formatPhaseLabel(phase)}
            </Badge>
          </div>
          <p className="text-xs text-muted-foreground">
            Unfiltered bootstrap &amp; engine logs, active Colab processes, workspace cache, backend CLI traces, and direct SSH console.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-2 rounded-lg border border-border bg-card px-2.5 py-1.5 text-xs text-muted-foreground cursor-pointer">
            <span>Auto-refresh (3s)</span>
            <Switch checked={autoRefresh} onCheckedChange={setAutoRefresh} aria-label="Auto refresh developer data" />
          </label>
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={refreshing}
            onClick={() => void fetchDevState(true)}
          >
            {refreshing ? <Loader2 className="size-3.5 animate-spin" /> : <RefreshCw className="size-3.5" />}
            Refresh View
          </Button>
          <Button
            type="button"
            size="sm"
            variant="secondary"
            disabled={!activeSession}
            onClick={() => {
              onProbe();
              window.setTimeout(() => void fetchDevState(false), 1800);
            }}
          >
            <Activity className="size-3.5" />
            Probe VM Now
          </Button>
        </div>
      </div>

      {devError ? (
        <Alert variant="warning">
          <AlertTitle>Developer snapshot refresh failed</AlertTitle>
          <AlertDescription>{devError}</AlertDescription>
        </Alert>
      ) : null}

      {/* Compact Live Summary Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-3.5 flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px] text-muted-foreground">
            <span>Colab Assignment</span>
            <Cpu className="size-3.5" />
          </div>
          <div className="font-mono text-sm font-semibold text-foreground truncate">
            {session ? `${session.hardware || "GPU"} · ${session.shape || "Std"}` : "No Active VM"}
          </div>
          <div className="font-mono text-[11px] text-muted-foreground truncate" title={session?.endpoint || ""}>
            {session ? session.endpoint || session.name : "Launch a runtime to inspect"}
          </div>
        </Card>

        <Card className="p-3.5 flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px] text-muted-foreground">
            <span>Tracked PID (/content/vllm.pid)</span>
            <Badge variant={dev?.vllm_ready ? "success" : dev?.vllm_alive ? "warning" : "outline"} className="text-[10px]">
              {dev?.vllm_ready ? "ready" : dev?.vllm_alive ? "running" : "idle"}
            </Badge>
          </div>
          <div className="font-mono text-sm font-semibold text-foreground">
            {dev?.vllm_pid != null ? `PID ${dev.vllm_pid}` : "—"}
          </div>
          <div className="font-mono text-[11px] text-muted-foreground truncate" title={dev?.vllm_cmdline || ""}>
            {dev?.vllm_cmdline || "No engine or bootstrap runner active"}
          </div>
        </Card>

        <Card className="p-3.5 flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px] text-muted-foreground">
            <span>Last Keep-Alive Probe</span>
            <Badge
              variant={keepalive.status === "healthy" ? "success" : keepalive.status === "busy_compiling" ? "warning" : "outline"}
              className="text-[10px]"
            >
              {keepalive.status || "idle"}
            </Badge>
          </div>
          <div className="font-mono text-sm font-semibold text-foreground">
            {keepalive.latency_ms != null ? `${keepalive.latency_ms} ms` : "—"}
          </div>
          <div className="font-mono text-[11px] text-muted-foreground">
            {dev?.heartbeat_ts ? `Heartbeat ${new Date(dev.heartbeat_ts * 1000).toLocaleTimeString()}` : "Awaiting probe"}
            {dev?.consecutive_deploy_failures ? ` · ${dev.consecutive_deploy_failures} fail(s)` : ""}
          </div>
        </Card>

        <Card className="p-3.5 flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px] text-muted-foreground">
            <span>Disk &amp; Cached Venvs</span>
            <HardDrive className="size-3.5" />
          </div>
          <div className="font-mono text-sm font-semibold text-foreground">
            {vm?.disk_total_gib ? `${vm.disk_used_gib ?? 0} / ${vm.disk_total_gib} GiB` : "—"}
          </div>
          <div className="flex flex-wrap gap-1 pt-0.5">
            {venvEntries.length > 0 ? (
              venvEntries.map(([name, ok]) => (
                <Badge key={name} variant={ok ? "success" : "outline"} className="font-mono text-[10px] px-1.5 py-0">
                  {name}
                </Badge>
              ))
            ) : (
              <span className="font-mono text-[11px] text-muted-foreground">RAM {vm?.ram_used_gib ?? 0}/{vm?.ram_total_gib ?? "—"} GiB</span>
            )}
          </div>
        </Card>
      </div>

      {/* Interactive SSH Console to Colab VM */}
      <Card>
        <CardHeader className="pb-3 flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <Terminal className="size-4 text-emerald-500 shrink-0" />
              <CardTitle>Interactive Colab SSH Console</CardTitle>
              <Badge
                variant={sshStatus === "connected" ? "success" : sshStatus === "connecting" ? "warning" : "outline"}
                className="text-[10px]"
              >
                {sshStatus === "connected" ? "Connected" : sshStatus === "connecting" ? "Connecting" : "Disconnected"}
              </Badge>
            </div>
            <CardDescription>
              Direct PTY via pinned OpenSSH ProxyCommand (<code className="font-mono">root@colab-runtime</code>). Works even while the notebook kernel is busy.
              {sshDetail ? ` · ${sshDetail}` : ""}
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {sshStatus === "disconnected" ? (
              <Button type="button" size="sm" disabled={!activeSession} onClick={connectSsh}>
                <PlugZap className="size-3.5" />
                Connect SSH
              </Button>
            ) : (
              <>
                <Button type="button" size="sm" variant="outline" onClick={() => sendRawInput("\x03")}>
                  <Square className="size-3" />
                  Ctrl+C
                </Button>
                <Button type="button" size="sm" variant="destructive" onClick={() => disconnectSsh(false)}>
                  <Plug className="size-3.5" />
                  Disconnect
                </Button>
              </>
            )}
            <Button type="button" size="sm" variant="ghost" onClick={() => setTermLines([""])}>
              <Trash2 className="size-3.5" />
              Clear
            </Button>
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-2.5">
          <div className="flex flex-wrap gap-1.5">
            {QUICK_SSH_COMMANDS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                disabled={sshStatus !== "connected"}
                onClick={() => handleSendCommand(preset.cmd)}
                className="rounded-md border border-border bg-muted/40 px-2 py-1 font-mono text-[11px] text-foreground hover:bg-muted transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                title={preset.cmd}
              >
                {preset.label}
              </button>
            ))}
          </div>

          <pre
            ref={termPreRef}
            onClick={() => inputRef.current?.focus()}
            data-testid="ssh-terminal-output"
            className="h-72 w-full overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs leading-[18px] text-zinc-100 whitespace-pre-wrap break-all cursor-text"
          >
            {termLines.join("\n")}
          </pre>

          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              handleSendCommand();
            }}
          >
            <Input
              ref={inputRef}
              aria-label="SSH terminal command"
              disabled={sshStatus !== "connected"}
              value={cmdInput}
              onChange={(e) => setCmdInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.ctrlKey && e.key.toLowerCase() === "c") {
                  e.preventDefault();
                  sendRawInput("\x03");
                } else if (e.ctrlKey && e.key.toLowerCase() === "d") {
                  e.preventDefault();
                  sendRawInput("\x04");
                } else if (e.key === "ArrowUp") {
                  const hist = historyRef.current;
                  if (hist.length > 0 && historyIdxRef.current + 1 < hist.length) {
                    e.preventDefault();
                    historyIdxRef.current += 1;
                    setCmdInput(hist[historyIdxRef.current]);
                  }
                } else if (e.key === "ArrowDown") {
                  if (historyIdxRef.current > 0) {
                    e.preventDefault();
                    historyIdxRef.current -= 1;
                    setCmdInput(historyRef.current[historyIdxRef.current]);
                  } else if (historyIdxRef.current === 0) {
                    e.preventDefault();
                    historyIdxRef.current = -1;
                    setCmdInput("");
                  }
                }
              }}
              placeholder={
                sshStatus === "connected"
                  ? "Type a shell command to run on the Colab VM (Enter to send, Ctrl+C to interrupt)..."
                  : activeSession
                  ? "Click Connect SSH above to start an interactive Colab shell"
                  : "Start a Colab GPU runtime first to open SSH"
              }
              className="font-mono text-xs bg-zinc-950 text-zinc-100 border-zinc-800 placeholder:text-zinc-500"
            />
            <Button type="submit" size="sm" disabled={sshStatus !== "connected"}>
              <Send className="size-3.5" />
              Send
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* Unfiltered Remote Logs (/content/vllm.log & /content/polystrata-engine.log) */}
      <Card>
        <CardHeader className="pb-3 flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <ScrollText className="size-4 text-muted-foreground shrink-0" />
              <CardTitle>Raw Colab Run Logs</CardTitle>
              <Badge
                variant={streamStatus === "streaming" ? "success" : streamStatus === "connecting" ? "warning" : "outline"}
                className="font-mono text-[10px]"
              >
                {streamStatus === "streaming"
                  ? "Live SSH"
                  : streamStatus === "connecting"
                  ? "Connecting"
                  : "Snapshot"}
              </Badge>
              <Badge variant="outline" className="font-mono text-[10px]">
                {logSource === "engine"
                  ? formatBytes(dev?.engine_log_size_bytes ?? 0)
                  : formatBytes(dev?.log_size_bytes ?? 0)}
              </Badge>
            </div>
            <CardDescription>
              Live bootstrap output (git sync, wheel install, binary SHA-256 check, HuggingFace weight download, tokenizer extraction, and server logs).
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <div className="inline-flex rounded-lg border border-border bg-muted/40 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setLogSource("bootstrap")}
                className={cn(
                  "rounded-md px-2.5 py-1 font-mono text-[11px] cursor-pointer transition-colors",
                  logSource === "bootstrap" ? "bg-card text-foreground shadow-xs" : "text-muted-foreground hover:text-foreground"
                )}
              >
                vllm.log
              </button>
              <button
                type="button"
                onClick={() => setLogSource("engine")}
                className={cn(
                  "rounded-md px-2.5 py-1 font-mono text-[11px] cursor-pointer transition-colors",
                  logSource === "engine" ? "bg-card text-foreground shadow-xs" : "text-muted-foreground hover:text-foreground"
                )}
              >
                polystrata-engine.log
              </button>
            </div>
            <label className="flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer">
              <span>Live</span>
              <Switch checked={liveStream} onCheckedChange={setLiveStream} aria-label="Stream remote logs live over SSH" />
            </label>
            <label className="flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer">
              <span>Follow</span>
              <Switch checked={logAutoScroll} onCheckedChange={setLogAutoScroll} aria-label="Auto scroll remote logs" />
            </label>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={!activeLogText}
              onClick={() => void handleCopyText("dev-log", activeLogText, logSource === "engine" ? "engine log" : "bootstrap log")}
            >
              {copiedKey === "dev-log" ? <Check className="size-3.5 text-emerald-500" /> : <Copy className="size-3.5" />}
              Copy
            </Button>
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {launchCommand ? (
            <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-muted/30 px-3 py-2 text-[11px]">
              <code className="font-mono text-muted-foreground truncate" title={launchCommand}>
                $ {launchCommand}
              </code>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className="h-6 px-2 shrink-0"
                onClick={() => void handleCopyText("dev-cmd", launchCommand, "launch command")}
              >
                {copiedKey === "dev-cmd" ? <Check className="size-3 text-emerald-500" /> : <Copy className="size-3" />}
              </Button>
            </div>
          ) : null}
          <pre
            ref={logPreRef}
            data-testid="dev-raw-log"
            className="h-80 w-full overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-100 whitespace-pre-wrap break-all"
          >
            {activeLogText ||
              (activeSession
                ? logSource === "engine"
                  ? "No /content/polystrata-engine.log output captured yet."
                  : "No /content/vllm.log lines captured yet. Click Probe VM Now or wait for the next 10s bootstrap poll."
                : "No active Colab session.")}
          </pre>
        </CardContent>
      </Card>

      {/* Active Remote Processes & Workspace Files */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Activity className="size-4 text-muted-foreground" />
                <CardTitle>Active Colab Processes</CardTitle>
              </div>
              <Badge variant="outline" className="font-mono text-[10px]">
                {processes.length} matched
              </Badge>
            </div>
            <CardDescription>Live downloaders, compilers, bootstrap runners, and serving binaries on the Colab VM.</CardDescription>
          </CardHeader>
          <CardContent>
            {processes.length === 0 ? (
              <div className="rounded-lg border border-dashed border-border p-4 text-center text-xs text-muted-foreground">
                {activeSession ? "No active engine, compiler, or downloader processes seen in last probe." : "No active VM."}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-[11px]">
                  <thead className="border-b border-border text-muted-foreground">
                    <tr>
                      <th className="py-1.5 pr-3">PID</th>
                      <th className="py-1.5 pr-3">CPU%</th>
                      <th className="py-1.5 pr-3">RSS</th>
                      <th className="py-1.5 pr-3">Elapsed</th>
                      <th className="py-1.5">Command</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/60">
                    {processes.map((p) => (
                      <tr key={p.pid}>
                        <td className="py-1.5 pr-3 whitespace-nowrap text-foreground">{p.pid}</td>
                        <td className="py-1.5 pr-3 whitespace-nowrap">{p.cpu_pct.toFixed(1)}%</td>
                        <td className="py-1.5 pr-3 whitespace-nowrap">{Math.round(p.rss_mib)} MiB</td>
                        <td className="py-1.5 pr-3 whitespace-nowrap text-muted-foreground">{p.elapsed}</td>
                        <td className="py-1.5 text-muted-foreground break-all">{p.cmd}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader className="pb-3">
            <div className="flex items-center gap-2">
              <FolderOpen className="size-4 text-muted-foreground" />
              <CardTitle>Colab Workspace (/content)</CardTitle>
            </div>
            <CardDescription>Cached model repositories and top-level runtime files.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3 text-xs">
            {modelDirs.length > 0 ? (
              <div className="flex flex-col gap-1.5">
                <div className="text-[11px] font-medium text-muted-foreground">Model Cache (/content/models)</div>
                {modelDirs.map((m) => (
                  <div key={m.name} className="flex items-center justify-between gap-2 rounded-md border border-border bg-muted/25 px-2.5 py-1.5 font-mono text-[11px]">
                    <span className="truncate text-foreground">{m.name}</span>
                    <Badge variant="outline" className="text-[10px] shrink-0">
                      {m.size_gib} GiB
                    </Badge>
                  </div>
                ))}
              </div>
            ) : null}

            <div className="flex flex-col gap-1">
              <div className="text-[11px] font-medium text-muted-foreground">Entries ({contentEntries.length})</div>
              {contentEntries.length === 0 ? (
                <div className="rounded-lg border border-dashed border-border p-3 text-center text-xs text-muted-foreground">
                  {activeSession ? "Waiting for probe..." : "No active VM."}
                </div>
              ) : (
                <div className="max-h-48 overflow-auto rounded-lg border border-border divide-y divide-border/60 font-mono text-[11px]">
                  {contentEntries.map((entry) => (
                    <div key={entry.name} className="flex items-center justify-between gap-2 px-2.5 py-1">
                      <span className="flex items-center gap-1.5 truncate text-foreground">
                        {entry.type === "dir" ? (
                          <FolderOpen className="size-3 text-muted-foreground shrink-0" />
                        ) : (
                          <FileText className="size-3 text-muted-foreground shrink-0" />
                        )}
                        <span className="truncate">{entry.name}</span>
                      </span>
                      <span className="text-muted-foreground shrink-0">
                        {entry.type === "dir" ? "dir" : entry.size_mib != null ? `${entry.size_mib} MiB` : "file"}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Backend Colab CLI Subprocess Trace & Controller Events */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Backend colab-cli Trace</CardTitle>
              <Badge variant="outline" className="font-mono text-[10px]">
                last {cliTrace.length}
              </Badge>
            </div>
            <CardDescription>Every subprocess issued by the controller with exit code, duration, and scrubbed output.</CardDescription>
          </CardHeader>
          <CardContent>
            {cliTrace.length === 0 ? (
              <div className="rounded-lg border border-dashed border-border p-4 text-center text-xs text-muted-foreground">
                No colab CLI commands recorded yet.
              </div>
            ) : (
              <div className="max-h-64 overflow-auto divide-y divide-border/60 rounded-lg border border-border font-mono text-[11px]">
                {cliTrace.map((item, idx) => (
                  <div key={`${item.ts}-${idx}`} className="flex flex-col gap-0.5 px-3 py-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-foreground truncate">{item.cmd}</span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <span className="text-muted-foreground">{item.duration_ms} ms</span>
                        <Badge
                          variant={item.status === "ok" ? "success" : item.status === "timeout" ? "warning" : "danger"}
                          className="text-[10px] px-1.5 py-0"
                        >
                          rc={item.returncode ?? "?"}
                        </Badge>
                        <span className="text-muted-foreground">{item.time}</span>
                      </div>
                    </div>
                    {item.detail ? <div className="text-muted-foreground truncate">{item.detail}</div> : null}
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Controller Event Log</CardTitle>
              <Badge variant="outline" className="font-mono text-[10px]">
                {events.length} events
              </Badge>
            </div>
            <CardDescription>Full transition, retry, tunnel, and cost-guard history.</CardDescription>
          </CardHeader>
          <CardContent>
            {events.length === 0 ? (
              <div className="rounded-lg border border-dashed border-border p-4 text-center text-xs text-muted-foreground">
                No controller events yet.
              </div>
            ) : (
              <div className="max-h-64 overflow-auto divide-y divide-border/60 rounded-lg border border-border text-[11px]">
                {events.map((ev, idx) => (
                  <div key={`${ev.time}-${idx}`} className="flex items-start justify-between gap-2 px-3 py-1.5">
                    <span
                      className={cn(
                        "leading-snug break-words",
                        ev.level === "error"
                          ? "text-danger"
                          : ev.level === "warn"
                          ? "text-warning"
                          : "text-foreground"
                      )}
                    >
                      {ev.msg}
                    </span>
                    <span className="font-mono text-muted-foreground shrink-0">{ev.time}</span>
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
