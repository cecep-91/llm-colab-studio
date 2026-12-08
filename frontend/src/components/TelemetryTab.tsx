import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, ChevronDown, ChevronUp, Cpu, HardDrive, RefreshCw, Thermometer } from "lucide-react";
import type { AppSnapshot } from "../types";
import { ActionTooltip, Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle } from "./ui";

export function TelemetryTab({
  snapshot,
  onProbe,
}: {
  snapshot: AppSnapshot;
  onProbe: () => void;
}) {
  const [showLogs, setShowLogs] = useState(false);
  const { remote, telemetry_history } = snapshot.state;
  const gpu = remote.gpu;
  const vm = remote.vm || {};

  const engineTitle =
    snapshot.config.engine === "sglang"
      ? "SGLang"
      : snapshot.config.engine === "llama_cpp"
      ? "llama.cpp"
      : "vLLM";
  const vramUsedGib = gpu ? (gpu.mem_used_mib / 1024).toFixed(1) : "0.0";
  const vramTotalGib = gpu ? (gpu.mem_total_mib / 1024).toFixed(1) : "-";
  const vramPct = gpu && gpu.mem_total_mib > 0 ? Math.round((gpu.mem_used_mib / gpu.mem_total_mib) * 100) : 0;

  return (
    <div className="space-y-6">
      {/* Hardware Metric Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">GPU VRAM Allocation</span>
            <Cpu className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-semibold tabular-nums">
              {gpu ? `${vramUsedGib} / ${vramTotalGib} GiB` : "Offline"}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              {gpu ? `${vramPct}% allocated · ${gpu.name}` : "No active GPU telemetry"}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Compute &amp; Thermals</span>
            <Thermometer className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-semibold tabular-nums">
              {gpu ? `${Math.round(gpu.util_pct)}% · ${Math.round(gpu.temp_c)}°C` : "-"}
            </div>
            <p className="mt-1 text-xs text-muted-foreground tabular-nums">
              {gpu ? `${Math.round(gpu.power_w)}W / ${Math.round(gpu.power_limit_w)}W power draw` : "Idle"}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Host System RAM</span>
            <Activity className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-semibold tabular-nums">
              {vm.ram_total_gib ? `${vm.ram_used_gib} / ${vm.ram_total_gib} GiB` : "-"}
            </div>
            <p className="mt-1 text-xs text-muted-foreground tabular-nums">
              {vm.cpu_count ? `${vm.cpu_count} vCPUs · load ${vm.load_1m ?? 0}` : "Waiting for probe"}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2 flex-row items-center justify-between space-y-0">
            <span className="text-xs font-medium text-muted-foreground">Runtime Disk (/content)</span>
            <HardDrive className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-semibold tabular-nums">
              {vm.disk_total_gib ? `${vm.disk_used_gib} / ${vm.disk_total_gib} GiB` : "-"}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              Cached FP8 model weights &amp; CUDA kernels
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Live Recharts Utilization Chart */}
      <Card>
        <CardHeader className="flex-row items-center justify-between space-y-0">
          <div className="space-y-1">
            <CardTitle>Real-Time Utilization</CardTitle>
            <CardDescription>VRAM %, GPU Compute %, and Host RAM % over recent heartbeat probes</CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <Badge variant="outline">VRAM</Badge>
            <Badge variant="success">GPU Compute</Badge>
            <ActionTooltip content="Run an immediate GPU telemetry probe and keep-alive heartbeat on the active Colab runtime">
              <Button size="sm" variant="secondary" onClick={onProbe}>
                <RefreshCw className="h-3.5 w-3.5" />
                Probe Now
              </Button>
            </ActionTooltip>
          </div>
        </CardHeader>
        <CardContent>
          {telemetry_history.length === 0 ? (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-border text-xs text-muted-foreground">
              Telemetry history will populate automatically while the GPU runtime is active.
            </div>
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={telemetry_history} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(128,128,138,0.18)" />
                  <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#a1a1aa" }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#a1a1aa" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#121215",
                      borderColor: "#27272a",
                      borderRadius: "8px",
                      fontSize: "12px",
                      color: "#fafafa",
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="vram_pct"
                    name="VRAM %"
                    stroke="#a1a1aa"
                    fill="#a1a1aa"
                    fillOpacity={0.14}
                    strokeWidth={2}
                  />
                  <Area
                    type="monotone"
                    dataKey="gpu_util_pct"
                    name="GPU Compute %"
                    stroke="#10b981"
                    fill="#10b981"
                    fillOpacity={0.2}
                    strokeWidth={2}
                  />
                  <Area
                    type="monotone"
                    dataKey="ram_pct"
                    name="Host RAM %"
                    stroke="#f59e0b"
                    fill="#f59e0b"
                    fillOpacity={0.08}
                    strokeWidth={1.5}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Collapsible Engine Diagnostics Log */}
      <Card>
        <CardHeader className="flex-row items-center justify-between space-y-0">
          <div>
            <CardTitle>{engineTitle} Engine Output</CardTitle>
            <CardDescription>
              Remote <code className="font-mono">/content/vllm.log</code> tail (PID {remote.vllm_pid ?? "-"})
            </CardDescription>
          </div>
          <ActionTooltip content={showLogs ? "Collapse remote engine logs" : "Expand live engine install and startup logs from the Colab VM"}>
            <Button size="sm" variant="secondary" onClick={() => setShowLogs((v) => !v)}>
              {showLogs ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              {showLogs ? "Hide Logs" : "Inspect Logs"}
            </Button>
          </ActionTooltip>
        </CardHeader>
        {showLogs ? (
          <CardContent>
            <pre className="max-h-80 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-4 font-mono text-[11px] leading-relaxed text-zinc-300">
              {remote.log_tail || "No remote vLLM log lines captured yet."}
            </pre>
          </CardContent>
        ) : null}
      </Card>
    </div>
  );
}
