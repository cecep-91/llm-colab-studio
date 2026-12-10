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
import {
  Activity,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  HardDrive,
  RefreshCw,
  Thermometer,
} from "lucide-react";
import type { AppSnapshot } from "@/types";
import { getEngineDisplay, hasActiveSession } from "@/lib/format";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { DynamicTileRow } from "@/components/ui/dynamic-tile";
import { Empty } from "@/components/ui/empty";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ActionTooltip } from "@/components/ui/tooltip";

type SeriesKey = "vram" | "gpu" | "ram";

export function TelemetryTab({
  snapshot,
  onProbe,
  onToast,
}: {
  snapshot: AppSnapshot;
  onProbe: () => void;
  onToast?: (msg: string, variant?: ToastVariant) => void;
}) {
  const [showLogs, setShowLogs] = useState(false);
  const { copiedKey, copy: copyWithFeedback } = useCopyFeedback<string>();
  const copiedLogs = copiedKey === "engine-logs";
  const [visibleSeries, setVisibleSeries] = useState<SeriesKey[]>(["vram", "gpu", "ram"]);

  const { remote, telemetry_history } = snapshot.state;
  const hasSession = hasActiveSession(snapshot);
  const gpu = hasSession ? remote.gpu : null;
  const vm = hasSession ? remote.vm || {} : {};
  const chartData = hasSession ? telemetry_history : [];

  const engineTitle = getEngineDisplay(snapshot.config.engine).short;
  const diskSubtitle =
    snapshot.config.engine === "polystrata"
      ? "Cached GGUF weights & PolyStrata runtime"
      : snapshot.config.engine === "llama_cpp"
      ? "Cached GGUF model weights & llama.cpp binaries"
      : "Cached model weights & CUDA kernels";
  const vramUsedGib = gpu ? (gpu.mem_used_mib / 1024).toFixed(1) : "0.0";
  const vramTotalGib = gpu ? (gpu.mem_total_mib / 1024).toFixed(1) : "-";
  const vramPct = gpu && gpu.mem_total_mib > 0 ? Math.round((gpu.mem_used_mib / gpu.mem_total_mib) * 100) : 0;

  const showVram = visibleSeries.includes("vram");
  const showGpu = visibleSeries.includes("gpu");
  const showRam = visibleSeries.includes("ram");

  async function handleCopyLogs() {
    if (!remote.log_tail) return;
    const ok = await copyWithFeedback("engine-logs", remote.log_tail);
    if (!ok) {
      onToast?.("Could not copy engine logs.", "error");
      return;
    }
    onToast?.("Copied engine logs", "success");
  }

  return (
    <div className="flex flex-col gap-5">
      {/* 4 Compact Horizontal Dynamic Hardware Metric Tiles */}
      <DynamicTileRow count={4} expandedWeight={1.68} compressedWeight={0.77} data-dynamic-tiles="telemetry-metrics">
        {(_active, tileProps) => (
          <>
            <div
              tabIndex={0}
              data-tile="vram"
              {...tileProps(0)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">VRAM</span>
                    <Cpu className="size-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-baseline justify-between gap-1.5 min-w-0">
                    <span
                      className={cn(
                        "font-semibold tabular-nums truncate",
                        gpu ? "text-lg text-foreground" : "text-base font-medium text-muted-foreground"
                      )}
                    >
                      {gpu ? `${vramUsedGib} / ${vramTotalGib} GiB` : "Offline"}
                    </span>
                    {gpu ? (
                      <span className="font-mono text-[11px] text-muted-foreground shrink-0">{vramPct}%</span>
                    ) : null}
                  </div>
                </div>
                <div className="dtile-aside flex flex-col gap-1.5 text-[11px] text-muted-foreground">
                  {gpu ? (
                    <>
                      <div className="font-mono text-foreground truncate">{gpu.name}</div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                        <div className="h-full bg-foreground/60" style={{ width: `${vramPct}%` }} />
                      </div>
                    </>
                  ) : (
                    <div className="truncate">No active GPU telemetry</div>
                  )}
                </div>
              </div>
            </div>

            <div
              tabIndex={0}
              data-tile="compute"
              {...tileProps(1)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Compute</span>
                    <Thermometer className="size-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-baseline gap-1.5 min-w-0">
                    <span
                      className={cn(
                        "font-semibold tabular-nums truncate",
                        gpu ? "text-lg text-foreground" : "text-base font-medium text-muted-foreground"
                      )}
                    >
                      {gpu ? `${Math.round(gpu.util_pct)}% · ${Math.round(gpu.temp_c)}°C` : "Idle"}
                    </span>
                  </div>
                </div>
                <div className="dtile-aside flex flex-col gap-1 text-[11px] text-muted-foreground">
                  <div className="flex items-center justify-between gap-2">
                    <span>Power</span>
                    <span className="font-mono text-foreground tabular-nums whitespace-nowrap">
                      {gpu ? `${Math.round(gpu.power_w)}W / ${Math.round(gpu.power_limit_w)}W` : "Standby"}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div
              tabIndex={0}
              data-tile="ram"
              {...tileProps(2)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Host RAM</span>
                    <Activity className="size-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-baseline gap-1.5 min-w-0">
                    <span
                      className={cn(
                        "font-semibold tabular-nums truncate",
                        vm.ram_total_gib ? "text-lg text-foreground" : "text-base font-medium text-muted-foreground"
                      )}
                    >
                      {vm.ram_total_gib ? `${vm.ram_used_gib} / ${vm.ram_total_gib} GiB` : "Standby"}
                    </span>
                  </div>
                </div>
                <div className="dtile-aside flex flex-col gap-1 text-[11px] text-muted-foreground">
                  <div className="flex items-center justify-between gap-2">
                    <span>CPU</span>
                    <span className="font-mono text-foreground tabular-nums truncate">
                      {vm.cpu_count ? `${vm.cpu_count} vCPUs · load ${vm.load_1m ?? 0}` : "Waiting"}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div
              tabIndex={0}
              data-tile="disk"
              {...tileProps(3)}
              className="dtile-card rounded-xl border border-border bg-card px-4 py-3 xl:h-[78px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <div className="dtile-split">
                <div className="dtile-main">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium truncate">Disk</span>
                    <HardDrive className="size-3.5 shrink-0 opacity-70" />
                  </div>
                  <div className="mt-1 flex items-baseline gap-1.5 min-w-0">
                    <span
                      className={cn(
                        "font-semibold tabular-nums truncate",
                        vm.disk_total_gib ? "text-lg text-foreground" : "text-base font-medium text-muted-foreground"
                      )}
                    >
                      {vm.disk_total_gib ? `${vm.disk_used_gib} / ${vm.disk_total_gib} GiB` : "No VM"}
                    </span>
                  </div>
                </div>
                <div className="dtile-aside flex flex-col gap-1 text-[11px] text-muted-foreground">
                  <div className="font-mono text-foreground">/content</div>
                  <div className="truncate text-[10px]" title={diskSubtitle}>
                    {diskSubtitle}
                  </div>
                </div>
              </div>
            </div>
          </>
        )}
      </DynamicTileRow>

      {/* Live Recharts Utilization Chart with Interactive Series Toggles */}
      <Card>
        <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between pb-3.5">
          <CardTitle>Real-Time Utilization</CardTitle>
          <div className="flex flex-wrap items-center gap-2">
            <ToggleGroup
              type="multiple"
              aria-label="Toggle utilization chart series"
              value={visibleSeries}
              onValueChange={(next) => {
                if (next.length > 0) setVisibleSeries(next as SeriesKey[]);
              }}
            >
              <ToggleGroupItem
                value="vram"
                aria-label="Toggle VRAM series"
                className="h-7 px-2.5 text-[11px] data-[state=on]:border-border data-[state=on]:bg-secondary data-[state=on]:text-foreground data-[state=off]:opacity-45"
              >
                <span className="size-2 rounded-full" style={{ backgroundColor: "var(--chart-vram)" }} />
                VRAM
              </ToggleGroupItem>
              <ToggleGroupItem
                value="gpu"
                aria-label="Toggle GPU Compute series"
                className="h-7 px-2.5 text-[11px] data-[state=on]:border-success-border data-[state=on]:bg-success-soft data-[state=on]:text-success data-[state=off]:opacity-45"
              >
                <span className="size-2 rounded-full" style={{ backgroundColor: "var(--chart-gpu)" }} />
                GPU Compute
              </ToggleGroupItem>
              <ToggleGroupItem
                value="ram"
                aria-label="Toggle Host RAM series"
                className="h-7 px-2.5 text-[11px] data-[state=on]:border-warning-border data-[state=on]:bg-warning-soft data-[state=on]:text-warning data-[state=off]:opacity-45"
              >
                <span className="size-2 rounded-full" style={{ backgroundColor: "var(--chart-ram)" }} />
                Host RAM
              </ToggleGroupItem>
            </ToggleGroup>

            <ActionTooltip
              content={
                hasSession
                  ? "Run an immediate GPU telemetry probe and keep-alive heartbeat on the active Colab runtime"
                  : "Start a Colab GPU runtime before running a hardware probe"
              }
              wrap
            >
              <Button size="sm" variant="secondary" disabled={!hasSession} onClick={onProbe}>
                <RefreshCw className="size-3.5" />
                Probe Now
              </Button>
            </ActionTooltip>
          </div>
        </CardHeader>
        <CardContent>
          {chartData.length === 0 ? (
            <Empty
              icon={Activity}
              title={hasSession ? "Awaiting first telemetry sample" : "No active GPU runtime"}
              description={
                hasSession
                  ? "Collecting initial VRAM, compute, and host RAM probes from your Colab runtime."
                  : "Utilization history resets cleanly when a runtime stops and streams automatically once started."
              }
              className="h-64"
            />
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis dataKey="time" tick={{ fontSize: 11, fill: "var(--chart-tick)" }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "var(--chart-tick)" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--popover)",
                      borderColor: "var(--border)",
                      borderRadius: "8px",
                      fontSize: "12px",
                      color: "var(--popover-foreground)",
                    }}
                  />
                  {showVram ? (
                    <Area
                      type="monotone"
                      dataKey="vram_pct"
                      name="VRAM %"
                      stroke="var(--chart-vram)"
                      fill="var(--chart-vram)"
                      fillOpacity={0.14}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                  ) : null}
                  {showGpu ? (
                    <Area
                      type="monotone"
                      dataKey="gpu_util_pct"
                      name="GPU Compute %"
                      stroke="var(--chart-gpu)"
                      fill="var(--chart-gpu)"
                      fillOpacity={0.2}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                  ) : null}
                  {showRam ? (
                    <Area
                      type="monotone"
                      dataKey="ram_pct"
                      name="Host RAM %"
                      stroke="var(--chart-ram)"
                      fill="var(--chart-ram)"
                      fillOpacity={0.08}
                      strokeWidth={1.5}
                      isAnimationActive={false}
                    />
                  ) : null}
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Collapsible Engine Diagnostics Log */}
      <Card>
        <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <CardTitle>{engineTitle} Engine Output</CardTitle>
            <Badge variant="outline" className="font-mono text-[10px]">
              /content/vllm.log · PID {remote.vllm_pid ?? "-"}
            </Badge>
          </div>
          <div className="flex items-center gap-2 shrink-0 self-start sm:self-auto">
            {showLogs && remote.log_tail ? (
              <Button size="sm" variant="outline" onClick={() => void handleCopyLogs()}>
                {copiedLogs ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
                {copiedLogs ? "Copied" : "Copy"}
              </Button>
            ) : null}
            <ActionTooltip
              content={
                showLogs
                  ? "Collapse remote engine logs"
                  : "Expand live engine install and startup logs from the Colab VM"
              }
            >
              <Button
                size="sm"
                variant="secondary"
                aria-expanded={showLogs}
                onClick={() => setShowLogs((v) => !v)}
              >
                {showLogs ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
                {showLogs ? "Hide Logs" : "Inspect Logs"}
              </Button>
            </ActionTooltip>
          </div>
        </CardHeader>
        {showLogs ? (
          <CardContent>
            <pre className="max-h-80 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-4 font-mono text-[11px] leading-relaxed text-zinc-300">
              {remote.log_tail || `No remote ${engineTitle} log lines captured yet.`}
            </pre>
          </CardContent>
        ) : null}
      </Card>
    </div>
  );
}
