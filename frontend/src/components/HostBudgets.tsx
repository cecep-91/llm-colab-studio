import type { RamOffloadPlan, VmMetrics } from "@/types";
import { cn } from "@/lib/utils";

const OFFLOAD_LABEL: Record<NonNullable<RamOffloadPlan["mode"]>, string> = {
  cpu_offload_gb: "Weights",
  weight_layers: "Layers",
  expert_tier: "Experts",
  kv_hicache: "KV HiCache",
};

// Mirrors backend/concurrency.py: offload must stay within 75% of host RAM.
const RAM_BUDGET_FRACTION = 0.75;

const gib = (v: number) => `${+v.toFixed(1)} GiB`;
const pct = (part: number, whole: number) => (whole > 0 ? Math.max(0, Math.min(100, (part / whole) * 100)) : 0);

function Legend({ swatch, label, value }: { swatch: string; label: string; value: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className={cn("h-2.5 w-2.5 shrink-0 rounded-xs", swatch)} />
      <span className="text-muted-foreground">
        {label}: <strong className="text-foreground">{value}</strong>
      </span>
    </div>
  );
}

/**
 * Host RAM and Disk rows for the VRAM budget panel. RAM shows the planned offload against the 75% limit
 * (plus live usage when a VM runs); Disk shows live usage plus the model download, since no engine
 * offloads to disk as a tier.
 */
export function HostBudgets({
  ramOffload,
  offloadEnabled,
  liveVm,
  modelFilesGib,
  ggufEngine,
}: {
  ramOffload?: RamOffloadPlan;
  offloadEnabled: boolean;
  liveVm: VmMetrics | null;
  modelFilesGib: number | null;
  ggufEngine: boolean;
}) {
  const liveRamTotal = liveVm?.ram_total_gib && liveVm.ram_total_gib > 0 ? liveVm.ram_total_gib : null;
  const hostRam = liveRamTotal ?? (ramOffload?.host_ram_gib && ramOffload.host_ram_gib > 0 ? ramOffload.host_ram_gib : null);
  const plannedOffload =
    offloadEnabled && ramOffload?.supported === true && (ramOffload.offload_gib ?? 0) > 0 ? ramOffload.offload_gib ?? 0 : 0;
  const ramLimit = hostRam != null ? hostRam * RAM_BUDGET_FRACTION : null;
  const overLimit = ramLimit != null && plannedOffload > ramLimit;
  const liveRamUsed = liveRamTotal != null && liveVm?.ram_used_gib != null ? liveVm.ram_used_gib : null;
  const offloadLabel = ramOffload?.mode ? OFFLOAD_LABEL[ramOffload.mode] : "Offload";

  const diskTotal = liveVm?.disk_total_gib && liveVm.disk_total_gib > 0 ? liveVm.disk_total_gib : null;
  const diskUsed = diskTotal != null ? Math.min(diskTotal, liveVm?.disk_used_gib ?? 0) : null;
  const diskFree = diskTotal != null && diskUsed != null ? Math.max(0, diskTotal - diskUsed) : null;
  const modelMayNotFit = diskFree != null && modelFilesGib != null && modelFilesGib > diskFree;

  return (
    <>
      {/* Host RAM */}
      <div className="space-y-2 border-t border-border pt-3" data-budget="ram">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-medium">
            Host RAM {hostRam != null ? `(${gib(hostRam)}${liveRamTotal != null ? "" : " est."})` : "(size unknown)"}
          </span>
          <span className="font-mono text-muted-foreground">
            {plannedOffload > 0 ? `Offload: ${gib(plannedOffload)}` : "No offload"}
          </span>
        </div>
        <div className="relative h-3.5 w-full overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
          {hostRam != null ? (
            <>
              <div
                style={{ width: `${pct(plannedOffload, hostRam)}%` }}
                className={cn("h-full transition-all", overLimit ? "bg-red-500" : "bg-sky-500")}
                title={`${offloadLabel} offloaded to host RAM: ${gib(plannedOffload)}`}
              />
              <div
                aria-hidden="true"
                style={{ left: `${RAM_BUDGET_FRACTION * 100}%` }}
                className="absolute inset-y-0 w-px border-l border-dashed border-foreground/50"
                title={`Offload limit (75% of host RAM): ${gib(ramLimit ?? 0)}`}
              />
              {liveRamUsed != null ? (
                <div
                  aria-hidden="true"
                  style={{ left: `calc(${pct(liveRamUsed, hostRam)}% - 1px)` }}
                  className="absolute inset-y-0 w-0.5 bg-foreground"
                  title={`In use now: ${gib(liveRamUsed)}`}
                />
              ) : null}
            </>
          ) : null}
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
          <Legend
            swatch={overLimit ? "bg-red-500" : "bg-sky-500"}
            label={plannedOffload > 0 ? offloadLabel : "Offload"}
            value={gib(plannedOffload)}
          />
          <Legend
            swatch="border border-dashed border-foreground/50 bg-transparent"
            label="Limit (75%)"
            value={ramLimit != null ? gib(ramLimit) : "?"}
          />
          {liveRamUsed != null ? <Legend swatch="bg-foreground" label="In use now" value={gib(liveRamUsed)} /> : null}
        </div>
      </div>

      {/* Disk */}
      <div className="space-y-2 border-t border-border pt-3" data-budget="disk">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-medium">Disk {diskTotal != null ? `(${gib(diskTotal)})` : ""}</span>
          <span className="font-mono text-muted-foreground">
            {diskFree != null ? `Free: ${gib(diskFree)}` : "Size known once a VM runs"}
          </span>
        </div>
        <div
          className={cn(
            "relative flex h-3.5 w-full overflow-hidden rounded-full",
            diskTotal != null ? "bg-zinc-200 dark:bg-zinc-800" : "border border-dashed border-border"
          )}
        >
          {diskTotal != null && diskUsed != null ? (
            <>
              <div
                style={{ width: `${pct(diskUsed, diskTotal)}%` }}
                className="h-full bg-zinc-500 transition-all"
                title={`Used now: ${gib(diskUsed)}`}
              />
              {modelFilesGib != null ? (
                <div
                  style={{ width: `${pct(Math.min(modelFilesGib, diskFree ?? 0), diskTotal)}%` }}
                  className={cn("h-full transition-all", modelMayNotFit ? "bg-red-500/60" : "bg-violet-500/60")}
                  title={`Model files to download: ~${gib(modelFilesGib)}`}
                />
              ) : null}
            </>
          ) : null}
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
          {diskUsed != null ? <Legend swatch="bg-zinc-500" label="Used now" value={gib(diskUsed)} /> : null}
          <Legend
            swatch={modelMayNotFit ? "bg-red-500/60" : "bg-violet-500/60"}
            label="Model files"
            value={modelFilesGib != null ? `~${gib(modelFilesGib)}` : "?"}
          />
        </div>
        <p className="text-[11px] text-muted-foreground">
          {modelMayNotFit
            ? "Model files exceed free space unless they are already downloaded. "
            : ""}
          Storage only: no engine offloads to disk.
          {ggufEngine ? " GGUF files are memory-mapped, so a RAM shortfall pages from disk (slow)." : ""}
        </p>
      </div>
    </>
  );
}
