import type { CostGuardState } from "@/types";
import { cn } from "@/lib/utils";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { ActionTooltip } from "@/components/ui/tooltip";

export function clampNum(raw: string, fallback: number, min: number, max: number, roundInt = false): number {
  const n = Number(raw);
  if (raw.trim() === "" || !Number.isFinite(n)) return fallback;
  const clamped = Math.max(min, Math.min(max, n));
  return roundInt ? Math.round(clamped) : clamped;
}

export function CostGuardPanel({
  canLaunch,
  launchBlockReason,
  hasLiveSession,
  costGuard,
  autostart,
  onAutostartChange,
  autoPing,
  onAutoPingChange,
  idleStopEnabled,
  onIdleStopEnabledChange,
  idleStopMinutesText,
  onIdleStopMinutesChange,
  maxSessionHoursText,
  onMaxSessionHoursChange,
  maxSessionCuSpendText,
  onMaxSessionCuSpendChange,
  autoStopFloor,
  onAutoStopFloorChange,
  minCuFloorText,
  onMinCuFloorChange,
}: {
  canLaunch: boolean;
  launchBlockReason: string;
  hasLiveSession: boolean;
  costGuard: CostGuardState | undefined;
  autostart: boolean;
  onAutostartChange: (v: boolean) => void;
  autoPing: boolean;
  onAutoPingChange: (v: boolean) => void;
  idleStopEnabled: boolean;
  onIdleStopEnabledChange: (v: boolean) => void;
  idleStopMinutesText: string;
  onIdleStopMinutesChange: (v: string) => void;
  maxSessionHoursText: string;
  onMaxSessionHoursChange: (v: string) => void;
  maxSessionCuSpendText: string;
  onMaxSessionCuSpendChange: (v: string) => void;
  autoStopFloor: boolean;
  onAutoStopFloorChange: (v: boolean) => void;
  minCuFloorText: string;
  onMinCuFloorChange: (v: string) => void;
}) {
  return (
    <Card>
      <CardHeader className="pb-3.5">
        <CardTitle>Automation &amp; Cost Guard</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {/* Auto-recover on startup */}
        <div className="flex items-start sm:items-center justify-between gap-4">
          <div className="flex flex-col gap-0.5 min-w-0">
            <Label
              htmlFor="cg-autostart"
              className={cn("text-sm font-medium cursor-pointer", !canLaunch && "text-muted-foreground")}
            >
              Auto-recover on startup
            </Label>
            <div className="text-xs text-muted-foreground">
              Resume or provision a GPU automatically when the container starts.
            </div>
            {!canLaunch ? (
              <div className="mt-0.5 text-[11px] text-warning">{launchBlockReason}</div>
            ) : null}
          </div>
          <ActionTooltip
            content={
              !canLaunch
                ? launchBlockReason
                : "Automatically resume GPU provisioning when the dashboard container starts"
            }
            wrap
          >
            <Switch
              id="cg-autostart"
              checked={canLaunch ? autostart : false}
              disabled={!canLaunch}
              onCheckedChange={onAutostartChange}
            />
          </ActionTooltip>
        </div>

        <Separator />

        {/* Keep-alive heartbeat */}
        <div className="flex items-start sm:items-center justify-between gap-4">
          <div className="flex flex-col gap-0.5 min-w-0">
            <Label htmlFor="cg-autoping" className="text-sm font-medium cursor-pointer">
              Keep-alive heartbeat
            </Label>
            <div className="text-xs text-muted-foreground">
              Ping the remote runtime every 45 seconds so Colab never idles out.
            </div>
          </div>
          <Switch id="cg-autoping" checked={autoPing} onCheckedChange={onAutoPingChange} />
        </div>

        <Separator />

        {/* Idle auto-stop */}
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-0.5 min-w-0">
            <Label htmlFor="cg-idle-stop" className="text-sm font-medium cursor-pointer">
              Idle auto-stop
            </Label>
            <div className="text-xs text-muted-foreground">
              Automatically stop the GPU after sustained inactivity (GPU util &lt; 5%).
              {hasLiveSession && costGuard ? ` Currently idle: ${costGuard.idle_minutes.toFixed(1)} min.` : ""}
            </div>
          </div>
          <div className="flex items-center justify-between sm:justify-end gap-3 shrink-0">
            <div className="flex items-center gap-1.5">
              <Input
                aria-label="Idle auto-stop minutes"
                type="number"
                min={5}
                max={720}
                step={5}
                disabled={!idleStopEnabled}
                className="w-20 font-mono text-xs"
                value={idleStopMinutesText}
                onChange={(e) => onIdleStopMinutesChange(e.target.value)}
                onBlur={() => onIdleStopMinutesChange(String(clampNum(idleStopMinutesText, 30, 5, 720, true)))}
              />
              <span className="w-7 text-xs text-muted-foreground">min</span>
            </div>
            <Switch id="cg-idle-stop" checked={idleStopEnabled} onCheckedChange={onIdleStopEnabledChange} />
          </div>
        </div>

        <Separator />

        {/* Max session duration */}
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-0.5 min-w-0">
            <Label htmlFor="cg-max-hours" className="text-sm font-medium cursor-pointer">
              Max session duration
            </Label>
            <div className="text-xs text-muted-foreground">
              Stop the GPU automatically after this many hours (0 = unlimited).
              {hasLiveSession && costGuard ? ` Elapsed: ${costGuard.session_hours.toFixed(2)} hrs.` : ""}
            </div>
          </div>
          <div className="flex items-center justify-between sm:justify-end gap-3 shrink-0">
            <div className="flex items-center gap-1.5">
              <Input
                id="cg-max-hours"
                aria-label="Max session duration hours"
                type="number"
                min={0}
                max={24}
                step={0.5}
                className="w-20 font-mono text-xs"
                value={maxSessionHoursText}
                onChange={(e) => onMaxSessionHoursChange(e.target.value)}
                onBlur={() => onMaxSessionHoursChange(String(clampNum(maxSessionHoursText, 0, 0, 24)))}
              />
              <span className="w-7 text-xs text-muted-foreground">hrs</span>
            </div>
            {/* Spacer keeps numeric column aligned with toggled rows */}
            <span aria-hidden="true" className="hidden sm:inline-block w-9 shrink-0" />
          </div>
        </div>

        <Separator />

        {/* Per-session CU spend cap */}
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-0.5 min-w-0">
            <Label htmlFor="cg-cu-cap" className="text-sm font-medium cursor-pointer">
              Per-session CU spend cap
            </Label>
            <div className="text-xs text-muted-foreground">
              Stop the GPU if a single session spends this many Compute Units (0 = unlimited).
              {hasLiveSession && costGuard ? ` Session spend: ${costGuard.session_cu_spent.toFixed(2)} CU.` : ""}
            </div>
          </div>
          <div className="flex items-center justify-between sm:justify-end gap-3 shrink-0">
            <div className="flex items-center gap-1.5">
              <Input
                id="cg-cu-cap"
                aria-label="Per-session CU spend cap"
                type="number"
                min={0}
                max={1000}
                step={5}
                className="w-20 font-mono text-xs"
                value={maxSessionCuSpendText}
                onChange={(e) => onMaxSessionCuSpendChange(e.target.value)}
                onBlur={() => onMaxSessionCuSpendChange(String(clampNum(maxSessionCuSpendText, 0, 0, 1000)))}
              />
              <span className="w-7 text-xs text-muted-foreground">CU</span>
            </div>
            <span aria-hidden="true" className="hidden sm:inline-block w-9 shrink-0" />
          </div>
        </div>

        <Separator />

        {/* Stop GPU at low CU floor */}
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-0.5 min-w-0">
            <Label htmlFor="cg-cu-floor" className="text-sm font-medium cursor-pointer">
              Stop GPU at low Compute Unit floor
            </Label>
            <div className="text-xs text-muted-foreground">
              Automatically release the VM when remaining credits fall below threshold.
            </div>
          </div>
          <div className="flex items-center justify-between sm:justify-end gap-3 shrink-0">
            <div className="flex items-center gap-1.5">
              <Input
                aria-label="Minimum Compute Unit floor"
                type="number"
                min={0}
                max={100000}
                step={5}
                disabled={!autoStopFloor}
                className="w-20 font-mono text-xs"
                value={minCuFloorText}
                onChange={(e) => onMinCuFloorChange(e.target.value)}
                onBlur={() => onMinCuFloorChange(String(clampNum(minCuFloorText, 15, 0, 100000)))}
              />
              <span className="w-7 text-xs text-muted-foreground">CU</span>
            </div>
            <Switch id="cg-cu-floor" checked={autoStopFloor} onCheckedChange={onAutoStopFloorChange} />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
