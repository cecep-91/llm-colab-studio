import * as React from "react";
import { cn } from "@/lib/utils";

/**
 * Row of KPI tiles. On wide hover-capable screens the hovered / keyboard-focused tile widens and slides its
 * details in from the right while the other tiles in the same row make room. Height never changes, so nothing
 * outside the row moves or gets covered. On touch / narrow screens details stay stacked under the headline.
 * Pure CSS (index.css `.focus-row`, `.focus-tile*`): no JS hover state, so no reflow feedback loops.
 */
export function FocusTileRow({ className, ...props }: React.HTMLAttributes<HTMLDivElement> & { "data-kpi-row"?: string }) {
  return <div className={cn("focus-row", className)} {...props} />;
}

export function FocusTile({
  label,
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement> & { label: string; "data-tile"?: string }) {
  return (
    <div
      tabIndex={0}
      role="group"
      aria-label={`${label} details`}
      className={cn("focus-tile min-w-0 rounded-xl focus-visible:outline-none", className)}
      {...props}
    >
      <div className="focus-tile-panel rounded-xl border border-border bg-card px-4 py-3">{children}</div>
    </div>
  );
}

export function FocusTileDetails({ className, children }: { className?: string; children: React.ReactNode }) {
  return (
    <div className="focus-tile-details">
      <div className={cn("min-w-0", className)}>{children}</div>
    </div>
  );
}
