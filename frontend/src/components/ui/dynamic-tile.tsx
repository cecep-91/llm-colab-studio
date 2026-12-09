import * as React from "react";
import { cn } from "@/lib/utils";

export interface DynamicTileBindProps {
  "data-tile-state": "idle" | "expanded" | "compressed";
  onPointerEnter: (e: React.PointerEvent<HTMLElement>) => void;
  onPointerMove: (e: React.PointerEvent<HTMLElement>) => void;
  onFocus: () => void;
}

/**
 * Vibration-free horizontal dynamic tiling row powered by deterministic CSS Grid `fr` track
 * interpolation plus switch-origin hysteresis (ignores synthetic boundary-slide re-entry when
 * a tile expands under a stationary cursor, while handing off immediately on real pointer motion).
 */
export function DynamicTileRow({
  count,
  expandedWeight = 1.55,
  compressedWeight = 0.85,
  className,
  role,
  "aria-label": ariaLabel,
  "data-dynamic-tiles": dataTag,
  children,
}: {
  count: number;
  expandedWeight?: number;
  compressedWeight?: number;
  className?: string;
  role?: string;
  "aria-label"?: string;
  "data-dynamic-tiles"?: string;
  children: (
    activeIdx: number | null,
    getTileProps: (idx: number) => DynamicTileBindProps
  ) => React.ReactNode;
}) {
  const [activeIdx, setActiveIdx] = React.useState<number | null>(null);
  const switchPointerRef = React.useRef<{ x: number; y: number } | null>(null);

  const cols = React.useMemo(() => {
    const safeCount = Math.max(1, count);
    return Array.from({ length: safeCount }, (_, i) => {
      if (activeIdx === null || activeIdx >= safeCount) return "1fr";
      return i === activeIdx ? `${expandedWeight}fr` : `${compressedWeight}fr`;
    }).join(" ");
  }, [count, activeIdx, expandedWeight, compressedWeight]);

  const tryActivate = React.useCallback(
    (idx: number, e: React.PointerEvent<HTMLElement>) => {
      if (activeIdx === idx) return;
      const origin = switchPointerRef.current;
      const movedEnough = !origin || Math.hypot(e.clientX - origin.x, e.clientY - origin.y) >= 6;
      if (activeIdx !== null && !movedEnough) {
        return;
      }
      switchPointerRef.current = { x: e.clientX, y: e.clientY };
      setActiveIdx(idx);
    },
    [activeIdx]
  );

  const getTileProps = React.useCallback(
    (idx: number): DynamicTileBindProps => ({
      "data-tile-state": activeIdx === null ? "idle" : activeIdx === idx ? "expanded" : "compressed",
      onPointerEnter: (e) => tryActivate(idx, e),
      onPointerMove: (e) => tryActivate(idx, e),
      onFocus: () => setActiveIdx(idx),
    }),
    [activeIdx, tryActivate]
  );

  return (
    <div
      role={role}
      aria-label={ariaLabel}
      data-dynamic-tiles={dataTag}
      data-tile-count={count}
      className={cn("dtile-grid", className)}
      style={{ ["--dtile-cols" as string]: cols }}
      onPointerLeave={() => {
        setActiveIdx(null);
        switchPointerRef.current = null;
      }}
      onBlurCapture={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setActiveIdx(null);
        }
      }}
    >
      {children(activeIdx, getTileProps)}
    </div>
  );
}
