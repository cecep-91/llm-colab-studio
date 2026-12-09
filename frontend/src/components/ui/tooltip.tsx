import * as React from "react";
import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import { cn } from "@/lib/utils";

export const TooltipProvider = TooltipPrimitive.Provider;

export function ActionTooltip({
  content,
  children,
  side = "top",
  align = "center",
  wrap = false,
  fullWidth = false,
  className,
}: {
  content?: React.ReactNode;
  children: React.ReactElement;
  side?: "top" | "right" | "bottom" | "left";
  align?: "start" | "center" | "end";
  wrap?: boolean;
  fullWidth?: boolean;
  className?: string;
}) {
  if (!content) {
    return children;
  }
  return (
    <TooltipPrimitive.Root>
      <TooltipPrimitive.Trigger asChild>
        {wrap ? <span className={fullWidth ? "flex w-full" : "inline-flex"}>{children}</span> : children}
      </TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side={side}
          align={align}
          sideOffset={6}
          className={cn(
            "z-[70] max-w-xs rounded-lg border border-border bg-primary px-2.5 py-1.5 text-[11px] font-normal leading-snug text-primary-foreground shadow-lg select-none pointer-events-none",
            className
          )}
        >
          {content}
          <TooltipPrimitive.Arrow className="fill-primary" />
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
