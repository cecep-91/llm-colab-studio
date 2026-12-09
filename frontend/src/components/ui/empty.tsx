import * as React from "react";
import { cn } from "@/lib/utils";

export function Empty({
  icon: Icon,
  title,
  description,
  action,
  className,
}: {
  icon?: React.ComponentType<{ className?: string }>;
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border bg-muted/20 px-4 py-8 text-center",
        className
      )}
    >
      {Icon ? (
        <div className="flex size-9 items-center justify-center rounded-lg border border-border bg-card text-muted-foreground">
          <Icon className="size-4" />
        </div>
      ) : null}
      <div className="text-xs font-medium text-foreground">{title}</div>
      {description ? (
        <p className="max-w-sm text-xs text-muted-foreground leading-relaxed">{description}</p>
      ) : null}
      {action ? <div className="pt-1">{action}</div> : null}
    </div>
  );
}
