import React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ErrorBoundaryProps {
  children: React.ReactNode;
  fallbackTitle?: string;
  resetKey?: string | number;
  fullScreen?: boolean;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: "" };
  }

  static getDerivedStateFromError(error: unknown): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error instanceof Error ? error.message : "An unexpected rendering error occurred.",
    };
  }

  componentDidCatch(error: unknown, errorInfo: React.ErrorInfo): void {
    console.error("[ErrorBoundary]", error, errorInfo);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: "" });
    }
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: "" });
    this.props.onReset?.();
  };

  private handleReload = () => {
    window.location.reload();
  };

  render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    const card = (
      <div
        role="alert"
        className="w-full max-w-md rounded-xl border border-danger-border bg-card-elevated p-6 text-foreground shadow-sm flex flex-col gap-3"
      >
        <div className="flex items-center gap-2 text-sm font-semibold">
          <AlertTriangle className="size-4 shrink-0 text-danger" />
          <span>{this.props.fallbackTitle || "Something went wrong"}</span>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed break-words">
          {this.state.errorMessage || "An unexpected interface error occurred in this view."}
        </p>
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <Button type="button" size="sm" variant="secondary" onClick={this.handleReset}>
            <RotateCcw className="size-3.5" />
            Reset View
          </Button>
          <Button type="button" size="sm" onClick={this.handleReload}>
            Reload Page
          </Button>
        </div>
      </div>
    );

    if (this.props.fullScreen) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background px-4 py-12">
          {card}
        </div>
      );
    }

    return <div className="flex items-center justify-center py-12">{card}</div>;
  }
}
