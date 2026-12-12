import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TelemetryTab } from "@/components/TelemetryTab";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSnapshot } from "./fixtures";

describe("TelemetryTab Probe Now", () => {
  function renderTab(probing: boolean) {
    const base = createSnapshot();
    const snapshot = createSnapshot({
      state: { ...base.state, sessions: [{ name: "llm-studio", endpoint: "m-s-qa", hardware: "G4" }] },
    });
    render(
      <TooltipProvider>
        <TelemetryTab snapshot={snapshot} probing={probing} onProbe={vi.fn()} />
      </TooltipProvider>
    );
  }

  it("is enabled when idle with an active session", () => {
    renderTab(false);
    expect(screen.getByRole("button", { name: /Probe Now/i })).toBeEnabled();
  });

  it("disables and reports progress while a probe is still running", () => {
    renderTab(true);
    expect(screen.getByRole("button", { name: /Probing/i })).toBeDisabled();
  });
});
