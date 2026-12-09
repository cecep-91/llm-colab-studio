import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { OverviewTab } from "@/components/OverviewTab";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSnapshot } from "./fixtures";

function renderOverview(snapshot = createSnapshot()) {
  const callbacks = {
    onToggleAuto: vi.fn(),
    onRestartEngine: vi.fn(),
    onStopModel: vi.fn(),
    onStopInstance: vi.fn(),
    onRefresh: vi.fn(),
    onToast: vi.fn(),
  };
  const view = render(
    <TooltipProvider>
      <OverviewTab snapshot={snapshot} busyAction={null} {...callbacks} />
    </TooltipProvider>
  );
  return { ...view, callbacks };
}

describe("OverviewTab billing safety and UX fixes", () => {
  it("keeps Stop Instance, burn rate, runway, and uptime visible for untracked GPUs (name === '?')", () => {
    const base = createSnapshot();
    const snapshot = createSnapshot({
      state: {
        ...base.state,
        phase: "serving",
        sessions: [
          {
            name: "?",
            endpoint: "m-s-untracked-a100",
            hardware: "NVIDIA A100-SXM4-80GB",
            region: "us-central1",
          },
        ],
        usage: {
          balance_cu: 120.5,
          usage_rate_hr: 11.77,
          active_assignments: 1,
          estimated_hours_left: 10.2,
          rate_estimated: false,
        },
        remote: {
          ...base.state.remote,
          vllm_alive: true,
          vllm_ready: true,
          vm: { uptime_sec: 4500 },
        },
      },
    });

    renderOverview(snapshot);

    // Billing-critical Stop Instance button MUST be visible even when session name === "?"
    expect(screen.getByRole("button", { name: /Stop Instance/i })).toBeInTheDocument();
    // Subtle warning badge alerts the operator that the session is untracked
    expect(screen.getByText("Untracked GPU")).toBeInTheDocument();
    // Runway, burn rate, and uptime remain visible instead of falling back to Standby/Idle
    expect(screen.getByText("~10h")).toBeInTheDocument();
    expect(screen.getByText("11.77/hr")).toBeInTheDocument();
    expect(screen.getByText("1h 15m")).toBeInTheDocument();
  });

  it("escapes cURL snippets safely using JSON.stringify and POSIX single quotes", () => {
    const snapshot = createSnapshot({
      config: {
        served_model_name: `evil'$(id)"model`,
      },
    });

    renderOverview(snapshot);

    const curlTab = screen.getByRole("tab", { name: /cURL/i });
    fireEvent.mouseDown(curlTab);
    fireEvent.click(curlTab);

    const pre = document.querySelector("pre");
    expect(pre?.textContent).toContain(`curl 'http://localhost:8000/v1/chat/completions'`);
    // Single quote inside JSON payload is escaped via '\'' and double quote via \"
    expect(pre?.textContent).toContain(`"model": "evil'\\''$(id)\\"model"`);
  });

  it("unconditionally clears Quick Test results when config.model changes even while vllm_ready stays true", async () => {
    const base = createSnapshot();
    const readySnapA = createSnapshot({
      config: { model: "Qwen/Model-A" },
      state: {
        ...base.state,
        phase: "serving",
        sessions: [{ name: "llm-studio-main", endpoint: "ep-1", hardware: "A100" }],
        remote: { ...base.state.remote, vllm_alive: true, vllm_ready: true },
      },
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          reply: "Hello from Model A",
          reasoning: "",
          latency_ms: 120,
          model: "qwen3.8-27b",
          tokens_per_sec: 42.5,
          completion_tokens: 12,
        }),
        { status: 200 }
      )
    );

    const { rerender, callbacks } = renderOverview(readySnapA);

    const qtTab = screen.getByRole("tab", { name: /Quick Test/i });
    fireEvent.mouseDown(qtTab);
    fireEvent.click(qtTab);

    fireEvent.click(screen.getByRole("button", { name: /Send/i }));
    expect(await screen.findByText("Hello from Model A")).toBeInTheDocument();

    // Switch config.model while staying online (vllm_ready: true)
    const readySnapB = createSnapshot({
      config: { model: "Qwen/Model-B" },
      state: {
        ...readySnapA.state,
      },
    });
    rerender(
      <TooltipProvider>
        <OverviewTab snapshot={readySnapB} busyAction={null} {...callbacks} />
      </TooltipProvider>
    );

    await waitFor(() => {
      expect(screen.queryByText("Hello from Model A")).not.toBeInTheDocument();
    });
  });
});
