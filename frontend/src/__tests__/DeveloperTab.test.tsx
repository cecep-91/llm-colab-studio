import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { appendTerminalChunk, DeveloperTab } from "@/components/DeveloperTab";
import { createSnapshot } from "./fixtures";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("appendTerminalChunk", () => {
  it("strips ANSI escape sequences and overwrites lines on bare carriage return", () => {
    let lines = [""];
    lines = appendTerminalChunk(lines, "\x1b[32mDownloading 10%\x1b[0m\rDownloading 55%\rDownloading 100%\r\nDone!\r\n");
    expect(lines).toEqual(["Downloading 100%", "Done!", ""]);
  });

  it("handles backspaces and caps total retained lines", () => {
    const edited = appendTerminalChunk(["abc"], "\b\bd");
    expect(edited).toEqual(["ad"]);

    const bulk = Array.from({ length: 700 }, (_, i) => `line-${i}`).join("\n");
    const capped = appendTerminalChunk([""], bulk);
    expect(capped.length).toBe(600);
    expect(capped[0]).toBe("line-100");
    expect(capped[599]).toBe("line-699");
  });
});

describe("DeveloperTab", () => {
  it("loads /api/dev/state, displays live processes and trace, and toggles bootstrap vs engine logs", async () => {
    const mockDev = {
      ts: 1700000100,
      phase: "loading_model",
      engine: "polystrata",
      model: "unsloth/GLM-5.3-Flash-GGUF",
      gguf_file: "UD-IQ2_XXS.gguf",
      served_model_name: "glm5",
      session_name: "llm-studio-main",
      session: null,
      tunnel: { running: false, local_url: null, bind_hosts: [], pid: null },
      keepalive: { last_ping_ts: 1700000098, ping_count: 4, latency_ms: 420, status: "healthy" },
      last_error: null,
      consecutive_deploy_failures: 0,
      launch_command: "polystrata-server --hf-repo unsloth/GLM-5.3-Flash-GGUF --alias glm5 --max-context 131072 --parallel 1",
      gpu: null,
      vm: { cpu_count: 12, load_1m: 1.5, ram_used_gib: 14, ram_total_gib: 167, disk_used_gib: 42, disk_total_gib: 236, uptime_sec: 300 },
      vllm_alive: true,
      vllm_ready: false,
      vllm_pid: 9012,
      vllm_cmdline: "python3 /content/.polystrata-bootstrap.py /content/.polystrata-bootstrap.json",
      models: [],
      heartbeat_ts: 1700000098,
      log_tail: "[bootstrap] Downloading GGUF weights (42%)",
      log_size_bytes: 2048,
      engine_log_tail: "[strata] loaded 2470 experts into VRAM",
      engine_log_size_bytes: 512,
      active_processes: [
        { pid: 9012, cpu_pct: 48.2, rss_mib: 612.0, elapsed: "01:12", cmd: "python3 /content/.polystrata-bootstrap.py" },
      ],
      workspace: {
        entries: [{ name: "vllm.log", type: "file", size_mib: 0.02 }],
        models: [{ name: "unsloth_GLM-5.3-Flash-GGUF", size_gib: 41.2 }],
        venvs: { vllm: false, sglang: false, polystrata: true },
      },
      events: [{ time: "14:40:01", level: "info", msg: "PolyStrata launched" }],
      cli_trace: [
        { ts: 1700000095, time: "14:40:00", cmd: "colab exec -s llm-studio-main --timeout 90", returncode: 0, duration_ms: 1450, status: "ok", detail: "LAUNCHED_PID:9012" },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(mockDev), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    const snapshot = createSnapshot();
    render(<DeveloperTab snapshot={snapshot} onProbe={() => {}} />);

    await waitFor(() => {
      expect(screen.getByTestId("dev-raw-log").textContent).toContain("Downloading GGUF weights (42%)");
    });
    expect(screen.getByText("PID 9012")).toBeInTheDocument();
    expect(screen.getByText("unsloth_GLM-5.3-Flash-GGUF")).toBeInTheDocument();
    expect(screen.getByText("LAUNCHED_PID:9012")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "polystrata-engine.log" }));
    expect(screen.getByTestId("dev-raw-log").textContent).toContain("loaded 2470 experts into VRAM");

    // No active VM session -> Connect SSH button disabled
    expect(screen.getByRole("button", { name: /Connect SSH/i })).toBeDisabled();
  });
});
