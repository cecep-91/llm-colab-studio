import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { apiRequest } from "@/lib/api";
import { createSnapshot } from "./fixtures";

function mockStateFetch(snapshot = createSnapshot()) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url === "/api/state") {
      return new Response(JSON.stringify(snapshot), { status: 200 });
    }
    if (url === "/api/concurrency/preview") {
      return new Response(JSON.stringify(snapshot.concurrency), { status: 200 });
    }
    if (url === "/api/auth/logout") {
      return new Response(null, { status: 204 });
    }
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  });
}

describe("App unsaved-changes guard, auth transition, stale banner, and ErrorBoundary", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("guards tab navigation, sign-out, and beforeunload when Model & Scaling has unsaved edits", async () => {
    mockStateFetch(createSnapshot());
    render(<App />);

    // Wait for authenticated shell
    const scalingNav = await screen.findByRole("button", { name: /Model & Scaling/i });
    fireEvent.click(scalingNav);

    // Wait for lazy ModelScalingTab to mount
    const aliasInput = await screen.findByLabelText(/Client-Facing Model Alias/i);
    fireEvent.change(aliasInput, { target: { value: "qwen3-edited" } });

    // beforeunload calls preventDefault when dirty
    const unloadEvent = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(unloadEvent);
    expect(unloadEvent.defaultPrevented).toBe(true);

    // Clicking Overview triggers Discard Unsaved Changes AlertDialog
    fireEvent.click(screen.getByRole("button", { name: /^Overview$/i }));
    expect(await screen.findByText(/Discard unsaved configuration changes\?/i)).toBeInTheDocument();

    // Choosing Keep Editing stays on Model & Scaling
    fireEvent.click(screen.getByRole("button", { name: /Keep Editing/i }));
    expect(screen.getByLabelText(/Client-Facing Model Alias/i)).toBeInTheDocument();

    // Clicking Sign Out when dirty (even with NO active GPU!) opens Sign Out confirmation
    const signOutButtons = screen.getAllByRole("button", { name: /^Sign out$/i });
    fireEvent.click(signOutButtons[0]);
    expect(
      await screen.findByText(/Sign out with unsaved configuration changes\?/i)
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Cancel$/i }));

    // Switching tabs and clicking Discard & Switch navigates away cleanly
    fireEvent.click(screen.getByRole("button", { name: /^Overview$/i }));
    fireEvent.click(await screen.findByRole("button", { name: /Discard & Switch/i }));
    expect(await screen.findByText(/Client Integration/i)).toBeInTheDocument();
  });

  it("immediately transitions to LoginScreen when ANY apiRequest receives 401", async () => {
    const fetchSpy = mockStateFetch(createSnapshot());
    render(<App />);

    expect(await screen.findByText(/Client Integration/i)).toBeInTheDocument();

    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Expired" }), { status: 401 })
    );

    await act(async () => {
      await expect(apiRequest("/api/ping", { method: "POST" })).rejects.toThrow();
    });

    expect(await screen.findByText(/Administrator Access/i)).toBeInTheDocument();
  });

  it("renders a non-blocking stale-connection Alert banner when polling fails while authenticated", async () => {
    let callCount = 0;
    const snapshot = createSnapshot();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/state") {
        callCount += 1;
        if (callCount === 1) {
          return new Response(JSON.stringify(snapshot), { status: 200 });
        }
        return new Response("<html>503 Service Unavailable</html>", { status: 503 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    render(<App />);
    expect(await screen.findByText(/Client Integration/i)).toBeInTheDocument();

    // Trigger immediate poll via visibilitychange back to visible
    Object.defineProperty(document, "hidden", { configurable: true, value: false });
    document.dispatchEvent(new Event("visibilitychange"));

    expect(
      await screen.findByText(/Connection Interrupted — Showing Last Synced State/i)
    ).toBeInTheDocument();
    // Dashboard workspace stays rendered (non-blocking)
    expect(screen.getByText(/Client Integration/i)).toBeInTheDocument();
  });

  it("recovers from render errors via ErrorBoundary Reset View", async () => {
    const consoleErr = vi.spyOn(console, "error").mockImplementation(() => {});
    let shouldCrash = true;

    function FlakyPanel() {
      if (shouldCrash) {
        throw new Error("Simulated panel failure");
      }
      return <div>Panel Recovered</div>;
    }

    render(
      <ErrorBoundary fallbackTitle="Panel Error">
        <FlakyPanel />
      </ErrorBoundary>
    );

    expect(screen.getByText("Panel Error")).toBeInTheDocument();
    expect(screen.getByText("Simulated panel failure")).toBeInTheDocument();

    shouldCrash = false;
    fireEvent.click(screen.getByRole("button", { name: /Reset View/i }));

    await waitFor(() => {
      expect(screen.getByText("Panel Recovered")).toBeInTheDocument();
    });
    consoleErr.mockRestore();
  });

  it("posts explicit session_name target to /api/stop-session for untracked/mismatched GPUs", async () => {
    const base = createSnapshot();
    const untrackedSnap = createSnapshot({
      state: {
        ...base.state,
        phase: "serving",
        sessions: [
          {
            name: "?",
            endpoint: "m-s-untracked-a100",
            hardware: "NVIDIA A100",
          },
        ],
        remote: { ...base.state.remote, vllm_alive: true, vllm_ready: true },
      },
    });
    const fetchSpy = mockStateFetch(untrackedSnap);
    render(<App />);

    const stopTrigger = await screen.findByRole("button", { name: /Stop Instance/i });
    fireEvent.click(stopTrigger);
    const confirmStop = await screen.findByRole("button", { name: /Stop & Release GPU/i });
    fireEvent.click(confirmStop);

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        "/api/stop-session",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({ session_name: "m-s-untracked-a100" }),
        })
      );
    });
  });
});
