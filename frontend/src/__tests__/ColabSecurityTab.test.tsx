import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ColabSecurityTab } from "@/components/ColabSecurityTab";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSnapshot } from "./fixtures";

function renderSecurityTab(snapshot = createSnapshot()) {
  const onReload = vi.fn();
  const onToast = vi.fn();
  const view = render(
    <TooltipProvider>
      <ColabSecurityTab snapshot={snapshot} onReload={onReload} onToast={onToast} />
    </TooltipProvider>
  );
  return { ...view, onReload, onToast };
}

describe("ColabSecurityTab 3-step DISCONNECT gate and password change form", () => {
  it("enforces the 3-step DISCONNECT gate when an active GPU runtime is running", async () => {
    const base = createSnapshot();
    const activeSnapshot = createSnapshot({
      state: {
        ...base.state,
        sessions: [
          {
            name: "llm-studio-main",
            endpoint: "m-s-active-h100",
            hardware: "NVIDIA H100",
          },
        ],
        usage: {
          ...base.state.usage,
          active_assignments: 1,
          usage_rate_hr: 14.5,
        },
      },
    });

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          ok: true,
          disconnected: true,
          forced_with_active_runtimes: true,
        }),
        { status: 200 }
      )
    );

    const { onReload, onToast } = renderSecurityTab(activeSnapshot);

    // Open Disconnect dialog -> Step 1 & Step 2 shown
    fireEvent.click(screen.getByRole("button", { name: /^Disconnect$/i }));
    const dialog = screen.getByRole("alertdialog");
    expect(within(dialog).getByText(/Step 1 · Active Runtime Alert/i)).toBeInTheDocument();
    expect(within(dialog).getByText(/m-s-active-h100/i)).toBeInTheDocument();

    // Advance to Step 3 final gate
    fireEvent.click(screen.getByRole("button", { name: /Leave GPU Running & Force Disconnect/i }));
    expect(screen.getByText(/Step 3 · Final Confirmation Gate/i)).toBeInTheDocument();

    const forceBtn = screen.getByRole("button", { name: /^Force Disconnect$/i });
    expect(forceBtn).toBeDisabled();

    // Checking only checkbox is NOT enough
    const checkbox = screen.getByRole("checkbox");
    fireEvent.click(checkbox);
    expect(forceBtn).toBeDisabled();

    // Wrong case phrase is NOT enough
    const phraseInput = screen.getByPlaceholderText("DISCONNECT");
    fireEvent.change(phraseInput, { target: { value: "disconnect" } });
    expect(forceBtn).toBeDisabled();

    // Exact DISCONNECT unlocks Force Disconnect
    fireEvent.change(phraseInput, { target: { value: "DISCONNECT" } });
    expect(forceBtn).toBeEnabled();

    fireEvent.click(forceBtn);

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        "/api/colab-oauth/disconnect",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({
            force_keep_running: true,
            confirm_phrase: "DISCONNECT",
          }),
        })
      );
    });

    const headers = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers);
    expect(headers.get("X-Requested-With")).toBe("XMLHttpRequest");
    expect(onToast).toHaveBeenCalledWith(
      expect.stringContaining("Force-disconnected"),
      "warning"
    );
    expect(onReload).toHaveBeenCalled();
  });

  it("handles 409 ACTIVE_RUNTIME_RUNNING conflict and malformed disconnect responses cleanly", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          detail: "GPU runtime started in background.",
          code: "ACTIVE_RUNTIME_RUNNING",
          active_sessions: [{ name: "?", endpoint: "m-s-race" }],
          active_assignments: 1,
        }),
        { status: 409 }
      )
    );

    renderSecurityTab(createSnapshot());

    fireEvent.click(screen.getByRole("button", { name: /^Disconnect$/i }));
    fireEvent.click(screen.getByRole("button", { name: /Disconnect Account/i }));

    expect(await screen.findByText(/Active Colab GPU Runtime Detected/i)).toBeInTheDocument();
    expect(screen.getByText(/GPU runtime started in background\./i)).toBeInTheDocument();
    expect(screen.getByText(/m-s-race/i)).toBeInTheDocument();

    // Malformed ok:false 200 response surfaces an error instead of silently succeeding
    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: false }), { status: 200 })
    );
    fireEvent.click(screen.getByRole("button", { name: /Stop Active GPU\(s\) & Disconnect/i }));
    expect(
      await screen.findByText(/Unexpected response from server while disconnecting/i)
    ).toBeInTheDocument();
  });

  it("requires Current Password and submits { current_password, new_password } to /api/users/me/change-password", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: true }), { status: 200 })
    );

    const { onReload, onToast } = renderSecurityTab(createSnapshot());

    const currentPw = screen.getByLabelText(/^Current Password$/i) as HTMLInputElement;
    const newPw = screen.getByLabelText(/^New Password$/i) as HTMLInputElement;
    const confirmPw = screen.getByLabelText(/^Confirm New Password$/i) as HTMLInputElement;
    const submitBtn = screen.getByRole("button", { name: /Update Password/i });

    expect(currentPw).toHaveAttribute("autocomplete", "current-password");
    expect(submitBtn).toBeDisabled();

    // Filling only new + confirm without current password keeps submit disabled
    fireEvent.change(newPw, { target: { value: "NewStrongPass123!" } });
    fireEvent.change(confirmPw, { target: { value: "NewStrongPass123!" } });
    expect(submitBtn).toBeDisabled();

    // Adding current password unlocks submit
    fireEvent.change(currentPw, { target: { value: "OldAdminPass123!" } });
    expect(submitBtn).toBeEnabled();

    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        "/api/users/me/change-password",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({
            current_password: "OldAdminPass123!",
            new_password: "NewStrongPass123!",
          }),
        })
      );
    });

    const headers = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers);
    expect(headers.get("X-Requested-With")).toBe("XMLHttpRequest");
    expect(currentPw.value).toBe("");
    expect(newPw.value).toBe("");
    expect(confirmPw.value).toBe("");
    expect(onToast).toHaveBeenCalledWith(expect.stringContaining("updated"), "success");
    expect(onReload).toHaveBeenCalled();
  });
});
