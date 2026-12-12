import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { apiRequest } from "@/lib/api";
import { ModelScalingTab } from "@/components/ModelScalingTab";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSnapshot } from "@/__tests__/fixtures";

vi.mock("@/lib/api", () => ({
  apiRequest: vi.fn(async () => ({})),
  UnauthorizedError: class UnauthorizedError extends Error {},
}));

describe("ModelScalingTab", () => {
  it("uses manual HuggingFace repo input with Qwen/Qwen4-35B-A3B-FP8 default and no model recommendation cards", () => {
    const snapshot = createSnapshot({
      config: {
        engine: "vllm",
        model: "Qwen/Qwen4-35B-A3B-FP8",
        served_model_name: "qwen4-35b-a3b",
      },
    });

    render(
      <TooltipProvider>
        <ModelScalingTab
          snapshot={snapshot}
          onSaved={vi.fn()}
          onRestartEngine={vi.fn()}
          onToast={vi.fn()}
        />
      </TooltipProvider>
    );

    const repoInput = screen.getByLabelText("HuggingFace Repository (org/repo)") as HTMLInputElement;
    expect(repoInput.value).toBe("Qwen/Qwen4-35B-A3B-FP8");

    // Curated model recommendation cards must not be rendered
    expect(screen.queryByText("Curated Open-Weight Models")).not.toBeInTheDocument();
    expect(screen.queryByText("Curated GGUF Models")).not.toBeInTheDocument();

    // Typing a custom repo exposes the compact one-click reset to the single official default
    fireEvent.change(repoInput, { target: { value: "custom-org/my-model-fp8" } });
    expect(repoInput.value).toBe("custom-org/my-model-fp8");
    const resetBtn = screen.getByRole("button", { name: /Reset to default \(Qwen\/Qwen4-35B-A3B-FP8\)/i });
    fireEvent.click(resetBtn);
    expect(repoInput.value).toBe("Qwen/Qwen4-35B-A3B-FP8");

    // Switching to llama.cpp also does not render any GGUF recommendation card
    fireEvent.click(screen.getByRole("radio", { name: /llama\.cpp/i }));
    expect(screen.queryByText("Curated GGUF Models")).not.toBeInTheDocument();
    expect(screen.queryByText("Curated Open-Weight Models")).not.toBeInTheDocument();
  });

  it("treats clicking around and back to the saved values as no change", () => {
    const snapshot = createSnapshot({
      config: { engine: "vllm", model: "Qwen/Qwen4-35B-A3B-FP8", served_model_name: "qwen4-35b-a3b" },
    });
    const onDirtyChange = vi.fn();
    render(
      <TooltipProvider>
        <ModelScalingTab
          snapshot={snapshot}
          onSaved={vi.fn()}
          onRestartEngine={vi.fn()}
          onToast={vi.fn()}
          onDirtyChange={onDirtyChange}
        />
      </TooltipProvider>
    );
    const lastDirty = () => onDirtyChange.mock.calls.at(-1)?.[0];

    // Engine round trip, including GGUF engines whose switch side effects must not count as edits.
    for (const name of [/SGLang/, /llama\.cpp/, /PolyStrata/]) {
      fireEvent.click(screen.getByRole("radio", { name }));
      expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
      expect(lastDirty()).toBe(true);
    }
    fireEvent.click(screen.getByRole("radio", { name: /vLLM/ }));
    expect(screen.getByText("All changes saved")).toBeInTheDocument();
    expect(lastDirty()).toBe(false);

    // Text edit typed and then restored.
    const alias = screen.getByLabelText("Client-Facing Model Alias") as HTMLInputElement;
    fireEvent.change(alias, { target: { value: "something-else" } });
    expect(lastDirty()).toBe(true);
    fireEvent.change(alias, { target: { value: "qwen4-35b-a3b" } });
    expect(lastDirty()).toBe(false);
    expect(screen.queryByRole("button", { name: /Discard/i })).not.toBeInTheDocument();

    // A real change still counts.
    fireEvent.change(alias, { target: { value: "my-model" } });
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    expect(lastDirty()).toBe(true);
  });

  it("marks Verify Model on a repo with missing saved metadata as unsaved changes", async () => {
    const mockedApi = vi.mocked(apiRequest);
    mockedApi.mockResolvedValueOnce({
      inspection: {
        verified: true,
        exists: true,
        gated: false,
        model_id: "Qwen/Qwen4-35B-A3B-FP8",
        format: "safetensors",
        has_gguf: false,
        has_safetensors: true,
        recommended_engine: "vllm",
        detected_bits: 8,
        precision_label: "FP8",
        weights_gib: 35.6,
        has_multiple_quants: false,
        gguf_quants: [],
        mmproj_files: [],
        selected_gguf_quant: null,
        safetensors_variants: [],
        arch_known: true,
        arch_summary: null,
        kv_params: null,
        max_position_embeddings: 262144,
        warnings: [],
        error: null,
      },
      concurrency: {
        known: true,
        gpu_tier: "G4",
        by_gpu: { G4: 1, H100: 1, A100: 1 },
        recommended_seqs: 1,
      },
    });
    const snapshot = createSnapshot({
      config: { engine: "vllm", model: "Qwen/Qwen4-35B-A3B-FP8", model_meta: null },
    });
    const onDirtyChange = vi.fn();
    render(
      <TooltipProvider>
        <ModelScalingTab
          snapshot={snapshot}
          onSaved={vi.fn()}
          onRestartEngine={vi.fn()}
          onToast={vi.fn()}
          onDirtyChange={onDirtyChange}
        />
      </TooltipProvider>
    );

    fireEvent.click(screen.getByRole("button", { name: /Verify Model/i }));
    await waitFor(() => {
      expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    });
    expect(onDirtyChange.mock.calls.at(-1)?.[0]).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: /Discard/i }));
    expect(screen.getByText("All changes saved")).toBeInTheDocument();
    expect(onDirtyChange.mock.calls.at(-1)?.[0]).toBe(false);
  });

  it("ignores double-clicks on Save Configuration while in flight and locks Apply while deploying", async () => {
    const mockedApi = vi.mocked(apiRequest);
    mockedApi.mockClear();
    const pendingSave: { resolve: ((v: unknown) => void) | null } = { resolve: null };
    mockedApi.mockImplementation(
      (url: string) =>
        new Promise((resolve) => {
          if (url === "/api/config") {
            pendingSave.resolve = resolve;
          } else {
            resolve({});
          }
        })
    );
    const base = createSnapshot();
    const snapshot = createSnapshot({
      state: {
        ...base.state,
        account: { email: "colab@example.com" },
        gpu_availability: { ...base.state.gpu_availability, can_launch: true },
        sessions: [{ name: "llm-studio", endpoint: "m-s-qa", hardware: "G4" }],
      },
    });

    const { rerender } = render(
      <TooltipProvider>
        <ModelScalingTab
          snapshot={snapshot}
          deploying={false}
          onSaved={vi.fn()}
          onRestartEngine={vi.fn()}
          onToast={vi.fn()}
        />
      </TooltipProvider>
    );

    const saveBtn = screen.getByRole("button", { name: /Save Configuration/i });
    fireEvent.click(saveBtn);
    fireEvent.click(saveBtn);
    await waitFor(() => {
      const configCalls = mockedApi.mock.calls.filter(([url]) => url === "/api/config");
      expect(configCalls).toHaveLength(1);
    });
    pendingSave.resolve?.({});
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Save Configuration/i })).toBeEnabled();
    });

    rerender(
      <TooltipProvider>
        <ModelScalingTab
          snapshot={snapshot}
          deploying
          onSaved={vi.fn()}
          onRestartEngine={vi.fn()}
          onToast={vi.fn()}
        />
      </TooltipProvider>
    );
    expect(screen.getByRole("button", { name: /Applying\.\.\./i })).toBeDisabled();
  });
});
