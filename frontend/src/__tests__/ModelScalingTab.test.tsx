import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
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
});
