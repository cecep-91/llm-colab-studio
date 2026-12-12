import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { ModelScalingTab } from "@/components/ModelScalingTab";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSnapshot } from "@/__tests__/fixtures";
import type { ModelInspection } from "@/types";

vi.mock("@/lib/api", () => ({
  apiRequest: vi.fn(async () => ({})),
  UnauthorizedError: class UnauthorizedError extends Error {},
}));

const MODEL = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF";
const meta: ModelInspection = {
  verified: true,
  exists: true,
  gated: false,
  model_id: MODEL,
  format: "gguf",
  has_gguf: true,
  has_safetensors: false,
  recommended_engine: "llama_cpp",
  detected_bits: 2,
  precision_label: "IQ2_XXS",
  weights_gib: 9.5,
  has_multiple_quants: true,
  gguf_quants: [
    { quant: "IQ2_XXS", filename: "a-IQ2_XXS-00001-of-00002.gguf", primary_file: "a-IQ2_XXS-00001-of-00002.gguf", shard_count: 2, size_gib: 9.5, bits_per_weight: 2.1 },
    { quant: "Q4_K_M", filename: "a-Q4_K_M.gguf", primary_file: "a-Q4_K_M.gguf", shard_count: 1, size_gib: 20, bits_per_weight: 4.8 },
  ],
  mmproj_files: ["mmproj-F16.gguf"],
  selected_gguf_quant: "IQ2_XXS",
  safetensors_variants: [],
  arch_known: true,
  arch_summary: null,
  kv_params: null,
  max_position_embeddings: 262144,
  warnings: [],
  error: null,
};

function setup() {
  const snapshot = createSnapshot({
    config: {
      engine: "polystrata",
      model: MODEL,
      gguf_file: "a-IQ2_XXS-00001-of-00002.gguf",
      gguf_quant: "IQ2_XXS",
      served_model_name: "qwen3.8-27b",
      gpu_chain: ["T4"],
      max_model_len: 65536,
      max_num_seqs: 1,
      auto_concurrency: true,
      model_meta: meta,
    },
    concurrency: { gpu_tier: "T4", by_gpu: { G4: 1, H100: 1, A100: 1, L4: 1, T4: 1 }, recommended_seqs: 1 },
  });
  const onDirtyChange = vi.fn();
  render(
    <TooltipProvider>
      <ModelScalingTab snapshot={snapshot} onSaved={vi.fn()} onRestartEngine={vi.fn()} onToast={vi.fn()} onDirtyChange={onDirtyChange} />
    </TooltipProvider>
  );
  return () => onDirtyChange.mock.calls.at(-1)?.[0] ?? false;
}

const radio = (name: RegExp) => fireEvent.click(screen.getByRole("radio", { name }));
const toggle = (label: RegExp | string) => fireEvent.click(screen.getByRole("switch", { name: label }));

// Each entry: [name, change, revert-by-hand]
const roundTrips: Array<[string, () => void, () => void]> = [
  ["engine via vLLM", () => radio(/^vLLM/), () => radio(/^PolyStrata/)],
  ["engine via SGLang", () => radio(/^SGLang/), () => radio(/^PolyStrata/)],
  ["engine via llama.cpp", () => radio(/^llama\.cpp/), () => radio(/^PolyStrata/)],
  ["engine via vLLM then llama.cpp", () => { radio(/^vLLM/); radio(/^llama\.cpp/); }, () => radio(/^PolyStrata/)],
  ["context length", () => radio(/32K context window/), () => radio(/64K context window/)],
  ["vision", () => toggle(/Image Input/), () => toggle(/Image Input/)],
  ["extra GPU tier", () => toggle("Assign L4 GPU"), () => toggle("Assign L4 GPU")],
  ["auto concurrency", () => toggle(/Concurrent users/), () => toggle(/Concurrent users/)],
  ["idle auto-stop", () => toggle(/Idle auto-stop/), () => toggle(/Idle auto-stop/)],
  ["keep-alive", () => toggle(/Keep-alive heartbeat/), () => toggle(/Keep-alive heartbeat/)],
  [
    "max session hours",
    () => fireEvent.change(screen.getByLabelText(/Max session duration/), { target: { value: "2" } }),
    () => fireEvent.change(screen.getByLabelText(/Max session duration/), { target: { value: "0" } }),
  ],
];

describe("ModelScalingTab dirty state on a PolyStrata / T4 config", () => {
  it.each(roundTrips)("reverting %s by hand clears the unsaved state", (_name, change, revert) => {
    const lastDirty = setup();
    change();
    expect(lastDirty()).toBe(true);
    revert();
    expect(lastDirty()).toBe(false);
  });

  it("several changes reverted one by one end clean", () => {
    const lastDirty = setup();
    for (const [, change] of roundTrips) change();
    expect(lastDirty()).toBe(true);
    for (const [, , revert] of [...roundTrips].reverse()) revert();
    expect(lastDirty()).toBe(false);
  });

  it("unticking and re-ticking a GPU restores its saved priority slot", () => {
    const snapshot = createSnapshot({ config: { engine: "vllm", gpu_chain: ["G4", "H100", "A100"] } });
    const onDirtyChange = vi.fn();
    render(
      <TooltipProvider>
        <ModelScalingTab snapshot={snapshot} onSaved={vi.fn()} onRestartEngine={vi.fn()} onToast={vi.fn()} onDirtyChange={onDirtyChange} />
      </TooltipProvider>
    );
    toggle("Assign H100 GPU");
    toggle("Assign G4 GPU");
    expect(onDirtyChange.mock.calls.at(-1)?.[0]).toBe(true);
    toggle("Assign H100 GPU");
    toggle("Assign G4 GPU");
    expect(onDirtyChange.mock.calls.at(-1)?.[0]).toBe(false);
  });
});
