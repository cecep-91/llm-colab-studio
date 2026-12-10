import { describe, expect, it } from "vitest";
import {
  DEFAULT_EXTRA_LLAMA_ARGS,
  DEFAULT_EXTRA_SGLANG_ARGS,
  DEFAULT_EXTRA_VLLM_ARGS,
  DEFAULT_MODEL_ID,
  DEFAULT_SERVED_MODEL_NAME,
  buildGeneratedCommand,
  formatFlagConstraint,
  formatTpsRange,
  getExtraFlagValue,
  hasExtraBoolFlag,
  updateExtraBoolFlag,
  updateExtraValueFlag,
} from "@/lib/launchArgs";

describe("launchArgs parsing and mutation", () => {
  it("extracts values and bool flags from vLLM and SGLang extra args", () => {
    expect(DEFAULT_MODEL_ID).toBe("Qwen/Qwen4-35B-A3B-FP8");
    expect(DEFAULT_SERVED_MODEL_NAME).toBe("qwen4-35b-a3b");
    expect(getExtraFlagValue("vllm", DEFAULT_EXTRA_VLLM_ARGS, "--gpu-memory-utilization")).toBe("0.90");
    expect(getExtraFlagValue("vllm", DEFAULT_EXTRA_VLLM_ARGS, "--tool-call-parser")).toBe("qwen4");
    expect(getExtraFlagValue("vllm", DEFAULT_EXTRA_VLLM_ARGS, "--reasoning-parser")).toBe("qwen4");
    expect(hasExtraBoolFlag("vllm", DEFAULT_EXTRA_VLLM_ARGS, "--enable-chunked-prefill")).toBe(true);
    expect(hasExtraBoolFlag("vllm", DEFAULT_EXTRA_VLLM_ARGS, "--trust-remote-code")).toBe(true);

    expect(getExtraFlagValue("sglang", DEFAULT_EXTRA_SGLANG_ARGS, "--mem-fraction-static")).toBe("0.88");
    expect(getExtraFlagValue("sglang", DEFAULT_EXTRA_SGLANG_ARGS, "--tool-call-parser")).toBe("qwen4");
    expect(getExtraFlagValue("sglang", "--kv-cache-dtype=fp8_e4m3", "--kv-cache-dtype")).toBe("fp8_e4m3");
  });

  it("canonicalizes llama.cpp short aliases (-ngl, -fa, -ctk, -ctv, -cb, -t)", () => {
    const raw = "-ngl 48 -fa auto -ctk q4_0 -ctv q8_0 -cb -t 8";
    expect(getExtraFlagValue("llama_cpp", raw, "--n-gpu-layers")).toBe("48");
    expect(getExtraFlagValue("llama_cpp", raw, "--flash-attn")).toBe("auto");
    expect(getExtraFlagValue("llama_cpp", raw, "--cache-type-k")).toBe("q4_0");
    expect(getExtraFlagValue("llama_cpp", raw, "--cache-type-v")).toBe("q8_0");
    expect(getExtraFlagValue("llama_cpp", raw, "--threads")).toBe("8");
    expect(hasExtraBoolFlag("llama_cpp", raw, "--cont-batching")).toBe(true);

    // Updating a canonical flag replaces the aliased token cleanly
    const updated = updateExtraValueFlag("llama_cpp", raw, "--n-gpu-layers", "999");
    expect(updated).not.toContain("-ngl");
    expect(getExtraFlagValue("llama_cpp", updated, "--n-gpu-layers")).toBe("999");
  });

  it("handles negative numeric flag values and removes blank values", () => {
    const neg = "--n-gpu-layers -1 --jinja";
    expect(getExtraFlagValue("llama_cpp", neg, "--n-gpu-layers")).toBe("-1");
    expect(hasExtraBoolFlag("llama_cpp", neg, "--jinja")).toBe(true);

    const removed = updateExtraValueFlag("llama_cpp", DEFAULT_EXTRA_LLAMA_ARGS, "--cache-type-k", "   ");
    expect(getExtraFlagValue("llama_cpp", removed, "--cache-type-k")).toBe("");
    expect(removed).not.toContain("--cache-type-k");
  });

  it("toggles bool flags and clears opposite flags", () => {
    const disabled = updateExtraBoolFlag(
      "vllm",
      "--enable-chunked-prefill --gpu-memory-utilization 0.92",
      "--no-enable-chunked-prefill",
      true,
      "--enable-chunked-prefill"
    );
    expect(hasExtraBoolFlag("vllm", disabled, "--no-enable-chunked-prefill")).toBe(true);
    expect(hasExtraBoolFlag("vllm", disabled, "--enable-chunked-prefill")).toBe(false);

    const reEnabled = updateExtraBoolFlag(
      "vllm",
      disabled,
      "--enable-chunked-prefill",
      true,
      "--no-enable-chunked-prefill"
    );
    expect(hasExtraBoolFlag("vllm", reEnabled, "--enable-chunked-prefill")).toBe(true);
    expect(hasExtraBoolFlag("vllm", reEnabled, "--no-enable-chunked-prefill")).toBe(false);
  });
});

describe("buildGeneratedCommand", () => {
  it("generates vLLM commands and overrides conflicting RAM offload flags", () => {
    const cmd = buildGeneratedCommand({
      engine: "vllm",
      model: "Qwen/Qwen3-27B-FP8",
      ggufFile: "",
      servedName: "qwen3-prod",
      maxLen: 32768,
      seqs: 8,
      extraArgs: "--gpu-memory-utilization 0.92 --cpu-offload-gb 4",
      ramOffloadFlag: "--cpu-offload-gb 12",
    });
    expect(cmd).toBe(
      "vllm serve Qwen/Qwen3-27B-FP8 --served-model-name qwen3-prod --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.92 --cpu-offload-gb 12"
    );
  });

  it("generates SGLang commands cleanly", () => {
    const cmd = buildGeneratedCommand({
      engine: "sglang",
      model: "Qwen/Qwen3-27B-FP8",
      ggufFile: "",
      servedName: "qwen3-sg",
      maxLen: 65536,
      seqs: 4,
      extraArgs: "--mem-fraction-static 0.88",
      ramOffloadFlag: null,
    });
    expect(cmd).toBe(
      "python3 -m sglang.launch_server --model-path Qwen/Qwen3-27B-FP8 --served-model-name qwen3-sg --context-length 65536 --max-running-requests 4 --mem-fraction-static 0.88"
    );
  });

  it("generates llama.cpp commands with shared total --ctx-size capped at 1048576 and canonicalized -ngl override", () => {
    const cmd = buildGeneratedCommand({
      engine: "llama_cpp",
      model: "bartowski/NousResearch_Arete-27B-GGUF",
      ggufFile: "Arete-27B-Q4_K_M.gguf",
      servedName: "arete-27b",
      maxLen: 32768,
      seqs: 4,
      extraArgs: "--flash-attn on --n-gpu-layers 999",
      ramOffloadFlag: "-ngl 42",
    });
    expect(cmd).toBe(
      "llama-server --hf-repo bartowski/NousResearch_Arete-27B-GGUF --hf-file Arete-27B-Q4_K_M.gguf --alias arete-27b --ctx-size 131072 --parallel 4 --flash-attn on --n-gpu-layers 42"
    );

    const capped = buildGeneratedCommand({
      engine: "llama_cpp",
      model: "org/model-gguf",
      ggufFile: "",
      servedName: "m1",
      maxLen: 262144,
      seqs: 8,
      extraArgs: "",
      ramOffloadFlag: null,
    });
    expect(capped).toContain("--ctx-size 1048576 --parallel 8");
  });

  it("generates PolyStrata commands with expert-tier offload flags", () => {
    const cmd = buildGeneratedCommand({
      engine: "polystrata",
      model: "unsloth/Qwen3.6-35B-A3B-GGUF",
      ggufFile: "Qwen3.6-35B-A3B-Q4_K_M.gguf",
      servedName: "qwen36-poly",
      maxLen: 32768,
      seqs: 4,
      extraArgs: "--kv q8_0 --basinkv --ram-experts-mib 8192",
      ramOffloadFlag: "--ram-experts-mib 16384",
    });
    expect(cmd).toBe(
      "polystrata-server --hf-repo unsloth/Qwen3.6-35B-A3B-GGUF --hf-file Qwen3.6-35B-A3B-Q4_K_M.gguf --alias qwen36-poly --max-context 32768 --parallel 4 --kv q8_0 --basinkv --ram-experts-mib 16384"
    );
  });

  it("formats TPS ranges and flag constraints", () => {
    expect(formatTpsRange(4.26, 8.94)).toBe("~4.3–8.9 tok/s");
    expect(formatTpsRange(24.4, 38.6)).toBe("~24–39 tok/s");
    expect(
      formatFlagConstraint({
        flag: "--gpu-memory-utilization",
        aliases: [],
        type: "float",
        min: 0.5,
        max: 0.98,
        choices: null,
        managed: false,
        description: "",
      })
    ).toBe("float 0.5..0.98");
    expect(
      formatFlagConstraint({
        flag: "--flash-attn",
        aliases: ["-fa"],
        type: "enum",
        min: null,
        max: null,
        choices: ["on", "auto", "off"],
        managed: false,
        description: "",
      })
    ).toBe("on | auto | off");
  });
});
