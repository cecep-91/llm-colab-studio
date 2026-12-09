import { describe, expect, it, vi } from "vitest";
import { inferToastVariant } from "@/App";
import { isValidGoogleOAuthUrl } from "@/components/ColabOAuthDialog";
import { hasActiveSession, posixSingleQuote, resolveStopSessionTarget } from "@/lib/format";
import { safeGetStorage, safeSetStorage } from "@/lib/storage";
import { createSnapshot } from "./fixtures";

describe("inferToastVariant", () => {
  it("evaluates warning/error before success and never matches 'disconnected' as 'connected'", () => {
    expect(inferToastVariant("Disconnected Google Colab account.")).toBe("warning");
    expect(
      inferToastVariant("Force-disconnected Google Colab account (active GPU runtime left billing).")
    ).toBe("warning");
    expect(
      inferToastVariant("Stopped active GPU runtime(s) and disconnected Google Colab account.")
    ).toBe("warning");
    expect(inferToastVariant("Discarded unsaved configuration changes.")).toBe("warning");
    expect(inferToastVariant("Auto-provisioner paused.")).toBe("warning");

    expect(inferToastVariant("Connected Google Colab account (user@gmail.com).")).toBe("success");
    expect(inferToastVariant("Saved settings (vLLM).")).toBe("success");
    expect(inferToastVariant("Copied Base URL")).toBe("success");
    expect(inferToastVariant("Verified GGUF repository (4 quants detected).")).toBe("success");

    expect(inferToastVariant("Failed to disconnect Google Colab account (500).")).toBe("error");
    expect(inferToastVariant("Could not copy Base URL.")).toBe("error");
    expect(inferToastVariant("Passwords do not match.")).toBe("error");
    expect(inferToastVariant("Launch command rejected by security allowlist.")).toBe("error");

    expect(inferToastVariant("Refreshed Colab status.")).toBe("info");
  });
});

describe("isValidGoogleOAuthUrl", () => {
  it("accepts genuine Google OAuth2 authorization URLs and rejects traversal or spoofed hosts", () => {
    expect(
      isValidGoogleOAuthUrl(
        "https://accounts.google.com/o/oauth2/v2/auth?client_id=123&response_type=code"
      )
    ).toBe(true);
    expect(isValidGoogleOAuthUrl("https://accounts.google.com/o/oauth2/auth")).toBe(true);

    expect(isValidGoogleOAuthUrl("http://accounts.google.com/o/oauth2/v2/auth")).toBe(false);
    expect(isValidGoogleOAuthUrl("https://accounts.google.com/o/oauth2/../../evil")).toBe(false);
    expect(isValidGoogleOAuthUrl("https://accounts.google.com.evil.example/o/oauth2/auth")).toBe(
      false
    );
    expect(isValidGoogleOAuthUrl("https://user@accounts.google.com/o/oauth2/auth")).toBe(false);
    expect(isValidGoogleOAuthUrl("https://accounts.google.com:8443/o/oauth2/auth")).toBe(false);
    expect(isValidGoogleOAuthUrl("javascript:alert(1)")).toBe(false);
    expect(isValidGoogleOAuthUrl(null)).toBe(false);
  });
});

describe("hasActiveSession, posixSingleQuote, and safe storage", () => {
  it("returns true for both tracked and untracked (name='?') sessions and resolves stop targets", () => {
    const empty = createSnapshot();
    expect(hasActiveSession(empty)).toBe(false);
    expect(resolveStopSessionTarget(empty)).toBeUndefined();

    const tracked = createSnapshot({
      state: {
        ...empty.state,
        sessions: [{ name: "llm-studio-main", endpoint: "m-s-tracked", hardware: "A100" }],
      },
    });
    expect(hasActiveSession(tracked)).toBe(true);
    expect(resolveStopSessionTarget(tracked)).toBeUndefined();

    const untracked = createSnapshot({
      state: {
        ...empty.state,
        sessions: [{ name: "?", endpoint: "m-s-untracked", hardware: "A100" }],
      },
    });
    expect(hasActiveSession(untracked)).toBe(true);
    expect(resolveStopSessionTarget(untracked)).toBe("m-s-untracked");

    const mismatchedNamed = createSnapshot({
      state: {
        ...empty.state,
        sessions: [{ name: "other-session", endpoint: "", hardware: "A100" }],
      },
    });
    expect(resolveStopSessionTarget(mismatchedNamed)).toBe("other-session");
  });

  it("safely single-quotes shell strings containing quotes and metacharacters", () => {
    expect(posixSingleQuote("hello")).toBe("'hello'");
    expect(posixSingleQuote("it's $(rm -rf /)")).toBe("'it'\\''s $(rm -rf /)'");
  });

  it("does not throw when localStorage access raises SecurityError", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "QuotaExceededError");
    });

    expect(safeGetStorage("qwen_theme")).toBeNull();
    expect(() => safeSetStorage("qwen_theme", "dark")).not.toThrow();
  });
});
