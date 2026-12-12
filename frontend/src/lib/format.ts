import type { AppSnapshot, EngineId, PendingActions } from "../types";

export const NO_PENDING_ACTIONS: PendingActions = Object.freeze({
  refresh: false,
  ping: false,
  deploy: false,
  stop_session: false,
});

export function hasActiveSession(snapshot: AppSnapshot): boolean {
  return snapshot.state.sessions.length > 0;
}

export function resolveStopSessionTarget(snapshot: AppSnapshot): string | undefined {
  const configuredName = snapshot.config.session_name;
  const sessions = snapshot.state.sessions;
  if (sessions.length === 0) return undefined;
  if (sessions.some((s) => s.name === configuredName)) {
    return undefined;
  }
  const active = sessions[0];
  if (!active) return undefined;
  const endpoint = active.endpoint?.trim();
  if (endpoint) return endpoint;
  const name = active.name?.trim();
  if (name && name !== "?") return name;
  return undefined;
}

export function posixSingleQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

export function getEngineDisplay(engine?: EngineId): {
  badge: string;
  short: string;
  loadStep: string;
} {
  if (engine === "polystrata") {
    return { badge: "GGUF · PolyStrata", short: "PolyStrata", loadStep: "2. Load PolyStrata" };
  }
  if (engine === "llama_cpp") {
    return { badge: "GGUF · llama.cpp", short: "llama.cpp", loadStep: "2. Load GGUF" };
  }
  if (engine === "sglang") {
    return { badge: "SGLang", short: "SGLang", loadStep: "2. Load SGLang" };
  }
  return { badge: "vLLM", short: "vLLM", loadStep: "2. Load Weights" };
}

export function formatTierBadge(
  tier: string,
  canLaunch: boolean,
  connected: boolean
): { label: string; variant: "success" | "warning" | "outline" | "default" } {
  const norm = (tier || "").toUpperCase();
  if (!connected || norm === "UNLINKED") {
    return { label: "Not Connected", variant: "outline" };
  }
  if (norm === "PRO_PLUS") {
    return { label: "Colab Pro+", variant: canLaunch ? "success" : "warning" };
  }
  if (norm === "PRO") {
    return { label: "Colab Pro", variant: canLaunch ? "success" : "warning" };
  }
  if (norm === "PAID" || norm === "PAYG") {
    return { label: "Colab Paid", variant: canLaunch ? "success" : "warning" };
  }
  if (norm === "FREE") {
    return { label: "Colab Free", variant: "warning" };
  }
  return {
    label: canLaunch ? "Connected" : "Checking Tier...",
    variant: canLaunch ? "default" : "outline",
  };
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to legacy textarea copy fallback for non-HTTPS LAN contexts
  }
  try {
    const el = document.createElement("textarea");
    el.value = text;
    el.setAttribute("readonly", "");
    el.style.position = "fixed";
    el.style.opacity = "0";
    document.body.appendChild(el);
    el.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(el);
    return ok;
  } catch {
    return false;
  }
}
