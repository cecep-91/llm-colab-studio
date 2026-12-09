import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  Clock,
  Copy,
  ExternalLink,
  Link2,
  Loader2,
  RefreshCw,
} from "lucide-react";
import { apiRequest } from "@/lib/api";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogClose, DialogContent } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ActionTooltip } from "@/components/ui/tooltip";

interface OAuthStartResponse {
  pending: boolean;
  auth_url: string | null;
  expires_at?: number;
  expires_in?: number;
  error: string | null;
}

interface OAuthFinishResponse {
  ok: boolean;
  email?: string;
  auth_provider?: string;
}

export function isValidGoogleOAuthUrl(rawUrl: string | null | undefined): boolean {
  if (!rawUrl) return false;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "https:") return false;
    if (parsed.hostname !== "accounts.google.com") return false;
    if (parsed.username || parsed.password) return false;
    if (parsed.port && parsed.port !== "443") return false;
    if (!parsed.pathname.startsWith("/o/oauth2/")) return false;
    return true;
  } catch {
    return false;
  }
}

function formatCountdown(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function ColabOAuthDialog({
  open,
  onOpenChange,
  connectedEmail,
  hasActiveRuntime = false,
  onSuccess,
  onToast,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  connectedEmail?: string;
  hasActiveRuntime?: boolean;
  onSuccess: (email?: string) => void;
  onToast: (msg: string, variant?: ToastVariant) => void;
}) {
  const [starting, setStarting] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [authUrl, setAuthUrl] = useState<string | null>(null);
  const [expiresAt, setExpiresAt] = useState<number | null>(null);
  const [secondsLeft, setSecondsLeft] = useState<number | null>(null);
  const [authInput, setAuthInput] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const { copiedKey, copy: copyWithFeedback, reset: resetCopyFeedback } = useCopyFeedback<string>();
  const copiedUrl = copiedKey === "oauth-url";

  // Reset transient errors/input whenever the dialog is closed.
  useEffect(() => {
    if (!open) {
      setErrorMsg(null);
      setAuthInput("");
      resetCopyFeedback();
    }
  }, [open, resetCopyFeedback]);

  // Live 1-second TTL countdown for the active 5-minute OAuth PKCE flow.
  useEffect(() => {
    if (!open || !expiresAt) {
      setSecondsLeft(null);
      return;
    }
    const updateRemaining = () => {
      const rem = Math.max(0, Math.floor(expiresAt - Date.now() / 1000));
      setSecondsLeft(rem);
    };
    updateRemaining();
    const timer = window.setInterval(updateRemaining, 1000);
    return () => window.clearInterval(timer);
  }, [open, expiresAt]);

  const isExpired = Boolean(authUrl && secondsLeft !== null && secondsLeft <= 0);
  const isCallbackUrl = /^https?:\/\//i.test(authInput.trim());

  async function startFlow() {
    setStarting(true);
    setErrorMsg(null);
    setAuthInput("");
    resetCopyFeedback();
    try {
      const res = await apiRequest<OAuthStartResponse>("/api/colab-oauth/start", {
        method: "POST",
      });
      if (!isValidGoogleOAuthUrl(res.auth_url)) {
        throw new Error(res.error || "Server did not return a valid Google OAuth authorization URL.");
      }
      setAuthUrl(res.auth_url);
      const nextExp = res.expires_at ?? Math.floor(Date.now() / 1000) + (res.expires_in ?? 300);
      setExpiresAt(nextExp);
      setSecondsLeft(Math.max(0, Math.floor(nextExp - Date.now() / 1000)));
    } catch (err) {
      setAuthUrl(null);
      setExpiresAt(null);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start Google OAuth flow.");
    } finally {
      setStarting(false);
    }
  }

  async function completeFlow(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = authInput.trim();
    if (!trimmed || isExpired) return;
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await apiRequest<OAuthFinishResponse>("/api/colab-oauth/finish", {
        method: "POST",
        body: JSON.stringify({ code: trimmed }),
      });
      if (res.ok) {
        setAuthInput("");
        setAuthUrl(null);
        setExpiresAt(null);
        setErrorMsg(null);
        onOpenChange(false);
        onSuccess(res.email);
        onToast(
          res.email
            ? `Connected Google Colab account (${res.email}).`
            : "Google Colab OAuth2 credentials saved.",
          "success"
        );
      } else {
        setErrorMsg("Google OAuth verification failed. Generate a new link and try again.");
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "OAuth code exchange failed.";
      setErrorMsg(message);
      if (/expired|no pending|state mismatch|consumed|invalid_grant/i.test(message)) {
        setAuthUrl(null);
        setExpiresAt(null);
      }
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCopyUrl() {
    if (!authUrl) return;
    const ok = await copyWithFeedback("oauth-url", authUrl);
    if (!ok) {
      onToast("Could not copy sign-in URL. Open it directly or copy manually.", "error");
      return;
    }
    onToast("Copied Google Sign-In URL.", "success");
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        className="max-w-lg"
        title="Connect / Switch Google Colab Account"
        description={
          connectedEmail
            ? `Currently linked to ${connectedEmail}. Your existing session stays untouched until the new login succeeds.`
            : "Authenticate with Google OAuth2 PKCE from your browser. Credentials are stored owner-only (0600) in the encrypted container keyring."
        }
      >
        <div className="space-y-4">
          {connectedEmail && hasActiveRuntime ? (
            <div
              role="status"
              className="flex items-start gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-700 dark:text-amber-300"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <span className="leading-relaxed">
                An active Colab GPU runtime is currently running on{" "}
                <strong className="font-medium text-foreground">{connectedEmail}</strong>. Switching Google accounts
                will not automatically stop the current account&apos;s running GPU VM.
              </span>
            </div>
          ) : null}

          <p className="text-[11px] text-muted-foreground leading-relaxed">
            First-time Colab accounts should visit{" "}
            <a
              href="https://colab.research.google.com/"
              target="_blank"
              rel="noopener noreferrer"
              className="font-mono text-foreground underline underline-offset-2 hover:opacity-80"
            >
              https://colab.research.google.com/
            </a>{" "}
            once in a browser to accept Google&apos;s Terms of Service before launching a GPU.
          </p>

          {errorMsg ? (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2.5 text-xs text-red-600 dark:text-red-400"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <span className="leading-relaxed">{errorMsg}</span>
            </div>
          ) : null}

          {!authUrl ? (
            <div className="space-y-4">
              <div className="rounded-lg border border-border bg-muted/30 p-3.5 text-xs text-muted-foreground space-y-2 leading-relaxed">
                <div className="flex items-start gap-2.5">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">
                    1
                  </span>
                  <span>Generate a one-time PKCE sign-in link (valid for 5 minutes) and open Google Sign-In.</span>
                </div>
                <div className="flex items-start gap-2.5">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">
                    2
                  </span>
                  <span>
                    After approving access, copy the verification code shown by Google or the full{" "}
                    <code className="font-mono text-foreground">http://localhost/...</code> callback URL from your
                    browser address bar.
                  </span>
                </div>
                <div className="flex items-start gap-2.5">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">
                    3
                  </span>
                  <span>Paste it here to complete login and sync your Google Colab account immediately.</span>
                </div>
              </div>

              <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center sm:justify-end">
                <DialogClose asChild>
                  <Button type="button" variant="secondary" className="w-full sm:w-auto" disabled={starting}>
                    Cancel
                  </Button>
                </DialogClose>
                <ActionTooltip content="Generate a fresh 5-minute OAuth2 PKCE sign-in URL for Google Colab" wrap>
                  <Button type="button" className="w-full sm:w-auto" onClick={startFlow} disabled={starting}>
                    {starting ? <Loader2 className="size-4 animate-spin" /> : <Link2 className="size-4" />}
                    Generate Google Sign-In Link
                  </Button>
                </ActionTooltip>
              </div>
            </div>
          ) : (
            <form onSubmit={completeFlow} className="space-y-4">
              {/* Step 1 */}
              <div className="rounded-lg border border-border bg-muted/30 p-3.5 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs font-medium text-foreground">
                    <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold">
                      1
                    </span>
                    Open Google Sign-In
                  </div>
                  <Badge variant={isExpired ? "danger" : secondsLeft !== null && secondsLeft <= 60 ? "warning" : "outline"}>
                    <Clock className="h-3 w-3" />
                    {isExpired
                      ? "Expired"
                      : secondsLeft !== null
                      ? `Expires in ${formatCountdown(secondsLeft)}`
                      : "5:00 TTL"}
                  </Badge>
                </div>

                {isExpired ? (
                  <div className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300 flex items-center justify-between gap-2">
                    <span>This sign-in link has expired. Generate a fresh PKCE link to continue.</span>
                    <Button type="button" size="sm" variant="secondary" onClick={startFlow} disabled={starting}>
                      {starting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                      New Link
                    </Button>
                  </div>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    <ActionTooltip content="Open Google Sign-In in a new tab to approve Colab access">
                      <Button asChild size="sm">
                        <a href={authUrl} target="_blank" rel="noopener noreferrer">
                          Open Google Sign-In
                          <ExternalLink className="h-3.5 w-3.5" />
                        </a>
                      </Button>
                    </ActionTooltip>
                    <ActionTooltip content="Copy the Google Sign-In link if you prefer opening it in another browser profile">
                      <Button type="button" size="sm" variant="secondary" onClick={handleCopyUrl}>
                        {copiedUrl ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                        {copiedUrl ? "Copied" : "Copy Link"}
                      </Button>
                    </ActionTooltip>
                    <ActionTooltip content="Invalidate this link and create a new 5-minute PKCE sign-in URL" wrap>
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        onClick={startFlow}
                        disabled={starting || submitting}
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                        Regenerate
                      </Button>
                    </ActionTooltip>
                  </div>
                )}
              </div>

              {/* Step 2 */}
              <div className="rounded-lg border border-border bg-muted/20 px-3.5 py-2.5 text-xs text-muted-foreground leading-relaxed">
                <div className="flex items-start gap-2">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">
                    2
                  </span>
                  <span>
                    Choose your Google Colab account and approve permissions, then copy either the verification code
                    displayed on the page or the full{" "}
                    <code className="font-mono text-foreground">http://localhost/...</code> / redirect callback URL
                    from your browser address bar.
                  </span>
                </div>
              </div>

              {/* Step 3 */}
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">
                    3
                  </span>
                  <Label htmlFor="colab-oauth-code">Paste Verification Code or Callback URL</Label>
                </div>
                <Input
                  id="colab-oauth-code"
                  required
                  autoComplete="off"
                  spellCheck={false}
                  disabled={submitting || isExpired}
                  placeholder="Paste code or full callback URL (e.g. http://localhost:...?code=...&state=...)"
                  value={authInput}
                  onChange={(e) => setAuthInput(e.target.value)}
                  className="font-mono text-xs"
                />
                {isCallbackUrl ? (
                  <p className="text-[11px] text-muted-foreground">
                    Full callback URL detected. The cryptographic <code className="font-mono">state</code> nonce will
                    be verified before exchanging tokens.
                  </p>
                ) : null}
              </div>

              <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center sm:justify-end pt-1">
                <DialogClose asChild>
                  <Button type="button" variant="secondary" className="w-full sm:w-auto" disabled={submitting}>
                    Cancel
                  </Button>
                </DialogClose>
                <ActionTooltip content="Exchange the verification code or callback URL and save Colab credentials" wrap>
                  <Button type="submit" className="w-full sm:w-auto" disabled={submitting || isExpired || !authInput.trim()}>
                    {submitting ? <Loader2 className="size-4 animate-spin" /> : null}
                    Complete Login
                  </Button>
                </ActionTooltip>
              </div>
            </form>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
