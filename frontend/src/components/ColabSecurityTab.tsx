import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  Clock,
  Copy,
  ExternalLink,
  KeyRound,
  Link2,
  Loader2,
  Power,
  RefreshCw,
  ShieldCheck,
  Unlink,
} from "lucide-react";
import type { AppSnapshot, ColabSessionItem } from "../types";
import { apiRequest } from "../lib/api";
import {
  ActionTooltip,
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Dialog,
  DialogClose,
  DialogContent,
  DialogTrigger,
  Input,
  Label,
} from "./ui";

const GOOGLE_OAUTH_PREFIX = "https://accounts.google.com/o/oauth2/";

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

interface OAuthDisconnectResponse {
  ok: boolean;
  disconnected: boolean;
  previous_email?: string | null;
  stopped_sessions?: string[];
  forced_with_active_runtimes?: boolean;
}

interface OAuthDisconnectConflict {
  detail?: string;
  code?: string;
  active_sessions?: ColabSessionItem[];
  active_assignments?: number;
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
  onToast: (msg: string) => void;
}) {
  const [starting, setStarting] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [authUrl, setAuthUrl] = useState<string | null>(null);
  const [expiresAt, setExpiresAt] = useState<number | null>(null);
  const [secondsLeft, setSecondsLeft] = useState<number | null>(null);
  const [authInput, setAuthInput] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedUrl, setCopiedUrl] = useState(false);

  // Reset transient errors/input whenever the dialog is closed.
  useEffect(() => {
    if (!open) {
      setErrorMsg(null);
      setAuthInput("");
      setCopiedUrl(false);
    }
  }, [open]);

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
    setCopiedUrl(false);
    try {
      const res = await apiRequest<OAuthStartResponse>("/api/colab-oauth/start", {
        method: "POST",
      });
      if (!res.auth_url || !res.auth_url.startsWith(GOOGLE_OAUTH_PREFIX)) {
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
            : "Google Colab OAuth2 credentials saved."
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

  function handleCopyUrl() {
    if (!authUrl) return;
    navigator.clipboard.writeText(authUrl);
    setCopiedUrl(true);
    onToast("Copied Google Sign-In URL.");
    window.setTimeout(() => setCopiedUrl(false), 1800);
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        className="max-w-lg"
        title="Connect / Switch Google Colab Account"
        description={
          connectedEmail
            ? `Currently linked to ${connectedEmail}. Your existing session stays untouched until the new login succeeds.`
            : "Authenticate with Google OAuth2 PKCE from your browser. Credentials are stored owner-only (0600) in the container keyring."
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

              <div className="flex items-center justify-end gap-2">
                <DialogClose asChild>
                  <Button type="button" variant="secondary" disabled={starting}>
                    Cancel
                  </Button>
                </DialogClose>
                <ActionTooltip content="Generate a fresh 5-minute OAuth2 PKCE sign-in URL for Google Colab" wrap>
                  <Button type="button" onClick={startFlow} disabled={starting}>
                    {starting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Link2 className="h-4 w-4" />}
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

              <div className="flex items-center justify-end gap-2 pt-1">
                <DialogClose asChild>
                  <Button type="button" variant="secondary" disabled={submitting}>
                    Cancel
                  </Button>
                </DialogClose>
                <ActionTooltip content="Exchange the verification code or callback URL and save Colab credentials" wrap>
                  <Button type="submit" disabled={submitting || isExpired || !authInput.trim()}>
                    {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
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

export function ColabSecurityTab({
  snapshot,
  onReload,
  onToast,
}: {
  snapshot: AppSnapshot;
  onReload: () => void;
  onToast: (msg: string) => void;
}) {
  const { state, viewer, audits } = snapshot;
  const connectedEmail = state.account.email;

  const [oauthOpen, setOauthOpen] = useState(false);
  const [disconnectOpen, setDisconnectOpen] = useState(false);
  const [disconnectStep, setDisconnectStep] = useState<"choose" | "final_gate">("choose");
  const [disconnectMode, setDisconnectMode] = useState<"idle" | "stop" | "force" | null>(null);
  const [forceAcknowledged, setForceAcknowledged] = useState(false);
  const [confirmPhrase, setConfirmPhrase] = useState("");
  const [disconnectError, setDisconnectError] = useState<string | null>(null);
  const [conflictSessions, setConflictSessions] = useState<ColabSessionItem[] | null>(null);
  const [conflictAssignments, setConflictAssignments] = useState<number | null>(null);

  // Password change state via fastapi-users PATCH /api/users/me
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [pwLoading, setPwLoading] = useState(false);

  const activeSessions = conflictSessions ?? state.sessions;
  const activeAssignments = Math.max(
    conflictAssignments ?? state.usage.active_assignments,
    activeSessions.length
  );
  const hasActiveRuntime = activeSessions.length > 0 || activeAssignments > 0;
  const usageRateHr = state.usage.usage_rate_hr;
  const disconnecting = disconnectMode !== null;
  const canForceDisconnect = forceAcknowledged && confirmPhrase === "DISCONNECT" && !disconnecting;

  function resetDisconnectState() {
    setDisconnectStep("choose");
    setForceAcknowledged(false);
    setConfirmPhrase("");
    setDisconnectError(null);
    setConflictSessions(null);
    setConflictAssignments(null);
  }

  function handleDisconnectOpenChange(nextOpen: boolean) {
    if (disconnecting) return;
    setDisconnectOpen(nextOpen);
    if (!nextOpen) {
      resetDisconnectState();
    }
  }

  async function submitDisconnect(
    payload: {
      stop_runtimes_first?: boolean;
      force_keep_running?: boolean;
      confirm_phrase?: string;
    },
    mode: "idle" | "stop" | "force"
  ) {
    setDisconnectMode(mode);
    setDisconnectError(null);
    try {
      const res = await fetch("/api/colab-oauth/disconnect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        credentials: "include",
      });
      if (res.status === 401) {
        onReload();
        return;
      }
      let data: OAuthDisconnectResponse | OAuthDisconnectConflict | null = null;
      try {
        data = (await res.json()) as OAuthDisconnectResponse | OAuthDisconnectConflict;
      } catch {
        data = null;
      }

      if (res.status === 409 && data && "code" in data && data.code === "ACTIVE_RUNTIME_RUNNING") {
        setConflictSessions(Array.isArray(data.active_sessions) ? data.active_sessions : []);
        setConflictAssignments(typeof data.active_assignments === "number" ? data.active_assignments : 1);
        setDisconnectStep("choose");
        setDisconnectError(
          data.detail ||
            "Active Colab GPU runtime(s) are still running and billing Compute Units. Stop them first or complete force-disconnect confirmation."
        );
        onReload();
        return;
      }

      if (!res.ok) {
        const msg =
          data && "detail" in data && typeof data.detail === "string"
            ? data.detail
            : `Failed to disconnect Google Colab account (${res.status}).`;
        setDisconnectError(msg);
        onToast(msg);
        onReload();
        return;
      }

      const okRes = data as OAuthDisconnectResponse | null;
      if (okRes?.ok) {
        resetDisconnectState();
        setDisconnectOpen(false);
        if (mode === "stop") {
          onToast("Stopped active GPU runtime(s) and disconnected Google Colab account.");
        } else if (mode === "force") {
          onToast("Force-disconnected Google Colab account (active GPU runtime left billing).");
        } else {
          onToast("Disconnected Google Colab account.");
        }
        onReload();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to disconnect Google Colab account.";
      setDisconnectError(msg);
      onToast(msg);
    } finally {
      setDisconnectMode(null);
    }
  }

  async function handlePasswordUpdate(e: React.FormEvent) {
    e.preventDefault();
    if (newPassword.length < 10) {
      onToast("Password must be at least 10 characters.");
      return;
    }
    if (newPassword !== confirmPassword) {
      onToast("Passwords do not match.");
      return;
    }
    setPwLoading(true);
    try {
      await apiRequest("/api/users/me", {
        method: "PATCH",
        body: JSON.stringify({ password: newPassword }),
      });
      setNewPassword("");
      setConfirmPassword("");
      onToast("Administrator password updated (Argon2id hash stored in PostgreSQL).");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Password update failed");
    } finally {
      setPwLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Google Colab Account (OAuth2 PKCE) */}
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Google Colab Account</CardTitle>
              <Badge variant={connectedEmail ? "success" : "warning"}>
                {connectedEmail ? "Connected" : "Login Required"}
              </Badge>
            </div>
            <CardDescription>
              Browser-driven OAuth2 PKCE login stored with <code className="font-mono">0600</code> permissions in the
              persistent <code className="font-mono">colab_keyring</code> volume.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="rounded-lg border border-border bg-muted/30 p-3.5 space-y-2 text-xs">
              <div className="flex justify-between gap-2">
                <span className="text-muted-foreground">Connected Account</span>
                <span className="font-medium truncate">{connectedEmail || "Not linked"}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-muted-foreground">Auth Provider</span>
                <span className="font-mono">{state.account.auth_provider || snapshot.env.colab_auth}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-muted-foreground">Token Status</span>
                <span className="font-mono text-muted-foreground">
                  {state.account.expires_in
                    ? `Active (refreshes in ${state.account.expires_in})`
                    : connectedEmail
                    ? "Active"
                    : "Not authenticated"}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-muted-foreground">Active Runtime Endpoint</span>
                <span className="font-mono truncate max-w-[210px]">
                  {state.sessions[0]?.endpoint || "None"}
                </span>
              </div>
            </div>

            {state.oauth_flow.error ? (
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300">
                Last OAuth notice: {state.oauth_flow.error}
              </div>
            ) : null}

            <div className="flex flex-wrap items-center gap-2">
              <ActionTooltip
                content={
                  connectedEmail
                    ? "Sign in again or switch to another Google Colab account via OAuth2 PKCE"
                    : "Connect your Google Colab account via OAuth2 PKCE to allocate GPUs"
                }
              >
                <Button
                  variant={connectedEmail ? "secondary" : "default"}
                  className="flex-1"
                  onClick={() => setOauthOpen(true)}
                >
                  <Link2 className="h-3.5 w-3.5" />
                  {connectedEmail ? "Switch / Re-authenticate Account" : "Connect Google Colab Account"}
                </Button>
              </ActionTooltip>

              {connectedEmail ? (
                <Dialog open={disconnectOpen} onOpenChange={handleDisconnectOpenChange}>
                  <ActionTooltip content="Remove stored Google Colab OAuth credentials (warns if an active GPU is still billing)">
                    <DialogTrigger asChild>
                      <Button variant="destructive">
                        <Unlink className="h-3.5 w-3.5" />
                        Disconnect
                      </Button>
                    </DialogTrigger>
                  </ActionTooltip>
                  {hasActiveRuntime ? (
                    <DialogContent
                      className="max-w-lg"
                      title={
                        disconnectStep === "choose"
                          ? "Active Colab GPU Runtime Detected"
                          : "Final Confirmation: Force Disconnect"
                      }
                      description={
                        disconnectStep === "choose"
                          ? `Disconnecting ${connectedEmail} while GPU runtime(s) are active leaves them burning Colab Compute Units without dashboard control.`
                          : `You are about to remove ${connectedEmail} while leaving active Colab GPU runtime(s) running and billing.`
                      }
                    >
                      <div className="space-y-4">
                        {disconnectError ? (
                          <div
                            role="alert"
                            className="flex items-start gap-2.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2.5 text-xs text-red-600 dark:text-red-400"
                          >
                            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                            <span className="leading-relaxed">{disconnectError}</span>
                          </div>
                        ) : null}

                        {disconnectStep === "choose" ? (
                          <>
                            {/* Step 1: Active Runtime Alert */}
                            <div className="space-y-2">
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-2 text-xs font-medium text-foreground">
                                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-red-500/35 bg-red-500/10 font-mono text-[11px] font-semibold text-red-600 dark:text-red-400">
                                    1
                                  </span>
                                  Step 1 · Active Runtime Alert
                                </div>
                                <Badge variant="danger" className="font-mono text-[11px]">
                                  {usageRateHr != null ? `${usageRateHr.toFixed(2)} CU/hr` : "Billing Active"}
                                </Badge>
                              </div>

                              <div
                                role="alert"
                                className="rounded-lg border border-red-500/30 bg-red-500/8 p-3.5 space-y-2.5 text-xs"
                              >
                                <div className="flex items-start gap-2 text-red-600 dark:text-red-400">
                                  <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                                  <p className="leading-relaxed">
                                    Disconnecting revokes this dashboard&apos;s Google OAuth2 credentials without
                                    terminating running VMs. Active GPUs will keep burning Colab Compute Units with no
                                    dashboard control.
                                  </p>
                                </div>

                                <div className="space-y-1.5">
                                  {activeSessions.length > 0 ? (
                                    activeSessions.map((sess) => (
                                      <div
                                        key={`${sess.endpoint}-${sess.name}`}
                                        className="rounded-md border border-red-500/20 bg-background/80 px-3 py-2 space-y-1"
                                      >
                                        <div className="flex flex-wrap items-center justify-between gap-2">
                                          <span className="font-medium text-foreground">
                                            {sess.name && sess.name !== "?" ? sess.name : "Untracked runtime"}
                                          </span>
                                          <div className="flex items-center gap-1.5">
                                            {sess.hardware ? (
                                              <Badge variant="outline" className="font-mono text-[10px]">
                                                {sess.hardware}
                                                {sess.shape ? ` · ${sess.shape}` : ""}
                                              </Badge>
                                            ) : null}
                                            {usageRateHr != null ? (
                                              <span className="font-mono text-[11px] text-red-600 dark:text-red-400">
                                                {usageRateHr.toFixed(2)} CU/hr
                                              </span>
                                            ) : null}
                                          </div>
                                        </div>
                                        <div className="font-mono text-[11px] text-muted-foreground break-all">
                                          {sess.endpoint}
                                        </div>
                                      </div>
                                    ))
                                  ) : (
                                    <div className="rounded-md border border-red-500/20 bg-background/80 px-3 py-2 flex items-center justify-between gap-2">
                                      <span className="font-medium text-foreground">
                                        {activeAssignments} active Colab assignment{activeAssignments === 1 ? "" : "s"}
                                      </span>
                                      {usageRateHr != null ? (
                                        <span className="font-mono text-[11px] text-red-600 dark:text-red-400">
                                          {usageRateHr.toFixed(2)} CU/hr
                                        </span>
                                      ) : null}
                                    </div>
                                  )}
                                </div>
                              </div>
                            </div>

                            {/* Step 2: Choose Safe Path */}
                            <div className="space-y-2.5">
                              <div className="flex items-center gap-2 text-xs font-medium text-foreground">
                                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border bg-card font-mono text-[11px] font-semibold text-foreground">
                                  2
                                </span>
                                Step 2 · Choose Safe Path
                              </div>

                              <div className="space-y-2">
                                <ActionTooltip
                                  content="Stops all active Colab GPU VMs to end billing first, then clears stored OAuth credentials"
                                  wrap
                                  fullWidth
                                >
                                  <Button
                                    type="button"
                                    className="w-full"
                                    disabled={disconnecting}
                                    onClick={() => void submitDisconnect({ stop_runtimes_first: true }, "stop")}
                                  >
                                    {disconnectMode === "stop" ? (
                                      <Loader2 className="h-4 w-4 animate-spin" />
                                    ) : (
                                      <Power className="h-4 w-4" />
                                    )}
                                    Stop Active GPU(s) &amp; Disconnect
                                  </Button>
                                </ActionTooltip>
                                <p className="text-[11px] text-muted-foreground px-0.5">
                                  Recommended: pauses auto-provisioning, stops the SSH tunnel, terminates active Colab
                                  VM(s), verifies billing stopped, and then clears credentials.
                                </p>

                                <ActionTooltip
                                  content="Proceed to final confirmation to clear credentials while leaving active GPU VMs billing"
                                  wrap
                                  fullWidth
                                >
                                  <Button
                                    type="button"
                                    variant="destructive"
                                    className="w-full"
                                    disabled={disconnecting}
                                    onClick={() => {
                                      setDisconnectError(null);
                                      setForceAcknowledged(false);
                                      setConfirmPhrase("");
                                      setDisconnectStep("final_gate");
                                    }}
                                  >
                                    <Unlink className="h-3.5 w-3.5" />
                                    Leave GPU Running &amp; Force Disconnect
                                  </Button>
                                </ActionTooltip>
                              </div>
                            </div>

                            <div className="flex justify-end pt-1">
                              <DialogClose asChild>
                                <Button type="button" variant="secondary" disabled={disconnecting}>
                                  Cancel
                                </Button>
                              </DialogClose>
                            </div>
                          </>
                        ) : (
                          /* Step 3: Final Gate */
                          <form
                            onSubmit={(e) => {
                              e.preventDefault();
                              if (!canForceDisconnect) return;
                              void submitDisconnect(
                                { force_keep_running: true, confirm_phrase: "DISCONNECT" },
                                "force"
                              );
                            }}
                            className="space-y-4"
                          >
                            <div className="flex items-center gap-2 text-xs font-medium text-foreground">
                              <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-red-500/35 bg-red-500/10 font-mono text-[11px] font-semibold text-red-600 dark:text-red-400">
                                3
                              </span>
                              Step 3 · Final Confirmation Gate
                            </div>

                            <div className="rounded-lg border border-red-500/30 bg-red-500/8 px-3.5 py-2.5 text-xs text-red-600 dark:text-red-400 leading-relaxed">
                              {Math.max(activeSessions.length, activeAssignments)} active Colab GPU runtime
                              {Math.max(activeSessions.length, activeAssignments) === 1 ? "" : "s"} will continue
                              running and billing
                              {usageRateHr != null ? ` (~${usageRateHr.toFixed(2)} CU/hr)` : ""} after credentials are
                              removed. This action is recorded in the PostgreSQL audit trail.
                            </div>

                            <label className="flex items-start gap-2.5 rounded-lg border border-border bg-muted/30 p-3 text-xs text-foreground cursor-pointer select-none">
                              <input
                                type="checkbox"
                                checked={forceAcknowledged}
                                onChange={(e) => setForceAcknowledged(e.target.checked)}
                                disabled={disconnecting}
                                className="mt-0.5 h-4 w-4 shrink-0 rounded border-border accent-red-600 cursor-pointer"
                              />
                              <span className="leading-relaxed">
                                I acknowledge that my active Colab GPU VM(s) will keep running and consuming Compute
                                Units without dashboard control.
                              </span>
                            </label>

                            <div className="space-y-1.5">
                              <Label htmlFor="disconnect-confirm-phrase">
                                Type{" "}
                                <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-foreground">
                                  DISCONNECT
                                </code>{" "}
                                verbatim to unlock force disconnect
                              </Label>
                              <Input
                                id="disconnect-confirm-phrase"
                                autoComplete="off"
                                spellCheck={false}
                                disabled={disconnecting}
                                placeholder="DISCONNECT"
                                value={confirmPhrase}
                                onChange={(e) => setConfirmPhrase(e.target.value)}
                                className="font-mono text-xs"
                              />
                            </div>

                            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                disabled={disconnecting}
                                onClick={() => {
                                  setDisconnectError(null);
                                  setForceAcknowledged(false);
                                  setConfirmPhrase("");
                                  setDisconnectStep("choose");
                                }}
                              >
                                <ArrowLeft className="h-3.5 w-3.5" />
                                Back
                              </Button>

                              <div className="flex items-center gap-2">
                                <DialogClose asChild>
                                  <Button type="button" variant="secondary" disabled={disconnecting}>
                                    Cancel
                                  </Button>
                                </DialogClose>
                                <ActionTooltip
                                  content={
                                    canForceDisconnect
                                      ? "Remove OAuth credentials immediately while leaving active GPU VMs running"
                                      : "Check the acknowledgement box and type DISCONNECT above to unlock"
                                  }
                                  wrap
                                >
                                  <Button type="submit" variant="destructive" disabled={!canForceDisconnect}>
                                    {disconnectMode === "force" ? (
                                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                    ) : (
                                      <Unlink className="h-3.5 w-3.5" />
                                    )}
                                    Force Disconnect
                                  </Button>
                                </ActionTooltip>
                              </div>
                            </div>
                          </form>
                        )}
                      </div>
                    </DialogContent>
                  ) : (
                    <DialogContent
                      title="Disconnect Google Colab Account?"
                      description={`This removes stored OAuth2 credentials for ${connectedEmail} from the container keyring. No active Colab GPU runtimes are currently running.`}
                    >
                      <div className="space-y-4">
                        {disconnectError ? (
                          <div
                            role="alert"
                            className="flex items-start gap-2.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2.5 text-xs text-red-600 dark:text-red-400"
                          >
                            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                            <span className="leading-relaxed">{disconnectError}</span>
                          </div>
                        ) : null}
                        <div className="flex justify-end gap-2 pt-1">
                          <DialogClose asChild>
                            <Button type="button" variant="secondary" disabled={disconnecting}>
                              Cancel
                            </Button>
                          </DialogClose>
                          <Button
                            type="button"
                            variant="destructive"
                            onClick={() => void submitDisconnect({}, "idle")}
                            disabled={disconnecting}
                          >
                            {disconnectMode === "idle" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                            Disconnect Account
                          </Button>
                        </div>
                      </div>
                    </DialogContent>
                  )}
                </Dialog>
              ) : null}
            </div>

            <ColabOAuthDialog
              open={oauthOpen}
              onOpenChange={setOauthOpen}
              connectedEmail={connectedEmail}
              hasActiveRuntime={state.sessions.length > 0 || state.usage.active_assignments > 0}
              onSuccess={() => onReload()}
              onToast={onToast}
            />
          </CardContent>
        </Card>

        {/* Dashboard Admin Account (fastapi-users + PostgreSQL) */}
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Administrator Credentials</CardTitle>
              <Badge variant="outline">
                <ShieldCheck className="h-3.5 w-3.5" />
                fastapi-users · Argon2id
              </Badge>
            </div>
            <CardDescription>
              Signed in as <strong className="text-foreground">{viewer.email}</strong>. Rotate your password anytime.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handlePasswordUpdate} className="space-y-3">
              <div className="space-y-1.5">
                <Label htmlFor="new-pw">New Password (min. 10 characters)</Label>
                <Input
                  id="new-pw"
                  type="password"
                  autoComplete="new-password"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="••••••••••••"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="confirm-pw">Confirm New Password</Label>
                <Input
                  id="confirm-pw"
                  type="password"
                  autoComplete="new-password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="••••••••••••"
                />
              </div>
              <ActionTooltip content="Save your new dashboard admin password (Argon2id hashed in PostgreSQL)" wrap>
                <Button type="submit" variant="secondary" disabled={pwLoading || !newPassword}>
                  <KeyRound className="h-3.5 w-3.5" />
                  Update Password
                </Button>
              </ActionTooltip>
            </form>
          </CardContent>
        </Card>
      </div>

      {/* PostgreSQL Security Audit Log */}
      <Card>
        <CardHeader>
          <CardTitle>PostgreSQL Audit Trail</CardTitle>
          <CardDescription>Immutable record of configuration &amp; runtime mutations stored in PostgreSQL 17.</CardDescription>
        </CardHeader>
        <CardContent>
          {audits.length === 0 ? (
            <div className="text-xs text-muted-foreground py-4">No administrative actions logged yet.</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="pb-2 font-medium">Timestamp (UTC)</th>
                    <th className="pb-2 font-medium">Actor</th>
                    <th className="pb-2 font-medium">Action</th>
                    <th className="pb-2 font-medium">Detail</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {audits.map((row) => (
                    <tr key={row.id}>
                      <td className="py-2 pr-3 font-mono text-[11px] text-muted-foreground whitespace-nowrap">
                        {row.created_at.replace("T", " ").slice(0, 19)}
                      </td>
                      <td className="py-2 pr-3 whitespace-nowrap">{row.actor}</td>
                      <td className="py-2 pr-3">
                        <Badge variant="outline" className="font-mono text-[11px]">
                          {row.action}
                        </Badge>
                      </td>
                      <td className="py-2 font-mono text-[11px] text-muted-foreground truncate max-w-md">
                        {row.detail}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
