import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  History,
  KeyRound,
  Link2,
  Loader2,
  Power,
  ShieldCheck,
  Unlink,
} from "lucide-react";
import type { AppSnapshot, ColabSessionItem } from "@/types";
import { ApiError, apiRequest, UnauthorizedError } from "@/lib/api";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { cn } from "@/lib/utils";
import { ColabOAuthDialog } from "@/components/ColabOAuthDialog";
import { Alert } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardIcon, CardTitle } from "@/components/ui/card";
import { Empty } from "@/components/ui/empty";
import { Input, PasswordInput } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ActionTooltip } from "@/components/ui/tooltip";

function auditActionVariant(action: string): "success" | "warning" | "danger" | "default" | "outline" {
  const a = action.toLowerCase();
  if (/disconnect|stop_|revoke|delete|fail/.test(a)) return "danger";
  if (/oauth_start|auto|pause|guard/.test(a)) return "warning";
  if (/oauth_finish|deploy|start|login|password/.test(a)) return "success";
  return "default";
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

export function ColabSecurityTab({
  snapshot,
  onReload,
  onToast,
}: {
  snapshot: AppSnapshot;
  onReload: () => Promise<void> | void;
  onToast: (msg: string, variant?: ToastVariant) => void;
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

  // Password change state via POST /api/users/me/change-password
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [pwLoading, setPwLoading] = useState(false);
  const [expandedAuditId, setExpandedAuditId] = useState<number | null>(null);
  const { copiedKey: copiedAuditId, copy: copyAuditWithFeedback } = useCopyFeedback<number>();

  const pwTooShort = newPassword.length > 0 && newPassword.length < 10;
  const pwMismatch = confirmPassword.length > 0 && newPassword !== confirmPassword;
  const pwValid =
    currentPassword.length > 0 && newPassword.length >= 10 && newPassword === confirmPassword;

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
      const okRes = await apiRequest<OAuthDisconnectResponse>("/api/colab-oauth/disconnect", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      if (!okRes || okRes.ok !== true) {
        const msg = "Unexpected response from server while disconnecting Google Colab account.";
        setDisconnectError(msg);
        onToast(msg, "error");
        void onReload();
        return;
      }

      resetDisconnectState();
      setDisconnectOpen(false);
      if (mode === "stop") {
        onToast("Stopped active GPU runtime(s) and disconnected Google Colab account.", "warning");
      } else if (mode === "force") {
        onToast("Force-disconnected Google Colab account (active GPU runtime left billing).", "warning");
      } else {
        onToast("Disconnected Google Colab account.", "warning");
      }
      void onReload();
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        return;
      }
      if (err instanceof ApiError && err.status === 409) {
        const conflict =
          err.data && typeof err.data === "object"
            ? (err.data as OAuthDisconnectConflict)
            : null;
        if (conflict?.code === "ACTIVE_RUNTIME_RUNNING") {
          setConflictSessions(Array.isArray(conflict.active_sessions) ? conflict.active_sessions : []);
          setConflictAssignments(
            typeof conflict.active_assignments === "number" ? conflict.active_assignments : 1
          );
          setDisconnectStep("choose");
          setDisconnectError(
            conflict.detail ||
              "Active Colab GPU runtime(s) are still running and billing Compute Units. Stop them first or complete force-disconnect confirmation."
          );
          void onReload();
          return;
        }
      }
      const msg = err instanceof Error ? err.message : "Failed to disconnect Google Colab account.";
      setDisconnectError(msg);
      onToast(msg, "error");
      void onReload();
    } finally {
      setDisconnectMode(null);
    }
  }

  async function handlePasswordUpdate(e: React.FormEvent) {
    e.preventDefault();
    if (!currentPassword) {
      onToast("Enter your current password.", "error");
      return;
    }
    if (newPassword.length < 10) {
      onToast("Password must be at least 10 characters.", "error");
      return;
    }
    if (newPassword !== confirmPassword) {
      onToast("Passwords do not match.", "error");
      return;
    }
    setPwLoading(true);
    try {
      await apiRequest("/api/users/me/change-password", {
        method: "POST",
        body: JSON.stringify({
          current_password: currentPassword,
          new_password: newPassword,
        }),
      });
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      onToast("Administrator password updated (Argon2id hash stored; other sessions revoked).", "success");
      void onReload();
    } catch (err) {
      if (!(err instanceof UnauthorizedError)) {
        onToast(err instanceof Error ? err.message : "Password update failed", "error");
      }
    } finally {
      setPwLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Google Colab Account (OAuth2 PKCE) */}
        <Card>
          <CardHeader className="pb-3.5">
            <div className="flex items-center justify-between gap-2">
              <CardTitle className="flex items-center gap-2.5">
                <CardIcon icon={Link2} />
                Google Colab Account
              </CardTitle>
              <Badge variant={connectedEmail ? "success" : "warning"}>
                {connectedEmail ? "Connected" : "Login Required"}
              </Badge>
            </div>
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
                <AlertDialog open={disconnectOpen} onOpenChange={handleDisconnectOpenChange}>
                  <ActionTooltip content="Remove stored Google Colab OAuth credentials (warns if an active GPU is still billing)">
                    <AlertDialogTrigger asChild>
                      <Button variant="destructive">
                        <Unlink className="size-3.5" />
                        Disconnect
                      </Button>
                    </AlertDialogTrigger>
                  </ActionTooltip>
                  {hasActiveRuntime ? (
                    <AlertDialogContent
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
                      <div className="flex flex-col gap-4">
                        {disconnectError ? (
                          <Alert variant="danger" className="px-3 py-2.5 sm:items-start">
                            <div className="flex items-start gap-2.5">
                              <AlertTriangle className="size-4 shrink-0 mt-0.5 text-danger" />
                              <span className="leading-relaxed">{disconnectError}</span>
                            </div>
                          </Alert>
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
                              <AlertDialogCancel asChild>
                                <Button type="button" variant="secondary" disabled={disconnecting}>
                                  Cancel
                                </Button>
                              </AlertDialogCancel>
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
                                <AlertDialogCancel asChild>
                                  <Button type="button" variant="secondary" disabled={disconnecting}>
                                    Cancel
                                  </Button>
                                </AlertDialogCancel>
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
                                      <Loader2 className="size-3.5 animate-spin" />
                                    ) : (
                                      <Unlink className="size-3.5" />
                                    )}
                                    Force Disconnect
                                  </Button>
                                </ActionTooltip>
                              </div>
                            </div>
                          </form>
                        )}
                      </div>
                    </AlertDialogContent>
                  ) : (
                    <AlertDialogContent
                      title="Disconnect Google Colab Account?"
                      description={`This removes stored OAuth2 credentials for ${connectedEmail} from the container keyring. No active Colab GPU runtimes are currently running.`}
                    >
                      <div className="flex flex-col gap-4">
                        {disconnectError ? (
                          <Alert variant="danger" className="px-3 py-2.5 sm:items-start">
                            <div className="flex items-start gap-2.5">
                              <AlertTriangle className="size-4 shrink-0 mt-0.5 text-danger" />
                              <span className="leading-relaxed">{disconnectError}</span>
                            </div>
                          </Alert>
                        ) : null}
                        <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end pt-1">
                          <AlertDialogCancel asChild>
                            <Button type="button" variant="secondary" disabled={disconnecting}>
                              Cancel
                            </Button>
                          </AlertDialogCancel>
                          <Button
                            type="button"
                            variant="destructive"
                            onClick={() => void submitDisconnect({}, "idle")}
                            disabled={disconnecting}
                          >
                            {disconnectMode === "idle" ? <Loader2 className="size-3.5 animate-spin" /> : null}
                            Disconnect Account
                          </Button>
                        </div>
                      </div>
                    </AlertDialogContent>
                  )}
                </AlertDialog>
              ) : null}
            </div>

            <ColabOAuthDialog
              open={oauthOpen}
              onOpenChange={setOauthOpen}
              connectedEmail={connectedEmail}
              hasActiveRuntime={state.sessions.length > 0 || state.usage.active_assignments > 0}
              onSuccess={() => void onReload()}
              onToast={onToast}
            />
          </CardContent>
        </Card>

        {/* Dashboard Admin Account (fastapi-users + PostgreSQL) */}
        <Card>
          <CardHeader className="pb-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="flex items-center gap-2.5">
                <CardIcon icon={KeyRound} />
                Admin Password
              </CardTitle>
              <Badge variant="outline" className="font-mono text-[11px] max-w-full truncate">
                <ShieldCheck className="size-3 shrink-0" />
                <span className="truncate">{viewer.email}</span>
              </Badge>
            </div>
          </CardHeader>
          <CardContent>
            <form onSubmit={handlePasswordUpdate} className="flex flex-col gap-3.5">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="current-pw">Current Password</Label>
                <PasswordInput
                  id="current-pw"
                  autoComplete="current-password"
                  required
                  value={currentPassword}
                  onChange={(e) => setCurrentPassword(e.target.value)}
                  placeholder="Enter current password"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between gap-2">
                  <Label htmlFor="new-pw">New Password</Label>
                  <span
                    className={cn(
                      "font-mono text-[11px]",
                      newPassword.length >= 10
                        ? "text-success"
                        : pwTooShort
                        ? "text-warning"
                        : "text-muted-foreground"
                    )}
                  >
                    {newPassword.length}/10+ chars
                  </span>
                </div>
                <PasswordInput
                  id="new-pw"
                  autoComplete="new-password"
                  aria-invalid={pwTooShort}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="At least 10 characters"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="confirm-pw">Confirm New Password</Label>
                <PasswordInput
                  id="confirm-pw"
                  autoComplete="new-password"
                  aria-invalid={pwMismatch}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Re-enter new password"
                />
                {pwMismatch ? (
                  <p className="text-[11px] text-danger">Passwords do not match.</p>
                ) : pwValid ? (
                  <p className="text-[11px] text-success">Passwords match and meet minimum length.</p>
                ) : null}
              </div>
              <div className="pt-0.5">
                <ActionTooltip
                  content={
                    pwValid
                      ? "Save your new dashboard admin password (Argon2id hashed in PostgreSQL; revokes other sessions)"
                      : "Enter your current password and matching new passwords of at least 10 characters"
                  }
                  wrap
                >
                  <Button type="submit" variant="secondary" disabled={pwLoading || !pwValid}>
                    {pwLoading ? <Loader2 className="size-3.5 animate-spin" /> : <KeyRound className="size-3.5" />}
                    Update Password
                  </Button>
                </ActionTooltip>
              </div>
            </form>
          </CardContent>
        </Card>
      </div>

      {/* PostgreSQL Security Audit Log */}
      <Card>
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 pb-3.5">
          <CardTitle className="flex items-center gap-2.5">
            <CardIcon icon={History} />
            Audit Trail
          </CardTitle>
          <Badge variant="outline" className="font-mono text-[10px]">
            PostgreSQL 17 · Immutable
          </Badge>
        </CardHeader>
        <CardContent>
          {audits.length === 0 ? (
            <Empty
              icon={ShieldCheck}
              title="No administrative actions logged yet"
              description="Logins, config changes, deploys, and stops appear here."
            />
          ) : (
            <>
              {/* Mobile (<sm): Stacked audit cards (zero sliced badges or hidden details) */}
              <div className="flex flex-col gap-2.5 sm:hidden">
                {audits.map((row) => {
                  const isExpanded = expandedAuditId === row.id;
                  const ts = row.created_at.replace("T", " ").slice(0, 19);
                  return (
                    <div
                      key={row.id}
                      className="rounded-lg border border-border bg-muted/20 p-3 flex flex-col gap-2 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <Badge variant={auditActionVariant(row.action)} className="font-mono text-[11px]">
                          {row.action}
                        </Badge>
                        <span className="font-mono text-[10px] text-muted-foreground">{ts}</span>
                      </div>
                      <div className="text-[11px] font-medium text-foreground truncate">{row.actor}</div>
                      {row.detail ? (
                        <div className="flex flex-col gap-1.5">
                          <button
                            type="button"
                            aria-expanded={isExpanded}
                            onClick={() => setExpandedAuditId(isExpanded ? null : row.id)}
                            className="flex items-start justify-between gap-2 text-left font-mono text-[11px] text-muted-foreground cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded"
                          >
                            <span className={cn(isExpanded ? "break-all whitespace-pre-wrap text-foreground" : "truncate")}>
                              {row.detail}
                            </span>
                            {isExpanded ? (
                              <ChevronUp className="size-3.5 shrink-0 mt-0.5" />
                            ) : (
                              <ChevronDown className="size-3.5 shrink-0 mt-0.5" />
                            )}
                          </button>
                        </div>
                      ) : null}
                    </div>
                  );
                })}
              </div>

              {/* Tablet & Desktop (sm+): Semantic Table with expandable detail rows */}
              <div className="hidden sm:block">
                <Table>
                  <TableHeader>
                    <TableRow className="hover:bg-transparent">
                      <TableHead>Timestamp (UTC)</TableHead>
                      <TableHead>Actor</TableHead>
                      <TableHead>Action</TableHead>
                      <TableHead className="w-full">Detail</TableHead>
                      <TableHead className="w-8 pr-0">
                        <span className="sr-only">Expand</span>
                      </TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {audits.map((row) => {
                      const isExpanded = expandedAuditId === row.id;
                      const ts = row.created_at.replace("T", " ").slice(0, 19);
                      return (
                        <React.Fragment key={row.id}>
                          <TableRow
                            className="cursor-pointer"
                            onClick={() => setExpandedAuditId(isExpanded ? null : row.id)}
                          >
                            <TableCell className="font-mono text-[11px] text-muted-foreground whitespace-nowrap">
                              {ts}
                            </TableCell>
                            <TableCell className="whitespace-nowrap">{row.actor}</TableCell>
                            <TableCell className="whitespace-nowrap">
                              <Badge variant={auditActionVariant(row.action)} className="font-mono text-[11px]">
                                {row.action}
                              </Badge>
                            </TableCell>
                            <TableCell className="font-mono text-[11px] text-muted-foreground max-w-md truncate">
                              {row.detail || "-"}
                            </TableCell>
                            <TableCell className="pr-0 text-right">
                              <button
                                type="button"
                                aria-label={isExpanded ? "Collapse audit detail" : "Expand audit detail"}
                                aria-expanded={isExpanded}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setExpandedAuditId(isExpanded ? null : row.id);
                                }}
                                className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                              >
                                {isExpanded ? (
                                  <ChevronUp className="size-3.5" />
                                ) : (
                                  <ChevronDown className="size-3.5" />
                                )}
                              </button>
                            </TableCell>
                          </TableRow>
                          {isExpanded ? (
                            <TableRow className="bg-muted/25 hover:bg-muted/25">
                              <TableCell colSpan={5} className="px-3 py-2.5">
                                <div className="flex items-start justify-between gap-3">
                                  <code className="font-mono text-[11px] text-foreground break-all whitespace-pre-wrap leading-relaxed">
                                    {row.detail || "(no detail payload)"}
                                  </code>
                                  {row.detail ? (
                                    <Button
                                      type="button"
                                      size="sm"
                                      variant="outline"
                                      className="shrink-0 h-7 px-2.5 text-[11px]"
                                      onClick={async (e) => {
                                        e.stopPropagation();
                                        const ok = await copyAuditWithFeedback(row.id, row.detail);
                                        if (ok) {
                                          onToast("Copied audit entry detail", "success");
                                        } else {
                                          onToast("Could not copy audit entry detail.", "error");
                                        }
                                      }}
                                    >
                                      {copiedAuditId === row.id ? (
                                        <Check className="size-3 text-success" />
                                      ) : (
                                        <Copy className="size-3" />
                                      )}
                                      {copiedAuditId === row.id ? "Copied" : "Copy"}
                                    </Button>
                                  ) : null}
                                </div>
                              </TableCell>
                            </TableRow>
                          ) : null}
                        </React.Fragment>
                      );
                    })}
                  </TableBody>
                </Table>
              </div>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
