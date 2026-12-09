import React, { useState } from "react";
import { AlertCircle, Loader2, Lock, Moon, Sun } from "lucide-react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, PasswordInput } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { loginWithCredentials } from "@/lib/api";

export function LoginScreen({
  dark,
  onToggleDark,
  onLoggedIn,
}: {
  dark: boolean;
  onToggleDark: () => void;
  onLoggedIn: () => Promise<void> | void;
}) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      await loginWithCredentials(email, password);
      await onLoggedIn();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="relative min-h-screen flex flex-col items-center justify-center bg-background px-4 py-12 overflow-hidden">
      {/* Subtle atmospheric framing */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,color-mix(in_srgb,var(--success)_8%,transparent),transparent_60%)]"
      />

      {/* Theme switcher */}
      <div className="fixed right-4 top-4 z-10">
        <Button
          type="button"
          size="icon"
          variant="outline"
          className="size-9 bg-card/80 backdrop-blur-xs"
          aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
          onClick={onToggleDark}
        >
          {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </Button>
      </div>

      <div className="relative z-10 w-full max-w-sm flex flex-col gap-6">
        <div className="flex flex-col items-center text-center gap-2">
          <img
            src="/logo.png"
            alt="LLM Colab Studio"
            className="size-12 rounded-xl border border-border shadow-sm object-cover"
          />
          <h1 className="text-xl font-semibold tracking-tight">LLM Colab Studio</h1>
          <p className="text-xs text-muted-foreground">
            Dedicated Google Colab GPU control plane
          </p>
        </div>

        <Card className="bg-card-elevated shadow-md">
          <CardHeader className="pb-4">
            <CardTitle>Administrator Access</CardTitle>
            <CardDescription>
              Enter your credentials to manage runtimes and scaling.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSubmit} className="flex flex-col gap-4">
              {error ? (
                <Alert variant="danger" className="px-3 py-2.5 sm:flex-row sm:items-start">
                  <div className="flex items-start gap-2">
                    <AlertCircle className="size-4 shrink-0 mt-0.5 text-danger" />
                    <span className="leading-snug">{error}</span>
                  </div>
                </Alert>
              ) : null}

              <div className="flex flex-col gap-1.5">
                <Label htmlFor="login-email">Email address</Label>
                <Input
                  id="login-email"
                  type="email"
                  autoComplete="username"
                  required
                  aria-invalid={Boolean(error)}
                  placeholder="admin@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <Label htmlFor="login-password">Password</Label>
                <PasswordInput
                  id="login-password"
                  autoComplete="current-password"
                  required
                  aria-invalid={Boolean(error)}
                  placeholder="Enter your password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </div>

              <Button type="submit" className="w-full mt-1" disabled={loading}>
                {loading ? (
                  <>
                    <Loader2 className="size-4 animate-spin" />
                    Verifying...
                  </>
                ) : (
                  <>
                    <Lock className="size-3.5" />
                    Sign in
                  </>
                )}
              </Button>
            </form>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
