export class UnauthorizedError extends Error {
  constructor() {
    super("Session expired or unauthorized");
  }
}

export async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers || {});
  if (init.body && typeof init.body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, {
    ...init,
    headers,
    credentials: "include",
  });
  if (res.status === 401) {
    throw new UnauthorizedError();
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") msg = data.detail;
      else if (data?.detail?.reason) msg = data.detail.reason;
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export async function loginWithCredentials(email: string, password: string): Promise<void> {
  const body = new URLSearchParams();
  body.set("username", email.trim());
  body.set("password", password);

  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body,
    credentials: "include",
  });

  if (res.status === 429) {
    throw new Error("Too many sign-in attempts. Please wait 60 seconds and try again.");
  }
  if (!res.ok) {
    throw new Error("Invalid email or password.");
  }
}

export async function logoutSession(): Promise<void> {
  await fetch("/api/auth/logout", {
    method: "POST",
    credentials: "include",
  });
}
