export class ApiError extends Error {
  readonly status: number;
  readonly data: unknown;

  constructor(status: number, message: string, data?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
  }
}

export class UnauthorizedError extends ApiError {
  constructor(message = "Session expired or unauthorized", data?: unknown) {
    super(401, message, data);
    this.name = "UnauthorizedError";
  }
}

type UnauthorizedHandler = () => void;

let unauthorizedHandler: UnauthorizedHandler | null = null;

export function setOnUnauthorized(handler: UnauthorizedHandler | null): () => void {
  unauthorizedHandler = handler;
  return () => {
    if (unauthorizedHandler === handler) {
      unauthorizedHandler = null;
    }
  };
}

function extractErrorMessage(data: unknown, fallback: string): string {
  if (data && typeof data === "object") {
    const obj = data as Record<string, unknown>;
    if (typeof obj.detail === "string" && obj.detail.trim()) {
      return obj.detail;
    }
    if (obj.detail && typeof obj.detail === "object") {
      if (Array.isArray(obj.detail)) {
        const first = obj.detail[0] as Record<string, unknown> | undefined;
        if (first && typeof first.msg === "string" && first.msg.trim()) {
          return first.msg;
        }
      } else {
        const detailObj = obj.detail as Record<string, unknown>;
        if (typeof detailObj.reason === "string" && detailObj.reason.trim()) {
          return detailObj.reason;
        }
        if (typeof detailObj.message === "string" && detailObj.message.trim()) {
          return detailObj.message;
        }
      }
    }
    if (typeof obj.message === "string" && obj.message.trim()) {
      return obj.message;
    }
  }
  return fallback;
}

async function readResponseBody(
  res: Response
): Promise<{ parsed: unknown; isJson: boolean; rawText: string }> {
  if (typeof res.text === "function") {
    const rawText = await res.text();
    if (!rawText.trim()) {
      return { parsed: undefined, isJson: false, rawText: "" };
    }
    try {
      return { parsed: JSON.parse(rawText), isJson: true, rawText };
    } catch {
      return { parsed: undefined, isJson: false, rawText };
    }
  }
  try {
    const parsed = await res.json();
    return { parsed, isJson: true, rawText: "" };
  } catch {
    return { parsed: undefined, isJson: false, rawText: "" };
  }
}

export async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method || "GET").toUpperCase();
  const headers = new Headers(init.headers || {});
  if (method !== "GET" && method !== "HEAD" && !headers.has("X-Requested-With")) {
    headers.set("X-Requested-With", "XMLHttpRequest");
  }
  if (init.body && typeof init.body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(path, {
    ...init,
    headers,
    credentials: "include",
  });

  if (res.status === 401) {
    const { parsed } = await readResponseBody(res);
    unauthorizedHandler?.();
    const msg = extractErrorMessage(parsed, "Session expired or unauthorized");
    throw new UnauthorizedError(msg, parsed);
  }

  if (!res.ok) {
    const { parsed, isJson, rawText } = await readResponseBody(res);
    const msg = extractErrorMessage(parsed, `Request failed (${res.status})`);
    throw new ApiError(res.status, msg, isJson ? parsed : rawText || undefined);
  }

  if (res.status === 204) {
    return undefined as T;
  }

  const { parsed, isJson, rawText } = await readResponseBody(res);
  if (!rawText && !isJson) {
    return undefined as T;
  }
  if (!isJson) {
    throw new ApiError(res.status, `Unexpected non-JSON response (${res.status})`, rawText);
  }
  return parsed as T;
}

export async function loginWithCredentials(email: string, password: string): Promise<void> {
  const body = new URLSearchParams();
  body.set("username", email.trim());
  body.set("password", password);

  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: {
      "Content-Type": "application/x-www-form-urlencoded",
      "X-Requested-With": "XMLHttpRequest",
    },
    body,
    credentials: "include",
  });

  if (res.status === 429) {
    throw new ApiError(429, "Too many sign-in attempts. Please wait 60 seconds and try again.");
  }
  if (!res.ok) {
    throw new ApiError(res.status, "Invalid email or password.");
  }
}

export async function logoutSession(): Promise<void> {
  await apiRequest<void>("/api/auth/logout", {
    method: "POST",
  });
}
