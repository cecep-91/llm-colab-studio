import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  UnauthorizedError,
  apiRequest,
  loginWithCredentials,
  logoutSession,
  setOnUnauthorized,
} from "@/lib/api";

function makeResponse(body: string, init: ResponseInit): Response {
  return new Response(body, init);
}

describe("apiRequest, ApiError, CSRF header, and auth helpers", () => {
  afterEach(() => {
    setOnUnauthorized(null);
    vi.restoreAllMocks();
  });

  it("attaches X-Requested-With on mutating methods but not on GET/HEAD", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => makeResponse(JSON.stringify({ ok: true }), { status: 200 }));

    await apiRequest("/api/state");
    const getHeaders = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers);
    expect(getHeaders.get("X-Requested-With")).toBeNull();
    expect(fetchSpy.mock.calls[0]?.[1]?.credentials).toBe("include");

    await apiRequest("/api/state", { method: "HEAD" });
    const headHeaders = new Headers(fetchSpy.mock.calls[1]?.[1]?.headers);
    expect(headHeaders.get("X-Requested-With")).toBeNull();

    await apiRequest("/api/config", { method: "POST", body: JSON.stringify({ model: "a/b" }) });
    const postHeaders = new Headers(fetchSpy.mock.calls[2]?.[1]?.headers);
    expect(postHeaders.get("X-Requested-With")).toBe("XMLHttpRequest");
    expect(postHeaders.get("Content-Type")).toBe("application/json");

    await apiRequest("/api/users/me", { method: "PATCH", body: JSON.stringify({}) });
    const patchHeaders = new Headers(fetchSpy.mock.calls[3]?.[1]?.headers);
    expect(patchHeaders.get("X-Requested-With")).toBe("XMLHttpRequest");
  });

  it("throws typed ApiError with status, message, and structured data on 409 conflict", async () => {
    const conflictPayload = {
      detail: "Active Colab GPU runtime is running.",
      code: "ACTIVE_RUNTIME_RUNNING",
      active_sessions: [{ name: "llm-studio", endpoint: "ep-1" }],
      active_assignments: 1,
    };
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeResponse(JSON.stringify(conflictPayload), { status: 409 })
    );

    await expect(
      apiRequest("/api/colab-oauth/disconnect", { method: "POST", body: "{}" })
    ).rejects.toSatisfy((err: unknown) => {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(409);
      expect(apiErr.message).toBe("Active Colab GPU runtime is running.");
      expect(apiErr.data).toEqual(conflictPayload);
      return true;
    });
  });

  it("guards against non-JSON proxy errors without throwing SyntaxError", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeResponse("<html><body>502 Bad Gateway</body></html>", {
        status: 502,
        headers: { "Content-Type": "text/html" },
      })
    );

    await expect(apiRequest("/api/state")).rejects.toSatisfy((err: unknown) => {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(502);
      expect(apiErr.message).toBe("Request failed (502)");
      expect(apiErr.data).toContain("502 Bad Gateway");
      return true;
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeResponse("<html>Unexpected proxy login</html>", {
        status: 200,
        headers: { "Content-Type": "text/html" },
      })
    );

    await expect(apiRequest("/api/state")).rejects.toSatisfy((err: unknown) => {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).message).toContain("Unexpected non-JSON response");
      return true;
    });
  });

  it("invokes onUnauthorized callback and throws UnauthorizedError on 401", async () => {
    const onUnauth = vi.fn();
    const unsub = setOnUnauthorized(onUnauth);

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeResponse(JSON.stringify({ detail: "Unauthorized" }), { status: 401 })
    );

    await expect(apiRequest("/api/state")).rejects.toBeInstanceOf(UnauthorizedError);
    expect(onUnauth).toHaveBeenCalledTimes(1);

    unsub();
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeResponse(JSON.stringify({ detail: "Unauthorized" }), { status: 401 })
    );
    await expect(apiRequest("/api/state")).rejects.toBeInstanceOf(ApiError);
    expect(onUnauth).toHaveBeenCalledTimes(1);
  });

  it("routes logoutSession through apiRequest with X-Requested-With and throws on non-ok response", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(null, { status: 204 }));

    await expect(logoutSession()).resolves.toBeUndefined();
    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/auth/logout",
      expect.objectContaining({
        method: "POST",
        credentials: "include",
      })
    );
    const logoutHeaders = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers);
    expect(logoutHeaders.get("X-Requested-With")).toBe("XMLHttpRequest");

    fetchSpy.mockResolvedValueOnce(
      makeResponse(JSON.stringify({ detail: "Logout failed" }), { status: 500 })
    );
    await expect(logoutSession()).rejects.toSatisfy((err: unknown) => {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).status).toBe(500);
      expect((err as ApiError).message).toBe("Logout failed");
      return true;
    });
  });

  it("sends X-Requested-With in loginWithCredentials and handles 429 rate limit", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(makeResponse("", { status: 429 }));

    await expect(loginWithCredentials("admin@example.com", "secret")).rejects.toThrow(
      /Too many sign-in attempts/i
    );
    const loginHeaders = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers);
    expect(loginHeaders.get("X-Requested-With")).toBe("XMLHttpRequest");
  });
});
