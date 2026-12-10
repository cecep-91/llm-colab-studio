# AGENTS.md — LLM Colab Studio Engineering Guide

Guidance for coding agents and contributors working in this repository.

## Project Scope & Google Colab ToS Boundary

LLM Colab Studio is a **personal, single-account, self-hosted** control plane for serving open-weight LLMs (**vLLM**, **SGLang**, **llama.cpp GGUF**, and **PolyStrata**) on the operator's own Google Colab GPU via the official [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) package (Apache-2.0).

**Non-negotiable boundaries:**
- **Single-account Google Colab ToS compliance:** Never add multi-account pooling/clustering, account rotation, password harvesting, or private web-scraping / anti-detection workarounds. Stick strictly to the official `google-colab-cli` package and official Google OAuth2 endpoints.
- **Secrets & live infrastructure hygiene:** Never read, print, log, or commit `.env` or secret values (`POSTGRES_PASSWORD`, `AUTH_SECRET`, `ADMIN_PASSWORD`, `VLLM_API_KEY`, `HF_TOKEN`, `KEYRING_ENCRYPTION_KEY`, OAuth tokens). Never touch a live VPS or live Colab VM during automated tests.

## Repository Architecture

```text
backend/
  app.py              FastAPI HTTP API, security/CSP/CSRF/proxy middleware, rate limiters,
                      audit log cache, bounded background executor, /api/chat/test loopback
                      proxy, and SPA static serving (frontend/dist).
  auth.py             fastapi-users (Argon2id + DB-backed tokens), Cookie (SameSite=Strict,
                      HttpOnly) + Bearer auth, current-password verification & session revocation.
  db.py               Async SQLAlchemy 2.0 models (user, accesstoken, runtime_config, audit_log),
                      token/audit retention pruning, fail-closed DATABASE_URL validation.
  migrations/         Alembic schema migrations (backend/alembic.ini); SQLite tests use create_all.
  colab_engine.py     Thread-safe ColabEngineController: Colab CLI orchestration, GPU fallback
                      chain, cost/idle/duration guards, circuit breaker, SSH tunnel lifecycle,
                      memoized snapshots.
  colab_keyring.py    EncryptedFileKeyring (Fernet + HKDF-SHA256, mode 0600) for Colab OAuth tokens.
  colab_oauth.py      PKCE OAuth2 flow helpers and callback parsing.
  colab_parsers.py    ANSI-stripped parsers for colab-cli sessions, usage, region & GPU eligibility.
  launch_args.py      Strict zero-shell-injection allowlist parser & canonical argv builder
                      for vllm, sglang, llama_cpp, and polystrata.
  remote_scripts.py   Remote Colab launcher/probe/stop script builders (shell=False, env secrets).
  concurrency.py      VRAM-aware KV-cache & concurrency calculator.
  hf_inspector.py     HuggingFace & GGUF model metadata inspector with bounded TTL cache.
  test_app.py         Isolated SQLite unittest suite (runs with DISABLE_WORKER=1 DISABLE_AUTOSTART=1).

frontend/
  src/App.tsx         Auth shell, AbortController polling, ErrorBoundary, lazy-loaded tabs.
  src/lib/api.ts      Unified apiRequest (X-Requested-With, typed ApiError, global 401 sign-out).
  src/lib/launchArgs.ts  Client-side launch command builder/parser (must stay aligned with backend).
  src/components/     OverviewTab, ModelScalingTab, TelemetryTab, DeveloperTab, ColabSecurityTab,
                      ColabOAuthDialog, AdvancedCommandEditor, CostGuardPanel, LoginScreen.
  src/__tests__/      Vitest + React Testing Library test suite.

Dockerfile            Multi-stage Alpine build (digest-pinned node:24-alpine + python:3.13-alpine),
                      read-only immutable app layers, non-root UID 10001, no compilers/pip at runtime.
docker-compose.yml    Local standalone stack (127.0.0.1 host ports, read_only FS, cap_drop ALL,
                      proxy headers disabled by default).
docker-compose.traefik.yml
                      VPS HTTPS stack behind Traefik v3 (COOKIE_SECURE=true, TRUST_PROXY_HEADERS=true,
                      explicit --proxy-headers --forwarded-allow-ips, loopback tunnel default).
```

## Security Invariants (Must Not Regress)

1. **Strict Launch Argument Allowlist (`backend/launch_args.py`):**
   - Reject shell metacharacters, quotes, escapes, newlines, tabs, null bytes, and non-ASCII/control characters *before* tokenizing.
   - Accept only engine-scoped, typed, allowlisted flags and reject protected flags (`--host`, `--port`, `--api-key`, `--model`, `-m`, `--chat-template`, `--lora-modules`).
   - Do not auto-inject `--trust-remote-code` based on untrusted remote model metadata; honor it only when explicitly requested.
   - Keep `frontend/src/lib/launchArgs.ts` aligned whenever allowed flags or canonical defaults change.

2. **No `shell=True` & Subprocess / Secret Hygiene:**
   - Every local subprocess (`colab`, `ssh`, `ssh-keygen`) and remote engine launch (`vllm`, `sglang`, `llama-server`) must pass a structured `list[str]` `argv` with `shell=False`.
   - Local child processes must receive a minimal allowlisted environment—never pass `DATABASE_URL`, `POSTGRES_PASSWORD`, `ADMIN_PASSWORD`, `VLLM_API_KEY`, or `HF_TOKEN` into `colab`/`ssh` subprocesses.
   - Pass inference API keys to remote engines via environment variables (`VLLM_API_KEY`, `SGLANG_API_KEY`, `LLAMA_API_KEY`, `STRATA_API_KEY`), never CLI `--api-key` argv or periodic `colab exec` probe code; scrub known secret values from logs, events, and errors.

3. **CSRF, Auth & Proxy Header Rules:**
   - Session cookies use `HttpOnly`, `SameSite=Strict`, and `Secure` on HTTPS/Traefik.
   - Cookie-authenticated mutating requests (`POST`/`PUT`/`PATCH`/`DELETE` under `/api/`) fail closed on non-`same-origin` `Sec-Fetch-Site` (blocking both `cross-site` and `same-site`), mismatched `scheme://netloc` `Origin`/`Referer`, or missing browser CSRF signals; the frontend always sends `X-Requested-With: XMLHttpRequest` through `apiRequest`.
   - `X-Forwarded-For` (all headers combined) and `X-Forwarded-Proto` are honored *only* when `TRUST_PROXY_HEADERS=true` and the TCP peer is a trusted proxy IP. Never add unconditional `--proxy-headers` to the standalone `Dockerfile` `CMD`.
   - Password changes must verify the current password (`POST /api/users/me/change-password`), revoke other active sessions, and record an audit log entry.
   - Production startup must fail closed when `DATABASE_URL` or `AUTH_SECRET` (< 32 chars) is missing outside explicit `APP_ENV=development` or `APP_ENV=test`.

4. **Encrypted Keyring & OAuth Hygiene (`backend/colab_keyring.py`):**
   - Colab OAuth credentials are stored encrypted at rest via `backend.colab_keyring.EncryptedFileKeyring` (Fernet key derived via HKDF-SHA256 from `KEYRING_ENCRYPTION_KEY` or domain-separated `AUTH_SECRET`, mode `0600`). Do not revert the container runtime to `PlaintextKeyring`.
   - Disconnecting a Colab account performs best-effort token revocation against Google's OAuth revoke endpoint before removing local credentials.

5. **Loopback Proxy, Tunnel & Billing Safety:**
   - `/api/chat/test` must dial only the active tunnel's recorded loopback target (`127.0.0.1:<bound_port>`) with redirects disabled and a strict response size cap.
   - Non-loopback `TUNNEL_BIND_HOSTS` under Traefik/HTTPS must fail closed unless `VLLM_API_KEY` is configured.
   - Active/untracked Colab GPU sessions (`name === "?"`) must keep `Stop Instance`, burn rate, and uptime visible in the UI; corrupt saved config must preserve valid cost guards and force `auto_enabled=False`.
   - Remind users that editing `.env` requires container recreation (`docker compose up -d --force-recreate`).

## Verification & Local Development

Run all automated checks with a single command before finishing any change:

```bash
make verify
```

`make verify` runs:
- `make test-backend` — Python `unittest` suite (`backend/test_app.py`) using `.venv/bin/python` (fallback `python3`)
- `make test-frontend` — `npx tsc --noEmit`, `npm test` (Vitest), `npm run build`, and `npm audit --audit-level=high`
- `make lint-compose` — `docker compose --env-file /dev/null ... config --quiet` on both `docker-compose.yml` and `docker-compose.traefik.yml` using non-secret dummy env vars

CI (`.github/workflows/ci.yml`) runs these same checks plus a Docker image build check on every push and pull request to `main`. See [CONTRIBUTING.md](CONTRIBUTING.md) for local hot-reload development (`DISABLE_WORKER=1 DISABLE_AUTOSTART=1`).
