# Contributing to LLM Colab Studio

Thank you for your interest in contributing! All participants are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Before Opening a Pull Request

1. **Keep changes focused:** One bug fix or feature per pull request.
2. **Never commit secrets or personal info:** Keep `.env`, tokens, domains, and local keys out of commits.
3. **Respect Google Colab Terms of Service:** Do not add multi-account pooling/clustering, password collection, or private web-scraping workarounds; stick to the official `google-colab-cli` package.

## Running Checks Locally

Run the full verification suite with a single command (after installing backend dev and frontend dependencies):

```bash
make verify
```

Or run each check individually:

```bash
# Backend tests (includes SQLite async test driver)
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements-dev.txt
.venv/bin/python -m unittest backend/test_app.py -v

# Frontend typecheck, unit tests, production build & dependency audit
cd frontend && npm ci && npx tsc --noEmit && npm test && npm run build && npm audit --audit-level=high

# Validate both Docker Compose stacks with non-secret dummy env vars
# (Ensure .env exists on disk first in a fresh clone, e.g. `cp .env.example .env`)
POSTGRES_DB=llmstudio POSTGRES_USER=llmstudio POSTGRES_PASSWORD=dummy-password \
  docker compose --env-file /dev/null -f docker-compose.yml config --quiet

POSTGRES_DB=llmstudio POSTGRES_USER=llmstudio POSTGRES_PASSWORD=dummy-password \
  DASHBOARD_DOMAIN=dashboard.example.com \
  docker compose --env-file /dev/null -f docker-compose.traefik.yml config --quiet
```

## Local Development (Hot Reload)

For fast UI and API iteration without starting Docker or launching Colab GPU sessions, run FastAPI (`uvicorn --reload`) and Vite (`npm run dev`) side by side with `DISABLE_WORKER=1 DISABLE_AUTOSTART=1`:

```bash
# Terminal 1: Backend API on http://127.0.0.1:8787 (isolated local SQLite DB)
mkdir -p .state
APP_ENV=development \
DATABASE_URL=sqlite+aiosqlite:///./.state/dev.db \
AUTH_SECRET=dev-only-secret-key-at-least-32-characters-long \
ADMIN_EMAIL=admin@example.com \
ADMIN_PASSWORD=dev-admin-password-change-me \
COOKIE_SECURE=false \
ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:8787 \
DISABLE_WORKER=1 \
DISABLE_AUTOSTART=1 \
  .venv/bin/uvicorn backend.app:app --reload --host 127.0.0.1 --port 8787
```

```bash
# Terminal 2: Frontend Vite dev server on http://localhost:5173 (proxies /api -> :8787)
cd frontend && npm install && npm run dev
```

Open `http://localhost:5173` in your browser and sign in with the `ADMIN_EMAIL` / `ADMIN_PASSWORD` values above.

## Reporting Bugs & Requesting Features

Please use the issue templates under `.github/ISSUE_TEMPLATE/` and include your OS, Docker version, and sanitized logs (with any API keys or tokens redacted).
