# Contributing to LLM Colab Studio

Thank you for your interest in contributing! All participants are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Before Opening a Pull Request

1. **Keep changes focused:** One bug fix or feature per pull request.
2. **Never commit secrets or personal info:** Keep `.env`, tokens, domains, and local keys out of commits.
3. **Respect Google Colab Terms of Service:** Do not add multi-account pooling/clustering, password collection, or private web-scraping workarounds; stick to the official `google-colab-cli` package.

## Running Checks Locally

```bash
# Backend tests
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m unittest backend/test_app.py -v

# Frontend build & dependency audit
cd frontend && npm ci && npm run build && npm audit --audit-level=high

# Validate Docker Compose stacks
docker compose -f docker-compose.yml config --quiet
```

## Reporting Bugs & Requesting Features

Please use the issue templates under `.github/ISSUE_TEMPLATE/` and include your OS, Docker version, and sanitized logs (with any API keys or tokens redacted).
