# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories:
- `https://github.com/cecep-91/llm-colab-studio/security/advisories/new`

Include steps to reproduce, affected files/endpoints, and potential impact. We will acknowledge reports promptly and coordinate a fix before disclosure.

## Operational Security Checklist for Users

- Always keep `.env` private (`chmod 600 .env`) and never commit it to version control.
- Use strong, unique random values for `POSTGRES_PASSWORD`, `AUTH_SECRET`, `ADMIN_PASSWORD`, and `VLLM_API_KEY`.
- On a public VPS, always deploy with `docker-compose.traefik.yml` (HTTPS enabled, `COOKIE_SECURE=true`, and zero host ports exposed directly).
- Never resell or expose your personal Colab runtime or `VLLM_API_KEY` to untrusted third parties.
