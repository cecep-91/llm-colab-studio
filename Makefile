PYTHON ?= $(shell if [ -x .venv/bin/python ]; then printf '%s' .venv/bin/python; else printf '%s' python3; fi)

COMPOSE_DUMMY_ENV := \
	POSTGRES_DB=llmstudio \
	POSTGRES_USER=llmstudio \
	POSTGRES_PASSWORD=dummy-compose-lint-password

.DEFAULT_GOAL := help
.PHONY: help verify test-backend test-frontend lint-compose

help:
	@echo "Available targets:"
	@echo "  make verify         Run backend tests, frontend checks/tests/audit, and Compose lint"
	@echo "  make test-backend   Run Python backend unittest suite ($(PYTHON))"
	@echo "  make test-frontend  Run frontend tsc, Vitest, Vite build, and npm audit"
	@echo "  make lint-compose   Validate docker-compose.yml and docker-compose.traefik.yml"

verify: test-backend test-frontend lint-compose

test-backend:
	$(PYTHON) -m unittest backend/test_app.py -v

test-frontend:
	cd frontend && npx tsc --noEmit && npm test && npm run build && npm audit --audit-level=high

lint-compose:
	@cleanup=0; \
	if [ ! -f .env ]; then cp .env.example .env && cleanup=1; fi; \
	trap 'if [ "$$cleanup" = "1" ]; then rm -f .env; fi' EXIT; \
	$(COMPOSE_DUMMY_ENV) docker compose --env-file /dev/null -f docker-compose.yml config --quiet && \
	$(COMPOSE_DUMMY_ENV) DASHBOARD_DOMAIN=dashboard.example.com docker compose --env-file /dev/null -f docker-compose.traefik.yml config --quiet
