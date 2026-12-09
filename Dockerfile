# Stage 1: Build Vite + React + TypeScript frontend bundle
FROM node:24-alpine@sha256:c20202e30389495313c0525dea9595a486ff2b09dda6bdf40bf95706e2498a54 AS frontend-builder

WORKDIR /frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Build Python virtualenv with hash-verified backend dependencies (compilers stay out of runtime)
FROM python:3.13-alpine@sha256:758d04216452bb905dc25d2c34792b88c111eb4306b754a4cabb655293fca8a5 AS python-builder

WORKDIR /build

RUN apk upgrade --no-cache \
    && apk add --no-cache \
        build-base \
        libffi-dev \
        openssl-dev

COPY backend/requirements.lock /tmp/requirements.lock
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /tmp/requirements.lock \
    && /opt/venv/bin/pip check \
    && printf '/app\n' > /opt/venv/lib/python3.13/site-packages/app_root.pth \
    && /opt/venv/bin/pip uninstall -y pip setuptools wheel \
    && rm -rf /tmp/requirements.lock /opt/venv/lib/python3.13/site-packages/pip* /opt/venv/lib/python3.13/site-packages/setuptools* /opt/venv/lib/python3.13/site-packages/wheel*

# Stage 3: Hardened minimal Python Alpine runtime (zero compilers, zero pip/ensurepip, non-root, read-only code)
FROM python:3.13-alpine@sha256:758d04216452bb905dc25d2c34792b88c111eb4306b754a4cabb655293fca8a5

WORKDIR /app

# Upgrade Alpine base packages and install minimal SSH + TLS deps (no curl, no build tools)
# Also remove unused base ensurepip/pip (contains vendored setuptools SBOM) from runtime image
RUN apk upgrade --no-cache \
    && apk add --no-cache \
        openssh-client \
        ca-certificates \
        libgcc \
    && rm -rf \
        /usr/local/lib/python3.13/ensurepip \
        /usr/local/lib/python3.13/site-packages/pip* \
        /usr/local/bin/pip*

# Create dedicated non-root runtime user and pre-create private state/config directories
# Keep /app owned by root:root so immutable application layers stay read-only to appuser
RUN addgroup -g 10001 -S appuser \
    && adduser -u 10001 -S -G appuser -h /home/appuser -s /bin/sh appuser \
    && mkdir -p \
        /home/appuser/.config/colab-cli \
        /home/appuser/.local/share/python_keyring \
        /app/.state \
    && chown -R 10001:10001 /home/appuser /app/.state \
    && chmod 700 \
        /home/appuser/.config/colab-cli \
        /home/appuser/.local/share/python_keyring \
        /app/.state

# Copy prebuilt Python virtualenv, backend source, and compiled frontend bundle as root-owned read-only layers
COPY --from=python-builder /opt/venv /opt/venv
COPY backend/ /app/backend/
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

RUN /opt/venv/bin/python -m compileall -q /app/backend \
    && chmod -R a+rX,go-w /opt/venv /app/backend /app/frontend/dist

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    HOME=/home/appuser \
    XDG_CONFIG_HOME=/home/appuser/.config \
    XDG_DATA_HOME=/home/appuser/.local/share \
    PYTHON_KEYRING_BACKEND=backend.colab_keyring.EncryptedFileKeyring \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STATE_DIR=/app/.state

USER 10001:10001

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/api/healthz', timeout=3)"]

# Default standalone CMD does NOT trust X-Forwarded-* headers; docker-compose.traefik.yml enables --proxy-headers explicitly.
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8787"]
