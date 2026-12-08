# Stage 1: Build Vite + React + TypeScript frontend bundle
FROM node:24-alpine AS frontend-builder

WORKDIR /frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Build Python virtualenv with all backend dependencies (compilers stay out of runtime)
FROM python:3.13-alpine AS python-builder

WORKDIR /build

RUN apk upgrade --no-cache \
    && apk add --no-cache \
        build-base \
        libffi-dev \
        openssl-dev

COPY backend/requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && /opt/venv/bin/pip uninstall -y pip setuptools wheel \
    && rm -rf /tmp/requirements.txt /opt/venv/lib/python3.13/site-packages/pip* /opt/venv/lib/python3.13/site-packages/setuptools* /opt/venv/lib/python3.13/site-packages/wheel*

# Stage 3: Hardened minimal Python Alpine runtime (zero compilers, zero pip/ensurepip, non-root)
FROM python:3.13-alpine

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
RUN addgroup -g 10001 -S appuser \
    && adduser -u 10001 -S -G appuser -h /home/appuser -s /bin/sh appuser \
    && mkdir -p \
        /home/appuser/.config/colab-cli \
        /home/appuser/.local/share/python_keyring \
        /app/.state \
    && chown -R 10001:10001 /home/appuser /app \
    && chmod 700 \
        /home/appuser/.config/colab-cli \
        /home/appuser/.local/share/python_keyring \
        /app/.state

# Copy prebuilt Python virtualenv, backend source, and compiled frontend bundle
COPY --from=python-builder --chown=10001:10001 /opt/venv /opt/venv
COPY --chown=10001:10001 backend/ /app/backend/
COPY --from=frontend-builder --chown=10001:10001 /frontend/dist /app/frontend/dist

ENV PATH="/opt/venv/bin:$PATH" \
    HOME=/home/appuser \
    XDG_CONFIG_HOME=/home/appuser/.config \
    XDG_DATA_HOME=/home/appuser/.local/share \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    PYTHONUNBUFFERED=1 \
    STATE_DIR=/app/.state

USER 10001:10001

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/api/healthz', timeout=3)"]

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8787", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"]
