"""Google Colab OAuth2 PKCE helpers and disconnect safety exceptions."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
from importlib import resources
import json
import os
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:
    from colab_cli.auth import (
        KEYRING_SERVICE_NAME as COLAB_KEYRING_SERVICE,
        KEYRING_USERNAME as COLAB_KEYRING_USERNAME,
        PUBLIC_SCOPES as COLAB_PUBLIC_SCOPES,
        REMOTE_REDIRECT_URI as COLAB_REMOTE_REDIRECT_URI,
    )
except Exception:
    COLAB_KEYRING_SERVICE = "google-colab-cli"
    COLAB_KEYRING_USERNAME = "oauth_token"
    COLAB_REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
    COLAB_PUBLIC_SCOPES = [
        "openid",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/colaboratory",
        "https://www.googleapis.com/auth/drive.file",
    ]

GOOGLE_AUTH_URL_PREFIX = "https://accounts.google.com/o/oauth2/"
GOOGLE_TOKEN_URI_PREFIXES = (
    "https://oauth2.googleapis.com/",
    "https://accounts.google.com/o/oauth2/",
)
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
OAUTH_FLOW_TTL_SECONDS = 300
OAUTH_CODE_RE = re.compile(r"^[A-Za-z0-9/._~%+=:-]{4,1024}$")
OAUTH_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@dataclass(slots=True)
class _PendingOAuthFlow:
    state: str
    code_verifier: str
    redirect_uri: str
    client_id: str
    client_secret: str
    token_uri: str
    scopes: list[str]
    created_at: float
    expires_at: float
    expires_mono: float


class ColabDisconnectBlockedError(Exception):
    """Raised when disconnecting Colab is blocked or cannot safely verify active runtimes stopped."""

    def __init__(
        self,
        detail: str,
        *,
        code: str = "ACTIVE_RUNTIME_RUNNING",
        active_sessions: list[dict[str, str]] | None = None,
        active_assignments: int = 0,
        status_code: int = 409,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code
        self.active_sessions = list(active_sessions or [])
        self.active_assignments = int(active_assignments)
        self.status_code = int(status_code)


def _pkce_code_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def load_colab_oauth_client_config(config_path: str | None = None) -> dict[str, Any]:
    """Load colab_cli's OAuth client configuration without hardcoding secrets."""
    cfg_path = (
        config_path
        or os.environ.get("COLAB_CLIENT_OAUTH_CONFIG")
        or os.path.expanduser("~/.colab-cli-oauth-config.json")
    )
    raw_cfg: dict[str, Any] | None = None
    if cfg_path and os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw_cfg = json.load(fh)
    else:
        config_resource = resources.files("colab_cli").joinpath("oauth_config.json")
        if config_resource.is_file():
            raw_cfg = json.loads(config_resource.read_text(encoding="utf-8"))

    if not isinstance(raw_cfg, dict):
        raise ValueError("Unable to load Google Colab OAuth client configuration.")

    section = raw_cfg.get("installed") or raw_cfg.get("web")
    if not isinstance(section, dict):
        raise ValueError("Invalid OAuth client configuration structure.")

    client_id = str(section.get("client_id") or "").strip()
    client_secret = str(section.get("client_secret") or "").strip()
    auth_uri = str(section.get("auth_uri") or "https://accounts.google.com/o/oauth2/auth").strip()
    token_uri = str(section.get("token_uri") or "https://oauth2.googleapis.com/token").strip()
    redirect_uris = section.get("redirect_uris") or ["http://localhost"]

    if not client_id:
        raise ValueError("OAuth client configuration is missing client_id.")
    if not auth_uri.startswith(GOOGLE_AUTH_URL_PREFIX):
        raise ValueError("OAuth auth_uri must start with https://accounts.google.com/o/oauth2/.")
    if not token_uri.startswith(GOOGLE_TOKEN_URI_PREFIXES):
        raise ValueError("OAuth token_uri must be an official Google HTTPS endpoint.")

    if client_id.startswith("764086051850-"):
        redirect_uri = COLAB_REMOTE_REDIRECT_URI
        token_usage = "remote"
    else:
        redirect_uri = str(redirect_uris[0]).strip() if redirect_uris else "http://localhost"
        token_usage = ""

    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "auth_uri": auth_uri,
        "token_uri": token_uri,
        "redirect_uri": redirect_uri,
        "token_usage": token_usage,
        "scopes": list(COLAB_PUBLIC_SCOPES),
    }


def parse_oauth_callback_input(
    raw_input: str,
    expected_state: str,
    allowed_redirect_uri: str | None = None,
) -> str:
    """Extract authorization code from either a raw code or a full redirect callback URL.

    If a callback URL (or query string) includes a `state` parameter, verifies it matches
    `expected_state` using constant-time `hmac.compare_digest`.
    """
    cleaned = (raw_input or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ValueError("Authorization code or callback URL is required.")
    if len(cleaned) > 4096:
        raise ValueError("Authorization input is too long.")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("Authorization input must be a single-line code or callback URL.")

    is_url = "://" in cleaned
    is_query_like = not is_url and (
        cleaned.startswith("?") or bool(re.search(r"(?:^|[?&])(?:code|state|error)=", cleaned))
    )

    if is_url or is_query_like:
        if is_url:
            parsed = urlparse(cleaned)
            if parsed.scheme not in ("http", "https"):
                raise ValueError("Callback URL must use http:// or https://.")
            hostname = (parsed.hostname or "").lower()
            allowed_hosts = {"localhost", "127.0.0.1", "::1", "sdk.cloud.google.com"}
            if allowed_redirect_uri:
                redir_host = (urlparse(allowed_redirect_uri).hostname or "").lower()
                if redir_host:
                    allowed_hosts.add(redir_host)
            if hostname not in allowed_hosts:
                raise ValueError("Callback URL host is not a recognized OAuth redirect target.")
            query_str = parsed.query
        else:
            query_str = cleaned.lstrip("?")

        params = parse_qs(query_str, keep_blank_values=True)
        if "error" in params:
            raise ValueError("Google authorization was declined or returned an error.")

        if "state" in params:
            provided_state = (params["state"][0] if params["state"] else "").strip()
            if not provided_state or not hmac.compare_digest(provided_state, expected_state):
                raise ValueError("OAuth state mismatch. Please start a new Google sign-in flow.")

        code_vals = params.get("code")
        code = (code_vals[0] if code_vals else "").strip()
        if not code:
            raise ValueError("Callback URL does not contain a valid authorization code.")
    else:
        code = unquote(cleaned) if ("%2f" in cleaned.lower()) else cleaned

    if not OAUTH_CODE_RE.match(code):
        raise ValueError("Invalid Google authorization code format.")
    return code
