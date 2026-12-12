"""Automated security, authentication, concurrency, and engine tests for LLM Colab Studio."""

from __future__ import annotations

import ast
import asyncio
import atexit
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse
import zipfile

# Configure isolated SQLite async DB, keyring & test env BEFORE importing backend modules
_TMP_DIR = tempfile.mkdtemp(prefix="llm_studio_test_")
atexit.register(shutil.rmtree, _TMP_DIR, ignore_errors=True)
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP_DIR}/test.db"
os.environ["STATE_DIR"] = f"{_TMP_DIR}/state"
os.environ["ENV_FILE_PATH"] = f"{_TMP_DIR}/.env"
os.environ["XDG_DATA_HOME"] = f"{_TMP_DIR}/xdg_data"
os.environ["XDG_CONFIG_HOME"] = f"{_TMP_DIR}/xdg_config"
os.environ["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
os.environ["AUTH_SECRET"] = "test-super-secret-key-at-least-32-chars-long-012345"
os.environ["COOKIE_SECURE"] = "false"
os.environ["ADMIN_EMAIL"] = "admin@example.com"
os.environ["ADMIN_PASSWORD"] = "StrongTestPass!2026"
os.environ["DISABLE_WORKER"] = "1"
os.environ["DISABLE_AUTOSTART"] = "1"

from fastapi.testclient import TestClient  # noqa: E402
from fastapi_users.db import SQLAlchemyUserDatabase  # noqa: E402
from google.oauth2.credentials import Credentials  # noqa: E402
import httpx  # noqa: E402
from keyrings.alt.file import PlaintextKeyring  # noqa: E402
from keyring.errors import PasswordDeleteError  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

from backend.app import (  # noqa: E402
    app,
    get_controller,
    reset_action_rate_limits,
    reset_chat_test_rate_limits,
    reset_launch_validate_rate_limits,
    reset_login_rate_limits,
    reset_model_inspect_rate_limits,
    reset_oauth_rate_limits,
    reset_password_change_rate_limits,
)
from backend.auth import UserCreate, UserManager  # noqa: E402
from backend.colab_engine import (  # noqa: E402
    COLAB_KEYRING_SERVICE,
    COLAB_KEYRING_USERNAME,
    COLAB_PUBLIC_SCOPES,
    CURATED_MODELS,
    DEFAULT_MODEL,
    DEFAULT_SERVED_NAME,
    GOOGLE_AUTH_URL_PREFIX,
    ColabEngineController,
    _is_tos_error,
    build_remote_llama_launch_code,
    build_remote_probe_code,
    build_remote_sglang_launch_code,
    build_remote_stop_engine_code,
    build_remote_vllm_launch_code,
    load_colab_oauth_client_config,
    parse_colab_gpu_eligibility,
    parse_colab_region,
    parse_oauth_callback_input,
    parse_sessions_output,
    strip_ansi,
)
from backend.colab_keyring import EncryptedFileKeyring  # noqa: E402
from backend.colab_oauth import GOOGLE_REVOKE_URL  # noqa: E402
from backend.concurrency import calculate_concurrency  # noqa: E402
from backend.db import User, async_session_maker  # noqa: E402
from backend.hf_inspector import (  # noqa: E402
    _collect_gguf_quants,
    clear_hf_inspect_cache,
    inspect_hf_model,
    sanitize_model_meta,
)
from backend.launch_args import (  # noqa: E402
    build_canonical_launch_argv,
    build_canonical_launch_command,
    llama_total_ctx_size,
    parse_and_validate_full_command,
)
from backend.remote_scripts import (  # noqa: E402
    LLAMA_CPP_PINNED_ASSETS,
    LLAMA_CPP_PINNED_COMMIT,
    LLAMA_CPP_PINNED_TAG,
    POLYSTRATA_PINNED_ASSET,
    POLYSTRATA_PINNED_COMMIT,
    POLYSTRATA_PINNED_TAG,
    build_remote_polystrata_launch_code,
)


SAME_ORIGIN_HEADERS = {"Origin": "http://testserver"}


def _browser_client(**kwargs) -> TestClient:
    """Create a TestClient configured like a same-origin browser session."""
    extra_headers = kwargs.pop("headers", None) or {}
    merged_headers = {**SAME_ORIGIN_HEADERS, **extra_headers}
    return TestClient(app, headers=merged_headers, **kwargs)


def _reset_all_rate_limits() -> None:
    reset_login_rate_limits()
    reset_password_change_rate_limits()
    reset_oauth_rate_limits()
    reset_chat_test_rate_limits()
    reset_model_inspect_rate_limits()
    reset_launch_validate_rate_limits()
    reset_action_rate_limits()
    clear_hf_inspect_cache()


def _extract_remote_cfg(script_code: str) -> dict:
    """Extract the JSON payload assigned to ``cfg = json.loads(...)`` inside a remote script."""
    tree = ast.parse(script_code)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "cfg"
            and isinstance(node.value, ast.Call)
            and len(node.value.args) == 1
            and isinstance(node.value.args[0], ast.Constant)
            and isinstance(node.value.args[0].value, str)
        ):
            return json.loads(node.value.args[0].value)
    raise AssertionError("Could not locate cfg = json.loads(...) in remote script")


def _make_fake_chat_stream(
    *,
    status_code: int = 200,
    body: dict | bytes = b"{}",
    headers: dict[str, str] | None = None,
    chunks: list[bytes] | None = None,
    error: BaseException | None = None,
):
    """Build an async context manager matching ``httpx.AsyncClient.stream(...)``."""
    raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
    stream_chunks = list(chunks) if chunks is not None else [raw]

    class _FakeStreamResp:
        def __init__(self) -> None:
            self.status_code = status_code
            self.headers = dict(headers or {})

        async def aiter_bytes(self, chunk_size: int = 65536):
            for ch in stream_chunks:
                yield ch

    class _FakeStreamCM:
        async def __aenter__(self):
            if error is not None:
                raise error
            return _FakeStreamResp()

        async def __aexit__(self, exc_type, exc, tb):
            return False

    return _FakeStreamCM()


def _make_fake_hf_client_cls(stream_fn):
    """Build a fake ``httpx.Client`` class delegating ``.stream(...)`` to ``stream_fn``."""

    class _FakeHFClient:
        created_count = 0
        init_kwargs: list[dict] = []

        def __init__(self, *args, **kwargs):
            type(self).created_count += 1
            type(self).init_kwargs.append(dict(kwargs))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def stream(self, method, url, headers=None, **kwargs):
            return stream_fn(method, url, headers=headers, **kwargs)

    return _FakeHFClient


def _set_tunnel_state(ctrl, *, running: bool, port: int | None = 8000, session_name: str = "llm-studio") -> dict:
    with ctrl.lock:
        prev = {
            "tunnel": dict(ctrl.state.get("tunnel") or {}),
            "tunnel_proc": ctrl.tunnel_proc,
            "bound_port": ctrl._tunnel_bound_port,
            "bound_session": ctrl._tunnel_bound_session,
        }
        if running and port is not None:
            fake_proc = MagicMock()
            fake_proc.pid = 12345
            fake_proc.poll.return_value = None
            ctrl.tunnel_proc = fake_proc
            ctrl._tunnel_bound_port = port
            ctrl._tunnel_bound_session = session_name
            ctrl.state["tunnel"] = {
                "running": True,
                "local_url": f"http://127.0.0.1:{port}/v1",
                "bind_hosts": ["127.0.0.1"],
                "pid": 12345,
                "port": port,
                "session_name": session_name,
            }
        else:
            ctrl.tunnel_proc = None
            ctrl._tunnel_bound_port = None
            ctrl._tunnel_bound_session = None
            ctrl.state["tunnel"] = {
                "running": False,
                "local_url": None,
                "bind_hosts": ["127.0.0.1"],
                "pid": None,
                "port": None,
                "session_name": None,
            }
        return prev


def _restore_tunnel_state(ctrl, prev: dict) -> None:
    with ctrl.lock:
        ctrl.tunnel_proc = prev["tunnel_proc"]
        ctrl._tunnel_bound_port = prev["bound_port"]
        ctrl._tunnel_bound_session = prev["bound_session"]
        ctrl.state["tunnel"] = dict(prev["tunnel"])


class ConcurrencyAndEngineTests(unittest.TestCase):
    def test_concurrency_calculator_across_gpus_and_kv_types(self):
        # Official default model: Qwen/Qwen4-35B-A3B-FP8 @ 262,144 context (0.90 util) -> G4=5, A100=2, H100=2
        self.assertEqual(DEFAULT_MODEL, "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(len(CURATED_MODELS), 1)
        self.assertEqual(CURATED_MODELS[0]["id"], "Qwen/Qwen4-35B-A3B-FP8")

        a100_default = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=262144,
            gpu_name_or_tier="NVIDIA A100-SXM4-80GB",
            detected_vram_mib=81920.0,
            gpu_mem_util=0.90,
        )
        self.assertEqual(a100_default["gpu_tier"], "A100")
        self.assertTrue(a100_default["known"])
        self.assertEqual(a100_default["recommended_seqs"], 2)
        self.assertEqual(a100_default["by_gpu"]["G4"], 5)
        self.assertEqual(a100_default["by_gpu"]["A100"], 2)
        self.assertEqual(a100_default["by_gpu"]["H100"], 2)

        g4_default = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=262144,
            gpu_name_or_tier="G4",
            gpu_mem_util=0.90,
        )
        self.assertEqual(g4_default["recommended_seqs"], 5)

        # Calibrated FP8 KV profile: A100-80GB @ 262,144 -> 4 users, G4 -> 6 users
        cold_fusion = "cbert33/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-FP8-KV-Calibrated"
        a100_fp8 = calculate_concurrency(
            model_id=cold_fusion,
            max_model_len=262144,
            gpu_name_or_tier="NVIDIA A100-SXM4-80GB",
            detected_vram_mib=81920.0,
        )
        self.assertEqual(a100_fp8["gpu_tier"], "A100")
        self.assertEqual(a100_fp8["recommended_seqs"], 4)
        self.assertEqual(a100_fp8["by_gpu"]["G4"], 6)
        self.assertEqual(a100_fp8["by_gpu"]["A100"], 4)
        self.assertEqual(a100_fp8["by_gpu"]["H100"], 4)

        g4_fp8 = calculate_concurrency(
            model_id=cold_fusion,
            max_model_len=262144,
            gpu_name_or_tier="G4",
        )
        self.assertEqual(g4_fp8["recommended_seqs"], 6)

        # A100-80GB + Qwen4-35B-A3B MoE @ 131,072 -> fits with calibrated MoE decode speed
        a100_q4_moe = calculate_concurrency(
            model_id="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            max_model_len=131072,
            gpu_name_or_tier="A100",
        )
        self.assertTrue(a100_q4_moe["known"])
        self.assertGreaterEqual(a100_q4_moe["recommended_seqs"], 4)
        self.assertGreater(a100_q4_moe["token_speed_estimate"]["decode_tps_high"], 45.0)
        self.assertLess(a100_q4_moe["token_speed_estimate"]["decode_tps_high"], 95.0)

        # A100-80GB + OrcaRouter 27B FP8 (gated) @ 262,144 -> known profile (2 users BF16 KV)
        a100_orca = calculate_concurrency(
            model_id="orcarouter/Qwen3.8-27B-Uncensored-FP8",
            max_model_len=262144,
            gpu_name_or_tier="A100",
        )
        self.assertTrue(a100_orca["known"])
        self.assertEqual(a100_orca["recommended_seqs"], 2)

    def test_simple_served_model_name_and_launch_script(self):
        self.assertEqual(DEFAULT_SERVED_NAME, "qwen4-35b-a3b")
        code = build_remote_vllm_launch_code(
            model=DEFAULT_MODEL,
            served_name=DEFAULT_SERVED_NAME,
            max_num_seqs=5,
            cfg={"max_model_len": 262144, "extra_vllm_args": "--gpu-memory-utilization 0.90"},
        )
        self.assertIn('cmd = list(cfg["cmd_argv"])', code)
        embedded = _extract_remote_cfg(code)
        self.assertEqual(embedded["served_name"], "qwen4-35b-a3b")
        self.assertEqual(embedded["max_num_seqs"], 5)
        self.assertEqual(
            embedded["cmd_argv"][:9],
            [
                "vllm",
                "serve",
                DEFAULT_MODEL,
                "--served-model-name",
                "qwen4-35b-a3b",
                "--max-model-len",
                "262144",
                "--max-num-seqs",
                "5",
            ],
        )
        self.assertIn("--host", embedded["cmd_argv"])
        self.assertIn("127.0.0.1", embedded["cmd_argv"])
        self.assertIn("--port", embedded["cmd_argv"])
        self.assertIn("8000", embedded["cmd_argv"])

    def test_duplicate_endpoint_dedup(self):
        raw = (
            "[llm-studio] gpu-a100-hm-zone0-example00001 | Hardware: A100 | Shape: High-RAM\n"
            "[?] gpu-a100-hm-zone0-example00001 | Hardware: A100 | Shape: High-RAM\n"
        )
        parsed = parse_sessions_output(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "llm-studio")

    def test_gguf_lora_and_legacy_v1_filtering_and_llama_concurrency_caps(self):
        siblings = [
            {"rfilename": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": int(20 * 1024**3)},
            {"rfilename": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size": int(13.75 * 1024**3)},
            {"rfilename": "v1/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": int(20 * 1024**3)},
            {"rfilename": "v1/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size": int(13.75 * 1024**3)},
            {"rfilename": "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", "size": int(35 * 1024**3)},
            {"rfilename": "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf", "size": int(23.01 * 1024**3)},
            {"rfilename": "lora/Qwen4-35B-A3B-Heretic-v2-LoRA.gguf", "size": int(0.19 * 1024**3)},
            {"rfilename": "v1/lora/Qwen4-35B-A3B-Heretic-LoRA.gguf", "size": int(0.13 * 1024**3)},
            {"rfilename": "mmproj-F16.gguf", "size": int(0.5 * 1024**3)},
        ]
        quants, mmproj, warnings = _collect_gguf_quants(siblings)
        self.assertEqual(warnings, [])
        self.assertEqual(mmproj, ["mmproj-F16.gguf"])
        quant_tags = [q["quant"] for q in quants]
        self.assertEqual(quant_tags, ["UD-Q4_K_XL", "UD-Q8_K_XL"])
        self.assertFalse(any("lora" in q["primary_file"].lower() for q in quants))
        self.assertFalse(any(q["primary_file"].startswith("v1/") for q in quants))

        # sanitize_model_meta also strips legacy LoRA & v1/ entries from pre-existing DB configs
        cleaned_legacy = sanitize_model_meta(
            {
                "verified": True,
                "model_id": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
                "format": "gguf",
                "gguf_quants": [
                    {"quant": "UD-Q4_K_XL", "primary_file": "Qwen4-UD-Q4_K_XL-00001-of-00002.gguf", "size_gib": 33.75},
                    {"quant": "UD-Q4_K_XL", "primary_file": "v1/Qwen4-UD-Q4_K_XL-00001-of-00002.gguf", "size_gib": 33.75},
                    {"quant": "GGUF", "primary_file": "lora/Qwen4-LoRA.gguf", "size_gib": 0.19},
                ],
            }
        )
        self.assertIsNotNone(cleaned_legacy)
        self.assertEqual([q["primary_file"] for q in cleaned_legacy["gguf_quants"]], ["Qwen4-UD-Q4_K_XL-00001-of-00002.gguf"])

        mock_meta = {
            "verified": True,
            "model_id": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
            "format": "gguf",
            "arch_known": True,
            "gguf_quants": quants,
            "kv_params": {
                "num_hidden_layers": 40,
                "full_attention_layers": 10,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_state_gib_per_seq": 0.15,
                "is_moe": True,
                "active_param_ratio": 0.086,
            },
        }
        q8_g4 = calculate_concurrency(
            model_id=mock_meta["model_id"],
            max_model_len=262144,
            gpu_name_or_tier="G4",
            engine="llama_cpp",
            model_meta=mock_meta,
            gguf_quant="UD-Q8_K_XL",
            kv_cache_dtype="q8_0",
            enable_ram_offload=True,
        )
        self.assertTrue(q8_g4["known"])
        self.assertLessEqual(q8_g4["recommended_seqs"], 4)
        self.assertGreaterEqual(q8_g4["token_speed_estimate"]["decode_tps_low"], 25.0)
        self.assertLessEqual(q8_g4["token_speed_estimate"]["decode_tps_high"], 65.0)
        self.assertEqual(q8_g4["by_gpu"]["L4"], 0)
        self.assertEqual(q8_g4["by_gpu"]["T4"], 0)

        q4_no_off = calculate_concurrency(
            model_id=mock_meta["model_id"],
            max_model_len=262144,
            gpu_name_or_tier="G4",
            engine="llama_cpp",
            model_meta=mock_meta,
            gguf_quant="UD-Q4_K_XL",
            kv_cache_dtype="q8_0",
            enable_ram_offload=False,
        )
        q4_with_off = calculate_concurrency(
            model_id=mock_meta["model_id"],
            max_model_len=262144,
            gpu_name_or_tier="G4",
            engine="llama_cpp",
            model_meta=mock_meta,
            gguf_quant="UD-Q4_K_XL",
            kv_cache_dtype="q8_0",
            enable_ram_offload=True,
        )
        self.assertEqual(q4_no_off["by_gpu"]["L4"], 0)
        self.assertEqual(q4_with_off["by_gpu"]["L4"], 1)

        llama_code = build_remote_llama_launch_code(
            model=mock_meta["model_id"],
            served_name="qwen4",
            max_num_seqs=4,
            cfg={"max_model_len": 262144},
        )
        self.assertIn("lora|loras|adapter|adapters", llama_code)
        self.assertNotIn("releases?per_page=", llama_code)
        self.assertIn(LLAMA_CPP_PINNED_TAG, llama_code)
        self.assertIn(LLAMA_CPP_PINNED_COMMIT, llama_code)
        self.assertIn("hmac.compare_digest", llama_code)
        self.assertIn("cudart-llama-", llama_code)
        self.assertIn("--list-devices", llama_code)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=native", llama_code)


class ApiAuthAndSecurityTests(unittest.TestCase):
    def setUp(self):
        _reset_all_rate_limits()

    def test_full_auth_csrf_headers_persistence_and_ratelimit(self):
        with TestClient(app) as client:
            # 1. Healthz works & enforces security headers (HSTS only on HTTPS or trusted proxy); OpenAPI docs disabled
            hz = client.get("/api/healthz")
            self.assertEqual(hz.status_code, 200)
            self.assertEqual(hz.headers.get("X-Frame-Options"), "DENY")
            self.assertEqual(hz.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertIn("default-src 'self'", hz.headers.get("Content-Security-Policy", ""))
            self.assertNotIn("Strict-Transport-Security", hz.headers)
            # Untrusted X-Forwarded-Proto must NOT emit HSTS
            hz_untrusted = client.get("/api/healthz", headers={"X-Forwarded-Proto": "https"})
            self.assertNotIn("Strict-Transport-Security", hz_untrusted.headers)
            # Trusted proxy peer + TRUST_PROXY_HEADERS=True DOES emit HSTS
            with patch("backend.app.TRUST_PROXY_HEADERS", True):
                with TestClient(app, client=("127.0.0.1", 50000)) as trusted_client:
                    hz_https = trusted_client.get("/api/healthz", headers={"X-Forwarded-Proto": "https"})
                    self.assertIn("max-age=31536000", hz_https.headers.get("Strict-Transport-Security", ""))
            # OpenAPI JSON schema must not be exposed
            oa = client.get("/openapi.json")
            self.assertNotIn("paths", oa.text)

            # 2. All API endpoints block unauthenticated access with 401
            for method, path in (
                ("GET", "/api/state"),
                ("POST", "/api/config"),
                ("POST", "/api/deploy"),
                ("POST", "/api/stop-session"),
            ):
                resp = client.request(method, path, json={}) if method == "POST" else client.get(path)
                self.assertEqual(resp.status_code, 401, f"{method} {path} should return 401")

            # 3. Cross-Origin CSRF attempt blocked with 403
            csrf = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "wrong"},
                headers={"Origin": "https://attacker.evil.invalid"},
            )
            self.assertEqual(csrf.status_code, 403)

            # 4. Login via fastapi-users sets HttpOnly SameSite=Strict cookie and grants access
            bad = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "wrongpassword"},
            )
            self.assertEqual(bad.status_code, 400)

            ok = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(ok.status_code, (200, 204))
            set_cookie = ok.headers.get("set-cookie", "")
            self.assertIn("llm_studio_session=", set_cookie)
            self.assertIn("HttpOnly", set_cookie)
            self.assertIn("samesite=strict", set_cookie.lower())
            token_val = client.cookies.get("llm_studio_session")
            self.assertTrue(token_val)

            # Simulate live A100-80GB GPU in controller and verify auto-concurrency = 2 & served alias = qwen4-35b-a3b
            ctrl = get_controller()
            with ctrl.lock:
                ctrl.state["remote"]["gpu"] = {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0}
            try:
                st = client.get("/api/state")
                self.assertEqual(st.status_code, 200)
                body = st.json()
                self.assertEqual(body["viewer"]["email"], "admin@example.com")
                self.assertEqual(body["config"]["served_model_name"], "qwen4-35b-a3b")
                self.assertEqual(body["concurrency"]["recommended_seqs"], 2)
                self.assertEqual(body["config"]["max_num_seqs"], 2)

                # Cookie-authenticated mutation without Origin/Sec-Fetch-Site/X-Requested-With fails closed (403)
                missing_csrf = client.post("/api/config", json={"served_model_name": "qwen4-35b-a3b"})
                self.assertEqual(missing_csrf.status_code, 403)

                # 5. Validation guards & DB config/audit persistence (with same-origin header)
                bad_repo = client.post(
                    "/api/config",
                    json={"model": "invalid model id with spaces"},
                    headers=SAME_ORIGIN_HEADERS,
                )
                self.assertEqual(bad_repo.status_code, 400)

                upd = client.post(
                    "/api/config",
                    json={"served_model_name": "qwen4-35b-a3b"},
                    headers=SAME_ORIGIN_HEADERS,
                )
                self.assertEqual(upd.status_code, 200)
                st2 = client.get("/api/state").json()
                self.assertTrue(any(a["action"] == "update_config" for a in st2["audits"]))
                self.assertTrue(any(a["action"] == "login" for a in st2["audits"]))

                # 6. Logout revokes token in database (replaying saved cookie value must 401!)
                lo = client.post("/api/auth/logout", headers=SAME_ORIGIN_HEADERS)
                self.assertIn(lo.status_code, (200, 204))
                client.cookies.set("llm_studio_session", token_val)
                after_logout = client.get("/api/state")
                self.assertEqual(after_logout.status_code, 401)
            finally:
                with ctrl.lock:
                    ctrl.state["remote"]["gpu"] = None

            # 7. Brute-force login rate limit returns 429 on 6th attempt within 60s
            reset_login_rate_limits()
            statuses = []
            for _ in range(6):
                r = client.post(
                    "/api/auth/login",
                    data={"username": "admin@example.com", "password": "wrong"},
                )
                statuses.append(r.status_code)
            self.assertEqual(statuses[:5], [400, 400, 400, 400, 400])
            self.assertEqual(statuses[5], 429)


class ColabOAuthSecurityTests(unittest.TestCase):
    def setUp(self):
        _reset_all_rate_limits()

    def test_parse_oauth_callback_input_variants(self):
        expected_state = "nonce-expected-state-value-123456"

        # Raw code accepted directly
        self.assertEqual(
            parse_oauth_callback_input("4/0MockAuthCode_ABC-123", expected_state),
            "4/0MockAuthCode_ABC-123",
        )

        # Full localhost redirect URL with matching state
        self.assertEqual(
            parse_oauth_callback_input(
                f"http://localhost:8080/?code=4%2F0MockLocalCode&state={expected_state}&scope=openid",
                expected_state,
            ),
            "4/0MockLocalCode",
        )

        # Full Google remote landing page URL with matching state
        self.assertEqual(
            parse_oauth_callback_input(
                f"https://sdk.cloud.google.com/applicationdefaultauthcode.html?state={expected_state}&code=4/0RemoteCode",
                expected_state,
            ),
            "4/0RemoteCode",
        )

        # Mismatched state must be rejected
        with self.assertRaises(ValueError) as ctx:
            parse_oauth_callback_input(
                "http://localhost:8080/?code=4/0MockLocalCode&state=tampered-state",
                expected_state,
            )
        self.assertIn("state mismatch", str(ctx.exception).lower())

        # Empty state parameter must also be rejected
        with self.assertRaises(ValueError):
            parse_oauth_callback_input(
                "http://localhost:8080/?code=4/0MockLocalCode&state=",
                expected_state,
            )

        # Untrusted host rejected
        with self.assertRaises(ValueError):
            parse_oauth_callback_input(
                f"https://evil.example.invalid/?code=4/0MockCode&state={expected_state}",
                expected_state,
            )

        # OAuth error callback rejected
        with self.assertRaises(ValueError):
            parse_oauth_callback_input(
                f"http://localhost:8080/?error=access_denied&state={expected_state}",
                expected_state,
            )

    def test_oauth_pkce_flow_security_and_no_secret_leakage(self):
        client_cfg = load_colab_oauth_client_config()
        real_client_secret = client_cfg.get("client_secret", "")

        def _fake_http_response(status_code: int, body: dict):
            resp = MagicMock()
            resp.status_code = status_code
            resp.json.return_value = body
            return resp

        with _browser_client() as client:
            # 1. Unauthenticated access to all Colab OAuth endpoints returns 401
            for path, payload in (
                ("/api/colab-oauth/start", None),
                ("/api/colab-oauth/finish", {"code": "mock-code"}),
                ("/api/colab-oauth/disconnect", None),
            ):
                r = client.post(path, json=payload) if payload is not None else client.post(path)
                self.assertEqual(r.status_code, 401, f"Unauthenticated POST {path} must return 401")

            # 2. Non-superuser authenticated user gets 403 Forbidden
            async def _create_regular_user():
                async with async_session_maker() as session:
                    user_db = SQLAlchemyUserDatabase(session, User)
                    existing = await user_db.get_by_email("viewer@example.com")
                    if existing is None:
                        mgr = UserManager(user_db)
                        await mgr.create(
                            UserCreate(
                                email="viewer@example.com",
                                password="RegularUserPass!2026",
                                is_superuser=False,
                                is_verified=True,
                            )
                        )

            asyncio.run(_create_regular_user())
            reg_login = client.post(
                "/api/auth/login",
                data={"username": "viewer@example.com", "password": "RegularUserPass!2026"},
            )
            self.assertIn(reg_login.status_code, (200, 204))
            for path, payload in (
                ("/api/colab-oauth/start", None),
                ("/api/colab-oauth/finish", {"code": "mock-code"}),
                ("/api/colab-oauth/disconnect", None),
            ):
                r = client.post(path, json=payload) if payload is not None else client.post(path)
                self.assertEqual(r.status_code, 403, f"Non-superuser POST {path} must return 403")
            client.post("/api/auth/logout")

            # 3. Login as superuser
            reset_login_rate_limits()
            reset_oauth_rate_limits()
            su_login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(su_login.status_code, (200, 204))

            # 4. Cross-origin CSRF attempts blocked with 403 on OAuth endpoints
            csrf_start = client.post(
                "/api/colab-oauth/start",
                headers={"Origin": "https://attacker.invalid"},
            )
            self.assertEqual(csrf_start.status_code, 403)
            csrf_finish = client.post(
                "/api/colab-oauth/finish",
                json={"code": "mock-code"},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            self.assertEqual(csrf_finish.status_code, 403)

            ctrl = get_controller()
            collected_responses: list[str] = []

            # 5. Start PKCE flow: validate strict Google URL, S256 challenge, state, scopes, no-store
            start_resp = client.post("/api/colab-oauth/start")
            self.assertEqual(start_resp.status_code, 200)
            self.assertEqual(start_resp.headers.get("cache-control"), "no-store")
            start_body = start_resp.json()
            collected_responses.append(start_resp.text)

            auth_url = start_body.get("auth_url") or ""
            self.assertTrue(auth_url.startswith(GOOGLE_AUTH_URL_PREFIX))
            parsed_auth = urlparse(auth_url)
            qs = parse_qs(parsed_auth.query)
            self.assertEqual(qs.get("response_type"), ["code"])
            self.assertEqual(qs.get("code_challenge_method"), ["S256"])
            self.assertEqual(qs.get("access_type"), ["offline"])
            self.assertIn("consent", (qs.get("prompt") or [""])[0])
            self.assertIn("select_account", (qs.get("prompt") or [""])[0])
            self.assertEqual(set((qs.get("scope") or [""])[0].split()), set(COLAB_PUBLIC_SCOPES))

            pending = ctrl._pending_oauth
            self.assertIsNotNone(pending)
            assert pending is not None
            expected_challenge = (
                base64.urlsafe_b64encode(hashlib.sha256(pending.code_verifier.encode("ascii")).digest())
                .rstrip(b"=")
                .decode("ascii")
            )
            self.assertEqual(qs.get("code_challenge"), [expected_challenge])
            self.assertEqual(qs.get("state"), [pending.state])
            # Pending verifier & secret must never be exposed in start response or /api/state
            self.assertNotIn(pending.code_verifier, start_resp.text)
            if real_client_secret:
                self.assertNotIn(real_client_secret, start_resp.text)

            state_mid = client.get("/api/state")
            self.assertEqual(state_mid.status_code, 200)
            self.assertIsNone(state_mid.json()["state"]["oauth_flow"]["auth_url"])
            self.assertNotIn(pending.state, state_mid.text)
            self.assertNotIn(pending.code_verifier, state_mid.text)

            # 6. Finish flow #1 using a RAW Google authorization code
            token_access_1 = "mock-access-token-primary-001"
            token_refresh_1 = "mock-refresh-token-primary-001"
            captured_post_data: dict[str, str] = {}

            def _mock_post_1(url, data=None, **kwargs):
                captured_post_data.clear()
                captured_post_data.update(data or {})
                return _fake_http_response(
                    200,
                    {
                        "access_token": token_access_1,
                        "refresh_token": token_refresh_1,
                        "expires_in": 3600,
                        "scope": " ".join(COLAB_PUBLIC_SCOPES),
                        "token_type": "Bearer",
                    },
                )

            def _mock_get_1(url, headers=None, **kwargs):
                self.assertEqual((headers or {}).get("Authorization"), f"Bearer {token_access_1}")
                return _fake_http_response(200, {"email": "first.user@example.com"})

            with (
                patch("backend.colab_engine.httpx.post", side_effect=_mock_post_1),
                patch("backend.colab_engine.httpx.get", side_effect=_mock_get_1),
                patch.object(ctrl, "refresh_colab_status") as mock_refresh,
            ):
                fin1 = client.post("/api/colab-oauth/finish", json={"code": "4/0RawMockCode001"})
                self.assertEqual(fin1.status_code, 200)
                self.assertEqual(fin1.headers.get("cache-control"), "no-store")
                fin1_body = fin1.json()
                collected_responses.append(fin1.text)
                self.assertTrue(fin1_body["ok"])
                self.assertEqual(fin1_body["email"], "first.user@example.com")
                mock_refresh.assert_called_once_with(include_probe=False, must_run=True)

            # Verify PKCE verifier & code were sent to token endpoint
            self.assertEqual(captured_post_data.get("code"), "4/0RawMockCode001")
            self.assertEqual(captured_post_data.get("code_verifier"), pending.code_verifier)
            self.assertEqual(captured_post_data.get("grant_type"), "authorization_code")

            # Verify keyring persisted in colab_cli's exact format with 0600 file permissions
            kr = PlaintextKeyring()
            self.assertTrue(os.path.isfile(kr.file_path))
            file_mode = stat.S_IMODE(os.stat(kr.file_path).st_mode)
            self.assertEqual(file_mode, 0o600, f"Keyring file must be 0600, got {oct(file_mode)}")
            stored_json_1 = kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)
            self.assertIsNotNone(stored_json_1)
            creds_1 = Credentials.from_authorized_user_info(json.loads(stored_json_1))
            self.assertEqual(creds_1.refresh_token, token_refresh_1)
            self.assertEqual(creds_1.token, token_access_1)

            # Single-use: replaying finish must fail with 400
            replay = client.post("/api/colab-oauth/finish", json={"code": "4/0RawMockCode001"})
            self.assertEqual(replay.status_code, 400)

            # 7. State mismatch rejection on callback URL MUST return 400 and NOT clobber existing token
            start2 = client.post("/api/colab-oauth/start")
            self.assertEqual(start2.status_code, 200)
            bad_state_resp = client.post(
                "/api/colab-oauth/finish",
                json={"code": "http://localhost:8080/?code=4/0BadStateCode&state=wrong-nonce-xyz"},
            )
            self.assertEqual(bad_state_resp.status_code, 400)
            self.assertIn("state mismatch", bad_state_resp.json()["detail"].lower())
            # Existing working credential must remain untouched
            self.assertEqual(
                Credentials.from_authorized_user_info(
                    json.loads(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
                ).refresh_token,
                token_refresh_1,
            )

            # 8. Failed Google token exchange MUST NOT clobber existing token and must not leak raw error body
            start3 = client.post("/api/colab-oauth/start")
            self.assertEqual(start3.status_code, 200)
            with patch(
                "backend.colab_engine.httpx.post",
                return_value=_fake_http_response(
                    400,
                    {"error": "invalid_grant", "error_description": "raw-internal-detail-do-not-leak"},
                ),
            ):
                failed_ex = client.post("/api/colab-oauth/finish", json={"code": "4/0ExpiredGrantCode"})
                self.assertEqual(failed_ex.status_code, 400)
                self.assertNotIn("raw-internal-detail-do-not-leak", failed_ex.text)
            self.assertEqual(
                Credentials.from_authorized_user_info(
                    json.loads(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
                ).refresh_token,
                token_refresh_1,
            )

            # 9. Expired 5-minute TTL flow must be rejected with 400
            start_exp = client.post("/api/colab-oauth/start")
            self.assertEqual(start_exp.status_code, 200)
            assert ctrl._pending_oauth is not None
            ctrl._pending_oauth.expires_mono = time.monotonic() - 1.0
            exp_resp = client.post("/api/colab-oauth/finish", json={"code": "4/0TooLateCode"})
            self.assertEqual(exp_resp.status_code, 400)
            self.assertIn("expired", exp_resp.json()["detail"].lower())
            self.assertIsNone(ctrl._pending_oauth)

            # 10. Switch account using FULL localhost callback URL with matching state
            reset_oauth_rate_limits()
            start4 = client.post("/api/colab-oauth/start")
            self.assertEqual(start4.status_code, 200)
            auth_url_4 = start4.json()["auth_url"]
            state_4 = parse_qs(urlparse(auth_url_4).query)["state"][0]

            token_access_2 = "mock-access-token-second-002"
            token_refresh_2 = "mock-refresh-token-second-002"
            with (
                patch(
                    "backend.colab_engine.httpx.post",
                    return_value=_fake_http_response(
                        200,
                        {
                            "access_token": token_access_2,
                            "refresh_token": token_refresh_2,
                            "expires_in": 3600,
                            "scope": " ".join(COLAB_PUBLIC_SCOPES),
                        },
                    ),
                ),
                patch(
                    "backend.colab_engine.httpx.get",
                    return_value=_fake_http_response(200, {"email": "second.user@example.com"}),
                ),
                patch.object(ctrl, "refresh_colab_status") as mock_refresh_2,
            ):
                callback_url = f"http://localhost:8765/callback?code=4%2F0SwitchCode002&state={state_4}&scope=openid"
                fin2 = client.post("/api/colab-oauth/finish", json={"code": callback_url})
                self.assertEqual(fin2.status_code, 200)
                collected_responses.append(fin2.text)
                self.assertEqual(fin2.json()["email"], "second.user@example.com")
                mock_refresh_2.assert_called_once_with(include_probe=False, must_run=True)

            # Keyring updated cleanly with 0600 permissions
            self.assertEqual(stat.S_IMODE(os.stat(kr.file_path).st_mode), 0o600)
            creds_2 = Credentials.from_authorized_user_info(
                json.loads(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            )
            self.assertEqual(creds_2.refresh_token, token_refresh_2)

            # 11. Verify ZERO token/secret leakage across /api/state, events, audits, and OAuth responses
            st_final = client.get("/api/state")
            self.assertEqual(st_final.status_code, 200)
            collected_responses.append(st_final.text)
            all_api_text = "\n".join(collected_responses)
            sensitive_values = [
                token_access_1,
                token_refresh_1,
                token_access_2,
                token_refresh_2,
                pending.code_verifier,
            ]
            if real_client_secret:
                sensitive_values.append(real_client_secret)
            for secret_val in sensitive_values:
                self.assertNotIn(secret_val, all_api_text, "Sensitive OAuth material leaked in API output/logs")

            audits = st_final.json()["audits"]
            self.assertTrue(any(a["action"] == "colab_oauth_start" for a in audits))
            self.assertTrue(
                any(a["action"] == "colab_oauth_finish" and "second.user@example.com" in a["detail"] for a in audits)
            )

            # 12. Disconnect clears keyring token and account state when idle
            def _mock_idle_colab(args, **kwargs):
                cp = MagicMock()
                cp.returncode = 0
                cp.stderr = ""
                if args and args[0] == "usage":
                    cp.stdout = "Current balance: 100.0\nUsage rate: 0.0\nActive assignments: 0\n"
                else:
                    cp.stdout = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_idle_colab),
                patch(
                    "backend.colab_engine.httpx.post",
                    return_value=_fake_http_response(200, {}),
                ) as mock_revoke_post,
            ):
                disc = client.post("/api/colab-oauth/disconnect")
            self.assertEqual(disc.status_code, 200)
            self.assertTrue(disc.json()["disconnected"])
            self.assertEqual(disc.json()["previous_email"], "second.user@example.com")
            mock_revoke_post.assert_called_once()
            self.assertEqual(mock_revoke_post.call_args.args[0], GOOGLE_REVOKE_URL)
            self.assertEqual(mock_revoke_post.call_args.kwargs.get("data"), {"token": token_refresh_2})
            self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            st_after_disc = client.get("/api/state").json()
            self.assertEqual(st_after_disc["state"]["account"], {})

            # 13. Dedicated OAuth rate limit returns 429 on 11th request within 60s
            reset_oauth_rate_limits()
            oauth_statuses = [client.post("/api/colab-oauth/start").status_code for _ in range(11)]
            self.assertEqual(oauth_statuses[:10], [200] * 10)
            self.assertEqual(oauth_statuses[10], 429)


class ColabDisconnectSafetyGuardTests(unittest.TestCase):
    def setUp(self):
        _reset_all_rate_limits()

    @staticmethod
    def _completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
        cp = MagicMock()
        cp.returncode = returncode
        cp.stdout = stdout
        cp.stderr = stderr
        return cp

    @staticmethod
    def _seed_connected_account(ctrl, email: str = "operator@example.com", token_tag: str = "guard-token"):
        creds = Credentials(
            token=f"access-{token_tag}",
            refresh_token=f"refresh-{token_tag}",
            token_uri="https://oauth2.googleapis.com/token",
            client_id="client-example.apps.googleusercontent.com",
            client_secret="not-a-real-secret",
            scopes=list(COLAB_PUBLIC_SCOPES),
        )
        ctrl._save_oauth_token_to_keyring(creds.to_json())
        with ctrl.lock:
            ctrl.state["account"] = {
                "auth_provider": "oauth2",
                "email": email,
                "expires_in": "55m",
            }
            ctrl.state["auto_enabled"] = True

    def test_disconnect_runtime_safety_guard_all_paths(self):
        kr = PlaintextKeyring()
        active_sessions_stdout = (
            "[llm-studio] gpu-a100-hm-zone0-example00001 | Hardware: A100 | Shape: High-RAM\n"
        )
        active_usage_stdout = "Current balance: 88.5\nUsage rate: 11.77\nActive assignments: 1\n"
        idle_usage_stdout = "Current balance: 88.5\nUsage rate: 0.0\nActive assignments: 0\n"

        with _browser_client() as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()
            mock_revoke_ok = MagicMock(status_code=200)

            # --- Path 1: 409 block when runtime is active (even if cached sessions were stale) ---
            self._seed_connected_account(ctrl, email="billing.user@example.com", token_tag="p1")
            with ctrl.lock:
                ctrl.state["sessions"] = []
                ctrl.state["usage"]["active_assignments"] = 0

            def _mock_live_active(args, **kwargs):
                if args == ["sessions"]:
                    return self._completed(0, active_sessions_stdout)
                if args == ["usage"]:
                    return self._completed(0, active_usage_stdout)
                return self._completed(0, "")

            with patch.object(ctrl, "_run_colab", side_effect=_mock_live_active):
                r_empty = client.post("/api/colab-oauth/disconnect")
                r_obj = client.post("/api/colab-oauth/disconnect", json={})

            for resp in (r_empty, r_obj):
                self.assertEqual(resp.status_code, 409)
                self.assertEqual(resp.headers.get("cache-control"), "no-store")
                body = resp.json()
                self.assertEqual(body["code"], "ACTIVE_RUNTIME_RUNNING")
                self.assertIn("Active Colab GPU runtime(s)", body["detail"])
                self.assertEqual(len(body["active_sessions"]), 1)
                self.assertEqual(body["active_sessions"][0]["endpoint"], "gpu-a100-hm-zone0-example00001")
                self.assertEqual(body["active_assignments"], 1)

            # Keyring credentials and account state MUST remain intact
            self.assertIsNotNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            self.assertEqual(ctrl.state["account"].get("email"), "billing.user@example.com")

            # Also verify 409 when sessions list is empty but usage.active_assignments > 0
            def _mock_assignment_only(args, **kwargs):
                if args == ["sessions"]:
                    return self._completed(0, "")
                if args == ["usage"]:
                    return self._completed(0, active_usage_stdout)
                return self._completed(0, "")

            with patch.object(ctrl, "_run_colab", side_effect=_mock_assignment_only):
                r_assign = client.post("/api/colab-oauth/disconnect", json={})
            self.assertEqual(r_assign.status_code, 409)
            self.assertEqual(r_assign.json()["code"], "ACTIVE_RUNTIME_RUNNING")
            self.assertEqual(r_assign.json()["active_assignments"], 1)
            self.assertIsNotNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))

            # --- Path 2: 409 when force_keep_running=True but confirm_phrase is missing or wrong ---
            with patch.object(ctrl, "_run_colab", side_effect=_mock_live_active):
                for bad_payload in (
                    {"force_keep_running": True},
                    {"force_keep_running": True, "confirm_phrase": ""},
                    {"force_keep_running": True, "confirm_phrase": "disconnect"},
                    {"force_keep_running": True, "confirm_phrase": "CONFIRM"},
                ):
                    r_bad = client.post("/api/colab-oauth/disconnect", json=bad_payload)
                    self.assertEqual(r_bad.status_code, 409, f"Expected 409 for payload {bad_payload}")
                    self.assertEqual(r_bad.json()["code"], "ACTIVE_RUNTIME_RUNNING")
            self.assertIsNotNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))

            # Verify POST /api/colab-oauth/start while runtime active works and preserves active token if abandoned
            reset_oauth_rate_limits()
            switch_start = client.post("/api/colab-oauth/start")
            self.assertEqual(switch_start.status_code, 200)
            self.assertTrue((switch_start.json().get("auth_url") or "").startswith(GOOGLE_AUTH_URL_PREFIX))
            self.assertIsNotNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))

            # --- Path 3: 200 force disconnect with confirm_phrase == "DISCONNECT" ---
            reset_oauth_rate_limits()
            force_calls: list[list[str]] = []

            def _mock_force_active(args, **kwargs):
                force_calls.append(list(args))
                return _mock_live_active(args, **kwargs)

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_force_active),
                patch.object(ctrl, "stop_tunnel", wraps=ctrl.stop_tunnel) as mock_stop_tunnel,
                patch("backend.colab_engine.httpx.post", return_value=mock_revoke_ok),
            ):
                r_force = client.post(
                    "/api/colab-oauth/disconnect",
                    json={"force_keep_running": True, "confirm_phrase": "DISCONNECT"},
                )

            self.assertEqual(r_force.status_code, 200)
            self.assertEqual(r_force.headers.get("cache-control"), "no-store")
            fbody = r_force.json()
            self.assertTrue(fbody["ok"])
            self.assertTrue(fbody["disconnected"])
            self.assertTrue(fbody["forced_with_active_runtimes"])
            self.assertEqual(fbody["previous_email"], "billing.user@example.com")
            self.assertFalse(ctrl.state["auto_enabled"])
            mock_stop_tunnel.assert_called()
            # colab stop MUST NOT have been invoked on force_keep_running
            self.assertFalse(any(cmd and cmd[0] == "stop" for cmd in force_calls))
            self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            self.assertEqual(ctrl.state["account"], {})

            st_after_force = client.get("/api/state").json()
            self.assertTrue(
                any(
                    a["action"] == "colab_oauth_disconnect"
                    and "active_runtimes_left_billing" in a["detail"]
                    for a in st_after_force["audits"]
                ),
                "Audit log must record active runtimes intentionally left billing",
            )

            # --- Path 4a: 200 stop_runtimes_first=True stops every session BEFORE wiping keyring ---
            reset_oauth_rate_limits()
            self._seed_connected_account(ctrl, email="stopfirst@example.com", token_tag="p4")
            two_sessions_stdout = (
                "[llm-studio] gpu-a100-hm-zone0-example00001 | Hardware: A100 | Shape: High-RAM\n"
                "[?] gpu-h100-hm-zone0-example00002 | Hardware: H100 | Shape: High-RAM\n"
            )
            call_order: list[str] = []
            stopped_endpoints: set[str] = set()

            def _mock_stop_first(args, **kwargs):
                if args == ["sessions"]:
                    call_order.append("sessions")
                    if len(stopped_endpoints) >= 2:
                        return self._completed(0, "")
                    return self._completed(0, two_sessions_stdout)
                if args == ["usage"]:
                    call_order.append("usage")
                    if len(stopped_endpoints) >= 2:
                        return self._completed(0, idle_usage_stdout)
                    return self._completed(0, "Current balance: 50.0\nUsage rate: 20.0\nActive assignments: 2\n")
                if len(args) == 3 and args[0] == "stop" and args[1] == "-s":
                    call_order.append(f"stop:{args[2]}")
                    # Keyring MUST still exist while stop commands are running!
                    self.assertIsNotNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
                    stopped_endpoints.add(args[2])
                    return self._completed(0, "[colab] Session terminated.\n")
                if args == ["whoami"]:
                    return self._completed(0, "Auth provider: oauth2\nEmail: stopfirst@example.com\n")
                return self._completed(0, "")

            orig_delete = ctrl._delete_oauth_token_from_keyring

            def _tracked_delete():
                call_order.append("delete_keyring")
                return orig_delete()

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_stop_first),
                patch.object(ctrl, "_delete_oauth_token_from_keyring", side_effect=_tracked_delete),
                patch.object(ctrl, "stop_tunnel", wraps=ctrl.stop_tunnel) as mock_stop_tunnel_2,
                patch("backend.colab_engine.httpx.post", return_value=mock_revoke_ok),
            ):
                r_stop = client.post(
                    "/api/colab-oauth/disconnect",
                    json={"stop_runtimes_first": True},
                )

            self.assertEqual(r_stop.status_code, 200)
            sbody = r_stop.json()
            self.assertTrue(sbody["ok"])
            self.assertTrue(sbody["disconnected"])
            self.assertFalse(sbody["forced_with_active_runtimes"])
            self.assertEqual(
                sbody["stopped_sessions"],
                ["gpu-a100-hm-zone0-example00001", "gpu-h100-hm-zone0-example00002"],
            )
            self.assertFalse(ctrl.state["auto_enabled"])
            mock_stop_tunnel_2.assert_called()
            self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))

            # Strictly verify both stops completed BEFORE delete_keyring
            del_idx = call_order.index("delete_keyring")
            stop1_idx = call_order.index("stop:gpu-a100-hm-zone0-example00001")
            stop2_idx = call_order.index("stop:gpu-h100-hm-zone0-example00002")
            self.assertLess(stop1_idx, del_idx)
            self.assertLess(stop2_idx, del_idx)

            # --- Path 4b: stop_runtimes_first=True failure MUST NOT wipe keyring ---
            reset_oauth_rate_limits()
            self._seed_connected_account(ctrl, email="stopfail@example.com", token_tag="p4fail")

            def _mock_stop_fails(args, **kwargs):
                if args == ["sessions"]:
                    return self._completed(0, active_sessions_stdout)
                if args == ["usage"]:
                    return self._completed(0, active_usage_stdout)
                if args and args[0] == "stop":
                    return self._completed(1, "", "API unavailable")
                if args == ["whoami"]:
                    return self._completed(0, "Auth provider: oauth2\nEmail: stopfail@example.com\n")
                return self._completed(0, "")

            with patch.object(ctrl, "_run_colab", side_effect=_mock_stop_fails):
                r_stop_fail = client.post(
                    "/api/colab-oauth/disconnect",
                    json={"stop_runtimes_first": True},
                )
            self.assertIn(r_stop_fail.status_code, (409, 500))
            self.assertEqual(r_stop_fail.json()["code"], "STOP_RUNTIME_FAILED")
            # Credentials MUST remain intact!
            self.assertIsNotNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            self.assertEqual(ctrl.state["account"].get("email"), "stopfail@example.com")

            # --- Path 5: 200 when idle (no active sessions and active_assignments == 0) ---
            reset_oauth_rate_limits()
            self._seed_connected_account(ctrl, email="idle.user@example.com", token_tag="p5")
            with ctrl.lock:
                ctrl.state["sessions"] = []
                ctrl.state["usage"]["active_assignments"] = 0

            def _mock_idle(args, **kwargs):
                if args == ["usage"]:
                    return self._completed(0, idle_usage_stdout)
                return self._completed(0, "")

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_idle),
                patch("backend.colab_engine.httpx.post", return_value=mock_revoke_ok),
            ):
                r_idle = client.post("/api/colab-oauth/disconnect", json={})
            self.assertEqual(r_idle.status_code, 200)
            self.assertTrue(r_idle.json()["disconnected"])
            self.assertEqual(r_idle.json()["previous_email"], "idle.user@example.com")
            self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            self.assertEqual(ctrl.state["account"], {})


class GpuEligibilityAndGatingTests(unittest.TestCase):
    def setUp(self):
        _reset_all_rate_limits()

    def test_parse_colab_gpu_eligibility_variants(self):
        free_parsed = parse_colab_gpu_eligibility(
            {
                "subscriptionTier": "SUBSCRIPTION_TIER_NONE",
                "paidComputeUnitsBalance": 0,
                "eligibleAccelerators": [
                    {"variant": "VARIANT_GPU", "models": ["T4"]},
                    {"variant": "VARIANT_TPU", "models": ["V5E1"]},
                ],
            }
        )
        self.assertEqual(free_parsed["subscription_tier"], "FREE")
        self.assertEqual(free_parsed["eligible_gpus"], ["T4"])
        self.assertEqual(free_parsed["supported_gpus"], {"G4": False, "H100": False, "A100": False})
        self.assertFalse(free_parsed["has_any_supported_gpu"])

        pro_plus_parsed = parse_colab_gpu_eligibility(
            {
                "subscriptionTier": "SUBSCRIPTION_TIER_PRO_PLUS",
                "paidComputeUnitsBalance": 250.0,
                "eligibleAccelerators": [
                    {"variant": "VARIANT_GPU", "models": ["G4", "H100", "A100", "L4", "T4"]},
                ],
            }
        )
        self.assertEqual(pro_plus_parsed["subscription_tier"], "PRO_PLUS")
        self.assertEqual(pro_plus_parsed["supported_gpus"], {"G4": True, "H100": True, "A100": True})
        self.assertTrue(pro_plus_parsed["has_any_supported_gpu"])

        flat_pro_parsed = parse_colab_gpu_eligibility(
            {
                "subscriptionTier": "SUBSCRIPTION_TIER_PRO",
                "eligibleGpus": ["T4", "L4", "A100"],
            }
        )
        self.assertEqual(flat_pro_parsed["subscription_tier"], "PRO")
        self.assertEqual(flat_pro_parsed["supported_gpus"], {"G4": False, "H100": False, "A100": True})
        self.assertTrue(flat_pro_parsed["has_any_supported_gpu"])

        # Exact live ccu-info 5-key shape (no subscriptionTier field)
        live_ccu_parsed = parse_colab_gpu_eligibility(
            {
                "assignmentsCount": 1,
                "consumptionRateHourly": 13.1,
                "currentBalance": 250.5,
                "eligibleGpus": ["H100", "G4", "A100", "L4", "T4"],
                "eligibleTpus": ["V6E1", "V5E1"],
            }
        )
        self.assertEqual(live_ccu_parsed["subscription_tier"], "PAID")
        self.assertTrue(live_ccu_parsed["eligible_gpus_known"])
        self.assertEqual(live_ccu_parsed["supported_gpus"], {"G4": True, "H100": True, "A100": True})
        self.assertTrue(live_ccu_parsed["has_any_supported_gpu"])

    def test_fail_open_vs_zero_cu_eligibility(self):
        with _browser_client() as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()

            # 1. Fail-open when ccu-info check fails but user has positive CU balance -> can_launch=True
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "paid.user@example.com"}
                ctrl.state["sessions"] = []
                ctrl.state["usage"]["balance_cu"] = 120.0
                ctrl.state["gpu_availability"]["checked"] = False
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(ctrl, "_fetch_colab_user_info", return_value=None):
                avail_paid = ctrl.refresh_gpu_availability(force=True)
            self.assertFalse(avail_paid["checked"])
            self.assertEqual(avail_paid["subscription_tier"], "PAID")
            self.assertTrue(avail_paid["can_launch"])
            self.assertIsNone(avail_paid["reason"])
            self.assertEqual(client.post("/api/auto", json={"enabled": True}).status_code, 200)
            ctrl.set_auto_enabled(False)

            # 2. Zero CU balance when eligibleGpus not returned -> FREE, can_launch=False, 400
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "zero.cu@example.com"}
                ctrl.state["sessions"] = []
                ctrl.state["usage"]["balance_cu"] = 0.0
                ctrl.state["gpu_availability"]["checked"] = False
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(ctrl, "_fetch_colab_user_info", return_value=None):
                avail_zero = ctrl.refresh_gpu_availability(force=True)
                self.assertEqual(avail_zero["subscription_tier"], "FREE")
                self.assertFalse(avail_zero["can_launch"])
                self.assertIn("Compute Units", avail_zero["reason"] or "")
                auto_zero = client.post("/api/auto", json={"enabled": True})
            self.assertEqual(auto_zero.status_code, 400)
            self.assertIn("Compute Units", auto_zero.json()["detail"])

    def test_gpu_eligibility_indicator_and_auto_launch_gating(self):
        with _browser_client() as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()

            # 1. Unlinked account -> can_launch=False, POST /api/auto enabled=True returns 400
            ctrl._delete_oauth_token_from_keyring()
            with ctrl.lock:
                ctrl.state["account"] = {}
                ctrl.state["sessions"] = []
                ctrl._last_gpu_avail_ts = 0.0
            avail_unlinked = ctrl.refresh_gpu_availability(force=True)
            self.assertEqual(avail_unlinked["subscription_tier"], "UNLINKED")
            self.assertFalse(avail_unlinked["has_any_supported_gpu"])
            self.assertFalse(avail_unlinked["can_launch"])
            self.assertIn("Connect", avail_unlinked["reason"] or "")

            st_unlinked = client.get("/api/state").json()["state"]["gpu_availability"]
            self.assertEqual(st_unlinked["subscription_tier"], "UNLINKED")
            self.assertFalse(st_unlinked["can_launch"])

            auto_unlinked = client.post("/api/auto", json={"enabled": True})
            self.assertEqual(auto_unlinked.status_code, 400)
            self.assertIn("Connect", auto_unlinked.json()["detail"])

            # Disabling auto is always allowed
            self.assertEqual(client.post("/api/auto", json={"enabled": False}).status_code, 200)

            # 2. FREE account (eligible_gpus=["T4"]) -> has_any_supported_gpu=False, can_launch=False, 400
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "free.user@example.com"}
                ctrl.state["sessions"] = []
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(
                ctrl,
                "_fetch_colab_user_info",
                return_value={
                    "subscriptionTier": "SUBSCRIPTION_TIER_FREE",
                    "eligibleAccelerators": [{"variant": "VARIANT_GPU", "models": ["T4"]}],
                },
            ):
                avail_free = ctrl.refresh_gpu_availability(force=True)

            self.assertTrue(avail_free["checked"])
            self.assertEqual(avail_free["subscription_tier"], "FREE")
            self.assertEqual(avail_free["eligible_gpus"], ["T4"])
            self.assertEqual(avail_free["supported_gpus"], {"G4": False, "H100": False, "A100": False})
            self.assertFalse(avail_free["has_any_supported_gpu"])
            self.assertFalse(avail_free["can_launch"])
            self.assertIn("FREE", avail_free["reason"] or "")

            st_free = client.get("/api/state").json()["state"]["gpu_availability"]
            self.assertFalse(st_free["has_any_supported_gpu"])
            self.assertFalse(st_free["can_launch"])

            auto_free = client.post("/api/auto", json={"enabled": True})
            self.assertEqual(auto_free.status_code, 400)
            self.assertIn("FREE", auto_free.json()["detail"])

            # 3. PRO_PLUS account (eligible_gpus=["G4", "H100", "A100"]) -> can_launch=True, 200
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "proplus.user@example.com"}
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(
                ctrl,
                "_fetch_colab_user_info",
                return_value={
                    "subscriptionTier": "SUBSCRIPTION_TIER_PRO_PLUS",
                    "paidComputeUnitsBalance": 500.0,
                    "eligibleAccelerators": [
                        {"variant": "VARIANT_GPU", "models": ["G4", "H100", "A100", "L4", "T4"]}
                    ],
                },
            ):
                avail_pro_plus = ctrl.refresh_gpu_availability(force=True)

            self.assertTrue(avail_pro_plus["checked"])
            self.assertEqual(avail_pro_plus["subscription_tier"], "PRO_PLUS")
            self.assertEqual(avail_pro_plus["supported_gpus"], {"G4": True, "H100": True, "A100": True})
            self.assertTrue(avail_pro_plus["has_any_supported_gpu"])
            self.assertTrue(avail_pro_plus["can_launch"])
            self.assertIsNone(avail_pro_plus["reason"])

            auto_pro_plus = client.post("/api/auto", json={"enabled": True})
            self.assertEqual(auto_pro_plus.status_code, 200)
            self.assertTrue(ctrl.state["auto_enabled"])
            client.post("/api/auto", json={"enabled": False})

            # 4. Partial eligibility (PRO with only A100) skips ineligible G4/H100 during provisioning
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "pro.a100@example.com"}
                ctrl.state["auto_enabled"] = True
                ctrl.state["sessions"] = []
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(
                ctrl,
                "_fetch_colab_user_info",
                return_value={
                    "subscriptionTier": "SUBSCRIPTION_TIER_PRO",
                    "eligibleAccelerators": [{"variant": "VARIANT_GPU", "models": ["A100", "T4"]}],
                },
            ):
                avail_pro = ctrl.refresh_gpu_availability(force=True)
            self.assertEqual(avail_pro["supported_gpus"], {"G4": False, "H100": False, "A100": True})
            self.assertTrue(avail_pro["can_launch"])

            requested_gpus: list[str] = []

            def _mock_assign_run(args, **kwargs):
                cp = MagicMock()
                cp.stderr = ""
                if args and args[0] == "new" and "--gpu" in args:
                    requested_gpus.append(args[args.index("--gpu") + 1])
                    cp.returncode = 1
                    cp.stdout = ""
                    return cp
                if args == ["usage"]:
                    cp.returncode = 0
                    cp.stdout = "Current balance: 100.0\nUsage rate: 0.0\nActive assignments: 0\n"
                    return cp
                cp.returncode = 0
                cp.stdout = ""
                return cp

            with patch.object(ctrl, "_run_colab", side_effect=_mock_assign_run):
                ctrl._attempt_assign_and_run()
            self.assertEqual(requested_gpus, ["A100"])
            ctrl.set_auto_enabled(False)

    def test_tos_acceptance_detection_pauses_and_clears(self):
        # 1. Generic HTTP 503 capacity hints from colab_cli must NOT trigger false-positive ToS lockouts
        generic_503 = (
            "[colab] Backend returned HTTP 503 while allocating G4. If this is a newly entitled "
            "or first-time Colab account, open https://colab.research.google.com/ once in a browser "
            "to accept the Colab Terms of Service. Otherwise, capacity for G4 may be temporarily unavailable."
        )
        self.assertFalse(_is_tos_error(generic_503))
        self.assertTrue(_is_tos_error("[colab] Allocation refused (precondition failed)."))
        self.assertTrue(_is_tos_error("FAILED_PRECONDITION: User must accept Terms of Service"))
        self.assertTrue(_is_tos_error("Error: TOS required for this account"))
        self.assertFalse(_is_tos_error("Connection timed out while contacting backend"))
        self.assertFalse(_is_tos_error("status: ok"))

        with _browser_client() as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()

            # Seed an eligible PRO_PLUS account with auto_enabled=True
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "newpro@example.com"}
                ctrl.state["sessions"] = []
                ctrl.state["auto_enabled"] = True
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(
                ctrl,
                "_fetch_colab_user_info",
                return_value={
                    "subscriptionTier": "SUBSCRIPTION_TIER_PRO_PLUS",
                    "eligibleAccelerators": [{"variant": "VARIANT_GPU", "models": ["G4", "H100", "A100"]}],
                },
            ):
                ctrl.refresh_gpu_availability(force=True)

            # 1b. Generic HTTP 503 falls through the GPU chain without pausing or setting colab_tos_required
            fallback_attempts: list[str] = []

            def _mock_503_fallback(args, **kwargs):
                cp = MagicMock()
                if args and args[0] == "new" and "--gpu" in args:
                    fallback_attempts.append(args[args.index("--gpu") + 1])
                    cp.returncode = 1
                    cp.stdout = ""
                    cp.stderr = generic_503
                    return cp
                if args == ["usage"]:
                    cp.returncode = 0
                    cp.stdout = "Current balance: 100.0\nUsage rate: 0.0\nActive assignments: 0\n"
                    cp.stderr = ""
                    return cp
                cp.returncode = 0
                cp.stdout = ""
                cp.stderr = ""
                return cp

            with patch.object(ctrl, "_run_colab", side_effect=_mock_503_fallback):
                ctrl._attempt_assign_and_run()
            self.assertEqual(fallback_attempts, ["G4", "H100", "A100"])
            self.assertFalse(ctrl.state["colab_tos_required"])
            self.assertTrue(ctrl.state["auto_enabled"])
            self.assertEqual(ctrl.state["phase"], "waiting_retry")

            # 2. Definite precondition/ToS rejection pauses auto-provisioning immediately
            tos_stderr = "FAILED_PRECONDITION: User must accept Google Colab Terms of Service before allocating a runtime."
            assign_attempts: list[list[str]] = []

            def _mock_tos_assign(args, **kwargs):
                cp = MagicMock()
                if args and args[0] == "new":
                    assign_attempts.append(list(args))
                    cp.returncode = 1
                    cp.stdout = ""
                    cp.stderr = tos_stderr
                    return cp
                if args == ["usage"]:
                    cp.returncode = 0
                    cp.stdout = "Current balance: 100.0\nUsage rate: 0.0\nActive assignments: 0\n"
                    cp.stderr = ""
                    return cp
                cp.returncode = 0
                cp.stdout = ""
                cp.stderr = ""
                return cp

            with patch.object(ctrl, "_run_colab", side_effect=_mock_tos_assign):
                ctrl._attempt_assign_and_run()

            # Must stop after the very first GPU attempt without blind retries
            self.assertEqual(len(assign_attempts), 1)
            snap = client.get("/api/state").json()["state"]
            self.assertTrue(snap["colab_tos_required"])
            self.assertIn("Terms of Service", snap["colab_tos_detail"] or "")
            self.assertEqual(snap["phase"], "tos_acceptance_required")
            self.assertFalse(snap["auto_enabled"])

            # 3. Re-enabling launch via POST /api/auto clears colab_tos_required cleanly
            re_enable = client.post("/api/auto", json={"enabled": True})
            self.assertEqual(re_enable.status_code, 200)
            snap_cleared = client.get("/api/state").json()["state"]
            self.assertFalse(snap_cleared["colab_tos_required"])
            self.assertIsNone(snap_cleared["colab_tos_detail"])
            self.assertTrue(snap_cleared["auto_enabled"])
            ctrl.set_auto_enabled(False)

            # 4. ToS error during refresh_colab_status sets flag, and active session / force_check clears it
            def _mock_usage_tos(args, **kwargs):
                cp = MagicMock()
                if args == ["usage"]:
                    cp.returncode = 1
                    cp.stdout = ""
                    cp.stderr = "FAILED_PRECONDITION: accept Colab Terms of Service"
                    return cp
                cp.returncode = 0
                cp.stdout = ""
                cp.stderr = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_usage_tos),
                patch.object(ctrl, "_fetch_colab_user_info", return_value=None),
            ):
                ctrl.refresh_colab_status(include_probe=False)
            self.assertTrue(ctrl.state["colab_tos_required"])
            self.assertEqual(ctrl.state["phase"], "tos_acceptance_required")

            def _mock_clean_refresh(args, **kwargs):
                cp = MagicMock()
                cp.returncode = 0
                cp.stderr = ""
                if args == ["usage"]:
                    cp.stdout = "Current balance: 100.0\nUsage rate: 0.0\nActive assignments: 0\n"
                elif args == ["whoami"]:
                    cp.stdout = "Auth provider: oauth2\nEmail: newpro@example.com\n"
                else:
                    cp.stdout = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_clean_refresh),
                patch.object(
                    ctrl,
                    "_fetch_colab_user_info",
                    return_value={
                        "subscriptionTier": "SUBSCRIPTION_TIER_PRO_PLUS",
                        "eligibleAccelerators": [{"variant": "VARIANT_GPU", "models": ["G4", "H100", "A100"]}],
                    },
                ),
            ):
                ctrl.refresh_colab_status(include_probe=False, force_check=True)
            self.assertFalse(ctrl.state["colab_tos_required"])
            self.assertIsNone(ctrl.state["colab_tos_detail"])
            self.assertEqual(ctrl.state["phase"], "idle")


class CostGuardRegionScrubAndChatTests(unittest.TestCase):
    def setUp(self):
        _reset_all_rate_limits()

    def test_region_parser_and_session_attachment(self):
        self.assertEqual(parse_colab_region("gpu-a100-hm-euw4a0-example00001"), "Europe West 4 (NL)")
        self.assertEqual(parse_colab_region("gpu-h100-s-usc1b1-example00002"), "US Central 1 (IA)")
        self.assertEqual(parse_colab_region("gpu-g4-s-ase1a0-example00003"), "Asia SE 1 (SG)")
        self.assertEqual(parse_colab_region("gpu-a100-hm-as1b0-example00004"), "Asia South 1 (IN)")
        self.assertEqual(parse_colab_region("gpu-a100-hm-ane1c0-example00005"), "Asia NE 1 (JP)")
        self.assertIsNone(parse_colab_region("gpu-a100-hm-zone0-example00001"))

        raw = "[llm-studio] gpu-a100-hm-euw4a0-example00001 | Hardware: A100 | Shape: High-RAM\n"
        parsed = parse_sessions_output(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].get("region"), "Europe West 4 (NL)")

    def test_remote_secret_scrubbing_in_code_and_history(self):
        launch_code = build_remote_vllm_launch_code(
            model=DEFAULT_MODEL,
            served_name=DEFAULT_SERVED_NAME,
            max_num_seqs=4,
            cfg={"max_model_len": 262144, "extra_vllm_args": "--gpu-memory-utilization 0.92"},
            hf_token="hf_mock_test_token_12345",
            vllm_api_key="sk-mock-vllm-secret-67890",
        )
        self.assertIn('cfg.pop("hf_token"', launch_code)
        self.assertIn('cfg.pop("vllm_api_key"', launch_code)
        self.assertIn('env.pop("HF_TOKEN", None)', launch_code)
        self.assertIn('env.pop("VLLM_API_KEY", None)', launch_code)
        self.assertIn("del cfg, env, _hf_tok, _vllm_key", launch_code)

        probe_code = build_remote_probe_code("sk-mock-probe-key-12345")
        compile(probe_code, "<remote_probe>", "exec")
        self.assertNotIn("sk-mock-probe-key-12345", probe_code)
        self.assertNotIn("PROBE_KEY", probe_code)
        self.assertNotIn("VLLM_API_KEY", probe_code)

        with TestClient(app):
            ctrl = get_controller()
            hist_dir = os.path.join(os.environ["XDG_CONFIG_HOME"], "colab-cli", "history")
            os.makedirs(hist_dir, exist_ok=True)
            hist_file = os.path.join(hist_dir, "llm-studio.jsonl")
            with open(hist_file, "w", encoding="utf-8") as fh:
                fh.write('{"event_type":"execution","code":"print(1)"}\n')
                fh.write('{"event_type":"execution","code":"env[\\"VLLM_API_KEY\\"] = \\"secret\\""}\n')
                fh.write('{"event_type":"execution","code":"env[\\"HF_TOKEN\\"] = \\"secret\\""}\n')
            ctrl._scrub_colab_cli_history()
            with open(hist_file, encoding="utf-8") as fh:
                remaining = fh.read()
            self.assertIn("print(1)", remaining)
            self.assertNotIn("VLLM_API_KEY", remaining)
            self.assertNotIn("HF_TOKEN", remaining)

    def test_cost_guard_idle_and_spend_cap_triggers(self):
        with _browser_client() as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()

            # Validation bounds
            self.assertEqual(client.post("/api/config", json={"idle_stop_minutes": 2}).status_code, 400)
            self.assertEqual(client.post("/api/config", json={"max_session_hours": 30}).status_code, 400)
            self.assertEqual(client.post("/api/config", json={"max_session_cu_spend": 5000}).status_code, 400)
            try:
                ok_cfg = client.post(
                    "/api/config",
                    json={
                        "idle_stop_enabled": True,
                        "idle_stop_minutes": 15,
                        "max_session_hours": 0,
                        "max_session_cu_spend": 0,
                    },
                )
                self.assertEqual(ok_cfg.status_code, 200)

                now = time.time()
                with ctrl.lock:
                    ctrl.state["sessions"] = [
                        {
                            "name": ctrl.config["session_name"],
                            "endpoint": "gpu-a100-hm-euw4a0-example00001",
                            "hardware": "A100",
                            "region": "Europe West 4 (NL)",
                        }
                    ]
                    ctrl.state["usage"]["balance_cu"] = 100.0
                    ctrl.state["auto_enabled"] = True
                    ctrl._tracked_session_endpoint = "gpu-a100-hm-euw4a0-example00001"
                    ctrl._session_started_ts = now - 1800
                    ctrl._session_start_cu = 100.0
                    ctrl._last_active_ts = now - (20 * 60)  # 20m idle >= 15m cap

                with patch.object(ctrl, "stop_remote_session") as mock_stop:
                    reason = ctrl.evaluate_cost_guard(now=now)
                self.assertIsNotNone(reason)
                self.assertIn("Idle auto-stop", reason or "")
                mock_stop.assert_called_once_with(ctrl.config["session_name"])
                self.assertEqual(ctrl.state["phase"], "stopped_cost_guard")
                self.assertFalse(ctrl.state["auto_enabled"])

                # Spend cap trigger
                ctrl.validate_and_update_config(
                    {"idle_stop_enabled": False, "max_session_cu_spend": 25.0, "max_session_hours": 0.0}
                )
                with ctrl.lock:
                    ctrl.state["sessions"] = [
                        {
                            "name": ctrl.config["session_name"],
                            "endpoint": "gpu-a100-hm-euw4a0-example00001",
                            "hardware": "A100",
                        }
                    ]
                    ctrl.state["usage"]["balance_cu"] = 70.0  # spent 30.0 CU >= 25.0 cap
                    ctrl._tracked_session_endpoint = "gpu-a100-hm-euw4a0-example00001"
                    ctrl._session_started_ts = now - 600
                    ctrl._session_start_cu = 100.0
                    ctrl._last_active_ts = now

                with patch.object(ctrl, "stop_remote_session") as mock_stop_2:
                    reason2 = ctrl.evaluate_cost_guard(now=now)
                self.assertIsNotNone(reason2)
                self.assertIn("CU spend cap", reason2 or "")
                mock_stop_2.assert_called_once_with(ctrl.config["session_name"])
                self.assertEqual(ctrl.state["phase"], "stopped_cost_guard")
            finally:
                client.post(
                    "/api/config",
                    json={
                        "idle_stop_enabled": False,
                        "idle_stop_minutes": 30,
                        "max_session_hours": 0,
                        "max_session_cu_spend": 0,
                    },
                )
                with ctrl.lock:
                    ctrl.state["sessions"] = []

    def test_builtin_quick_test_chat_endpoint(self):
        with _browser_client() as client:
            # 1. Unauthenticated returns 401
            self.assertEqual(
                client.post("/api/chat/test", json={"prompt": "hi"}).status_code,
                401,
            )

            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))

            # 2. Validation bounds
            self.assertEqual(client.post("/api/chat/test", json={"prompt": "   "}).status_code, 400)
            self.assertEqual(
                client.post("/api/chat/test", json={"prompt": "hi", "max_tokens": 4}).status_code,
                400,
            )
            self.assertEqual(
                client.post("/api/chat/test", json={"prompt": "hi", "max_tokens": 4096}).status_code,
                400,
            )

            ctrl = get_controller()
            secret_vllm_key = "sk-internal-test-key-never-expose"
            with ctrl.lock:
                prev_vllm_key = ctrl.env_vars.get("VLLM_API_KEY", "")
                ctrl.env_vars["VLLM_API_KEY"] = secret_vllm_key
                ctrl._last_active_ts = 1.0
            prev_tunnel = _set_tunnel_state(ctrl, running=False)

            try:
                # Stopped tunnel returns 503 before touching upstream HTTP client
                r_down = client.post("/api/chat/test", json={"prompt": "Say hi", "max_tokens": 128})
                self.assertEqual(r_down.status_code, 503)

                _set_tunnel_state(ctrl, running=True, port=8000)
                captured: dict[str, object] = {}

                def _fake_stream(method, url, json=None, headers=None, **kwargs):
                    captured["method"] = method
                    captured["url"] = url
                    captured["json"] = json
                    captured["headers"] = headers
                    return _make_fake_chat_stream(
                        status_code=200,
                        body={
                            "model": "qwen3-32b",
                            "choices": [
                                {
                                    "message": {
                                        "content": "Hello from Qwen3!",
                                        "reasoning_content": "Brief reasoning check.",
                                    }
                                }
                            ],
                        },
                    )

                with patch.object(app.state.chat_http_client, "stream", side_effect=_fake_stream):
                    r_ok = client.post(
                        "/api/chat/test",
                        json={"prompt": "Say hi", "max_tokens": 128},
                    )

                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.headers.get("cache-control"), "no-store")
                self.assertNotIn(secret_vllm_key, r_ok.text)
                body = r_ok.json()
                self.assertEqual(body["reply"], "Hello from Qwen3!")
                self.assertEqual(body["reasoning"], "Brief reasoning check.")
                self.assertEqual(body["model"], "qwen3-32b")
                self.assertIsInstance(body["latency_ms"], int)
                self.assertEqual(captured["method"], "POST")
                self.assertEqual(captured["url"], "http://127.0.0.1:8000/v1/chat/completions")
                self.assertEqual((captured["headers"] or {}).get("Authorization"), f"Bearer {secret_vllm_key}")
                self.assertGreater(ctrl._last_active_ts or 0.0, 100.0)
            finally:
                _restore_tunnel_state(ctrl, prev_tunnel)
                with ctrl.lock:
                    ctrl.env_vars["VLLM_API_KEY"] = prev_vllm_key


class MultiEngineLaunchSecurityAndInspectTests(unittest.TestCase):
    def setUp(self):
        _reset_all_rate_limits()

    @staticmethod
    def _login_admin(client: TestClient) -> None:
        resp = client.post(
            "/api/auth/login",
            data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
        )
        assert resp.status_code in (200, 204), f"Login failed: {resp.status_code} {resp.text}"

    @staticmethod
    def _reset_controller_defaults(ctrl) -> None:
        ctrl.validate_and_update_config(
            {
                "engine": "vllm",
                "model": DEFAULT_MODEL,
                "served_model_name": DEFAULT_SERVED_NAME,
                "gguf_file": "",
                "gguf_quant": "",
                "model_meta": None,
                "max_model_len": 262144,
                "auto_concurrency": True,
                "max_num_seqs": 4,
                "enable_ram_offload": False,
                "gpu_chain": ["G4", "H100", "A100"],
                "extra_vllm_args": (
                    "--gpu-memory-utilization 0.92 --max-num-batched-tokens 16384 "
                    "--enable-chunked-prefill --reasoning-parser qwen3 "
                    "--enable-auto-tool-choice --tool-call-parser qwen3_coder"
                ),
                "extra_sglang_args": (
                    "--mem-fraction-static 0.88 --attention-backend flashinfer "
                    "--reasoning-parser qwen3 --tool-call-parser qwen3_coder"
                ),
                "extra_llama_args": "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --n-gpu-layers 999",
                "extra_polystrata_args": "",
            }
        )

    def test_launch_command_injection_and_escape_blocking_all_engines(self):
        with _browser_client() as client:
            # 1. Auth gating
            self.assertEqual(client.get("/api/launch-command/schema").status_code, 401)
            self.assertEqual(
                client.post("/api/launch-command/validate", json={"command": "vllm serve org/repo"}).status_code,
                401,
            )

            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

            # 2. Schema endpoint returns all 3 engines + canonical preview with no-store
            schema_resp = client.get("/api/launch-command/schema")
            self.assertEqual(schema_resp.status_code, 200)
            self.assertEqual(schema_resp.headers.get("cache-control"), "no-store")
            schema_body = schema_resp.json()
            self.assertEqual(set(schema_body["engines"].keys()), {"vllm", "sglang", "llama_cpp", "polystrata"})
            self.assertIn("--host", schema_body["protected_flags"])
            self.assertIn("--port", schema_body["protected_flags"])
            self.assertIn("--api-key", schema_body["protected_flags"])
            self.assertTrue(schema_body["canonical_command"].startswith("vllm serve "))

            # 3. Exhaustive shell injection, escape chars, smuggling, unknown & protected flags
            malicious_commands = [
                f"vllm serve {DEFAULT_MODEL} && id",
                f"vllm serve {DEFAULT_MODEL} || true",
                f"vllm serve {DEFAULT_MODEL}; cat /etc/passwd",
                f"vllm serve {DEFAULT_MODEL} | sh",
                f"vllm serve {DEFAULT_MODEL} $(id)",
                f"vllm serve {DEFAULT_MODEL} `id`",
                f"vllm serve {DEFAULT_MODEL}\nid",
                f"vllm serve {DEFAULT_MODEL}\rid",
                f"vllm serve {DEFAULT_MODEL}\x00id",
                f'vllm serve {DEFAULT_MODEL} "quoted"',
                f"vllm serve {DEFAULT_MODEL} 'quoted'",
                f"vllm serve {DEFAULT_MODEL} \\--enforce-eager",
                f"vllm serve {DEFAULT_MODEL} > /tmp/x",
                f"vllm serve {DEFAULT_MODEL} < /etc/passwd",
                f"vllm serve {DEFAULT_MODEL} --evil-flag 1",
                f"vllm serve {DEFAULT_MODEL} --host 0.0.0.0",
                f"vllm serve {DEFAULT_MODEL} --host=0.0.0.0",
                f"vllm serve {DEFAULT_MODEL} --port 9999",
                f"vllm serve {DEFAULT_MODEL} --api-key leaked",
                f"vllm serve {DEFAULT_MODEL} --chat-template /etc/passwd",
                f"vllm serve {DEFAULT_MODEL} --lora-modules a=b",
                f"vllm serve {DEFAULT_MODEL} --gpu-memory-utilization=0.92;id",
                f"vllm serve {DEFAULT_MODEL} --enable-chunked-prefill=true",
                "python3 -m sglang.launch_server --model-path org/repo && id",
                "python3 -c os.system --model-path org/repo",
                "python3 -m http.server --model-path org/repo",
                "python3 -m sglang.launch_server --model-path org/repo --host 0.0.0.0",
                "python3 -m sglang.launch_server --model-path org/repo --unknown-flag 1",
                "llama-server --hf-repo org/repo --hf-file ../../etc/passwd.gguf",
                "llama-server --hf-repo org/repo --hf-file /etc/passwd.gguf",
                "llama-server --hf-repo org/repo -m /content/evil.gguf",
                "llama-server --hf-repo org/repo --port 8080",
                "llama-server --hf-repo org/repo --api-key bad",
                "llama-server --hf-repo org/repo --flash-attn on & id",
                "bash -c whoami",
            ]

            for bad_cmd in malicious_commands:
                reset_launch_validate_rate_limits()
                r_val = client.post("/api/launch-command/validate", json={"command": bad_cmd})
                self.assertEqual(r_val.status_code, 400, f"validate must reject: {bad_cmd!r}")
                self.assertEqual(r_val.headers.get("cache-control"), "no-store")

                r_cfg = client.post("/api/config", json={"launch_command": bad_cmd})
                self.assertEqual(r_cfg.status_code, 400, f"/api/config must reject: {bad_cmd!r}")

            # Extra args & gguf_file injection / traversal checks on /api/config
            for bad_patch in (
                {"extra_vllm_args": "--gpu-memory-utilization 0.92 && id"},
                {"extra_vllm_args": "--host 0.0.0.0"},
                {"extra_vllm_args": "--served-model-name hijack"},
                {"extra_sglang_args": "--mem-fraction-static 0.88; whoami"},
                {"extra_sglang_args": "--api-key steal"},
                {"extra_llama_args": "--flash-attn on | cat /etc/passwd"},
                {"extra_llama_args": "--alias override"},
                {"extra_polystrata_args": "--kv q8_0 && id"},
                {"extra_polystrata_args": "--parallel 4"},
                {"extra_polystrata_args": "--kv-whole --kv-resident 2048"},
                {"gguf_file": "../../etc/passwd.gguf"},
                {"gguf_file": "/etc/passwd.gguf"},
                {"gguf_file": "model.gguf;id"},
                {"model_meta": {"model_id": "org/repo", "padding": "x" * 70000}},
            ):
                r_bad = client.post("/api/config", json=bad_patch)
                self.assertEqual(r_bad.status_code, 400, f"Expected 400 for patch {bad_patch.keys()}")

            # Verify rate limiting on /api/launch-command/validate (61st request returns 429)
            reset_launch_validate_rate_limits()
            valid_cmd = f"vllm serve {DEFAULT_MODEL} --served-model-name qwen3-32b --max-model-len 262144 --max-num-seqs 4"
            statuses = [
                client.post("/api/launch-command/validate", json={"command": valid_cmd}).status_code
                for _ in range(61)
            ]
            self.assertEqual(statuses[:60], [200] * 60)
            self.assertEqual(statuses[60], 429)

    def test_valid_full_command_editing_vllm_sglang_and_llama(self):
        with _browser_client() as client:
            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)
            try:
                # 1. Valid vLLM full command edit
                vllm_cmd = (
                    "vllm serve Qwen/Qwen3-30B-A3B-FP8 --served-model-name qwen3-moe "
                    "--max-model-len 131072 --max-num-seqs 2 --gpu-memory-utilization 0.90 "
                    "--kv-cache-dtype fp8 --enforce-eager"
                )
                r_v = client.post("/api/launch-command/validate", json={"command": vllm_cmd, "engine": "vllm"})
                self.assertEqual(r_v.status_code, 200)
                self.assertTrue(r_v.json()["valid"])
                self.assertEqual(r_v.json()["parsed"]["engine"], "vllm")

                save_v = client.post("/api/config", json={"launch_command": vllm_cmd})
                self.assertEqual(save_v.status_code, 200)
                body_v = save_v.json()
                self.assertEqual(body_v["config"]["engine"], "vllm")
                self.assertEqual(body_v["config"]["model"], "Qwen/Qwen3-30B-A3B-FP8")
                self.assertEqual(body_v["config"]["served_model_name"], "qwen3-moe")
                self.assertEqual(body_v["config"]["max_model_len"], 131072)
                self.assertEqual(body_v["config"]["max_num_seqs"], 2)
                self.assertIn("--kv-cache-dtype fp8", body_v["launch_command_preview"])
                self.assertIn("--enforce-eager", body_v["launch_command_preview"])

                # Regression: explicit max_num_seqs edit in launch_command must stick even if patch includes auto_concurrency=True
                self._reset_controller_defaults(ctrl)
                with ctrl.lock:
                    ctrl.state["remote"]["gpu"] = {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0}
                override_cmd = (
                    f"vllm serve {DEFAULT_MODEL} --served-model-name qwen3-32b "
                    "--max-model-len 262144 --max-num-seqs 2 --gpu-memory-utilization 0.92"
                )
                save_override = client.post(
                    "/api/config",
                    json={"auto_concurrency": True, "launch_command": override_cmd},
                )
                self.assertEqual(save_override.status_code, 200)
                override_body = save_override.json()
                self.assertEqual(override_body["config"]["max_num_seqs"], 2)
                self.assertFalse(override_body["config"]["auto_concurrency"])
                self.assertIn("--max-num-seqs 2", override_body["launch_command_preview"])
                with ctrl.lock:
                    ctrl.state["remote"]["gpu"] = None

                # Default vLLM 27B still blocks L4/T4 in gpu_chain
                bad_gpu_vllm = client.post("/api/config", json={"gpu_chain": ["G4", "L4", "T4"]})
                self.assertEqual(bad_gpu_vllm.status_code, 400)

                # 2. Valid SGLang full command edit
                sglang_cmd = (
                    "python3 -m sglang.launch_server --model-path Qwen/Qwen3-30B-A3B-FP8 "
                    "--served-model-name qwen3-sglang --context-length 65536 --max-running-requests 3 "
                    "--mem-fraction-static 0.88 --attention-backend flashinfer --reasoning-parser qwen3"
                )
                r_sg = client.post("/api/launch-command/validate", json={"command": sglang_cmd, "engine": "sglang"})
                self.assertEqual(r_sg.status_code, 200)
                self.assertEqual(r_sg.json()["parsed"]["engine"], "sglang")

                save_sg = client.post("/api/config", json={"launch_command": sglang_cmd})
                self.assertEqual(save_sg.status_code, 200)
                body_sg = save_sg.json()
                self.assertEqual(body_sg["config"]["engine"], "sglang")
                self.assertEqual(body_sg["config"]["served_model_name"], "qwen3-sglang")
                self.assertEqual(body_sg["config"]["max_model_len"], 65536)
                self.assertEqual(body_sg["config"]["max_num_seqs"], 3)
                self.assertTrue(body_sg["launch_command_preview"].startswith("python3 -m sglang.launch_server"))

                # 3. Valid llama-server GGUF full command edit + L4/T4 allowed in gpu_chain
                llama_cmd = (
                    "llama-server --hf-repo unsloth/Example-27B-GGUF "
                    "--hf-file Example-27B-Q4_K_M-00001-of-00002.gguf "
                    "--alias example-gguf --ctx-size 32768 --parallel 2 "
                    "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --n-gpu-layers 64"
                )
                r_ll = client.post("/api/launch-command/validate", json={"command": llama_cmd, "engine": "llama_cpp"})
                self.assertEqual(r_ll.status_code, 200)
                self.assertEqual(r_ll.json()["parsed"]["engine"], "llama_cpp")
                self.assertEqual(r_ll.json()["parsed"]["gguf_file"], "Example-27B-Q4_K_M-00001-of-00002.gguf")
                # Total --ctx-size 32768 / --parallel 2 -> per-slot max_model_len 16384
                self.assertEqual(r_ll.json()["parsed"]["max_model_len"], 16384)

                save_ll = client.post(
                    "/api/config",
                    json={"launch_command": llama_cmd, "gpu_chain": ["G4", "A100", "L4", "T4"]},
                )
                self.assertEqual(save_ll.status_code, 200)
                body_ll = save_ll.json()
                self.assertEqual(body_ll["config"]["engine"], "llama_cpp")
                self.assertEqual(body_ll["config"]["gguf_file"], "Example-27B-Q4_K_M-00001-of-00002.gguf")
                self.assertEqual(body_ll["config"]["gpu_chain"], ["G4", "A100", "L4", "T4"])
                self.assertTrue(body_ll["launch_command_preview"].startswith("llama-server --hf-repo "))
                self.assertIn("--ctx-size 32768 --parallel 2", body_ll["launch_command_preview"])

                # 4. Valid polystrata-server GGUF full command edit + expert_tier args + parallel<=16
                poly_cmd = (
                    "polystrata-server --hf-repo unsloth/Qwen3.6-35B-A3B-GGUF "
                    "--hf-file Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf "
                    "--alias qwen36-poly --max-context 65536 --parallel 4 "
                    "--kv q8_0 --ram-experts-mib 16384 --basinkv"
                )
                r_ps = client.post("/api/launch-command/validate", json={"command": poly_cmd, "engine": "polystrata"})
                self.assertEqual(r_ps.status_code, 200)
                self.assertEqual(r_ps.json()["parsed"]["engine"], "polystrata")
                self.assertEqual(r_ps.json()["parsed"]["max_model_len"], 65536)
                self.assertEqual(r_ps.json()["parsed"]["max_num_seqs"], 4)
                self.assertEqual(r_ps.json()["parsed"]["gguf_file"], "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")

                save_ps = client.post(
                    "/api/config",
                    json={"launch_command": poly_cmd, "gpu_chain": ["G4", "A100", "L4", "T4"]},
                )
                self.assertEqual(save_ps.status_code, 200)
                body_ps = save_ps.json()
                self.assertEqual(body_ps["config"]["engine"], "polystrata")
                self.assertEqual(body_ps["config"]["max_num_seqs"], 4)
                self.assertTrue(body_ps["launch_command_preview"].startswith("polystrata-server --hf-repo "))
                self.assertIn("--max-context 65536 --parallel 4", body_ps["launch_command_preview"])
                self.assertIn("--basinkv", body_ps["launch_command_preview"])

                # Verify /api/state exposes preview, schema, and all 5 GPU tiers
                st = client.get("/api/state").json()
                self.assertIn("launch_command_preview", st)
                self.assertIn("allowed_launch_args", st)
                self.assertEqual(
                    set(st["state"]["gpu_availability"]["all_gpus"].keys()),
                    {"G4", "H100", "A100", "L4", "T4"},
                )
            finally:
                with ctrl.lock:
                    ctrl.state["remote"]["gpu"] = None
                self._reset_controller_defaults(ctrl)
                client.post("/api/config", json=ctrl.get_config_snapshot())

    def test_hf_model_inspect_endpoint_gguf_safetensors_and_errors(self):
        def _fake_stream(status_code: int, body: dict | bytes):
            raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
            r = MagicMock()
            r.status_code = status_code
            r.headers = {}
            r.iter_bytes.return_value = iter([raw])
            cm = MagicMock()
            cm.__enter__.return_value = r
            cm.__exit__.return_value = False
            return cm

        clear_hf_inspect_cache()
        with _browser_client() as client:
            # 1. Auth required
            self.assertEqual(
                client.post("/api/model/inspect", json={"model": "org/repo"}).status_code,
                401,
            )

            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)
            secret_hf = "hf_super_secret_token_never_echo_999"
            with ctrl.lock:
                prev_hf = ctrl.env_vars.get("HF_TOKEN", "")
                ctrl.env_vars["HF_TOKEN"] = secret_hf

            try:
                # 2. SSRF / invalid repo ID rejected with 400 before network call
                with patch("backend.hf_inspector.httpx.Client") as mock_client_cls:
                    for bad_id in (
                        "http://169.254.169.254/latest/meta-data",
                        "../etc/passwd",
                        "org/repo && id",
                        "no-slash",
                    ):
                        resp = client.post("/api/model/inspect", json={"model": bad_id})
                        self.assertEqual(resp.status_code, 400, f"Should reject invalid model_id {bad_id!r}")
                    mock_client_cls.assert_not_called()

                # 3. Multi-quant GGUF with split shards + mmproj excluded + base_model config.json
                gib = 1024 ** 3
                gguf_api_payload = {
                    "id": "unsloth/Example-27B-GGUF",
                    "gated": False,
                    "cardData": {"base_model": "base-org/Example-27B"},
                    "siblings": [
                        {"rfilename": "mmproj-F16.gguf", "size": int(0.8 * gib)},
                        {"rfilename": "Example-27B-Q4_K_M-00001-of-00002.gguf", "size": int(9.0 * gib)},
                        {"rfilename": "Example-27B-Q4_K_M-00002-of-00002.gguf", "size": int(7.5 * gib)},
                        {"rfilename": "Example-27B-Q6_K.gguf", "size": int(22.0 * gib)},
                    ],
                }
                base_cfg_payload = {
                    "architectures": ["Qwen3ForCausalLM"],
                    "num_hidden_layers": 64,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "max_position_embeddings": 131072,
                }

                def _mock_gguf_stream(method, url, headers=None, **kwargs):
                    self.assertEqual(method, "GET")
                    self.assertTrue(url.startswith("https://huggingface.co/"))
                    if "/api/models/unsloth/Example-27B-GGUF" in url:
                        return _fake_stream(200, gguf_api_payload)
                    if "/base-org/Example-27B/raw/main/config.json" in url:
                        return _fake_stream(200, base_cfg_payload)
                    return _fake_stream(404, {})

                clear_hf_inspect_cache()
                fake_gguf_cls = _make_fake_hf_client_cls(_mock_gguf_stream)
                with patch("backend.hf_inspector.httpx.Client", fake_gguf_cls):
                    r_gguf = client.post(
                        "/api/model/inspect",
                        json={"model": "unsloth/Example-27B-GGUF", "max_model_len": 32768, "gpu_tier": "A100"},
                    )
                    r_gguf_q6 = client.post(
                        "/api/model/inspect",
                        json={
                            "model": "unsloth/Example-27B-GGUF",
                            "gguf_quant": "Q6_K",
                            "max_model_len": 32768,
                            "gpu_tier": "A100",
                        },
                    )
                # Second call reused cached verified inspection via a single httpx.Client session
                self.assertEqual(fake_gguf_cls.created_count, 1)

                self.assertEqual(r_gguf.status_code, 200)
                self.assertEqual(r_gguf.headers.get("cache-control"), "no-store")
                self.assertNotIn(secret_hf, r_gguf.text)
                g_body = r_gguf.json()
                insp = g_body["inspection"]
                self.assertTrue(insp["verified"])
                self.assertEqual(insp["format"], "gguf")
                self.assertEqual(insp["recommended_engine"], "llama_cpp")
                self.assertTrue(insp["has_multiple_quants"])
                self.assertEqual(len(insp["gguf_quants"]), 2)
                q4 = next(q for q in insp["gguf_quants"] if q["quant"] == "Q4_K_M")
                self.assertEqual(q4["shard_count"], 2)
                self.assertAlmostEqual(q4["size_gib"], 16.5, places=1)
                self.assertEqual(q4["primary_file"], "Example-27B-Q4_K_M-00001-of-00002.gguf")
                self.assertTrue(g_body["concurrency"]["known"])
                self.assertAlmostEqual(g_body["concurrency"]["weights_gib"], 16.5, places=1)
                self.assertAlmostEqual(r_gguf_q6.json()["concurrency"]["weights_gib"], 22.0, places=1)

                # 4. Safetensors repos: FP8, AWQ (4-bit), BF16 (16-bit)
                for repo_id, qcfg, torch_dtype, size_g, expected_bits in (
                    ("vendor/Model-FP8", {"quant_method": "fp8"}, "bfloat16", 28.0, 8.0),
                    ("vendor/Model-AWQ", {"quant_method": "awq", "bits": 4}, "float16", 15.0, 4.0),
                    ("vendor/Model-BF16", None, "bfloat16", 54.0, 16.0),
                ):
                    clear_hf_inspect_cache()
                    st_api = {
                        "id": repo_id,
                        "siblings": [
                            {"rfilename": "config.json", "size": 2048},
                            {"rfilename": "model-00001-of-00001.safetensors", "size": int(size_g * gib)},
                        ],
                    }
                    st_cfg = {
                        "architectures": ["LlamaForCausalLM"],
                        "num_hidden_layers": 40,
                        "num_attention_heads": 32,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "max_position_embeddings": 65536,
                        "torch_dtype": torch_dtype,
                    }
                    if qcfg:
                        st_cfg["quantization_config"] = qcfg

                    def _mock_st_stream(method, url, headers=None, _api=st_api, _cfg=st_cfg, **kwargs):
                        if "/api/models/" in url:
                            return _fake_stream(200, _api)
                        return _fake_stream(200, _cfg)

                    with patch("backend.hf_inspector.httpx.Client", _make_fake_hf_client_cls(_mock_st_stream)):
                        r_st = client.post("/api/model/inspect", json={"model": repo_id, "max_model_len": 32768})
                    self.assertEqual(r_st.status_code, 200)
                    st_insp = r_st.json()["inspection"]
                    self.assertEqual(st_insp["format"], "safetensors")
                    self.assertEqual(st_insp["recommended_engine"], "vllm")
                    self.assertEqual(st_insp["detected_bits"], expected_bits)
                    self.assertAlmostEqual(st_insp["weights_gib"], size_g, places=1)
                    self.assertTrue(r_st.json()["concurrency"]["known"])

                # 5. 404 Not Found, 403 Gated, and oversized streaming responses never crash or leak HF_TOKEN
                clear_hf_inspect_cache()
                with patch(
                    "backend.hf_inspector.httpx.Client",
                    _make_fake_hf_client_cls(lambda *a, **kw: _fake_stream(404, {"error": "Not found"})),
                ):
                    r_404 = client.post("/api/model/inspect", json={"model": "missing-org/does-not-exist"})
                self.assertEqual(r_404.status_code, 200)
                self.assertFalse(r_404.json()["inspection"]["exists"])
                self.assertFalse(r_404.json()["concurrency"]["known"])
                self.assertNotIn(secret_hf, r_404.text)

                with patch(
                    "backend.hf_inspector.httpx.Client",
                    _make_fake_hf_client_cls(lambda *a, **kw: _fake_stream(403, {"error": "Gated"})),
                ):
                    r_403 = client.post("/api/model/inspect", json={"model": "gated-org/private-model"})
                self.assertEqual(r_403.status_code, 200)
                self.assertTrue(r_403.json()["inspection"]["gated"])
                self.assertFalse(r_403.json()["inspection"]["verified"])
                self.assertFalse(r_403.json()["concurrency"]["known"])
                self.assertNotIn(secret_hf, r_403.text)

                # Oversized streaming response aborts early before reading past byte cap
                chunks_yielded = 0

                def _huge_chunk_gen():
                    nonlocal chunks_yielded
                    for _ in range(200):
                        chunks_yielded += 1
                        yield b"x" * (64 * 1024)

                huge_r = MagicMock()
                huge_r.status_code = 200
                huge_r.headers = {}
                huge_r.iter_bytes.return_value = _huge_chunk_gen()
                huge_cm = MagicMock()
                huge_cm.__enter__.return_value = huge_r
                huge_cm.__exit__.return_value = False
                with patch(
                    "backend.hf_inspector.httpx.Client",
                    _make_fake_hf_client_cls(lambda *a, **kw: huge_cm),
                ):
                    r_huge = client.post("/api/model/inspect", json={"model": "huge-org/oversized-meta"})
                self.assertEqual(r_huge.status_code, 200)
                self.assertFalse(r_huge.json()["inspection"]["verified"])
                self.assertLess(chunks_yielded, 90)

                # 6. Rate limiting on /api/model/inspect (21st request within 60s -> 429)
                reset_model_inspect_rate_limits()
                clear_hf_inspect_cache()
                with patch(
                    "backend.hf_inspector.httpx.Client",
                    _make_fake_hf_client_cls(lambda *a, **kw: _fake_stream(404, {})),
                ):
                    rl_codes = [
                        client.post("/api/model/inspect", json={"model": "missing-org/rl-check"}).status_code
                        for _ in range(21)
                    ]
                self.assertEqual(rl_codes[:20], [200] * 20)
                self.assertEqual(rl_codes[20], 429)
            finally:
                clear_hf_inspect_cache()
                with ctrl.lock:
                    ctrl.env_vars["HF_TOKEN"] = prev_hf

    def test_dynamic_vram_unknown_ram_offload_and_token_speed_estimator(self):
        # 1. Unverified custom model returns known=False, ram_offload.supported="unknown", token_speed.known=False
        unk = calculate_concurrency(
            model_id="mystery-org/unverified-custom-12b",
            max_model_len=32768,
            gpu_name_or_tier="A100",
        )
        self.assertFalse(unk["known"])
        self.assertIsNone(unk["recommended_seqs"])
        self.assertEqual(unk["by_gpu"], {})
        self.assertEqual(unk["ram_offload"]["supported"], "unknown")
        self.assertFalse(unk["token_speed_estimate"]["known"])
        self.assertTrue(unk["token_speed_estimate"]["experimental"])

        # 2. Curated model returns known=True and experimental HBM token speed estimate
        cur = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=32768,
            gpu_name_or_tier="H100",
        )
        self.assertTrue(cur["known"])
        self.assertTrue(cur["token_speed_estimate"]["known"])
        self.assertEqual(cur["token_speed_estimate"]["bottleneck"], "hbm_bandwidth")
        self.assertGreater(cur["token_speed_estimate"]["decode_tps_high"], cur["token_speed_estimate"]["decode_tps_low"])

        # 3. llama_cpp RAM offload auto-detection (layer calc on L4 22.5 GiB)
        gguf_meta = {
            "verified": True,
            "exists": True,
            "model_id": "unsloth/Big-27B-GGUF",
            "format": "gguf",
            "recommended_engine": "llama_cpp",
            "weights_gib": 26.0,
            "gguf_quants": [
                {
                    "quant": "Q6_K",
                    "filename": "Big-27B-Q6_K.gguf",
                    "primary_file": "Big-27B-Q6_K.gguf",
                    "shard_count": 1,
                    "size_gib": 26.0,
                    "bits_per_weight": 6.56,
                }
            ],
            "selected_gguf_quant": "Q6_K",
            "arch_known": True,
            "kv_params": {
                "num_hidden_layers": 64,
                "full_attention_layers": 16,
                "linear_attention_layers": 48,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "fp8_kv_calibrated": False,
                "linear_state_gib_per_seq": 0.145,
                "is_moe": False,
                "active_param_ratio": 1.0,
            },
        }
        ll_no_off = calculate_concurrency(
            model_id="unsloth/Big-27B-GGUF",
            max_model_len=32768,
            gpu_name_or_tier="L4",
            engine="llama_cpp",
            model_meta=gguf_meta,
            gguf_quant="Q6_K",
            kv_cache_dtype="q8_0",
            detected_ram_gib=53.0,
            enable_ram_offload=False,
        )
        self.assertTrue(ll_no_off["known"])
        self.assertFalse(ll_no_off["fits_on_gpu"])
        self.assertTrue(ll_no_off["ram_offload"]["supported"])
        self.assertEqual(ll_no_off["ram_offload"]["mode"], "weight_layers")
        self.assertTrue(ll_no_off["ram_offload"]["needed"])
        self.assertIsNotNone(ll_no_off["ram_offload"]["recommended_gpu_layers"])
        self.assertTrue((ll_no_off["ram_offload"]["recommended_flag"] or "").startswith("--n-gpu-layers "))

        ll_with_off = calculate_concurrency(
            model_id="unsloth/Big-27B-GGUF",
            max_model_len=32768,
            gpu_name_or_tier="L4",
            engine="llama_cpp",
            model_meta=gguf_meta,
            gguf_quant="Q6_K",
            kv_cache_dtype="q8_0",
            detected_ram_gib=53.0,
            enable_ram_offload=True,
        )
        self.assertTrue(ll_with_off["fits_on_gpu"])
        self.assertEqual(ll_with_off["token_speed_estimate"]["bottleneck"], "ram_offload_pcie")
        self.assertGreater(ll_with_off["token_speed_estimate"]["decode_tps_high"], 0.0)

        # 4. vLLM CPU offload (--cpu-offload-gb) on L4 22.5 GiB
        st_meta = {
            "verified": True,
            "exists": True,
            "model_id": "custom/Model-27B-FP8",
            "format": "safetensors",
            "recommended_engine": "vllm",
            "weights_gib": 26.0,
            "gguf_quants": [],
            "arch_known": True,
            "kv_params": {
                "num_hidden_layers": 64,
                "full_attention_layers": 16,
                "linear_attention_layers": 48,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "fp8_kv_calibrated": True,
                "linear_state_gib_per_seq": 0.145,
                "is_moe": False,
                "active_param_ratio": 1.0,
            },
        }
        vllm_off = calculate_concurrency(
            model_id="custom/Model-27B-FP8",
            max_model_len=32768,
            gpu_name_or_tier="L4",
            engine="vllm",
            model_meta=st_meta,
            detected_ram_gib=53.0,
            enable_ram_offload=True,
        )
        self.assertTrue(vllm_off["ram_offload"]["supported"])
        self.assertEqual(vllm_off["ram_offload"]["mode"], "cpu_offload_gb")
        self.assertTrue((vllm_off["ram_offload"]["recommended_flag"] or "").startswith("--cpu-offload-gb "))
        self.assertTrue(vllm_off["fits_on_gpu"])

        # 5. SGLang: HiCache supported when weights fit, unsupported for weight offload when weights exceed VRAM
        sg_hicache = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=262144,
            gpu_name_or_tier="A100",
            engine="sglang",
            detected_ram_gib=83.5,
            enable_ram_offload=True,
        )
        self.assertTrue(sg_hicache["ram_offload"]["supported"])
        self.assertEqual(sg_hicache["ram_offload"]["mode"], "kv_hicache")
        self.assertIn("--enable-hierarchical-cache", sg_hicache["ram_offload"]["recommended_flag"] or "")
        self.assertIn("--hicache-size", sg_hicache["ram_offload"]["recommended_flag"] or "")

        sg_no_weight_off = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=32768,
            gpu_name_or_tier="L4",
            engine="sglang",
            detected_ram_gib=53.0,
            enable_ram_offload=True,
        )
        self.assertFalse(sg_no_weight_off["ram_offload"]["supported"])
        self.assertFalse(sg_no_weight_off["ram_offload"]["fits_with_offload"])

        # 6. Controller preserves integer max_num_seqs when custom model has known=False,
        #    and merges RAM offload flag cleanly into launch_command_preview when enabled!
        with _browser_client() as client:
            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

            try:
                save_unk = client.post(
                    "/api/config",
                    json={
                        "engine": "vllm",
                        "model": "mystery-org/unverified-custom-12b",
                        "model_meta": None,
                        "auto_concurrency": True,
                        "max_num_seqs": 3,
                    },
                )
                self.assertEqual(save_unk.status_code, 200)
                self.assertFalse(save_unk.json()["concurrency"]["known"])
                self.assertEqual(save_unk.json()["config"]["max_num_seqs"], 3)

                # Enable RAM offload on llama_cpp with L4 -> preview replaces --n-gpu-layers 999 with recommended -ngl
                with ctrl.lock:
                    ctrl.state["remote"]["gpu"] = {"name": "NVIDIA L4", "mem_total_mib": 23040.0}
                    ctrl.state["remote"]["vm"] = {"ram_total_gib": 53.0}
                save_ll_off = client.post(
                    "/api/config",
                    json={
                        "engine": "llama_cpp",
                        "model": "unsloth/Big-27B-GGUF",
                        "gguf_file": "Big-27B-Q6_K.gguf",
                        "gguf_quant": "Q6_K",
                        "model_meta": gguf_meta,
                        "max_model_len": 32768,
                        "gpu_chain": ["L4", "A100"],
                        "enable_ram_offload": True,
                    },
                )
                self.assertEqual(save_ll_off.status_code, 200)
                preview = save_ll_off.json()["launch_command_preview"]
                rec_flag = save_ll_off.json()["concurrency"]["ram_offload"]["recommended_flag"]
                self.assertIsNotNone(rec_flag)
                self.assertIn(rec_flag, preview)
                self.assertNotIn("--n-gpu-layers 999", preview)

                # /api/concurrency/preview supports all new fields
                prev_resp = client.post(
                    "/api/concurrency/preview",
                    json={
                        "engine": "llama_cpp",
                        "model": "unsloth/Big-27B-GGUF",
                        "gguf_quant": "Q6_K",
                        "model_meta": gguf_meta,
                        "max_model_len": 32768,
                        "gpu_tier": "L4",
                        "kv_cache_dtype": "q8_0",
                        "enable_ram_offload": True,
                    },
                )
                self.assertEqual(prev_resp.status_code, 200)
                self.assertEqual(prev_resp.headers.get("cache-control"), "no-store")
                self.assertTrue(prev_resp.json()["known"])
                self.assertTrue(prev_resp.json()["fits_on_gpu"])
            finally:
                with ctrl.lock:
                    ctrl.state["remote"]["gpu"] = None
                    ctrl.state["remote"]["vm"] = {}
                self._reset_controller_defaults(ctrl)
                client.post("/api/config", json=ctrl.get_config_snapshot())

    def test_remote_launch_code_builders_all_engines_safe_popen_and_scrubbing(self):
        vllm_code = build_remote_vllm_launch_code(
            model=DEFAULT_MODEL,
            served_name=DEFAULT_SERVED_NAME,
            max_num_seqs=4,
            cfg={"max_model_len": 262144, "extra_vllm_args": "--gpu-memory-utilization 0.92 --cpu-offload-gb 8"},
            hf_token="hf_mock_vllm_tok",
            vllm_api_key="sk-mock-vllm-key",
        )
        sglang_code = build_remote_sglang_launch_code(
            model=DEFAULT_MODEL,
            served_name="qwen3-sg",
            max_num_seqs=4,
            cfg={
                "max_model_len": 262144,
                "extra_sglang_args": "--mem-fraction-static 0.88 --enable-hierarchical-cache --hicache-size 32",
            },
            hf_token="hf_mock_sglang_tok",
            vllm_api_key="sk-mock-sglang-key",
        )
        llama_code = build_remote_llama_launch_code(
            model="unsloth/Example-27B-GGUF",
            served_name="example-gguf",
            max_num_seqs=2,
            cfg={
                "max_model_len": 32768,
                "gguf_file": "Example-27B-Q4_K_M-00001-of-00002.gguf",
                "extra_llama_args": "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --n-gpu-layers 48",
            },
            hf_token="hf_mock_llama_tok",
            vllm_api_key="sk-mock-llama-key",
        )
        poly_code = build_remote_polystrata_launch_code(
            model="unsloth/Qwen3.6-35B-A3B-GGUF",
            served_name="qwen36-poly",
            max_num_seqs=4,
            cfg={
                "max_model_len": 32768,
                "gguf_file": "Qwen3.6-35B-A3B-Q4_K_M.gguf",
                "extra_polystrata_args": "--kv q8_0 --ram-experts-mib 16384 --basinkv",
            },
            hf_token="hf_mock_poly_tok",
            vllm_api_key="sk-mock-poly-key",
        )

        for label, code in (
            ("vllm", vllm_code),
            ("sglang", sglang_code),
            ("llama_cpp", llama_code),
            ("polystrata", poly_code),
        ):
            # Must be syntactically valid Python
            compile(code, f"<{label}_remote>", "exec")
            self.assertIn("shell=False", code, f"{label} must explicitly use shell=False")
            self.assertNotIn("shell=True", code, f"{label} must never use shell=True")
            self.assertIn("subprocess.Popen(cmd", code)
            self.assertIn('cfg.pop("hf_token"', code)
            self.assertIn('cfg.pop("vllm_api_key"', code)
            self.assertIn('env.pop("HF_TOKEN", None)', code)
            self.assertIn("/content/vllm.pid", code)
            self.assertIn("/content/vllm.log", code)

        # llama_cpp specific safety & functionality checks
        llama_cfg = _extract_remote_cfg(llama_code)
        sglang_cfg = _extract_remote_cfg(sglang_code)
        vllm_cfg = _extract_remote_cfg(vllm_code)

        self.assertIn("snapshot_download", llama_code)
        self.assertIn("hf_hub_download", llama_code)
        self.assertIn('env.pop("LLAMA_API_KEY", None)', llama_code)
        self.assertIn('safe_cmd = list(cfg["cmd_argv"])', llama_code)
        self.assertIn("--alias", llama_cfg["cmd_argv"])
        self.assertIn("example-gguf", llama_cfg["cmd_argv"])
        self.assertIn("--ctx-size", llama_cfg["cmd_argv"])
        self.assertIn("65536", llama_cfg["cmd_argv"])
        self.assertIn("--parallel", llama_cfg["cmd_argv"])
        self.assertIn("2", llama_cfg["cmd_argv"])
        self.assertIn("--host", llama_cfg["cmd_argv"])
        self.assertIn("127.0.0.1", llama_cfg["cmd_argv"])
        self.assertIn("--port", llama_cfg["cmd_argv"])
        self.assertIn("8000", llama_cfg["cmd_argv"])
        # API keys must be passed via env only, never on argv
        self.assertNotIn("--api-key", vllm_cfg["cmd_argv"])
        self.assertNotIn("--api-key", sglang_cfg["cmd_argv"])
        self.assertNotIn("--api-key", llama_cfg["cmd_argv"])
        self.assertIn("safe_cmd", llama_code)
        self.assertNotIn("urlretrieve", llama_code)
        self.assertIn("timeout=180", llama_code)
        self.assertIn("max_bytes=768 * 1024 * 1024", llama_code)
        self.assertIn("os.path.isabs(member.linkname)", llama_code)
        self.assertIn("elif not (member.isfile() or member.isdir()):", llama_code)

        # polystrata specific safety, detached runner & pinned release checks
        self.assertIn("/content/.llama-bootstrap.py", llama_code)
        self.assertIn("/content/.polystrata-bootstrap.py", poly_code)
        self.assertIn("os.execvpe(safe_cmd[0], safe_cmd, env)", llama_code)
        self.assertIn("os.execvpe(safe_cmd[0], safe_cmd, env)", poly_code)
        # Ensure secrets are popped into env before dumping sanitized cfg JSON to disk
        self.assertLess(llama_code.index('cfg.pop("hf_token"'), llama_code.index("json.dump(cfg, cf)"))
        self.assertLess(llama_code.index('cfg.pop("vllm_api_key"'), llama_code.index("json.dump(cfg, cf)"))
        self.assertLess(poly_code.index('cfg.pop("hf_token"'), poly_code.index("json.dump(cfg, cf)"))
        self.assertLess(poly_code.index('cfg.pop("vllm_api_key"'), poly_code.index("json.dump(cfg, cf)"))
        poly_cfg = _extract_remote_cfg(poly_code)
        self.assertIn(POLYSTRATA_PINNED_TAG, poly_code)
        self.assertIn(POLYSTRATA_PINNED_COMMIT, poly_code)
        self.assertIn(POLYSTRATA_PINNED_ASSET[0], poly_code)
        self.assertIn(POLYSTRATA_PINNED_ASSET[2], poly_code)
        self.assertIn('env["STRATA_API_KEY"]', poly_code)
        self.assertIn('env.pop("STRATA_API_KEY", None)', poly_code)
        self.assertIn("strata_tokenizer.py", poly_code)
        self.assertIn('"terminal", "serve", "server.py"', poly_code)
        self.assertNotIn("--api-key", poly_cfg["cmd_argv"])
        self.assertNotIn("--batch", poly_cfg["cmd_argv"])
        self.assertIn("--max-context", poly_cfg["cmd_argv"])
        self.assertIn("--parallel", poly_cfg["cmd_argv"])

        poly_concurrency = calculate_concurrency(
            model_id="unsloth/Qwen3.6-35B-A3B-GGUF",
            max_model_len=32768,
            gpu_name_or_tier="L4",
            engine="polystrata",
            model_meta={
                "verified": True,
                "model_id": "unsloth/Qwen3.6-35B-A3B-GGUF",
                "format": "gguf",
                "weights_gib": 23.0,
                "detected_bits": 4.5,
                "kv_params": {
                    "num_hidden_layers": 40,
                    "full_attention_layers": 10,
                    "linear_attention_layers": 30,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "fp8_kv_calibrated": False,
                    "linear_state_gib_per_seq": 0.08,
                    "is_moe": True,
                    "active_param_ratio": 0.086,
                },
            },
            gguf_quant="UD-Q4_K_XL",
            kv_cache_dtype="q8_0",
            enable_ram_offload=True,
            detected_ram_gib=53.0,
        )
        self.assertTrue(poly_concurrency["known"])
        self.assertEqual(poly_concurrency["ram_offload"]["mode"], "expert_tier")
        self.assertTrue(poly_concurrency["ram_offload"]["needed"])
        self.assertTrue(poly_concurrency["ram_offload"]["fits_with_offload"])
        self.assertIn("--ram-experts-mib", poly_concurrency["ram_offload"]["recommended_flag"])
        self.assertGreaterEqual(poly_concurrency["recommended_seqs"], 1)

        # GLM-5.3-Flash / huihui-ai GLM-5.3-Flash-abliterated (hybrid linear + sparse MLA) must NOT overcount 45 full GQA layers
        from backend.hf_inspector import _extract_architecture_kv_params

        glm5_cfg = {
            "architectures": ["Glm5NextForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 45,
                "num_attention_heads": 64,
                "hidden_size": 4096,
                "head_dim": 0,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 0,
                "index_head_dim": 128,
                "n_routed_experts": 288,
                "num_experts_per_tok": 8,
                "max_position_embeddings": 1048576,
                "layer_types": (["linear_attention"] * 3 + ["deepseek_sparse_attention"]) * 11 + ["linear_attention"],
            },
        }
        arch_ok, arch_summary, glm5_kv, _max_pos = _extract_architecture_kv_params(
            glm5_cfg, fp8_kv_calibrated=False, quant_method="gguf"
        )
        self.assertTrue(arch_ok)
        self.assertIsNotNone(glm5_kv)
        assert glm5_kv is not None
        self.assertEqual(glm5_kv["full_attention_layers"], 11)
        self.assertEqual(glm5_kv["linear_attention_layers"], 34)
        self.assertTrue(glm5_kv["is_mla"])
        self.assertEqual(glm5_kv["mla_kv_dim"], 640)
        self.assertIn("MLA 640d", arch_summary or "")

        glm5_g4_256k = calculate_concurrency(
            model_id="huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF",
            max_model_len=262144,
            gpu_name_or_tier="G4",
            engine="polystrata",
            model_meta={
                "verified": True,
                "model_id": "huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF",
                "format": "gguf",
                "weights_gib": 94.85,
                "detected_bits": 2.1,
                "kv_params": glm5_kv,
            },
            gguf_quant="UD-IQ2_XXS",
            enable_ram_offload=True,
            detected_ram_gib=167.0,
        )
        self.assertTrue(glm5_g4_256k["known"])
        self.assertTrue(glm5_g4_256k["fits_on_gpu"])
        self.assertLess(glm5_g4_256k["kv_per_session_gib"], 5.0)
        self.assertLess(glm5_g4_256k["ram_offload"]["offload_gib"], 25.0)
        self.assertGreaterEqual(glm5_g4_256k["recommended_seqs"], 1)

        # sglang specific checks
        self.assertIn("sglang.launch_server", sglang_code)
        self.assertIn('env.pop("SGLANG_API_KEY", None)', sglang_code)
        self.assertIn("safe_cmd", sglang_code)

        # Builders reject injection & path traversal directly before generating script
        with self.assertRaises(ValueError):
            build_remote_llama_launch_code(
                model="unsloth/Example-27B-GGUF",
                served_name="example-gguf",
                max_num_seqs=2,
                cfg={"max_model_len": 32768, "gguf_file": "../../etc/passwd.gguf", "extra_llama_args": ""},
            )
        with self.assertRaises(ValueError):
            build_remote_llama_launch_code(
                model="unsloth/Example-27B-GGUF",
                served_name="example-gguf",
                max_num_seqs=2,
                cfg={"max_model_len": 32768, "gguf_file": "ok.gguf", "extra_llama_args": "--flash-attn on && id"},
            )
        with self.assertRaises(ValueError):
            build_remote_sglang_launch_code(
                model=DEFAULT_MODEL,
                served_name="sg",
                max_num_seqs=2,
                cfg={"max_model_len": 32768, "extra_sglang_args": "--host 0.0.0.0"},
            )

    def test_dev_state_endpoint_ssh_websocket_guards_and_hardened_ssh_argv(self):
        from starlette.websockets import WebSocketDisconnect as StarletteWsDisconnect

        with _browser_client() as client:
            # 1. /api/dev/state requires superuser auth
            self.assertEqual(client.get("/api/dev/state").status_code, 401)

            # 2. /api/dev/ssh fails closed on cross-origin and unauthenticated handshakes
            with self.assertRaises(StarletteWsDisconnect) as ctx_origin:
                with client.websocket_connect("/api/dev/ssh", headers={"Origin": "https://evil.example"}):
                    pass
            self.assertEqual(ctx_origin.exception.code, 4403)

            with self.assertRaises(StarletteWsDisconnect) as ctx_unauth:
                with client.websocket_connect("/api/dev/ssh", headers={"Origin": "http://testserver"}):
                    pass
            self.assertEqual(ctx_unauth.exception.code, 4401)

            # 3. Authenticated superuser gets scrubbed developer diagnostics + no-store
            self._login_admin(client)
            ctrl = get_controller()
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {"name": ctrl.config["session_name"], "endpoint": "gpu-g4-test", "hardware": "G4", "shape": "High-RAM"}
                ]
                ctrl.state["remote"]["log_tail"] = "[bootstrap] downloading weights..."
                ctrl.state["remote"]["engine_log_tail"] = "[strata] READY"
                ctrl.state["remote"]["active_processes"] = [
                    {"pid": 4242, "cpu_pct": 12.5, "rss_mib": 256.0, "elapsed": "00:15", "cmd": "python3 /content/.polystrata-bootstrap.py"}
                ]
            try:
                resp = client.get("/api/dev/state")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("cache-control"), "no-store")
                body = resp.json()
                self.assertIn("downloading weights", body["log_tail"])
                self.assertIn("[strata] READY", body["engine_log_tail"])
                self.assertEqual(body["active_processes"][0]["pid"], 4242)
                self.assertIn("cli_trace", body)
                self.assertIn("workspace", body)
                self.assertIn("launch_command", body)

                # 4. build_interactive_ssh_command enforces pinned hardened OpenSSH targeting root@colab-runtime
                with tempfile.TemporaryDirectory(prefix="llm_dev_ssh_") as tmp_dir:
                    key_p = Path(tmp_dir) / "tunnel_ed25519"
                    kh_p = Path(tmp_dir) / "known_hosts"
                    key_p.write_text("k", encoding="utf-8")
                    kh_p.write_text("colab-runtime ssh-ed25519 AAAA\n", encoding="utf-8")
                    with (
                        patch.object(ctrl, "_ensure_tunnel_key", return_value=key_p),
                        patch.object(ctrl, "_fetch_and_pin_ssh_host_key", return_value=(kh_p, True)),
                    ):
                        ssh_cmd, ssh_env, sess = ctrl.build_interactive_ssh_command()
                    self.assertEqual(sess, ctrl.config["session_name"])
                    self.assertEqual(ssh_cmd[0:2], ["ssh", "-tt"])
                    self.assertEqual(ssh_cmd[-1], "root@colab-runtime")
                    self.assertIn("ForwardAgent=no", ssh_cmd)
                    self.assertIn("PermitLocalCommand=no", ssh_cmd)
                    self.assertIn("StrictHostKeyChecking=yes", ssh_cmd)
                    self.assertEqual(ssh_env.get("TERM"), "xterm-256color")
                    self.assertNotIn("DATABASE_URL", ssh_env)
                    self.assertNotIn("AUTH_SECRET", ssh_env)
                    self.assertNotIn("VLLM_API_KEY", ssh_env)
                    self.assertNotIn("HF_TOKEN", ssh_env)
            finally:
                with ctrl.lock:
                    ctrl.state["sessions"] = []
                    ctrl.state["remote"]["active_processes"] = []
                    ctrl.state["remote"]["engine_log_tail"] = ""

    def test_quick_test_chat_measures_experimental_token_speed(self):
        with _browser_client() as client:
            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)
            prev_tunnel = _set_tunnel_state(ctrl, running=True, port=8000)

            try:
                # 1. OpenAI standard usage response (vLLM / SGLang)
                usage_payload = {
                    "model": "qwen3-32b",
                    "choices": [{"message": {"content": "Measured response."}}],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 64, "total_tokens": 82},
                }
                with patch.object(
                    app.state.chat_http_client,
                    "stream",
                    side_effect=lambda *a, **kw: _make_fake_chat_stream(status_code=200, body=usage_payload),
                ):
                    r1 = client.post("/api/chat/test", json={"prompt": "Benchmark speed", "max_tokens": 128})
                self.assertEqual(r1.status_code, 200)
                b1 = r1.json()
                self.assertTrue(b1["experimental"])
                self.assertEqual(b1["completion_tokens"], 64)
                self.assertEqual(b1["prompt_tokens"], 18)
                self.assertIsInstance(b1["tokens_per_sec"], float)
                self.assertGreater(b1["tokens_per_sec"], 0.0)

                st1 = client.get("/api/state").json()["state"]["token_speed"]
                self.assertEqual(st1["measured_tps"], b1["tokens_per_sec"])
                self.assertEqual(st1["completion_tokens"], 64)
                self.assertEqual(st1["latency_ms"], b1["latency_ms"])
                self.assertIsNotNone(st1["measured_at"])

                # 2. llama-server timings response
                llama_payload = {
                    "model": "example-gguf",
                    "choices": [{"message": {"content": "GGUF reply."}}],
                    "timings": {"predicted_per_second": 48.62, "predicted_n": 50, "prompt_n": 12},
                }
                with patch.object(
                    app.state.chat_http_client,
                    "stream",
                    side_effect=lambda *a, **kw: _make_fake_chat_stream(status_code=200, body=llama_payload),
                ):
                    r2 = client.post("/api/chat/test", json={"prompt": "Test llama timings", "max_tokens": 128})
                self.assertEqual(r2.status_code, 200)
                b2 = r2.json()
                self.assertEqual(b2["tokens_per_sec"], 48.6)
                self.assertEqual(b2["completion_tokens"], 50)
                self.assertEqual(b2["prompt_tokens"], 12)
                self.assertTrue(b2["experimental"])
            finally:
                _restore_tunnel_state(ctrl, prev_tunnel)

    def test_deploy_dispatch_llama_and_sglang_with_ram_offload(self):
        with TestClient(app):
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

            gguf_meta = {
                "verified": True,
                "exists": True,
                "model_id": "unsloth/Big-27B-GGUF",
                "format": "gguf",
                "recommended_engine": "llama_cpp",
                "weights_gib": 26.0,
                "gguf_quants": [
                    {
                        "quant": "Q6_K",
                        "filename": "Big-27B-Q6_K.gguf",
                        "primary_file": "Big-27B-Q6_K.gguf",
                        "shard_count": 1,
                        "size_gib": 26.0,
                        "bits_per_weight": 6.56,
                    }
                ],
                "selected_gguf_quant": "Q6_K",
                "arch_known": True,
                "kv_params": {
                    "num_hidden_layers": 64,
                    "full_attention_layers": 16,
                    "linear_attention_layers": 48,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "fp8_kv_calibrated": False,
                    "linear_state_gib_per_seq": 0.145,
                    "is_moe": False,
                    "active_param_ratio": 1.0,
                },
            }

            ctrl.validate_and_update_config(
                {
                    "engine": "llama_cpp",
                    "model": "unsloth/Big-27B-GGUF",
                    "gguf_file": "Big-27B-Q6_K.gguf",
                    "gguf_quant": "Q6_K",
                    "served_model_name": "big-gguf",
                    "model_meta": gguf_meta,
                    "max_model_len": 32768,
                    "gpu_chain": ["L4", "A100"],
                    "enable_ram_offload": True,
                    "auto_tunnel": False,
                }
            )
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {
                        "name": ctrl.config["session_name"],
                        "endpoint": "gpu-l4-hm-euw4a0-example00001",
                        "hardware": "L4",
                    }
                ]
                ctrl.state["remote"]["gpu"] = {"name": "NVIDIA L4", "mem_total_mib": 23040.0}
                ctrl.state["remote"]["vm"] = {"ram_total_gib": 53.0}

            captured_stdin: list[str] = []

            def _mock_exec(args, stdin_text=None, **kwargs):
                if stdin_text:
                    captured_stdin.append(stdin_text)
                cp = MagicMock()
                cp.returncode = 0
                cp.stdout = "LAUNCHED_PID:4242\n"
                cp.stderr = ""
                return cp

            with (
                patch.object(
                    ctrl,
                    "_probe_and_keepalive",
                    return_value={
                        "gpu": {"name": "NVIDIA L4", "mem_total_mib": 23040.0},
                        "vm": {"ram_total_gib": 53.0},
                    },
                ),
                patch.object(ctrl, "_run_colab", side_effect=_mock_exec),
            ):
                ok_llama = ctrl.deploy_vllm_on_active_session(force_restart=True)
            self.assertTrue(ok_llama)
            self.assertEqual(len(captured_stdin), 1)
            self.assertIn("llama-server", captured_stdin[0])
            self.assertIn('"--n-gpu-layers"', captured_stdin[0])
            self.assertNotIn('"999"', captured_stdin[0])

            # Dispatch to sglang on A100 with HiCache RAM offload
            captured_stdin.clear()
            ctrl.validate_and_update_config(
                {
                    "engine": "sglang",
                    "model": DEFAULT_MODEL,
                    "served_model_name": "qwen3-sg",
                    "max_model_len": 262144,
                    "gpu_chain": ["A100"],
                    "enable_ram_offload": True,
                    "auto_tunnel": False,
                }
            )
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {
                        "name": ctrl.config["session_name"],
                        "endpoint": "gpu-a100-hm-euw4a0-example00002",
                        "hardware": "A100",
                    }
                ]
                ctrl.state["remote"]["gpu"] = {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0}
                ctrl.state["remote"]["vm"] = {"ram_total_gib": 83.5}

            with (
                patch.object(
                    ctrl,
                    "_probe_and_keepalive",
                    return_value={
                        "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0},
                        "vm": {"ram_total_gib": 83.5},
                    },
                ),
                patch.object(ctrl, "_run_colab", side_effect=_mock_exec),
            ):
                ok_sg = ctrl.deploy_vllm_on_active_session(force_restart=True)
            self.assertTrue(ok_sg)
            self.assertEqual(len(captured_stdin), 1)
            self.assertIn("sglang.launch_server", captured_stdin[0])
            self.assertIn("--enable-hierarchical-cache", captured_stdin[0])
            self.assertIn("--hicache-size", captured_stdin[0])

            with ctrl.lock:
                ctrl.state["sessions"] = []
                ctrl.state["remote"]["gpu"] = None
                ctrl.state["remote"]["vm"] = {}
            self._reset_controller_defaults(ctrl)

    def test_stop_engine_endpoint_ansi_strip_isolated_venvs_and_backoff(self):
        from backend.launch_args import parse_and_validate_full_command

        # 1. ANSI escape sequence stripping
        noisy = "\x1b[0;31mCalledProcessError\x1b[0m: \x1b[1;32mexit 1\x1b[0m"
        self.assertEqual(strip_ansi(noisy), "CalledProcessError: exit 1")

        # 2. Qwen4 & isolated Python 3.12 venv launch scripts + zombie detection
        sg_code = build_remote_sglang_launch_code(
            model="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            served_name="qwen4",
            max_num_seqs=4,
            cfg={"max_model_len": 131072, "extra_sglang_args": "--mem-fraction-static 0.85 --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4"},
        )
        self.assertIn("/opt/sglang-venv", sg_code)
        self.assertIn("--python", sg_code)
        self.assertIn("3.12", sg_code)
        self.assertIn("--prerelease=allow", sg_code)
        self.assertIn("0baf6b37b473d0fd4c5479d0a5be84acae118643", sg_code)
        self.assertNotIn("refs/pull/55182/head", sg_code)
        self.assertIn("os.killpg", sg_code)
        self.assertIn('fields[0] in ("Z", "X")', sg_code)

        vllm_code = build_remote_vllm_launch_code(
            model="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            served_name="qwen4",
            max_num_seqs=4,
            cfg={"max_model_len": 131072, "extra_vllm_args": "--gpu-memory-utilization 0.90 --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4"},
        )
        self.assertIn("/opt/vllm-venv", vllm_code)
        self.assertIn("https://wheels.vllm.ai/nightly", vllm_code)
        self.assertIn("Qwen4MoeForConditionalGeneration", vllm_code)
        self.assertIn("--trust-remote-code", vllm_code)

        llama_code = build_remote_llama_launch_code(
            model="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
            served_name="qwen4-gguf",
            max_num_seqs=2,
            cfg={"max_model_len": 32768, "gguf_file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "extra_llama_args": "--cpu-moe --moe-cache-mib 8192 --jinja"},
        )
        self.assertIn(LLAMA_CPP_PINNED_TAG, llama_code)
        self.assertIn(LLAMA_CPP_PINNED_COMMIT, llama_code)
        self.assertIn(LLAMA_CPP_PINNED_ASSETS[0][0], llama_code)
        self.assertIn(LLAMA_CPP_PINNED_ASSETS[0][2], llama_code)
        self.assertIn("hmac.compare_digest", llama_code)
        self.assertIn("/usr/local/cuda/lib64", llama_code)

        # 3. Conflicting PLE offload flags rejected by allowlist
        with self.assertRaises(ValueError):
            parse_and_validate_full_command(
                "python3 -m sglang.launch_server --model-path Jaython/Qwen4-35B-A3B-FP8-Uncensored "
                "--ple-offload-embedding --no-ple-offload-embedding"
            )

        # 4. Stop-engine remote script & POST /api/stop-engine API (NEVER calls `colab stop`)
        stop_script = build_remote_stop_engine_code()
        self.assertIn("STOPPED_ENGINE:", stop_script)
        self.assertIn("sglang.launch_server", stop_script)

        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
                headers={"Origin": "http://localhost:8787"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {
                        "name": ctrl.config["session_name"],
                        "endpoint": "gpu-a100-hm-euw4a0-example00099",
                        "hardware": "A100",
                    }
                ]
                ctrl.state["auto_enabled"] = True
                ctrl.state["remote"]["vllm_alive"] = True
                ctrl.state["remote"]["vllm_ready"] = True
                ctrl.state["phase"] = "serving"

            seen_cmds: list[list[str]] = []

            def _mock_stop_exec(args, stdin_text=None, **kwargs):
                seen_cmds.append(list(args))
                cp = MagicMock()
                cp.returncode = 0
                cp.stdout = "STOPPED_ENGINE:9999\n"
                cp.stderr = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_stop_exec),
                patch.object(ctrl, "_probe_and_keepalive", return_value=None),
            ):
                res = client.post(
                    "/api/stop-engine",
                    headers={"Origin": "http://localhost:8787"},
                )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["ok"])
            self.assertTrue(body["stopped"])
            self.assertTrue(body["gpu_kept"])
            # Must use `colab exec`, NEVER `colab stop`
            self.assertTrue(any(cmd[0] == "exec" for cmd in seen_cmds))
            self.assertFalse(any(cmd[0] == "stop" for cmd in seen_cmds))
            with ctrl.lock:
                self.assertFalse(ctrl.state["auto_enabled"])
                self.assertTrue(ctrl.state["engine_stopped_by_user"])
                self.assertEqual(ctrl.state["phase"], "engine_stopped")
                self.assertFalse(ctrl.state["remote"]["vllm_alive"])

            # 5. Consecutive deploy failure backoff & 3-strike auto-pause + ANSI stripping
            with ctrl.lock:
                ctrl.state["auto_enabled"] = True
                ctrl._consecutive_deploy_failures = 0

            def _mock_fail(args, stdin_text=None, **kwargs):
                cp = MagicMock()
                cp.returncode = 1
                cp.stdout = "\x1b[0;31mCalledProcessError: simulated failure\x1b[0m\n"
                cp.stderr = ""
                return cp

            with (
                patch.object(
                    ctrl,
                    "_probe_and_keepalive",
                    return_value={"gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0}, "vm": {"ram_total_gib": 83.5}},
                ),
                patch.object(ctrl, "_run_colab", side_effect=_mock_fail),
            ):
                for _ in range(3):
                    self.assertFalse(ctrl.deploy_vllm_on_active_session(force_restart=False))

            with ctrl.lock:
                self.assertFalse(ctrl.state["auto_enabled"])
                self.assertEqual(ctrl.state["phase"], "deploy_failed")
                self.assertNotIn("\x1b[", ctrl.state["last_error"] or "")

            # 6. Pre-flight hardware guard: SGLang + Qwen4 on Ampere A100 (sm_80) fails fast with clear guidance
            ctrl.validate_and_update_config(
                {
                    "engine": "sglang",
                    "model": "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
                    "served_model_name": "qwen4",
                    "max_model_len": 131072,
                    "gpu_chain": ["A100"],
                }
            )
            with ctrl.lock:
                ctrl.state["auto_enabled"] = True
            with (
                patch.object(
                    ctrl,
                    "_probe_and_keepalive",
                    return_value={
                        "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0, "compute_cap": 8.0},
                        "vm": {"ram_total_gib": 167.0},
                    },
                ),
                patch.object(ctrl, "_run_colab") as mock_colab,
            ):
                ok_guard = ctrl.deploy_vllm_on_active_session(force_restart=True)
            self.assertFalse(ok_guard)
            mock_colab.assert_not_called()
            with ctrl.lock:
                self.assertFalse(ctrl.state["auto_enabled"])
                self.assertEqual(ctrl.state["phase"], "deploy_failed")
                self.assertIn("vLLM", ctrl.state["last_error"] or "")
                ctrl.state["sessions"] = []
                ctrl.state["engine_stopped_by_user"] = False
            self._reset_controller_defaults(ctrl)

    def test_session_stop_and_switch_resets_telemetry_and_computes_immediate_runway(self):
        with TestClient(app):
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

            # 1. Fresh L4 runtime while Colab billing API still lags at 0.00/hr -> immediate estimated runway!
            def _mock_l4_lag(args, **kwargs):
                cp = MagicMock(returncode=0, stderr="")
                if args == ["usage"]:
                    cp.stdout = "Current balance: 2053.60 compute units\nUsage rate: 0.00/hr\nActive assignments: 1\n"
                elif args == ["sessions"]:
                    cp.stdout = "[llm-studio] gpu-l4-s-ase1b0-example00001 | Hardware: L4 | Shape: Standard\n"
                elif args == ["whoami"]:
                    cp.stdout = "Auth provider: oauth2\nEmail: test@example.com\n"
                else:
                    cp.stdout = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_l4_lag),
                patch.object(ctrl, "refresh_gpu_availability"),
            ):
                ctrl.refresh_colab_status(include_probe=False)

            with ctrl.lock:
                u = dict(ctrl.state["usage"])
            self.assertAlmostEqual(u["usage_rate_hr"], 2.73, places=2)
            self.assertTrue(u["rate_estimated"])
            self.assertAlmostEqual(u["estimated_hours_left"], round(2053.60 / 2.73, 2), places=2)

            # 2. Once Colab reports exact live rate (> 0), switch seamlessly from estimate to live rate
            def _mock_l4_live(args, **kwargs):
                cp = _mock_l4_lag(args, **kwargs)
                if args == ["usage"]:
                    cp.stdout = "Current balance: 2053.00 compute units\nUsage rate: 2.85/hr\nActive assignments: 1\n"
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_l4_live),
                patch.object(ctrl, "refresh_gpu_availability"),
            ):
                ctrl.refresh_colab_status(include_probe=False)

            with ctrl.lock:
                u2 = dict(ctrl.state["usage"])
            self.assertAlmostEqual(u2["usage_rate_hr"], 2.85, places=2)
            self.assertFalse(u2["rate_estimated"])
            self.assertAlmostEqual(u2["estimated_hours_left"], round(2053.00 / 2.85, 2), places=2)

            # Populate stale telemetry_history, keepalive, and measured token speed on L4 VM
            with ctrl.lock:
                ctrl.state["telemetry_history"] = [
                    {"ts": 100, "time": "22:43:05", "vram_pct": 50.0, "gpu_util_pct": 35.0, "ram_pct": 12.0, "temp_c": 52.0, "ping_ms": 900}
                ]
                ctrl.state["keepalive"] = {"last_ping_ts": 100, "ping_count": 33, "latency_ms": 15709, "status": "healthy"}
                ctrl.state["token_speed"]["measured_tps"] = 58.2

            # 3. Switching directly to a DIFFERENT VM endpoint resets stale telemetry, keepalive, and token_speed
            def _mock_new_a100(args, **kwargs):
                cp = MagicMock(returncode=0, stderr="")
                if args == ["usage"]:
                    cp.stdout = "Current balance: 2050.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 1\n"
                elif args == ["sessions"]:
                    cp.stdout = "[llm-studio] gpu-a100-hm-euw4a0-brandnew999 | Hardware: A100 | Shape: High-RAM\n"
                else:
                    cp.stdout = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_new_a100),
                patch.object(ctrl, "refresh_gpu_availability"),
            ):
                ctrl.refresh_colab_status(include_probe=False)

            with ctrl.lock:
                self.assertEqual(ctrl.state["telemetry_history"], [])
                self.assertEqual(ctrl.state["keepalive"]["ping_count"], 0)
                self.assertIsNone(ctrl.state["keepalive"]["latency_ms"])
                self.assertIsNone(ctrl.state["token_speed"]["measured_tps"])
                self.assertAlmostEqual(ctrl.state["usage"]["usage_rate_hr"], 13.10, places=2)
                self.assertTrue(ctrl.state["usage"]["rate_estimated"])

                # Add a point on the new VM, then stop the session
                ctrl.state["telemetry_history"] = [
                    {"ts": 200, "time": "23:43:11", "vram_pct": 62.0, "gpu_util_pct": 10.0, "ram_pct": 18.0, "temp_c": 48.0, "ping_ms": 400}
                ]
                ctrl.state["keepalive"] = {"last_ping_ts": 200, "ping_count": 4, "latency_ms": 400, "status": "healthy"}

            # 4. Stopping session resets telemetry graph, keepalive, remote, and sets Compute Runway to idle 0.00/hr
            def _mock_after_stop(args, **kwargs):
                cp = MagicMock(returncode=0, stderr="")
                if args == ["usage"]:
                    cp.stdout = "Current balance: 2049.50 compute units\nUsage rate: 13.10/hr\nActive assignments: 0\n"
                else:
                    cp.stdout = ""
                return cp

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_after_stop),
                patch.object(ctrl, "refresh_gpu_availability"),
                patch.object(ctrl, "stop_tunnel"),
            ):
                ctrl.stop_remote_session("llm-studio")

            with ctrl.lock:
                self.assertEqual(ctrl.state["sessions"], [])
                self.assertEqual(ctrl.state["telemetry_history"], [])
                self.assertEqual(ctrl.state["keepalive"]["ping_count"], 0)
                self.assertIsNone(ctrl.state["keepalive"]["latency_ms"])
                self.assertEqual(ctrl.state["keepalive"]["status"], "standby")
                self.assertIsNone(ctrl.state["remote"]["gpu"])
                self.assertIsNone(ctrl.state["usage"]["estimated_hours_left"])
                self.assertEqual(ctrl.state["usage"]["usage_rate_hr"], 0.0)
                self.assertFalse(ctrl.state["usage"]["rate_estimated"])

            # 5. Late in-flight probe finishing after stop MUST NOT resurrect telemetry_history
            late_probe_cp = MagicMock(
                returncode=0,
                stderr="",
                stdout='COLAB_PROBE_JSON:{"gpu":{"name":"NVIDIA A100","mem_used_mib":40000,"mem_total_mib":81920,"util_pct":50,"temp_c":60},"vm":{"ram_used_gib":10,"ram_total_gib":83.5},"vllm_alive":true,"vllm_ready":true}\n',
            )
            with patch.object(ctrl, "_run_colab", return_value=late_probe_cp):
                self.assertIsNone(ctrl._probe_and_keepalive("llm-studio"))
            with ctrl.lock:
                self.assertEqual(ctrl.state["telemetry_history"], [])
            self._reset_controller_defaults(ctrl)


class AuditRegressionAndSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_all_rate_limits()

    def test_low_cu_floor_triggers_during_active_serving(self):
        with TestClient(app):
            ctrl = get_controller()
            with ctrl.lock:
                ctrl.config["session_name"] = "llm-studio"
                ctrl.config["auto_stop_on_floor"] = True
                ctrl.config["min_cu_floor"] = 20.0
                ctrl.config["idle_stop_enabled"] = False
                ctrl.config["max_session_hours"] = 0.0
                ctrl.config["max_session_cu_spend"] = 0.0
                ctrl.state["auto_enabled"] = False  # Even when provisioner is paused, active GPU must still stop!
                ctrl.state["sessions"] = [{"name": "llm-studio", "endpoint": "gpu-l4-s-ase1b0-1", "hardware": "L4"}]
                ctrl.state["remote"]["vllm_alive"] = True
                ctrl.state["remote"]["vllm_ready"] = True
                ctrl.state["usage"] = {
                    "balance_cu": 14.5,
                    "usage_rate_hr": 2.73,
                    "active_assignments": 1,
                    "estimated_hours_left": 5.31,
                    "rate_estimated": False,
                }
            try:
                stopped: list[str] = []
                with patch.object(ctrl, "stop_remote_session", side_effect=lambda name: stopped.append(name)):
                    reason = ctrl.evaluate_cost_guard()
                self.assertIsNotNone(reason)
                self.assertIn("14.50 CU", reason or "")
                self.assertEqual(stopped, ["llm-studio"])
                with ctrl.lock:
                    self.assertEqual(ctrl.state["phase"], "paused_low_cu")
                    self.assertFalse(ctrl.state["auto_enabled"])
            finally:
                with ctrl.lock:
                    ctrl.config["auto_stop_on_floor"] = False
                    ctrl.config["min_cu_floor"] = 15.0
                    ctrl.state["sessions"] = []

    def test_nan_inf_type_errors_rejected_and_db_first_config_atomicity(self):
        with _browser_client() as client:
            ok = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(ok.status_code, (200, 204))
            ctrl = get_controller()

            for bad_payload in (
                {"min_cu_floor": "NaN"},
                {"min_cu_floor": "Infinity"},
                {"min_cu_floor": -5},
                {"min_cu_floor": True},
                {"max_model_len": None},
                {"gpu_chain": 12345},
            ):
                resp = client.post("/api/config", json=bad_payload)
                self.assertEqual(resp.status_code, 400, f"Must reject {bad_payload!r} with 400")

            # /api/state stays completely healthy after malformed payloads
            st = client.get("/api/state")
            self.assertEqual(st.status_code, 200)

            # Simulated DB failure must NOT mutate in-memory ctrl.config
            prev_alias = ctrl.config["served_model_name"]
            with patch("backend.app._save_db_config", side_effect=RuntimeError("db down")):
                with self.assertRaises(RuntimeError):
                    client.post("/api/config", json={"served_model_name": "should-not-stick"})
            self.assertEqual(ctrl.config["served_model_name"], prev_alias)

    def test_nvfp4_kv_cache_math_and_non_destructive_manual_deploy_and_deploy_lock(self):
        fp8_res = calculate_concurrency(
            model_id="NousResearch/Arete-27B",
            max_model_len=65536,
            gpu_name_or_tier="H100",
            engine="vllm",
            kv_cache_dtype="fp8",
        )
        nvfp4_res = calculate_concurrency(
            model_id="NousResearch/Arete-27B",
            max_model_len=65536,
            gpu_name_or_tier="H100",
            engine="vllm",
            kv_cache_dtype="nvfp4",
        )
        self.assertEqual(nvfp4_res["kv_dtype_label"], "NVFP4 KV (4-bit)")
        self.assertLess(nvfp4_res["kv_per_session_gib"], fp8_res["kv_per_session_gib"])

        with TestClient(app):
            ctrl = get_controller()
            with ctrl.lock:
                ctrl.config["session_name"] = "llm-studio"
                ctrl.config["gpu_chain"] = ["G4", "H100", "A100"]
                ctrl.config["strict_hardware"] = True
                ctrl.config["engine"] = "vllm"
                ctrl.state["sessions"] = [{"name": "llm-studio", "endpoint": "gpu-l4-s-ase1b0-9", "hardware": "L4"}]

            fake_probe = {"gpu": {"name": "NVIDIA L4", "mem_total_mib": 23034.0}, "vm": {"ram_total_gib": 53.0}}
            with (
                patch.object(ctrl, "_probe_and_keepalive", return_value=fake_probe),
                patch.object(ctrl, "stop_remote_session") as mock_stop_sess,
                patch.object(ctrl, "_run_colab") as mock_run_colab,
            ):
                # Manual deploy (release_on_mismatch=False) MUST keep the active GPU VM alive!
                res_manual = ctrl.deploy_vllm_on_active_session(force_restart=True)
                self.assertFalse(res_manual)
                mock_stop_sess.assert_not_called()
                mock_run_colab.assert_not_called()
                self.assertEqual(ctrl.state["phase"], "deploy_failed")

                # Fresh assign mismatch (release_on_mismatch=True) calls clean stop_remote_session()
                res_assign = ctrl.deploy_vllm_on_active_session(release_on_mismatch=True)
                self.assertFalse(res_assign)
                mock_stop_sess.assert_called_once_with("llm-studio")

            # Concurrent deploy lock skips overlapping calls
            import threading as _th

            entered = _th.Event()
            release = _th.Event()

            def _slow_probe(_name):
                entered.set()
                release.wait(timeout=3)
                return fake_probe

            with (
                patch.object(ctrl, "_probe_and_keepalive", side_effect=_slow_probe),
                patch.object(ctrl, "stop_remote_session"),
            ):
                t1 = _th.Thread(target=ctrl.deploy_vllm_on_active_session, kwargs={"force_restart": True})
                t1.start()
                self.assertTrue(entered.wait(timeout=2))
                # Second call while first holds deploy_lock must immediately return False
                self.assertFalse(ctrl.deploy_vllm_on_active_session(force_restart=True))
                release.set()
                t1.join(timeout=3)

            with ctrl.lock:
                ctrl.state["sessions"] = []

    def test_xff_spoofing_blocked_and_limiter_eviction(self):
        from backend.app import SlidingWindowLimiter, _client_ip

        # 1. Spoofing X-Forwarded-For on local/direct (TRUST_PROXY_HEADERS=False) cannot bypass login limit
        with TestClient(app) as client:
            reset_login_rate_limits()
            codes = []
            for idx in range(6):
                r = client.post(
                    "/api/auth/login",
                    data={"username": "admin@example.com", "password": "wrong"},
                    headers={"X-Forwarded-For": f"198.51.100.{idx + 1}"},
                )
                codes.append(r.status_code)
            self.assertEqual(codes[:5], [400, 400, 400, 400, 400])
            self.assertEqual(codes[5], 429)

        # 2. When behind a trusted proxy, rightmost non-private hop wins (client-spoofed leftmost IP ignored)
        fake_req = MagicMock()
        fake_req.client = MagicMock(host="172.18.0.2")
        fake_req.headers = {"x-forwarded-for": "1.2.3.4, 198.51.100.77, 10.0.0.5"}
        with patch("backend.app.TRUST_PROXY_HEADERS", True):
            self.assertEqual(_client_ip(fake_req), "198.51.100.77")

        # 3. Limiter evicts expired keys and bounds max_keys
        lim = SlidingWindowLimiter(max_attempts=2, window_sec=0.05, max_keys=64)
        for i in range(80):
            lim.allow(f"ip-{i}")
        self.assertLessEqual(len(lim._buckets), 64)
        time.sleep(0.06)
        self.assertTrue(lim.allow("ip-79"))

    def test_password_change_revokes_other_sessions_and_audits_and_prunes_db(self):
        from datetime import datetime, timedelta, timezone
        from backend.db import AccessToken, AuditLogRow, prune_expired_tokens_and_audits

        orig_pw = "StrongTestPass!2026"
        new_pw = "RotatedStrongPass!2026"
        rotated = False

        with _browser_client() as c1, _browser_client() as c2:
            # Log in on two independent browser sessions
            self.assertIn(
                c1.post("/api/auth/login", data={"username": "admin@example.com", "password": orig_pw}).status_code,
                (200, 204),
            )
            self.assertIn(
                c2.post("/api/auth/login", data={"username": "admin@example.com", "password": orig_pw}).status_code,
                (200, 204),
            )
            self.assertEqual(c2.get("/api/state").status_code, 200)

            try:
                # Raw PATCH /api/users/me password change without current_password must fail (400)
                raw_patch = c1.patch("/api/users/me", json={"password": new_pw})
                self.assertEqual(raw_patch.status_code, 400)

                # Wrong current_password on POST /api/users/me/change-password must fail (400)
                wrong_cur = c1.post(
                    "/api/users/me/change-password",
                    json={"current_password": "DefinitelyWrongPass!1", "new_password": new_pw},
                )
                self.assertEqual(wrong_cur.status_code, 400)

                # Rotate password via dedicated endpoint -> session 1 stays valid, session 2 revoked, audit logged!
                upd = c1.post(
                    "/api/users/me/change-password",
                    json={"current_password": orig_pw, "new_password": new_pw},
                )
                self.assertEqual(upd.status_code, 200)
                rotated = True
                upd_body = upd.json()
                self.assertTrue(upd_body["ok"])
                self.assertEqual(upd_body["email"], "admin@example.com")
                self.assertGreaterEqual(upd_body["revoked_sessions"], 1)

                st1 = c1.get("/api/state")
                self.assertEqual(st1.status_code, 200)
                audits = st1.json()["audits"]
                self.assertTrue(any(a["action"] == "update_password" for a in audits))
                self.assertTrue(any(a["action"] == "login" for a in audits))
                self.assertEqual(c2.get("/api/state").status_code, 401)
            finally:
                # Always restore original test password so other tests stay isolated
                if rotated:
                    reset_password_change_rate_limits()
                    restore = c1.post(
                        "/api/users/me/change-password",
                        json={"current_password": new_pw, "new_password": orig_pw},
                    )
                    self.assertEqual(restore.status_code, 200)

            # Verify DB pruning deletes expired tokens and caps audit rows
            async def _seed_and_prune():
                async with async_session_maker() as sess:
                    user = (await sess.execute(
                        __import__("sqlalchemy").select(User).where(User.email == "admin@example.com")
                    )).scalar_one()
                    old_dt = datetime.now(timezone.utc) - timedelta(days=10)
                    sess.add(AccessToken(token="expired-tok-test-1", user_id=user.id, created_at=old_dt))
                    for i in range(5):
                        sess.add(AuditLogRow(actor="admin@example.com", action="prune_test", detail=f"row-{i}"))
                    await sess.commit()
                return await prune_expired_tokens_and_audits(token_lifetime_seconds=3600, max_audit_rows=5)

            pruned_toks, _pruned_audits = asyncio.run(_seed_and_prune())
            self.assertGreaterEqual(pruned_toks, 1)

    def test_chat_test_errors_use_active_engine_name(self):
        with _browser_client() as client:
            self.assertIn(
                client.post("/api/auth/login", data={"username": "admin@example.com", "password": "StrongTestPass!2026"}).status_code,
                (200, 204),
            )
            ctrl = get_controller()
            prev_eng = ctrl.config["engine"]
            prev_tunnel = _set_tunnel_state(ctrl, running=True, port=8000)
            with ctrl.lock:
                ctrl.config["engine"] = "llama_cpp"

            try:
                with patch.object(
                    app.state.chat_http_client,
                    "stream",
                    side_effect=lambda *a, **kw: _make_fake_chat_stream(error=httpx.ConnectError("refused")),
                ):
                    r = client.post("/api/chat/test", json={"prompt": "hi", "max_tokens": 64})
                self.assertEqual(r.status_code, 503)
                self.assertIn("llama.cpp", r.json()["detail"])
                self.assertNotIn("vLLM", r.json()["detail"])
            finally:
                _restore_tunnel_state(ctrl, prev_tunnel)
                with ctrl.lock:
                    ctrl.config["engine"] = prev_eng


class HardenedProxyCsrfAuthAndChatTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_all_rate_limits()

    def tearDown(self) -> None:
        _reset_all_rate_limits()

    def test_multi_xff_getlist_and_trusted_proxy_hsts(self):
        from backend.app import _client_ip

        # Multi-header X-Forwarded-For combined via Headers.getlist; rightmost non-private hop wins
        fake_req = MagicMock()
        fake_req.client = MagicMock(host="172.18.0.2")
        fake_req.headers = Headers(
            raw=[
                (b"x-forwarded-for", b"1.1.1.1, 2.2.2.2"),
                (b"x-forwarded-for", b"198.51.100.42, 10.0.0.5"),
            ]
        )
        with patch("backend.app.TRUST_PROXY_HEADERS", True):
            self.assertEqual(_client_ip(fake_req), "198.51.100.42")
        # When TRUST_PROXY_HEADERS is False, ignore X-Forwarded-For completely
        with patch("backend.app.TRUST_PROXY_HEADERS", False):
            self.assertEqual(_client_ip(fake_req), "172.18.0.2")
        # When peer is NOT a trusted proxy CIDR, ignore X-Forwarded-For even if TRUST_PROXY_HEADERS=True
        fake_req.client = MagicMock(host="203.0.113.9")
        with patch("backend.app.TRUST_PROXY_HEADERS", True):
            self.assertEqual(_client_ip(fake_req), "203.0.113.9")

        # Untrusted X-Forwarded-Proto: https MUST NOT emit HSTS
        with patch("backend.app.TRUST_PROXY_HEADERS", False):
            with TestClient(app, client=("127.0.0.1", 50000)) as c_untrusted_flag:
                r1 = c_untrusted_flag.get("/api/healthz", headers={"X-Forwarded-Proto": "https"})
                self.assertEqual(r1.status_code, 200)
                self.assertNotIn("Strict-Transport-Security", r1.headers)

        with patch("backend.app.TRUST_PROXY_HEADERS", True):
            # Public (untrusted) peer sending X-Forwarded-Proto: https MUST NOT emit HSTS
            with TestClient(app, client=("203.0.113.9", 50000)) as c_untrusted_peer:
                r2 = c_untrusted_peer.get("/api/healthz", headers={"X-Forwarded-Proto": "https"})
                self.assertEqual(r2.status_code, 200)
                self.assertNotIn("Strict-Transport-Security", r2.headers)

            # Trusted proxy peer: rightmost hop decides (https -> HSTS, https,http -> no HSTS)
            with TestClient(app, client=("127.0.0.1", 50000)) as c_trusted:
                r_https = c_trusted.get("/api/healthz", headers={"X-Forwarded-Proto": "http, https"})
                self.assertIn("max-age=31536000", r_https.headers.get("Strict-Transport-Security", ""))
                r_downgraded = c_trusted.get("/api/healthz", headers={"X-Forwarded-Proto": "https, http"})
                self.assertNotIn("Strict-Transport-Security", r_downgraded.headers)

        # Direct HTTPS request emits HSTS, and X-Request-ID is echoed/sanitized
        with TestClient(app, base_url="https://testserver") as c_tls:
            r_tls = c_tls.get("/api/healthz", headers={"X-Request-ID": "req-abc_123.ok"})
            self.assertIn("max-age=31536000", r_tls.headers.get("Strict-Transport-Security", ""))
            self.assertEqual(r_tls.headers.get("X-Request-ID"), "req-abc_123.ok")

            r_bad_rid = c_tls.get("/api/healthz", headers={"X-Request-ID": "bad rid; DROP TABLE"})
            generated_rid = r_bad_rid.headers.get("X-Request-ID", "")
            self.assertTrue(generated_rid)
            self.assertNotEqual(generated_rid, "bad rid; DROP TABLE")
            self.assertEqual(len(generated_rid), 16)

    def test_fail_closed_scheme_aware_csrf_samesite_strict_and_pure_bearer(self):
        # 1. Cookie session fail-closed CSRF checks + SameSite=Strict
        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            set_cookie = login.headers.get("set-cookie", "")
            self.assertIn("samesite=strict", set_cookie.lower())
            self.assertIn("httponly", set_cookie.lower())

            # Missing Origin/Referer/Sec-Fetch-Site/X-Requested-With -> 403 fail closed
            r_missing = client.post("/api/config", json={"served_model_name": DEFAULT_SERVED_NAME})
            self.assertEqual(r_missing.status_code, 403)

            # Sec-Fetch-Site: same-site and cross-site -> both blocked (403)
            r_same_site = client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"Sec-Fetch-Site": "same-site", "Origin": "http://testserver"},
            )
            self.assertEqual(r_same_site.status_code, 403)
            r_cross_site = client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"Sec-Fetch-Site": "cross-site", "Origin": "http://testserver"},
            )
            self.assertEqual(r_cross_site.status_code, 403)

            # Origin: null -> blocked (403)
            r_null_origin = client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"Origin": "null"},
            )
            self.assertEqual(r_null_origin.status_code, 403)

            # Sec-Fetch-Site: same-origin succeeds
            r_same_origin = client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"Sec-Fetch-Site": "same-origin"},
            )
            self.assertEqual(r_same_origin.status_code, 200)

            # X-Requested-With: XMLHttpRequest succeeds
            r_xhr = client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(r_xhr.status_code, 200)

        # 2. Scheme-downgraded Origin/Referer blocked on HTTPS request (403)
        with patch("backend.app.TRUST_PROXY_HEADERS", True):
            with TestClient(app, client=("127.0.0.1", 50000)) as tls_client:
                login_tls = tls_client.post(
                    "/api/auth/login",
                    data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
                    headers={"X-Forwarded-Proto": "https", "Origin": "https://testserver"},
                )
                self.assertIn(login_tls.status_code, (200, 204))

                r_downgrade_origin = tls_client.post(
                    "/api/config",
                    json={"served_model_name": DEFAULT_SERVED_NAME},
                    headers={"X-Forwarded-Proto": "https", "Origin": "http://testserver"},
                )
                self.assertEqual(r_downgrade_origin.status_code, 403)

                r_downgrade_referer = tls_client.post(
                    "/api/config",
                    json={"served_model_name": DEFAULT_SERVED_NAME},
                    headers={"X-Forwarded-Proto": "https", "Referer": "http://testserver/settings"},
                )
                self.assertEqual(r_downgrade_referer.status_code, 403)

                r_https_origin = tls_client.post(
                    "/api/config",
                    json={"served_model_name": DEFAULT_SERVED_NAME},
                    headers={"X-Forwarded-Proto": "https", "Origin": "https://testserver"},
                )
                self.assertEqual(r_https_origin.status_code, 200)

        # 3. Pure Authorization: Bearer works WITHOUT Origin/Sec-Fetch-Site/X-Requested-With
        reset_login_rate_limits()
        with TestClient(app) as bearer_client:
            b_login = bearer_client.post(
                "/api/auth/bearer/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertEqual(b_login.status_code, 200)
            access_token = b_login.json().get("access_token")
            self.assertTrue(access_token)
            self.assertFalse(bearer_client.cookies.get("llm_studio_session"))

            r_bearer_ok = bearer_client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"Authorization": f"Bearer {access_token}"},
            )
            self.assertEqual(r_bearer_ok.status_code, 200)

            # Verify bearer login audit was recorded
            st = bearer_client.get(
                "/api/state",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            self.assertEqual(st.status_code, 200)
            self.assertTrue(
                any(a["action"] == "login" and "mode=bearer" in a["detail"] for a in st.json()["audits"])
            )

            # Attaching a session cookie alongside Bearer disables pure-Bearer exemption -> 403 without CSRF header
            bearer_client.cookies.set("llm_studio_session", "stale-or-active-cookie")
            r_mixed = bearer_client.post(
                "/api/config",
                json={"served_model_name": DEFAULT_SERVED_NAME},
                headers={"Authorization": f"Bearer {access_token}"},
            )
            self.assertEqual(r_mixed.status_code, 403)

    def test_per_account_login_throttling_across_rotated_ips(self):
        reset_login_rate_limits()
        with patch("backend.app.TRUST_PROXY_HEADERS", True):
            with TestClient(app, client=("127.0.0.1", 50000)) as client:
                try:
                    statuses = []
                    for idx in range(6):
                        r = client.post(
                            "/api/auth/login",
                            data={"username": "admin@example.com", "password": "wrong-password"},
                            headers={"X-Forwarded-For": f"198.51.100.{idx + 10}"},
                        )
                        statuses.append(r.status_code)
                    self.assertEqual(statuses[:5], [400, 400, 400, 400, 400])
                    self.assertEqual(statuses[5], 429)

                    # Another account from a fresh IP is not blocked by admin@example.com's account bucket
                    r_other = client.post(
                        "/api/auth/login",
                        data={"username": "another@example.com", "password": "wrong-password"},
                        headers={"X-Forwarded-For": "198.51.100.99"},
                    )
                    self.assertEqual(r_other.status_code, 400)
                finally:
                    reset_login_rate_limits()

    def test_change_password_endpoint_patch_guard_rate_limit_and_login_audit(self):
        orig_pw = "StrongTestPass!2026"
        new_pw = "NewHardenedPass!2026"
        rotated = False

        with _browser_client() as c1, _browser_client() as c2:
            self.assertIn(
                c1.post("/api/auth/login", data={"username": "admin@example.com", "password": orig_pw}).status_code,
                (200, 204),
            )
            self.assertIn(
                c2.post("/api/auth/login", data={"username": "admin@example.com", "password": orig_pw}).status_code,
                (200, 204),
            )
            try:
                # Login audit recorded
                audits_init = c1.get("/api/state").json()["audits"]
                self.assertTrue(
                    any(a["action"] == "login" and "mode=cookie" in a["detail"] for a in audits_init)
                )

                # Raw PATCH /api/users/me for password or email without current_password must fail with 400
                self.assertEqual(c1.patch("/api/users/me", json={"password": new_pw}).status_code, 400)
                self.assertEqual(
                    c1.patch("/api/users/me", json={"password": new_pw, "current_password": "Wrong!Pass123"}).status_code,
                    400,
                )
                self.assertEqual(
                    c1.patch("/api/users/me", json={"email": "renamed@example.com"}).status_code,
                    400,
                )

                # POST /api/users/me/change-password rejects wrong current password & short new password
                r_bad_cur = c1.post(
                    "/api/users/me/change-password",
                    json={"current_password": "BadCurrentPass!1", "new_password": new_pw},
                )
                self.assertEqual(r_bad_cur.status_code, 400)
                r_short = c1.post(
                    "/api/users/me/change-password",
                    json={"current_password": orig_pw, "new_password": "short"},
                )
                self.assertEqual(r_short.status_code, 400)

                # Valid password change succeeds, keeps c1 alive, revokes c2 immediately
                r_ok = c1.post(
                    "/api/users/me/change-password",
                    json={"current_password": orig_pw, "new_password": new_pw},
                )
                self.assertEqual(r_ok.status_code, 200)
                rotated = True
                self.assertTrue(r_ok.json()["ok"])
                self.assertGreaterEqual(r_ok.json()["revoked_sessions"], 1)
                self.assertEqual(c1.get("/api/state").status_code, 200)
                self.assertEqual(c2.get("/api/state").status_code, 401)

                # Verify new password authenticates and old password is rejected
                reset_login_rate_limits()
                with _browser_client() as c3:
                    self.assertEqual(
                        c3.post("/api/auth/login", data={"username": "admin@example.com", "password": orig_pw}).status_code,
                        400,
                    )
                    self.assertIn(
                        c3.post("/api/auth/login", data={"username": "admin@example.com", "password": new_pw}).status_code,
                        (200, 204),
                    )
                    c3.post("/api/auth/logout")

                # Rate limit on /api/users/me/change-password (11th attempt -> 429)
                reset_password_change_rate_limits()
                pw_codes = [
                    c1.post(
                        "/api/users/me/change-password",
                        json={"current_password": "wrong-attempt", "new_password": orig_pw},
                    ).status_code
                    for _ in range(11)
                ]
                self.assertEqual(pw_codes[:10], [400] * 10)
                self.assertEqual(pw_codes[10], 429)
            finally:
                reset_password_change_rate_limits()
                if rotated:
                    restore = c1.post(
                        "/api/users/me/change-password",
                        json={"current_password": new_pw, "new_password": orig_pw},
                    )
                    self.assertEqual(restore.status_code, 200)

    def test_chat_proxy_stopped_tunnel_bound_port_redirect_2mib_cap_and_action_dedup(self):
        with _browser_client() as client:
            self.assertIn(
                client.post(
                    "/api/auth/login",
                    data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
                ).status_code,
                (200, 204),
            )
            ctrl = get_controller()
            prev_tunnel = _set_tunnel_state(ctrl, running=False)

            try:
                # Verify shared chat client is configured without following redirects
                self.assertFalse(app.state.chat_http_client.follow_redirects)

                # 1. Stopped tunnel returns 503 and never invokes upstream HTTP client
                with patch.object(app.state.chat_http_client, "stream") as mock_stream:
                    r_stopped = client.post("/api/chat/test", json={"prompt": "hello", "max_tokens": 64})
                self.assertEqual(r_stopped.status_code, 503)
                mock_stream.assert_not_called()

                # 2. Active tunnel on custom bound port dials exact bound loopback port
                _set_tunnel_state(ctrl, running=True, port=18443)
                dialed_urls: list[str] = []

                def _capture_stream(method, url, **kwargs):
                    dialed_urls.append(url)
                    return _make_fake_chat_stream(
                        status_code=200,
                        body={"model": "qwen3.8-27b", "choices": [{"message": {"content": "ok"}}]},
                    )

                with patch.object(app.state.chat_http_client, "stream", side_effect=_capture_stream):
                    r_port = client.post("/api/chat/test", json={"prompt": "check port", "max_tokens": 64})
                self.assertEqual(r_port.status_code, 200)
                self.assertEqual(dialed_urls, ["http://127.0.0.1:18443/v1/chat/completions"])

                # 3. 3xx redirect from upstream rejected with 502
                with patch.object(
                    app.state.chat_http_client,
                    "stream",
                    side_effect=lambda *a, **kw: _make_fake_chat_stream(
                        status_code=302,
                        headers={"location": "http://169.254.169.254/latest/meta-data"},
                    ),
                ):
                    r_redir = client.post("/api/chat/test", json={"prompt": "redir", "max_tokens": 64})
                self.assertEqual(r_redir.status_code, 502)
                self.assertIn("redirect", r_redir.json()["detail"].lower())

                # 4. Response exceeding 2 MiB rejected via Content-Length header
                with patch.object(
                    app.state.chat_http_client,
                    "stream",
                    side_effect=lambda *a, **kw: _make_fake_chat_stream(
                        status_code=200,
                        headers={"content-length": str(3 * 1024 * 1024)},
                        body=b"{}",
                    ),
                ):
                    r_cl = client.post("/api/chat/test", json={"prompt": "cl cap", "max_tokens": 64})
                self.assertEqual(r_cl.status_code, 502)
                self.assertIn("2 MiB", r_cl.json()["detail"])

                # 5. Streaming response exceeding 2 MiB aborts early and returns 502
                yielded = 0

                class _OversizedStreamResp:
                    status_code = 200
                    headers: dict[str, str] = {}

                    async def aiter_bytes(self, chunk_size: int = 65536):
                        nonlocal yielded
                        for _ in range(60):  # 60 * 64 KiB = 3.75 MiB
                            yielded += 1
                            yield b"A" * (64 * 1024)

                class _OversizedCM:
                    async def __aenter__(self):
                        return _OversizedStreamResp()

                    async def __aexit__(self, *args):
                        return False

                with patch.object(app.state.chat_http_client, "stream", return_value=_OversizedCM()):
                    r_big = client.post("/api/chat/test", json={"prompt": "stream cap", "max_tokens": 64})
                self.assertEqual(r_big.status_code, 502)
                self.assertIn("2 MiB", r_big.json()["detail"])
                # 2 MiB / 64 KiB = 32 chunks; must abort at chunk 33 without reading all 60
                self.assertLessEqual(yielded, 34)

                # 6. Bounded background action deduplication reports already_running when lock is busy
                ctrl.refresh_lock.acquire()
                try:
                    r_dup = client.post("/api/refresh")
                    self.assertEqual(r_dup.status_code, 200)
                    self.assertEqual(
                        r_dup.json(),
                        {"ok": True, "started": False, "already_running": True, "status": "already_running"},
                    )
                finally:
                    ctrl.refresh_lock.release()
            finally:
                _restore_tunnel_state(ctrl, prev_tunnel)


class ActionFeedbackStateTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_all_rate_limits()

    def test_pause_clears_queued_and_hold_phases_but_keeps_failure(self):
        with _browser_client():
            ctrl = get_controller()
            prev_phase = ctrl.state["phase"]
            try:
                for stale in ("autostart_queued", "single_vm_guard_hold", "assigning_G4", "waiting_retry"):
                    with ctrl.lock:
                        ctrl.state["phase"] = stale
                        ctrl.state["auto_enabled"] = True
                    ctrl.set_auto_enabled(False)
                    self.assertEqual(ctrl.state["phase"], "idle", stale)
                with ctrl.lock:
                    ctrl.state["phase"] = "deploy_failed"
                ctrl.set_auto_enabled(False)
                self.assertEqual(ctrl.state["phase"], "deploy_failed")
            finally:
                with ctrl.lock:
                    ctrl.state["phase"] = prev_phase
                    ctrl.state["auto_enabled"] = False

    def test_pause_during_reconcile_never_requests_a_vm(self):
        with _browser_client():
            ctrl = get_controller()
            with ctrl.lock:
                ctrl.state["account"] = {"auth_provider": "oauth2", "email": "pause.race@example.com"}
                ctrl.state["sessions"] = []
                ctrl.state["usage"]["balance_cu"] = 100.0
                ctrl._last_gpu_avail_ts = 0.0
            with patch.object(
                ctrl,
                "_fetch_colab_user_info",
                return_value={
                    "subscriptionTier": "SUBSCRIPTION_TIER_PRO",
                    "eligibleAccelerators": [{"variant": "VARIANT_GPU", "models": ["A100", "T4"]}],
                },
            ):
                self.assertTrue(ctrl.refresh_gpu_availability(force=True)["can_launch"])
            ctrl.set_auto_enabled(True)

            reconcile_calls = {"n": 0}

            def _reconcile_with_pause(_name):
                reconcile_calls["n"] += 1
                if reconcile_calls["n"] >= 2:  # the per-GPU recheck, right before `colab new`
                    ctrl.set_auto_enabled(False)  # user clicks Pause while `colab sessions` runs
                return "none", None

            colab_calls: list[list[str]] = []

            def _record_colab(args, **_kwargs):
                colab_calls.append(list(args))
                cp = MagicMock()
                cp.returncode, cp.stdout, cp.stderr = 1, "", ""
                return cp

            try:
                with patch.object(ctrl, "_reconcile_single_runtime", side_effect=_reconcile_with_pause), patch.object(
                    ctrl, "_run_colab", side_effect=_record_colab
                ):
                    ctrl._attempt_assign_and_run_locked()
                self.assertGreaterEqual(reconcile_calls["n"], 2)
                self.assertEqual([c for c in colab_calls if c and c[0] == "new"], [])
                self.assertEqual(ctrl.state["phase"], "idle")
            finally:
                ctrl.set_auto_enabled(False)
                with ctrl.lock:
                    ctrl.state["account"] = {}
                    ctrl.state["usage"]["balance_cu"] = None
                    ctrl.state["gpu_availability"] = ctrl._build_gpu_availability(
                        checked=False, subscription_tier="UNLINKED", eligible_gpus=[], eligible_gpus_known=False
                    )

    def test_state_reports_inflight_background_actions(self):
        from backend import app as app_module

        with _browser_client() as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()
            release = threading.Event()
            with patch.object(ctrl, "_probe_and_keepalive", side_effect=lambda *_a, **_k: release.wait(5)):
                idle = client.get("/api/state").json()["pending_actions"]
                self.assertEqual(idle, {"refresh": False, "ping": False, "deploy": False, "stop_session": False})

                started = client.post("/api/ping").json()
                self.assertTrue(started["started"])
                self.assertTrue(client.get("/api/state").json()["pending_actions"]["ping"])
                self.assertTrue(client.post("/api/ping").json()["already_running"])

                release.set()
                with app_module._inflight_actions_lock:
                    fut = app_module._inflight_actions["ping"]
                fut.result(timeout=5)
                self.assertFalse(client.get("/api/state").json()["pending_actions"]["ping"])


class EncryptedKeyringAndOAuthRevokeTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_all_rate_limits()

    def test_encrypted_keyring_round_trip_permissions_and_domain_separation(self):
        with tempfile.TemporaryDirectory(prefix="llm_kr_rt_") as tmp_xdg:
            secret_payload = json.dumps({"refresh_token": "rt-secret-roundtrip-999", "token": "at-secret-111"})
            with patch.dict(
                os.environ,
                {
                    "XDG_DATA_HOME": tmp_xdg,
                    "KEYRING_ENCRYPTION_KEY": "dedicated-test-keyring-secret-0123456789",
                    "AUTH_SECRET": "fallback-auth-secret-at-least-32-chars-012345",
                    "PYTHON_KEYRING_BACKEND": "backend.colab_keyring.EncryptedFileKeyring",
                },
                clear=False,
            ):
                kr = EncryptedFileKeyring()
                self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))

                kr.set_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME, secret_payload)
                self.assertTrue(os.path.isfile(kr.file_path))
                self.assertEqual(stat.S_IMODE(os.stat(kr.file_path).st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(kr.file_path)).st_mode), 0o700)

                # Plaintext secret MUST NOT appear on disk
                raw_disk = Path(kr.file_path).read_bytes()
                self.assertNotIn(b"rt-secret-roundtrip-999", raw_disk)
                self.assertNotIn(b"at-secret-111", raw_disk)

                self.assertEqual(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME), secret_payload)

                # Controller picks up EncryptedFileKeyring when PYTHON_KEYRING_BACKEND selects it
                ctrl = ColabEngineController(
                    honor_autostart=False,
                    state_dir=Path(tmp_xdg) / "state",
                    env_path=Path(tmp_xdg) / ".env",
                )
                self.assertIsInstance(ctrl._get_colab_keyring(), EncryptedFileKeyring)

                # Switching key (or using AUTH_SECRET fallback with same raw value) is domain-separated
                with patch.dict(
                    os.environ,
                    {
                        "KEYRING_ENCRYPTION_KEY": "",
                        "AUTH_SECRET": "dedicated-test-keyring-secret-0123456789",
                    },
                    clear=False,
                ):
                    self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))

                kr.delete_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)
                self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
                with self.assertRaises(PasswordDeleteError):
                    kr.delete_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)

                # AUTH_SECRET fallback works cleanly when KEYRING_ENCRYPTION_KEY is unset
                with patch.dict(os.environ, {"KEYRING_ENCRYPTION_KEY": ""}, clear=False):
                    kr.set_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME, secret_payload)
                    self.assertEqual(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME), secret_payload)

    def test_encrypted_keyring_fail_closed_without_key(self):
        with tempfile.TemporaryDirectory(prefix="llm_kr_fc_") as tmp_xdg:
            # First write a valid encrypted store using a key
            with patch.dict(
                os.environ,
                {"XDG_DATA_HOME": tmp_xdg, "KEYRING_ENCRYPTION_KEY": "valid-key-for-seed-0123456789"},
                clear=False,
            ):
                kr = EncryptedFileKeyring()
                kr.set_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME, '{"refresh_token":"tok"}')

            # Without KEYRING_ENCRYPTION_KEY and AUTH_SECRET, both write and read MUST fail closed
            with patch.dict(
                os.environ,
                {"XDG_DATA_HOME": tmp_xdg, "KEYRING_ENCRYPTION_KEY": "", "AUTH_SECRET": ""},
                clear=False,
            ):
                kr_nokey = EncryptedFileKeyring()
                with self.assertRaises(RuntimeError):
                    kr_nokey.set_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME, "secret")
                with self.assertRaises(RuntimeError):
                    kr_nokey.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)

    def test_encrypted_keyring_legacy_plaintext_migration(self):
        with tempfile.TemporaryDirectory(prefix="llm_kr_mig_") as tmp_xdg:
            legacy_secret = json.dumps({"refresh_token": "rt-legacy-migrate-777", "token": "at-legacy-777"})
            with patch.dict(
                os.environ,
                {
                    "XDG_DATA_HOME": tmp_xdg,
                    "KEYRING_ENCRYPTION_KEY": "migration-key-secret-0123456789",
                },
                clear=False,
            ):
                legacy_dir = os.path.join(tmp_xdg, "python_keyring")
                os.makedirs(legacy_dir, mode=0o700, exist_ok=True)
                legacy_path = os.path.join(legacy_dir, "keyring_pass.cfg")

                legacy_kr = PlaintextKeyring()
                legacy_kr.file_path = legacy_path
                legacy_kr.set_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME, legacy_secret)
                self.assertTrue(os.path.isfile(legacy_path))

                enc_kr = EncryptedFileKeyring()
                self.assertFalse(os.path.isfile(enc_kr.file_path))

                # First read migrates transparently from PlaintextKeyring -> EncryptedFileKeyring
                migrated = enc_kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME)
                self.assertEqual(migrated, legacy_secret)
                self.assertTrue(os.path.isfile(enc_kr.file_path))
                self.assertEqual(stat.S_IMODE(os.stat(enc_kr.file_path).st_mode), 0o600)
                self.assertNotIn(b"rt-legacy-migrate-777", Path(enc_kr.file_path).read_bytes())
                # Legacy PlaintextKeyring entry & secret bytes must be removed
                self.assertIsNone(legacy_kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
                if os.path.exists(legacy_path):
                    legacy_bytes = Path(legacy_path).read_bytes()
                    self.assertNotIn(b"rt-legacy-migrate-777", legacy_bytes)
                    self.assertNotIn(base64.b64encode(legacy_secret.encode("utf-8")), legacy_bytes)

                # Subsequent reads continue serving from encrypted store
                self.assertEqual(enc_kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME), legacy_secret)

    def test_disconnect_colab_account_calls_google_revoke_and_continues_on_network_error(self):
        with tempfile.TemporaryDirectory(prefix="llm_kr_rev_") as tmp_dir:
            with patch.dict(
                os.environ,
                {
                    "XDG_DATA_HOME": os.path.join(tmp_dir, "xdg_data"),
                    "XDG_CONFIG_HOME": os.path.join(tmp_dir, "xdg_config"),
                    "KEYRING_ENCRYPTION_KEY": "revoke-test-key-secret-0123456789",
                    "PYTHON_KEYRING_BACKEND": "backend.colab_keyring.EncryptedFileKeyring",
                },
                clear=False,
            ):
                ctrl = ColabEngineController(
                    honor_autostart=False,
                    state_dir=Path(tmp_dir) / "state",
                    env_path=Path(tmp_dir) / ".env",
                )

                def _mock_idle(args, **kwargs):
                    cp = MagicMock(returncode=0, stderr="")
                    cp.stdout = (
                        "Current balance: 100.0\nUsage rate: 0.0\nActive assignments: 0\n"
                        if args == ["usage"]
                        else ""
                    )
                    return cp

                # 1. Successful revocation happens BEFORE local keyring wipe
                token_payload_1 = json.dumps(
                    {"refresh_token": "rt-revoke-target-001", "token": "at-revoke-target-001"}
                )
                ctrl._save_oauth_token_to_keyring(token_payload_1)
                with ctrl.lock:
                    ctrl.state["account"] = {"auth_provider": "oauth2", "email": "revoke.ok@example.com"}

                call_order: list[str] = []
                orig_delete = ctrl._delete_oauth_token_from_keyring

                def _tracked_revoke(url, data=None, headers=None, timeout=None, follow_redirects=None, **kwargs):
                    call_order.append("revoke")
                    self.assertEqual(url, GOOGLE_REVOKE_URL)
                    self.assertEqual(data, {"token": "rt-revoke-target-001"})
                    self.assertEqual(timeout, 8.0)
                    self.assertFalse(follow_redirects)
                    return MagicMock(status_code=200)

                def _tracked_del():
                    call_order.append("delete_keyring")
                    return orig_delete()

                with (
                    patch.object(ctrl, "_run_colab", side_effect=_mock_idle),
                    patch("backend.colab_engine.httpx.post", side_effect=_tracked_revoke),
                    patch.object(ctrl, "_delete_oauth_token_from_keyring", side_effect=_tracked_del),
                ):
                    res1 = ctrl.disconnect_colab_account()

                self.assertTrue(res1["disconnected"])
                self.assertTrue(res1["revoked_token"])
                self.assertEqual(call_order, ["revoke", "delete_keyring"])
                self.assertIsNone(ctrl._read_stored_oauth_token_json())

                # 2. Best-effort: network failure during Google revoke still clears local credentials cleanly
                token_payload_2 = json.dumps(
                    {"refresh_token": "rt-revoke-fail-002", "token": "at-revoke-fail-002"}
                )
                ctrl._save_oauth_token_to_keyring(token_payload_2)
                with ctrl.lock:
                    ctrl.state["account"] = {"auth_provider": "oauth2", "email": "revoke.fail@example.com"}

                with (
                    patch.object(ctrl, "_run_colab", side_effect=_mock_idle),
                    patch("backend.colab_engine.httpx.post", side_effect=httpx.ConnectError("offline")),
                ):
                    res2 = ctrl.disconnect_colab_account()

                self.assertTrue(res2["disconnected"])
                self.assertFalse(res2["revoked_token"])
                self.assertIsNone(ctrl._read_stored_oauth_token_json())
                self.assertNotIn("rt-revoke-fail-002", json.dumps(ctrl.state["events"]))


class RuntimeReliabilityAndTunnelTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_all_rate_limits()

    @staticmethod
    def _make_isolated_controller(tmp_dir: str, *, honor_autostart: bool = False) -> ColabEngineController:
        return ColabEngineController(
            honor_autostart=honor_autostart,
            state_dir=Path(tmp_dir) / "state",
            env_path=Path(tmp_dir) / ".env",
        )

    def test_post_spawn_circuit_breaker_and_force_restart_separation(self):
        with tempfile.TemporaryDirectory(prefix="llm_rt_cb_") as tmp_dir:
            ctrl = self._make_isolated_controller(tmp_dir)
            ctrl.validate_and_update_config({"auto_tunnel": False, "gpu_chain": ["A100"]})
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {
                        "name": ctrl.config["session_name"],
                        "endpoint": "gpu-a100-hm-euw4a0-cb001",
                        "hardware": "A100",
                    }
                ]
                ctrl.state["auto_enabled"] = True
                ctrl._consecutive_deploy_failures = 0

            probe_loading = json.dumps(
                {
                    "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0, "compute_cap": 8.0},
                    "vm": {"ram_total_gib": 83.5},
                    "vllm_alive": True,
                    "vllm_ready": False,
                }
            )
            probe_crashed = json.dumps(
                {
                    "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0, "compute_cap": 8.0},
                    "vm": {"ram_total_gib": 83.5},
                    "vllm_alive": False,
                    "vllm_ready": False,
                }
            )
            probe_ready = json.dumps(
                {
                    "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0, "compute_cap": 8.0},
                    "vm": {"ram_total_gib": 83.5},
                    "vllm_alive": True,
                    "vllm_ready": True,
                    "models": [DEFAULT_SERVED_NAME],
                }
            )

            def _mock_spawn(args, stdin_text=None, **kwargs):
                return MagicMock(returncode=0, stdout="LAUNCHED_PID:5555\n", stderr="")

            def _run_probe(payload_str: str):
                cp = MagicMock(returncode=0, stdout=f"COLAB_PROBE_JSON:{payload_str}\n", stderr="")
                with patch.object(ctrl, "_run_colab", return_value=cp):
                    return ctrl._probe_and_keepalive(ctrl.config["session_name"])

            # 3 post-spawn crashes before readiness must trip the 3-strike circuit breaker,
            # and force_restart=True WITHOUT reset_failures=True must NOT reset the counter!
            for expected_fails in (1, 2, 3):
                with (
                    patch.object(
                        ctrl,
                        "_probe_and_keepalive",
                        return_value={
                            "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0, "compute_cap": 8.0},
                            "vm": {"ram_total_gib": 83.5},
                            "vllm_alive": True,
                            "vllm_ready": False,
                        },
                    ),
                    patch.object(ctrl, "_run_colab", side_effect=_mock_spawn),
                ):
                    ok = ctrl.deploy_vllm_on_active_session(force_restart=True)
                self.assertTrue(ok)
                # Failure counter must NOT have been reset by spawn or by force_restart=True
                self.assertEqual(ctrl._consecutive_deploy_failures, expected_fails - 1)
                self.assertTrue(ctrl._deploy_pending_readiness)

                # Still loading (alive, not ready) does NOT reset counter or mark failed
                _run_probe(probe_loading)
                self.assertEqual(ctrl._consecutive_deploy_failures, expected_fails - 1)
                self.assertEqual(ctrl.state["phase"], "loading_model")

                # Engine dies before becoming ready -> increments failure counter
                _run_probe(probe_crashed)
                self.assertEqual(ctrl._consecutive_deploy_failures, expected_fails)
                self.assertFalse(ctrl._deploy_pending_readiness)
                self.assertEqual(ctrl.state["phase"], "deploy_failed")
                if expected_fails < 3:
                    self.assertTrue(ctrl.state["auto_enabled"])
                    self.assertIsNotNone(ctrl.state["next_retry_ts"])
                else:
                    self.assertFalse(ctrl.state["auto_enabled"])
                    self.assertIsNone(ctrl.state["next_retry_ts"])

            # Observing vllm_ready=True resets _consecutive_deploy_failures to 0
            with ctrl.lock:
                ctrl._consecutive_deploy_failures = 2
                ctrl._deploy_pending_readiness = True
            _run_probe(probe_ready)
            self.assertEqual(ctrl._consecutive_deploy_failures, 0)
            self.assertFalse(ctrl._deploy_pending_readiness)
            self.assertEqual(ctrl.state["phase"], "serving")

            # Explicit reset_failures=True resets counter before deploy
            with ctrl.lock:
                ctrl._consecutive_deploy_failures = 2
            with (
                patch.object(
                    ctrl,
                    "_probe_and_keepalive",
                    return_value={
                        "gpu": {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0, "compute_cap": 8.0},
                        "vm": {"ram_total_gib": 83.5},
                    },
                ),
                patch.object(ctrl, "_run_colab", side_effect=_mock_spawn),
            ):
                self.assertTrue(ctrl.deploy_vllm_on_active_session(force_restart=True, reset_failures=True))
            self.assertEqual(ctrl._consecutive_deploy_failures, 0)

    def test_apply_loaded_config_partial_validation_preserves_cost_guards_and_disables_autostart(self):
        with tempfile.TemporaryDirectory(prefix="llm_rt_cfg_") as tmp_dir:
            ctrl = self._make_isolated_controller(tmp_dir, honor_autostart=True)
            ctrl.apply_loaded_config(
                {
                    "autostart": True,
                    "min_cu_floor": 42.5,
                    "auto_stop_on_floor": True,
                    "idle_stop_enabled": True,
                    "idle_stop_minutes": 20,
                    "max_session_hours": 4.5,
                    "max_session_cu_spend": 35.0,
                    "max_model_len": "corrupt-not-an-int",
                    "gpu_chain": ["INVALID_GPU"],
                    "served_model_name": "-leading-dash-invalid",
                }
            )
            cfg = ctrl.get_config_snapshot()
            # Valid cost guards preserved
            self.assertEqual(cfg["min_cu_floor"], 42.5)
            self.assertTrue(cfg["auto_stop_on_floor"])
            self.assertTrue(cfg["idle_stop_enabled"])
            self.assertEqual(cfg["idle_stop_minutes"], 20)
            self.assertEqual(cfg["max_session_hours"], 4.5)
            self.assertEqual(cfg["max_session_cu_spend"], 35.0)
            # Invalid fields fell back to safe defaults
            self.assertEqual(cfg["max_model_len"], 262144)
            self.assertEqual(cfg["gpu_chain"], ["G4", "H100", "A100"])
            self.assertEqual(cfg["served_model_name"], DEFAULT_SERVED_NAME)
            # Partial validation failure MUST force auto_enabled=False even when honor_autostart=True
            self.assertFalse(ctrl.state["auto_enabled"])
            self.assertEqual(ctrl.state["phase"], "idle")

            # Non-dict corrupt config also forces auto_enabled=False
            ctrl2 = self._make_isolated_controller(tmp_dir, honor_autostart=True)
            ctrl2.apply_loaded_config(["corrupt", "list"])
            self.assertFalse(ctrl2.state["auto_enabled"])
            self.assertEqual(ctrl2.state["phase"], "idle")

    def test_vm_uptime_recovery_on_startup_preserves_max_session_hours(self):
        with tempfile.TemporaryDirectory(prefix="llm_rt_up_") as tmp_dir:
            ctrl = self._make_isolated_controller(tmp_dir)
            ctrl.validate_and_update_config(
                {
                    "max_session_hours": 2.0,
                    "idle_stop_enabled": False,
                    "auto_stop_on_floor": False,
                    "max_session_cu_spend": 0.0,
                }
            )
            now = time.time()
            # 1. Startup discovers an already-running session BEFORE first probe supplies vm.uptime_sec
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {
                        "name": ctrl.config["session_name"],
                        "endpoint": "gpu-a100-hm-euw4a0-adopted01",
                        "hardware": "A100",
                    }
                ]
                ctrl.state["remote"]["vm"] = {}
                ctrl.state["auto_enabled"] = True

            cg_before = ctrl._sync_cost_guard_tracking(now=now)
            self.assertEqual(cg_before["session_hours"], 0.0)
            self.assertFalse(ctrl._session_uptime_synced)

            # 2. First probe arrives reporting the VM has already been up for 2.1 hours (7560s)
            with ctrl.lock:
                ctrl.state["remote"]["vm"] = {"uptime_sec": 7560}

            with patch.object(ctrl, "stop_remote_session") as mock_stop:
                reason = ctrl.evaluate_cost_guard(now=now)
            self.assertTrue(ctrl._session_uptime_synced)
            self.assertIsNotNone(reason)
            self.assertIn("Max session duration reached", reason or "")
            self.assertGreaterEqual(ctrl.state["cost_guard"]["session_hours"], 2.0)
            mock_stop.assert_called_once_with(ctrl.config["session_name"])
            self.assertEqual(ctrl.state["phase"], "stopped_cost_guard")
            self.assertFalse(ctrl.state["auto_enabled"])

    def test_llama_total_ctx_size_round_trip_and_stale_gguf_cleared_on_model_change(self):
        # 1. llama_total_ctx_size pool sizing & bounds
        self.assertEqual(llama_total_ctx_size(16384, 4), 65536)
        self.assertEqual(llama_total_ctx_size(262144, 8), 1048576)
        self.assertEqual(llama_total_ctx_size(2048, 1), 2048)

        argv = build_canonical_launch_argv(
            engine="llama_cpp",
            model="unsloth/Model-A-GGUF",
            served_model_name="model-a",
            max_model_len=32768,
            max_num_seqs=4,
            extra_args="--flash-attn on --jinja",
            gguf_file="Model-A-Q4_K_M.gguf",
        )
        ctx_idx = argv.index("--ctx-size")
        par_idx = argv.index("--parallel")
        self.assertEqual(argv[ctx_idx + 1], "131072")  # 32768 * 4
        self.assertEqual(argv[par_idx + 1], "4")

        canonical_cmd = build_canonical_launch_command(
            engine="llama_cpp",
            model="unsloth/Model-A-GGUF",
            served_model_name="model-a",
            max_model_len=32768,
            max_num_seqs=4,
            extra_args="--flash-attn on --jinja",
            gguf_file="Model-A-Q4_K_M.gguf",
        )
        parsed = parse_and_validate_full_command(canonical_cmd, expected_engine="llama_cpp")
        self.assertEqual(parsed["max_model_len"], 32768)
        self.assertEqual(parsed["max_num_seqs"], 4)
        self.assertEqual(parsed["gguf_file"], "Model-A-Q4_K_M.gguf")

        # Per-slot ctx < 2048 must be rejected (4096 // 4 == 1024 < 2048)
        with self.assertRaises(ValueError):
            parse_and_validate_full_command(
                "llama-server --hf-repo unsloth/Model-A-GGUF --ctx-size 4096 --parallel 4",
                expected_engine="llama_cpp",
            )

        # 2. Stale gguf_file & gguf_quant cleared on model change (direct patch and launch_command)
        with tempfile.TemporaryDirectory(prefix="llm_rt_gguf_") as tmp_dir:
            ctrl = self._make_isolated_controller(tmp_dir)
            ctrl.validate_and_update_config(
                {
                    "engine": "llama_cpp",
                    "model": "unsloth/Model-A-GGUF",
                    "gguf_file": "Model-A-Q4_K_M.gguf",
                    "gguf_quant": "Q4_K_M",
                }
            )
            self.assertEqual(ctrl.config["gguf_file"], "Model-A-Q4_K_M.gguf")
            self.assertEqual(ctrl.config["gguf_quant"], "Q4_K_M")

            # Changing model directly clears stale GGUF selections
            ctrl.validate_and_update_config({"model": "unsloth/Model-B-GGUF"})
            self.assertEqual(ctrl.config["gguf_file"], "")
            self.assertEqual(ctrl.config["gguf_quant"], "")

            # Changing model via launch_command also clears stale GGUF selections
            ctrl.validate_and_update_config(
                {"gguf_file": "Model-B-Q8_0.gguf", "gguf_quant": "Q8_0"}
            )
            ctrl.validate_and_update_config(
                {
                    "launch_command": (
                        "llama-server --hf-repo unsloth/Model-C-GGUF --alias model-c "
                        "--ctx-size 32768 --parallel 2 --jinja"
                    )
                }
            )
            self.assertEqual(ctrl.config["model"], "unsloth/Model-C-GGUF")
            self.assertEqual(ctrl.config["gguf_file"], "")
            self.assertEqual(ctrl.config["gguf_quant"], "")

    def test_run_colab_timeout_oserror_and_minimal_subprocess_env(self):
        with tempfile.TemporaryDirectory(prefix="llm_rt_env_") as tmp_dir:
            ctrl = self._make_isolated_controller(tmp_dir)
            with patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql+asyncpg://user:pass@db/app",
                    "AUTH_SECRET": "super-secret-auth-key-never-leak-to-subproc",
                    "ADMIN_PASSWORD": "SuperSecretAdminPassword!2026",
                    "POSTGRES_PASSWORD": "SuperSecretPostgresPassword!2026",
                    "VLLM_API_KEY": "sk-secret-vllm-key-never-leak",
                    "HF_TOKEN": "hf_secret_token_never_leak",
                },
                clear=False,
            ):
                sub_env = ctrl._build_subprocess_env()
                for forbidden in (
                    "DATABASE_URL",
                    "AUTH_SECRET",
                    "ADMIN_PASSWORD",
                    "POSTGRES_PASSWORD",
                    "VLLM_API_KEY",
                    "HF_TOKEN",
                ):
                    self.assertNotIn(forbidden, sub_env, f"{forbidden} must be omitted from subprocess env")
                self.assertIn("PATH", sub_env)
                self.assertIn("PYTHONPATH", sub_env)
                self.assertIn("XDG_DATA_HOME", sub_env)

            # Verify EncryptedFileKeyring subprocess env: omits AUTH_SECRET when KEYRING_ENCRYPTION_KEY is set,
            # and forwards AUTH_SECRET only as fallback when KEYRING_ENCRYPTION_KEY is unset
            with patch.dict(
                os.environ,
                {
                    "PYTHON_KEYRING_BACKEND": "backend.colab_keyring.EncryptedFileKeyring",
                    "KEYRING_ENCRYPTION_KEY": "explicit-kr-key-0123456789",
                    "AUTH_SECRET": "super-secret-auth-key-never-leak-to-subproc",
                },
                clear=False,
            ):
                env_with_kr_key = ctrl._build_subprocess_env()
                self.assertIn("KEYRING_ENCRYPTION_KEY", env_with_kr_key)
                self.assertNotIn("AUTH_SECRET", env_with_kr_key)
            with patch.dict(
                os.environ,
                {
                    "PYTHON_KEYRING_BACKEND": "backend.colab_keyring.EncryptedFileKeyring",
                    "KEYRING_ENCRYPTION_KEY": "",
                    "AUTH_SECRET": "super-secret-auth-key-fallback-only",
                },
                clear=False,
            ):
                env_fallback = ctrl._build_subprocess_env()
                self.assertEqual(env_fallback.get("AUTH_SECRET"), "super-secret-auth-key-fallback-only")

            # Verify stop_remote_session(None) resolves untracked active session endpoint and pauses auto_enabled
            with ctrl.lock:
                ctrl.state["sessions"] = [
                    {"name": "?", "endpoint": "gpu-a100-hm-euw4a0-untracked01", "hardware": "A100"}
                ]
                ctrl.state["auto_enabled"] = True
            seen_stop_args: list[list[str]] = []

            def _mock_untracked_stop(args, **kwargs):
                seen_stop_args.append(list(args))
                return MagicMock(returncode=0, stdout="", stderr="")

            with (
                patch.object(ctrl, "_run_colab", side_effect=_mock_untracked_stop),
                patch.object(ctrl, "refresh_colab_status"),
                patch.object(ctrl, "stop_tunnel"),
            ):
                ctrl.stop_remote_session(None)
            self.assertIn(["stop", "-s", "gpu-a100-hm-euw4a0-untracked01"], seen_stop_args)
            self.assertFalse(ctrl.state["auto_enabled"])

            # TimeoutExpired handled cleanly (rc=124) by default, and re-raised when raise_on_timeout=True
            timeout_exc = subprocess.TimeoutExpired(cmd=["colab", "usage"], timeout=105)
            with patch("backend.colab_engine.subprocess.run", side_effect=timeout_exc):
                cp_to = ctrl._run_colab(["usage"], timeout=90)
                self.assertEqual(cp_to.returncode, 124)
                self.assertIn("timed out", cp_to.stderr.lower())

                with self.assertRaises(subprocess.TimeoutExpired):
                    ctrl._run_colab(["usage"], timeout=90, raise_on_timeout=True)

            # OSError returns rc=127 without crashing
            with patch("backend.colab_engine.subprocess.run", side_effect=FileNotFoundError("colab not found")):
                cp_os = ctrl._run_colab(["sessions"])
                self.assertEqual(cp_os.returncode, 127)
                self.assertIn("colab not found", cp_os.stderr)

    def test_start_stop_tunnel_bound_port_openssh_flags_and_non_loopback_guard(self):
        with tempfile.TemporaryDirectory(prefix="llm_rt_tun_") as tmp_dir:
            ctrl = self._make_isolated_controller(tmp_dir)
            ctrl.validate_and_update_config({"local_port": 18888, "session_name": "llm-studio"})
            key_path = ctrl.state_dir / "tunnel_ed25519"
            key_path.write_text("fake-key", encoding="utf-8")
            os.chmod(key_path, 0o600)
            kh_path = ctrl._known_hosts_path("llm-studio")
            kh_path.write_text("colab-runtime ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData\n", encoding="utf-8")
            os.chmod(kh_path, 0o600)

            popen_calls: list[tuple[list[str], dict]] = []
            spawned_procs: list[MagicMock] = []

            def _fake_popen(cmd, **kwargs):
                popen_calls.append((list(cmd), dict(kwargs)))
                proc = MagicMock()
                proc.pid = 40000 + len(spawned_procs)
                proc.poll.return_value = None
                proc.stderr = io.StringIO("")
                spawned_procs.append(proc)
                return proc

            with (
                patch.object(ctrl, "_ensure_tunnel_key", return_value=key_path),
                patch.object(ctrl, "_fetch_and_pin_ssh_host_key", return_value=(kh_path, True)),
                patch("backend.colab_engine.subprocess.Popen", side_effect=_fake_popen),
                patch("backend.colab_engine.time.sleep"),
            ):
                ctrl.start_tunnel()

            self.assertEqual(len(popen_calls), 1)
            ssh_cmd, ssh_kwargs = popen_calls[0]
            self.assertTrue(ssh_kwargs.get("start_new_session"))
            self.assertNotIn("DATABASE_URL", ssh_kwargs.get("env") or {})
            self.assertNotIn("AUTH_SECRET", ssh_kwargs.get("env") or {})
            self.assertNotIn("ADMIN_PASSWORD", ssh_kwargs.get("env") or {})
            for expected_flag in (
                "-N",
                "-T",
                "127.0.0.1:18888:127.0.0.1:8000",
                "BatchMode=yes",
                "ForwardAgent=no",
                "PermitLocalCommand=no",
                "GlobalKnownHostsFile=/dev/null",
                "ExitOnForwardFailure=yes",
                "IdentitiesOnly=yes",
                "StrictHostKeyChecking=yes",
                f"UserKnownHostsFile={kh_path}",
            ):
                self.assertIn(expected_flag, ssh_cmd)

            self.assertTrue(ctrl.state["tunnel"]["running"])
            self.assertEqual(ctrl.state["tunnel"]["port"], 18888)
            self.assertEqual(ctrl.state["tunnel"]["session_name"], "llm-studio")
            target = ctrl.get_chat_proxy_target()
            self.assertTrue(target["running"])
            self.assertEqual(target["port"], 18888)
            self.assertEqual(target["url"], "http://127.0.0.1:18888/v1/chat/completions")

            # Changing local_port restarts tunnel onto new bound port; unpinned host key uses accept-new
            ctrl.validate_and_update_config({"local_port": 19999})
            with (
                patch.object(ctrl, "_ensure_tunnel_key", return_value=key_path),
                patch.object(ctrl, "_fetch_and_pin_ssh_host_key", return_value=(kh_path, False)),
                patch("backend.colab_engine.subprocess.Popen", side_effect=_fake_popen),
                patch("backend.colab_engine.time.sleep"),
                patch("backend.colab_engine.os.getpgid", side_effect=lambda p: p),
                patch("backend.colab_engine.os.killpg") as mock_killpg_restart,
            ):
                ctrl.start_tunnel()

            self.assertEqual(len(popen_calls), 2)
            mock_killpg_restart.assert_called_once()
            self.assertIn("StrictHostKeyChecking=accept-new", popen_calls[1][0])
            self.assertEqual(ctrl.state["tunnel"]["port"], 19999)
            self.assertEqual(ctrl.get_chat_proxy_target()["port"], 19999)

            # stop_tunnel terminates cleanly and clears bound port & session
            with (
                patch("backend.colab_engine.os.getpgid", side_effect=lambda p: p),
                patch("backend.colab_engine.os.killpg") as mock_killpg_stop,
            ):
                ctrl.stop_tunnel()
            mock_killpg_stop.assert_called_once()
            spawned_procs[-1].wait.assert_called()
            self.assertFalse(ctrl.state["tunnel"]["running"])
            self.assertIsNone(ctrl.state["tunnel"]["port"])
            self.assertIsNone(ctrl.state["tunnel"]["session_name"])
            self.assertFalse(ctrl.get_chat_proxy_target()["running"])

            # Non-loopback bind in production without VLLM_API_KEY fails closed; invalid IP rejected
            with ctrl.lock:
                ctrl.env_vars["TUNNEL_BIND_HOSTS"] = "0.0.0.0"
                ctrl.env_vars["VLLM_API_KEY"] = ""
                ctrl.env_vars["ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL"] = ""
            with patch.dict(
                os.environ,
                {"APP_ENV": "production", "COOKIE_SECURE": "true", "ALLOW_UNAUTHENTICATED_NON_LOOPBACK_TUNNEL": ""},
                clear=False,
            ):
                with self.assertRaises(ValueError):
                    ctrl._resolve_tunnel_bind_hosts()

            with ctrl.lock:
                ctrl.env_vars["TUNNEL_BIND_HOSTS"] = "not-an-ip"
            with self.assertRaises(ValueError):
                ctrl._resolve_tunnel_bind_hosts()


class RemoteScriptGuardsAndHfInspectorTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_all_rate_limits()

    def tearDown(self) -> None:
        clear_hf_inspect_cache()

    @staticmethod
    def _extract_ast_func(script_code: str, func_name: str) -> ast.FunctionDef:
        tree = ast.parse(script_code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return node
        raise AssertionError(f"Function {func_name!r} not found in generated remote script")

    @staticmethod
    def _extract_ast_class(script_code: str, class_name: str) -> ast.ClassDef:
        tree = ast.parse(script_code)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return node
        raise AssertionError(f"Class {class_name!r} not found in generated remote script")

    def test_execute_embedded_tarfile_and_zipfile_traversal_and_symlink_filters(self):
        llama_code = build_remote_llama_launch_code(
            model="unsloth/Example-27B-GGUF",
            served_name="example-gguf",
            max_num_seqs=2,
            cfg={"max_model_len": 32768, "gguf_file": "Example-Q4_K_M.gguf"},
        )
        # Locate the embedded detached runner source `_RUNNER_CODE` and parse its archive extraction guard
        outer_tree = ast.parse(llama_code)
        runner_src: str | None = None
        for node in outer_tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_RUNNER_CODE"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                runner_src = node.value.value
                break
        self.assertIsNotNone(runner_src, "Detached _RUNNER_CODE missing from llama launch script")
        assert runner_src is not None
        tree = ast.parse(runner_src)
        extract_if: ast.If | None = None
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.BoolOp)
                and node.test.values
                and isinstance(node.test.values[0], ast.Call)
                and isinstance(node.test.values[0].func, ast.Attribute)
                and isinstance(node.test.values[0].func.value, ast.Name)
                and node.test.values[0].func.value.id == "dest_path"
                and node.test.values[0].func.attr == "endswith"
            ):
                extract_if = node
                break
        self.assertIsNotNone(extract_if, "Archive extraction guard block missing from llama launch script")
        assert extract_if is not None
        extract_code = compile(
            ast.fix_missing_locations(ast.Module(body=[extract_if], type_ignores=[])),
            "<embedded_llama_extract>",
            "exec",
        )

        with tempfile.TemporaryDirectory(prefix="llm_arch_guard_") as tmp_dir:
            # 1. Tarball: allow safe file + internal symlink; block traversal, abs path, abs/escaping symlinks, hardlinks
            tar_target = os.path.realpath(os.path.join(tmp_dir, "tar_sandbox", "nested", "target"))
            os.makedirs(tar_target, exist_ok=True)
            tar_path = os.path.join(tmp_dir, "release_0.tar.gz")
            with tarfile.open(tar_path, "w:gz") as tf:
                safe_bytes = b"ELF-LLAMA-SAFE"
                ti_safe = tarfile.TarInfo("bin/llama-server")
                ti_safe.size = len(safe_bytes)
                tf.addfile(ti_safe, io.BytesIO(safe_bytes))

                evil_bytes = b"ESCAPED"
                ti_trav = tarfile.TarInfo("../../tar_escape.txt")
                ti_trav.size = len(evil_bytes)
                tf.addfile(ti_trav, io.BytesIO(evil_bytes))

                abs_escape = os.path.join(tmp_dir, "tar_abs_escape.txt")
                ti_abs = tarfile.TarInfo(abs_escape)
                ti_abs.size = len(evil_bytes)
                tf.addfile(ti_abs, io.BytesIO(evil_bytes))

                ti_abs_sym = tarfile.TarInfo("abs_sym")
                ti_abs_sym.type = tarfile.SYMTYPE
                ti_abs_sym.linkname = "/etc/passwd"
                tf.addfile(ti_abs_sym)

                ti_rel_escape_sym = tarfile.TarInfo("rel_escape_sym")
                ti_rel_escape_sym.type = tarfile.SYMTYPE
                ti_rel_escape_sym.linkname = "../../../../etc/passwd"
                tf.addfile(ti_rel_escape_sym)

                ti_safe_sym = tarfile.TarInfo("bin/llama-alias")
                ti_safe_sym.type = tarfile.SYMTYPE
                ti_safe_sym.linkname = "llama-server"
                tf.addfile(ti_safe_sym)

                ti_hard = tarfile.TarInfo("hard_link")
                ti_hard.type = tarfile.LNKTYPE
                ti_hard.linkname = "bin/llama-server"
                tf.addfile(ti_hard)

            exec(
                extract_code,
                {
                    "dest_path": tar_path,
                    "target_root": tar_target,
                    "tarfile": tarfile,
                    "zipfile": zipfile,
                    "os": os,
                },
            )

            self.assertEqual(Path(tar_target, "bin", "llama-server").read_bytes(), b"ELF-LLAMA-SAFE")
            self.assertTrue(os.path.islink(os.path.join(tar_target, "bin", "llama-alias")))
            self.assertEqual(
                os.path.realpath(os.path.join(tar_target, "bin", "llama-alias")),
                os.path.realpath(os.path.join(tar_target, "bin", "llama-server")),
            )
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "tar_sandbox", "tar_escape.txt")))
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "tar_abs_escape.txt")))
            self.assertFalse(os.path.lexists(os.path.join(tar_target, "abs_sym")))
            self.assertFalse(os.path.lexists(os.path.join(tar_target, "rel_escape_sym")))
            self.assertFalse(os.path.lexists(os.path.join(tar_target, "hard_link")))

            # 2. Zipfile: allow safe file; block path traversal & zip symlink entries
            zip_target = os.path.realpath(os.path.join(tmp_dir, "zip_sandbox", "nested", "target"))
            os.makedirs(zip_target, exist_ok=True)
            zip_path = os.path.join(tmp_dir, "release_0.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("bin/llama-server", b"ZIP-LLAMA-SAFE")
                zf.writestr("../../zip_escape.txt", b"ZIP-ESCAPED")
                sym_info = zipfile.ZipInfo("zip_sym")
                sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(sym_info, "/etc/passwd")

            exec(
                extract_code,
                {
                    "dest_path": zip_path,
                    "target_root": zip_target,
                    "tarfile": tarfile,
                    "zipfile": zipfile,
                    "os": os,
                },
            )

            self.assertEqual(Path(zip_target, "bin", "llama-server").read_bytes(), b"ZIP-LLAMA-SAFE")
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "zip_sandbox", "zip_escape.txt")))
            self.assertFalse(os.path.lexists(os.path.join(zip_target, "zip_sym")))

    def test_execute_embedded_pid_alive_and_bounded_json_fetch_helpers(self):
        import urllib.error
        import urllib.request

        probe_code = build_remote_probe_code()
        pid_alive_fn_node = self._extract_ast_func(probe_code, "_pid_alive")
        pid_code = compile(
            ast.fix_missing_locations(ast.Module(body=[pid_alive_fn_node], type_ignores=[])),
            "<embedded_pid_alive>",
            "exec",
        )

        # Live test against current process and non-existent PID
        ns_live: dict = {"os": os}
        exec(pid_code, ns_live)
        self.assertTrue(ns_live["_pid_alive"](os.getpid()))
        self.assertFalse(ns_live["_pid_alive"](99999999))

        # Zombie / dead / running states via synthetic /proc/<pid>/stat
        for stat_line, expected_alive in (
            ("12345 (python) Z 1 2 3 0\n", False),
            ("12345 (worker (gpu)) Z 1 2 3 0\n", False),
            ("12345 (python) X 1 2 3 0\n", False),
            ("12345 (python) S 1 2 3 0\n", True),
        ):
            fake_os = MagicMock()
            fake_os.kill.return_value = None
            ns_stat = {
                "os": fake_os,
                "open": lambda _path, _s=stat_line: io.StringIO(_s),
            }
            exec(pid_code, ns_stat)
            self.assertEqual(ns_stat["_pid_alive"](12345), expected_alive)

        # Execute embedded _NoRedirectHandler & _fetch_bounded_json from vLLM launch script
        vllm_code = build_remote_vllm_launch_code(
            model=DEFAULT_MODEL,
            served_name=DEFAULT_SERVED_NAME,
            max_num_seqs=4,
            cfg={"max_model_len": 262144},
        )
        vllm_tree = ast.parse(vllm_code)
        vllm_runner_src = next(
            node.value.value
            for node in ast.walk(vllm_tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_RUNNER_CODE" for t in node.targets)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        no_redir_node = self._extract_ast_class(vllm_runner_src, "_NoRedirectHandler")
        fetch_node = self._extract_ast_func(vllm_runner_src, "_fetch_bounded_json")
        fetch_mod = compile(
            ast.fix_missing_locations(ast.Module(body=[no_redir_node, fetch_node], type_ignores=[])),
            "<embedded_fetch_json>",
            "exec",
        )
        ns_fetch = {"urllib": __import__("urllib"), "json": json}
        exec(fetch_mod, ns_fetch)

        # Redirect handler must refuse 3xx redirects
        req = urllib.request.Request("https://huggingface.co/org/repo/raw/main/config.json")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            ns_fetch["_NoRedirectHandler"]().redirect_request(
                req, None, 302, "Found", {}, "https://evil.invalid/config.json"
            )
        self.assertEqual(ctx.exception.code, 302)

        # _fetch_bounded_json enforces max_bytes cap and parses valid bounded JSON
        fake_opener = MagicMock()
        over_cm = MagicMock()
        over_cm.__enter__.return_value.read.return_value = b"{" + b"x" * 100
        over_cm.__exit__.return_value = False
        fake_opener.open.return_value = over_cm
        with patch("urllib.request.build_opener", return_value=fake_opener):
            with self.assertRaises(RuntimeError):
                ns_fetch["_fetch_bounded_json"]("https://huggingface.co/test", max_bytes=32)

        ok_cm = MagicMock()
        ok_cm.__enter__.return_value.read.return_value = b'{"model_type":"qwen3"}'
        ok_cm.__exit__.return_value = False
        fake_opener.open.return_value = ok_cm
        with patch("urllib.request.build_opener", return_value=fake_opener):
            self.assertEqual(
                ns_fetch["_fetch_bounded_json"]("https://huggingface.co/test", max_bytes=1024),
                {"model_type": "qwen3"},
            )

    def test_no_api_key_in_argv_and_no_silent_trust_remote_code_injection(self):
        secret_api_key = "sk-never-put-on-argv-987654321"
        vllm_code = build_remote_vllm_launch_code(
            model="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            served_name="qwen4",
            max_num_seqs=4,
            cfg={"max_model_len": 131072, "extra_vllm_args": "--gpu-memory-utilization 0.90"},
            vllm_api_key=secret_api_key,
        )
        sglang_code = build_remote_sglang_launch_code(
            model="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            served_name="qwen4",
            max_num_seqs=4,
            cfg={"max_model_len": 131072, "extra_sglang_args": "--mem-fraction-static 0.85"},
            vllm_api_key=secret_api_key,
        )
        llama_code = build_remote_llama_launch_code(
            model="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
            served_name="qwen4-gguf",
            max_num_seqs=2,
            cfg={"max_model_len": 32768, "gguf_file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
            vllm_api_key=secret_api_key,
        )

        for label, code in (("vllm", vllm_code), ("sglang", sglang_code), ("llama_cpp", llama_code)):
            embedded = _extract_remote_cfg(code)
            self.assertNotIn("--api-key", embedded["cmd_argv"], f"{label} must not pass --api-key on argv")
            self.assertNotIn(secret_api_key, embedded["cmd_argv"], f"{label} must not pass API key secret on argv")
            self.assertNotIn('"--api-key"', code, f"{label} script must not append --api-key to argv")

        # No silent --trust-remote-code injection for Qwen4 when not explicitly configured
        self.assertNotIn("--trust-remote-code", vllm_code)
        self.assertNotIn("--trust-remote-code", sglang_code)

    def test_hf_inspector_ttl_cache_isolation_incomplete_shards_and_timeout(self):
        def _fake_stream(status_code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            r = MagicMock()
            r.status_code = status_code
            r.headers = {}
            r.iter_bytes.return_value = iter([raw])
            cm = MagicMock()
            cm.__enter__.return_value = r
            cm.__exit__.return_value = False
            return cm

        gib = 1024 ** 3
        api_payload = {
            "id": "cache-org/model-fp8",
            "siblings": [
                {"rfilename": "config.json", "size": 1024},
                {"rfilename": "model-00001-of-00001.safetensors", "size": int(20 * gib)},
            ],
        }
        cfg_payload = {
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 65536,
            "quantization_config": {"quant_method": "fp8"},
        }

        def _stream_ok(method, url, headers=None, **kwargs):
            if "/api/models/" in url:
                return _fake_stream(200, api_payload)
            return _fake_stream(200, cfg_payload)

        # 1. TTL cache hit, deep-copy isolation, token isolation, and clear_hf_inspect_cache()
        clear_hf_inspect_cache()
        fake_cls = _make_fake_hf_client_cls(_stream_ok)
        with patch("backend.hf_inspector.httpx.Client", fake_cls):
            res1 = inspect_hf_model("cache-org/model-fp8", hf_token="tok-alpha")
            res2 = inspect_hf_model("cache-org/model-fp8", hf_token="tok-alpha")
            self.assertEqual(fake_cls.created_count, 1)
            self.assertTrue(res1["verified"])
            self.assertEqual(res1, res2)

            # Mutating returned payload must NOT corrupt cached entry
            res1["warnings"].append("mutated-in-caller")
            res1["format"] = "corrupted"
            res3 = inspect_hf_model("cache-org/model-fp8", hf_token="tok-alpha")
            self.assertEqual(fake_cls.created_count, 1)
            self.assertEqual(res3["format"], "safetensors")
            self.assertNotIn("mutated-in-caller", res3["warnings"])

            # Different HF token uses an isolated cache key
            inspect_hf_model("cache-org/model-fp8", hf_token="tok-beta")
            self.assertEqual(fake_cls.created_count, 2)

            # clear_hf_inspect_cache() forces a fresh network call
            clear_hf_inspect_cache()
            inspect_hf_model("cache-org/model-fp8", hf_token="tok-alpha")
            self.assertEqual(fake_cls.created_count, 3)

        # 2. Incomplete GGUF shard warnings
        incomplete_siblings = [
            {"rfilename": "Model-Q4_K_M-00001-of-00003.gguf", "size": int(8 * gib)},
            {"rfilename": "Model-Q4_K_M-00002-of-00003.gguf", "size": int(8 * gib)},
        ]
        quants, _mmproj, shard_warnings = _collect_gguf_quants(incomplete_siblings)
        self.assertEqual(len(quants), 1)
        self.assertEqual(quants[0]["shard_count"], 2)
        self.assertTrue(
            any("incomplete (2/3 shards found)" in w for w in shard_warnings),
            f"Expected incomplete shard warning, got {shard_warnings!r}",
        )

        # Also end-to-end via inspect_hf_model
        clear_hf_inspect_cache()
        incomplete_api = {"id": "shard-org/broken-gguf", "siblings": incomplete_siblings}
        with patch(
            "backend.hf_inspector.httpx.Client",
            _make_fake_hf_client_cls(
                lambda m, u, **kw: _fake_stream(200, incomplete_api) if "/api/models/" in u else _fake_stream(404, {})
            ),
        ):
            res_inc = inspect_hf_model("shard-org/broken-gguf")
        self.assertTrue(res_inc["verified"])
        self.assertTrue(any("incomplete (2/3 shards found)" in w for w in res_inc["warnings"]))

        # 3. Timeout error path returns clean unverified error, never leaks token, and is NOT cached
        clear_hf_inspect_cache()

        def _stream_timeout(*args, **kwargs):
            raise httpx.TimeoutException("read timed out")

        timeout_cls = _make_fake_hf_client_cls(_stream_timeout)
        secret_tok = "hf_timeout_secret_never_leak_555"
        with patch("backend.hf_inspector.httpx.Client", timeout_cls):
            res_to_1 = inspect_hf_model("slow-org/timeout-model", hf_token=secret_tok)
            res_to_2 = inspect_hf_model("slow-org/timeout-model", hf_token=secret_tok)
        self.assertFalse(res_to_1["verified"])
        self.assertFalse(res_to_1["exists"])
        self.assertIn("timed out", (res_to_1["error"] or "").lower())
        self.assertNotIn(secret_tok, json.dumps(res_to_1))
        # Unverified timeout error MUST NOT be cached
        self.assertEqual(timeout_cls.created_count, 2)
        self.assertFalse(res_to_2["verified"])

    def test_vllm_mm_encoder_attn_backend_and_cuda_ptx_mismatch_guard(self):
        import ast
        from backend.launch_args import build_canonical_launch_argv, validate_extra_args

        # Allowlisted multimodal/vision flags validate cleanly
        tokens = validate_extra_args("vllm", "--mm-encoder-attn-backend TORCH_SDPA --language-model-only")
        self.assertEqual(tokens, ["--mm-encoder-attn-backend", "TORCH_SDPA", "--language-model-only"])
        argv = build_canonical_launch_argv(
            engine="vllm",
            model="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            served_model_name="qwen4",
            max_model_len=262144,
            max_num_seqs=5,
            extra_args="--mm-encoder-attn-backend TORCH_SDPA",
        )
        self.assertIn("--mm-encoder-attn-backend", argv)
        self.assertIn("TORCH_SDPA", argv)

        # Invalid enum value is rejected
        with self.assertRaises(ValueError):
            validate_extra_args("vllm", "--mm-encoder-attn-backend INVALID_BACKEND")

        # Generated remote vLLM bootstrap script parses as valid Python and includes CUDA_HOME/PATH + PTX guard
        code = build_remote_vllm_launch_code(
            model="Jaython/Qwen4-35B-A3B-FP8-Uncensored",
            served_name="qwen4",
            max_num_seqs=5,
            cfg={"max_model_len": 262144, "extra_vllm_args": "--gpu-memory-utilization 0.90"},
        )
        ast.parse(code)
        self.assertIn('env["CUDA_HOME"] = "/usr/local/cuda"', code)
        self.assertIn("_detect_cuda_ptx_mismatch", code)
        self.assertIn('"--mm-encoder-attn-backend", "TORCH_SDPA"', code)
        self.assertIn('"--attention-backend", "TRITON_ATTN"', code)

    def test_ssh_mux_log_stream_deploy_queue_and_polystrata_nested_tokenizer(self):
        import socket
        from types import SimpleNamespace
        from starlette.websockets import WebSocketDisconnect

        poly_code = build_remote_polystrata_launch_code(
            model="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            served_name="qwen4",
            max_num_seqs=1,
            cfg={"max_model_len": 16384, "extra_polystrata_args": ""},
        )
        self.assertIn('os.path.join(tok_root, "tokenizer")', poly_code)
        self.assertIn("TQDM_MININTERVAL", poly_code)
        self.assertIn("UV_HTTP_TIMEOUT", poly_code)
        self.assertIn("UV_CONCURRENT_DOWNLOADS", poly_code)

        # vLLM and SGLang are detached too, and SGLang exposes venv PATH (ninja), CUDA_HOME, and 1.0 CUDA-graph translation
        import ast
        from backend.launch_args import validate_extra_args
        self.assertEqual(
            validate_extra_args("sglang", "--disable-decode-cuda-graph --disable-prefill-cuda-graph"),
            ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"],
        )
        sg_code = build_remote_sglang_launch_code(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            served_name="qwen-sgl",
            max_num_seqs=2,
            cfg={"max_model_len": 2048, "extra_sglang_args": "--disable-cuda-graph"},
        )
        self.assertIn("/content/.sglang-bootstrap.py", sg_code)
        self.assertIn('env["CUDA_HOME"] = "/usr/local/cuda"', sg_code)
        self.assertIn("venv_bin_dir", sg_code)
        self.assertIn("--disable-decode-cuda-graph", sg_code)
        self.assertIn("--disable-prefill-cuda-graph", sg_code)
        self.assertIn(".sglang-exec.py", sg_code)
        self.assertIn("_args.api_key = _k", sg_code)
        sg_runner = next(
            n.value.value
            for n in ast.walk(ast.parse(sg_code))
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_RUNNER_CODE" for t in n.targets)
        )
        ast.parse(sg_runner)
        stop_code = build_remote_stop_engine_code()
        self.assertIn(".vllm-bootstrap.py", stop_code)
        self.assertIn(".sglang-bootstrap.py", stop_code)

        with _browser_client() as client:
            with self.assertRaises(WebSocketDisconnect) as ctx_origin:
                with client.websocket_connect("/api/dev/logs?source=bootstrap", headers={"origin": "https://evil.example"}):
                    pass
            self.assertEqual(ctx_origin.exception.code, 4403)

            with self.assertRaises(WebSocketDisconnect) as ctx_auth:
                with client.websocket_connect("/api/dev/logs?source=bootstrap", headers={"origin": "http://testserver"}):
                    pass
            self.assertEqual(ctx_auth.exception.code, 4401)

            MultiEngineLaunchSecurityAndInspectTests._login_admin(client)
            with self.assertRaises(WebSocketDisconnect) as ctx_src:
                with client.websocket_connect("/api/dev/logs?source=../../etc/passwd", headers={"origin": "http://testserver"}):
                    pass
            self.assertEqual(ctx_src.exception.code, 4400)

            ctrl = get_controller()
            sess_name = str(ctrl.config["session_name"])
            with ctrl.lock:
                prev_sessions = list(ctrl.state["sessions"])
                prev_phase = ctrl.state["phase"]
                prev_tun = ctrl.tunnel_proc
                prev_bound = ctrl._tunnel_bound_session
                ctrl.state["sessions"] = [{"name": sess_name, "hardware": "T4"}]
                ctrl.state["phase"] = "idle"
            sock_path = ctrl._ssh_control_path(sess_name)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                ctrl.mark_deploy_queued(reset_failures=True)
                self.assertEqual(ctrl.state["phase"], "bootstrapping_vllm")

                with self.assertRaises(ValueError):
                    ctrl.build_log_stream_ssh_command("evil")

                with patch.object(ctrl, "_fetch_and_pin_ssh_host_key") as mock_hk:
                    with ctrl.lock:
                        ctrl.tunnel_proc = None
                    with self.assertRaises(RuntimeError):
                        ctrl.build_log_stream_ssh_command("bootstrap")
                    mock_hk.assert_not_called()

                if sock_path.exists():
                    sock_path.unlink()
                srv.bind(str(sock_path))
                with ctrl.lock:
                    ctrl.tunnel_proc = SimpleNamespace(poll=lambda: None)
                    ctrl._tunnel_bound_session = sess_name
                argv_ssh, _, _ = ctrl.build_interactive_ssh_command()
                self.assertIn(f"ControlPath={sock_path}", argv_ssh)
                self.assertIn("ControlMaster=no", argv_ssh)
                self.assertFalse(any(a.startswith("ProxyCommand=") for a in argv_ssh))

                argv_log, _, _ = ctrl.build_log_stream_ssh_command("engine")
                self.assertIn("-T", argv_log)
                self.assertIn(f"ControlPath={sock_path}", argv_log)
                self.assertIn("/content/polystrata-engine.log", argv_log[-1])
            finally:
                srv.close()
                if sock_path.exists():
                    sock_path.unlink()
                with ctrl.lock:
                    ctrl.state["sessions"] = prev_sessions
                    ctrl.state["phase"] = prev_phase
                    ctrl.tunnel_proc = prev_tun
                    ctrl._tunnel_bound_session = prev_bound

    def test_hf_subpath_hybrid_variants_and_remote_launch(self):
        import ast
        from backend.hf_inspector import inspect_hf_model, sanitize_model_meta
        from backend.launch_args import parse_hf_model_input, validate_model_subpath

        # 1. Subpath validation and HuggingFace URL parsing
        self.assertEqual(validate_model_subpath("GGUF/"), "GGUF")
        self.assertEqual(validate_model_subpath("recompute-20261205/gguf"), "recompute-20261205/gguf")
        self.assertEqual(validate_model_subpath("   "), "")
        for bad_sub in ("/etc/passwd", "../escape", "a/../b", "-flag", "a/-flag", "a//b", "has space", "a;id"):
            with self.assertRaises(ValueError, msg=f"Should reject subpath {bad_sub!r}"):
                validate_model_subpath(bad_sub)

        self.assertEqual(
            parse_hf_model_input("https://huggingface.co/joyfox/Qwen3.8-27B-Uncensored-JoyFox-Aggressive/tree/main/GGUF"),
            ("joyfox/Qwen3.8-27B-Uncensored-JoyFox-Aggressive", "GGUF"),
        )
        self.assertEqual(
            parse_hf_model_input("https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main"),
            ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", ""),
        )
        self.assertEqual(
            parse_hf_model_input(
                "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main/bf16",
                explicit_subpath="fp8/",
            ),
            ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "fp8"),
        )
        for bad_url in (
            "https://evil.example/org/repo/tree/main/GGUF",
            "https://huggingface.co/org/repo/tree/dev/GGUF",
            "https://huggingface.co/org/repo/tree/main/../secret",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject URL {bad_url!r}"):
                parse_hf_model_input(bad_url)

        # 2. Hybrid multi-folder inspection (separate per-folder safetensors sizing, MTP excluded, tree fallback)
        gib = 1024 ** 3

        def _stream(status: int, body: dict | list):
            raw = json.dumps(body).encode("utf-8")
            r = MagicMock()
            r.status_code = status
            r.headers = {}
            r.iter_bytes.return_value = iter([raw])
            cm = MagicMock()
            cm.__enter__.return_value = r
            cm.__exit__.return_value = False
            return cm

        hybrid_api = {
            "id": "hybrid-org/Multi-Model",
            "gated": False,
            "siblings": [
                {"rfilename": "Model-Q4_K_M.gguf", "size": int(18.0 * gib)},
                {"rfilename": "GGUF/mtp-Model-BF16.gguf", "size": int(2.0 * gib)},
                {"rfilename": "bf16/config.json", "size": 1024},
                {"rfilename": "bf16/model-00001-of-00002.safetensors", "size": int(34.0 * gib)},
                {"rfilename": "bf16/model-00002-of-00002.safetensors", "size": int(34.0 * gib)},
                {"rfilename": "fp8/config.json", "size": 1024},
                {"rfilename": "fp8/model-00001-of-00002.safetensors", "size": int(18.0 * gib)},
                {"rfilename": "fp8/model-00002-of-00002.safetensors", "size": int(18.0 * gib)},
                {"rfilename": "ple-shards/index.json", "size": 256},
            ],
        }
        base_arch = {
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 65536,
            "torch_dtype": "bfloat16",
        }
        fp8_arch = {**base_arch, "quantization_config": {"quant_method": "fp8"}}
        deep_tree = [
            {"type": "file", "path": "deep/sub/Model-Q6_K.gguf", "size": int(25.0 * gib)},
        ]

        def _mock_hybrid(method, url, headers=None, **kwargs):
            if "/api/models/hybrid-org/Multi-Model/tree/main/deep/sub" in url:
                return _stream(200, deep_tree)
            if "/api/models/hybrid-org/Multi-Model/tree/main/missing" in url:
                return _stream(404, {"error": "Not found"})
            if "/api/models/hybrid-org/Multi-Model" in url:
                return _stream(200, hybrid_api)
            if "/hybrid-org/Multi-Model/raw/main/fp8/config.json" in url:
                return _stream(200, fp8_arch)
            if "/hybrid-org/Multi-Model/raw/main/bf16/config.json" in url:
                return _stream(200, base_arch)
            return _stream(404, {})

        clear_hf_inspect_cache()
        try:
            with patch("backend.hf_inspector.httpx.Client", _make_fake_hf_client_cls(_mock_hybrid)):
                root_insp = inspect_hf_model("hybrid-org/Multi-Model")
                deep_insp = inspect_hf_model("hybrid-org/Multi-Model", subpath="deep/sub")
                empty_insp = inspect_hf_model("hybrid-org/Multi-Model", subpath="ple-shards")
                miss_insp = inspect_hf_model("hybrid-org/Multi-Model", subpath="missing")

            self.assertTrue(root_insp["verified"])
            self.assertTrue(root_insp["has_gguf"])
            self.assertTrue(root_insp["has_safetensors"])
            self.assertEqual([q["primary_file"] for q in root_insp["gguf_quants"]], ["Model-Q4_K_M.gguf"])
            by_path = {v["path"]: v for v in root_insp["safetensors_variants"]}
            self.assertEqual(set(by_path.keys()), {"bf16", "fp8"})
            self.assertAlmostEqual(by_path["bf16"]["size_gib"], 68.0, places=1)
            self.assertAlmostEqual(by_path["fp8"]["size_gib"], 36.0, places=1)
            self.assertEqual(by_path["fp8"]["detected_bits"], 8.0)

            clean_meta = sanitize_model_meta(root_insp)
            self.assertIsNotNone(clean_meta)
            self.assertEqual(len(clean_meta["safetensors_variants"]), 2)
            c_fp8 = calculate_concurrency("hybrid-org/Multi-Model", 32768, "H100", engine="vllm", model_meta=clean_meta, model_subpath="fp8")
            c_bf16 = calculate_concurrency("hybrid-org/Multi-Model", 32768, "H100", engine="vllm", model_meta=clean_meta, model_subpath="bf16")
            self.assertAlmostEqual(c_fp8["weights_gib"], 36.0, places=1)
            self.assertAlmostEqual(c_bf16["weights_gib"], 68.0, places=1)

            # Recursive /tree/main fallback discovers unlisted nested GGUF
            self.assertTrue(deep_insp["subpath_found"])
            self.assertTrue(deep_insp["has_gguf"])
            self.assertEqual(deep_insp["gguf_quants"][0]["primary_file"], "deep/sub/Model-Q6_K.gguf")

            # Existing folder with no weights vs missing path
            self.assertTrue(empty_insp["subpath_found"])
            self.assertFalse(empty_insp["has_gguf"])
            self.assertFalse(empty_insp["has_safetensors"])
            self.assertFalse(miss_insp["subpath_found"])
        finally:
            clear_hf_inspect_cache()

        # 3. Remote launch scripts embed valid AST, subfolder snapshot download, and reject traversal
        for builder, sub in (
            (build_remote_vllm_launch_code, "fp8"),
            (build_remote_sglang_launch_code, "fp8"),
            (build_remote_llama_launch_code, "GGUF"),
            (build_remote_polystrata_launch_code, "GGUF"),
        ):
            script = builder(
                model="hybrid-org/Multi-Model",
                served_name="multi",
                max_num_seqs=1,
                cfg={"max_model_len": 8192, "model_subpath": sub},
            )
            tree = ast.parse(script)
            runner = next(
                (
                    n.value.value
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "_RUNNER_CODE" for t in n.targets)
                ),
                None,
            )
            if runner is not None:
                ast.parse(runner)
            self.assertIn(sub, script)
            if builder in (build_remote_vllm_launch_code, build_remote_sglang_launch_code):
                self.assertIn('allow_patterns=[subpath + "/**"]', script)
                self.assertIn("os.path.realpath", script)
                self.assertIn("/raw/main/", script)
            with self.assertRaises(ValueError):
                builder(
                    model="hybrid-org/Multi-Model",
                    served_name="multi",
                    max_num_seqs=1,
                    cfg={"max_model_len": 8192, "model_subpath": "../evil"},
                )

        # 4. API endpoints accept HF URL + subpath, persist model_subpath, and clear it on model change
        with _browser_client() as client:
            MultiEngineLaunchSecurityAndInspectTests._login_admin(client)
            ctrl = get_controller()
            MultiEngineLaunchSecurityAndInspectTests._reset_controller_defaults(ctrl)
            clear_hf_inspect_cache()
            try:
                with patch("backend.hf_inspector.httpx.Client", _make_fake_hf_client_cls(_mock_hybrid)):
                    r_ins = client.post(
                        "/api/model/inspect",
                        json={"model": "https://huggingface.co/hybrid-org/Multi-Model/tree/main/fp8", "engine": "vllm"},
                    )
                self.assertEqual(r_ins.status_code, 200)
                body = r_ins.json()
                self.assertEqual(body["inspection"]["model_id"], "hybrid-org/Multi-Model")
                self.assertEqual(body["inspection"]["subpath"], "fp8")
                self.assertAlmostEqual(body["concurrency"]["weights_gib"], 36.0, places=1)

                r_save = client.post(
                    "/api/config",
                    json={"model": "hybrid-org/Multi-Model", "model_subpath": "fp8/"},
                )
                self.assertEqual(r_save.status_code, 200)
                self.assertEqual(r_save.json()["config"]["model_subpath"], "fp8")

                r_chg = client.post("/api/config", json={"model": DEFAULT_MODEL})
                self.assertEqual(r_chg.status_code, 200)
                self.assertEqual(r_chg.json()["config"]["model_subpath"], "")

                self.assertEqual(
                    client.post("/api/config", json={"model_subpath": "../evil"}).status_code,
                    400,
                )

                # 5. Vision / mmproj config validation, persistence, and remote launch wiring
                r_vis_on = client.post(
                    "/api/config",
                    json={
                        "engine": "polystrata",
                        "model": "llmfan46/G4-MeroMero-26B-A4B-it-uncensored-heretic-GGUF",
                        "gpu_chain": ["T4"],
                        "enable_vision": True,
                        "mmproj_file": "G4-mmproj-BF16.gguf",
                    },
                )
                self.assertEqual(r_vis_on.status_code, 200)
                self.assertTrue(r_vis_on.json()["config"]["enable_vision"])
                self.assertEqual(r_vis_on.json()["config"]["mmproj_file"], "G4-mmproj-BF16.gguf")
                for bad_mp in ("../mmproj-BF16.gguf", "not-a-projector.gguf", "/etc/mmproj.gguf"):
                    self.assertEqual(client.post("/api/config", json={"mmproj_file": bad_mp}).status_code, 400)
                r_vis_off = client.post("/api/config", json={"enable_vision": False})
                self.assertEqual(r_vis_off.status_code, 200)
                self.assertFalse(r_vis_off.json()["config"]["enable_vision"])
            finally:
                clear_hf_inspect_cache()
                MultiEngineLaunchSecurityAndInspectTests._reset_controller_defaults(ctrl)
                client.post("/api/config", json=ctrl.get_config_snapshot())

        for builder, marker in (
            (build_remote_llama_launch_code, '"--mmproj"'),
            (build_remote_polystrata_launch_code, "_ensure_strata_vision"),
        ):
            v_script = builder(
                model="llmfan46/G4-MeroMero-26B-A4B-it-uncensored-heretic-GGUF",
                served_name="gemma4",
                max_num_seqs=1,
                cfg={"max_model_len": 8192, "enable_vision": True, "mmproj_file": "GGUF/mmproj-BF16.gguf"},
            )
            v_tree = ast.parse(v_script)
            v_runner = next(
                n.value.value
                for n in ast.walk(v_tree)
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "_RUNNER_CODE" for t in n.targets)
            )
            ast.parse(v_runner)
            self.assertIn(marker, v_runner)
            self.assertIn("GGUF/mmproj-BF16.gguf", v_script)
            with self.assertRaises(ValueError):
                builder(
                    model="llmfan46/G4-MeroMero-26B-A4B-it-uncensored-heretic-GGUF",
                    served_name="gemma4",
                    max_num_seqs=1,
                    cfg={"max_model_len": 8192, "enable_vision": True, "mmproj_file": "weights.gguf"},
                )

    def test_free_tier_provisioning_and_dynamic_host_ram(self):
        from types import SimpleNamespace

        gguf_meta = {
            "verified": True,
            "exists": True,
            "model_id": "test-org/Test-MoE-GGUF",
            "format": "gguf",
            "recommended_engine": "polystrata",
            "weights_gib": 21.55,
            "gguf_quants": [
                {
                    "quant": "IQ2_XXS",
                    "filename": "Test-MoE-IQ2_XXS.gguf",
                    "primary_file": "Test-MoE-IQ2_XXS.gguf",
                    "shard_count": 1,
                    "size_gib": 21.55,
                    "bits_per_weight": 2.4,
                }
            ],
            "selected_gguf_quant": "IQ2_XXS",
            "arch_known": True,
            "kv_params": {
                "num_hidden_layers": 40,
                "full_attention_layers": 10,
                "linear_attention_layers": 30,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "fp8_kv_calibrated": False,
                "linear_state_gib_per_seq": 0.0586,
                "is_moe": True,
                "active_param_ratio": 0.09,
            },
        }
        with _browser_client() as client:
            MultiEngineLaunchSecurityAndInspectTests._login_admin(client)
            ctrl = get_controller()
            MultiEngineLaunchSecurityAndInspectTests._reset_controller_defaults(ctrl)
            try:
                ctrl.validate_and_update_config(
                    {
                        "engine": "polystrata",
                        "model": "test-org/Test-MoE-GGUF",
                        "gguf_file": "Test-MoE-IQ2_XXS.gguf",
                        "gguf_quant": "IQ2_XXS",
                        "model_meta": gguf_meta,
                        "gpu_chain": ["T4"],
                        "high_mem": False,
                        "enable_ram_offload": True,
                        "min_cu_floor": 15.0,
                        "auto_stop_on_floor": True,
                        "max_model_len": 32768,
                    }
                )
                with ctrl.lock:
                    ctrl.state["account"] = {"email": "free@example.com"}
                    ctrl.state["gpu_availability"] = ctrl._build_gpu_availability(
                        checked=True,
                        subscription_tier="FREE",
                        eligible_gpus=["T4"],
                        eligible_gpus_known=True,
                    )
                    ctrl.state["usage"] = {
                        "balance_cu": 0.0,
                        "usage_rate_hr": 0.0,
                        "active_assignments": 0,
                        "estimated_hours_left": None,
                        "rate_estimated": False,
                    }
                    ctrl.state["sessions"] = []
                    ctrl.state["remote"]["gpu"] = None
                    ctrl.state["remote"]["vm"] = {}

                # 1. FREE account estimates standard 12.7 GiB T4 host RAM (not 51 GiB High-RAM)
                free_conc = ctrl._compute_concurrency_for_cfg(ctrl.get_config_snapshot())
                self.assertEqual(free_conc["ram_offload"]["host_ram_gib"], 12.7)
                self.assertFalse(free_conc["ram_offload"]["fits_with_offload"])

                # Preview endpoint matches 12.7 GiB for FREE account
                r_prev = client.post(
                    "/api/concurrency/preview",
                    json={
                        "engine": "polystrata",
                        "model": "test-org/Test-MoE-GGUF",
                        "gguf_file": "Test-MoE-IQ2_XXS.gguf",
                        "gguf_quant": "IQ2_XXS",
                        "model_meta": gguf_meta,
                        "gpu_chain": ["T4"],
                        "gpu_tier": "T4",
                        "enable_ram_offload": True,
                        "max_model_len": 32768,
                    },
                )
                self.assertEqual(r_prev.status_code, 200)
                self.assertEqual(r_prev.json()["ram_offload"]["host_ram_gib"], 12.7)

                # 2. Active-session cost guard skips CU floor on FREE account
                with ctrl.lock:
                    ctrl.state["sessions"] = [{"name": ctrl.config["session_name"], "endpoint": "gpu-t4-s-free1", "hardware": "T4"}]
                self.assertIsNone(ctrl.evaluate_cost_guard())

                # 3. Provisioner skips CU floor on FREE account and omits --high-mem
                seen_cmds: list[list[str]] = []
                with ctrl.lock:
                    ctrl.state["sessions"] = []
                    ctrl.state["auto_enabled"] = True

                def _fake_colab_free(args, **kwargs):
                    seen_cmds.append(list(args))
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                reconcile_seq = iter([("none", None), ("none", None), ("adopt", {"name": ctrl.config["session_name"], "hardware": "T4"})])
                with (
                    patch.object(ctrl, "_reconcile_single_runtime", side_effect=lambda _s: next(reconcile_seq)),
                    patch.object(ctrl, "_run_colab", side_effect=_fake_colab_free),
                    patch.object(ctrl, "deploy_vllm_on_active_session", return_value=True) as mock_deploy,
                ):
                    ctrl._attempt_assign_and_run_locked()
                self.assertEqual(seen_cmds, [["new", "-s", ctrl.config["session_name"], "--gpu", "T4"]])
                mock_deploy.assert_called_once()

                # 4. PAID tier: 51.0 GiB default with offload, -s- endpoint overrides to 12.7, -hm- to 51.0, live vm overrides all
                with ctrl.lock:
                    ctrl.state["gpu_availability"] = ctrl._build_gpu_availability(
                        checked=True,
                        subscription_tier="PRO",
                        eligible_gpus=["T4", "L4"],
                        eligible_gpus_known=True,
                    )
                    ctrl.state["sessions"] = []
                self.assertEqual(ctrl._compute_concurrency_for_cfg(ctrl.get_config_snapshot())["ram_offload"]["host_ram_gib"], 51.0)
                with ctrl.lock:
                    ctrl.state["sessions"] = [{"name": ctrl.config["session_name"], "endpoint": "gpu-t4-s-std1", "hardware": "T4"}]
                self.assertEqual(ctrl._compute_concurrency_for_cfg(ctrl.get_config_snapshot())["ram_offload"]["host_ram_gib"], 12.7)
                with ctrl.lock:
                    ctrl.state["sessions"] = [{"name": ctrl.config["session_name"], "endpoint": "gpu-t4-hm-hi1", "hardware": "T4"}]
                self.assertEqual(ctrl._compute_concurrency_for_cfg(ctrl.get_config_snapshot())["ram_offload"]["host_ram_gib"], 51.0)
                with ctrl.lock:
                    ctrl.state["remote"]["vm"] = {"ram_total_gib": 25.4}
                self.assertEqual(ctrl._compute_concurrency_for_cfg(ctrl.get_config_snapshot())["ram_offload"]["host_ram_gib"], 25.4)

                # 5. PAID tier below min_cu_floor still pauses and logs a warning
                with ctrl.lock:
                    ctrl.state["sessions"] = []
                    ctrl.state["remote"]["vm"] = {}
                    ctrl.state["usage"]["balance_cu"] = 5.0
                    ctrl.state["auto_enabled"] = True
                    ctrl.state["events"] = []
                with patch.object(ctrl, "_reconcile_single_runtime", return_value=("none", None)):
                    ctrl._attempt_assign_and_run_locked()
                with ctrl.lock:
                    self.assertEqual(ctrl.state["phase"], "paused_low_cu")
                    self.assertFalse(ctrl.state["auto_enabled"])
                    self.assertTrue(any("CU floor" in str(e.get("msg", "")) for e in ctrl.state["events"]))

                # 6. High-mem eligibility rejection falls back to standard RAM without --high-mem
                retry_cmds: list[list[str]] = []
                with ctrl.lock:
                    ctrl.state["usage"]["balance_cu"] = None
                    ctrl.state["gpu_availability"] = ctrl._build_gpu_availability(
                        checked=False,
                        subscription_tier="UNKNOWN",
                        eligible_gpus=[],
                        eligible_gpus_known=False,
                    )
                    ctrl.state["auto_enabled"] = True

                def _fake_colab_fallback(args, **kwargs):
                    retry_cmds.append(list(args))
                    if "--high-mem" in args:
                        return SimpleNamespace(returncode=1, stdout="", stderr="403 high-mem runtime requires Colab Pro subscription")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                fb_seq = iter([("none", None), ("none", None), ("none", None), ("adopt", {"name": ctrl.config["session_name"], "hardware": "T4"})])
                with (
                    patch.object(ctrl, "_reconcile_single_runtime", side_effect=lambda _s: next(fb_seq)),
                    patch.object(ctrl, "_run_colab", side_effect=_fake_colab_fallback),
                    patch.object(ctrl, "deploy_vllm_on_active_session", return_value=True),
                ):
                    ctrl._attempt_assign_and_run_locked()
                self.assertEqual(
                    retry_cmds,
                    [
                        ["new", "-s", ctrl.config["session_name"], "--gpu", "T4", "--high-mem"],
                        ["new", "-s", ctrl.config["session_name"], "--gpu", "T4"],
                    ],
                )
            finally:
                with ctrl.lock:
                    ctrl.state["account"] = {}
                    ctrl.state["sessions"] = []
                    ctrl.state["remote"]["gpu"] = None
                    ctrl.state["remote"]["vm"] = {}
                    ctrl.state["usage"]["balance_cu"] = None
                    ctrl.state["auto_enabled"] = False
                    ctrl.state["gpu_availability"] = ctrl._build_gpu_availability(
                        checked=False,
                        subscription_tier="UNLINKED",
                        eligible_gpus=[],
                        eligible_gpus_known=False,
                    )
                MultiEngineLaunchSecurityAndInspectTests._reset_controller_defaults(ctrl)
                client.post("/api/config", json=ctrl.get_config_snapshot())


if __name__ == "__main__":
    unittest.main()
