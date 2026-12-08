"""Automated security, authentication, concurrency, and engine tests for LLM Colab Studio."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import stat
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

# Configure isolated SQLite async DB, keyring & test env BEFORE importing backend modules
_TMP_DIR = tempfile.mkdtemp(prefix="llm_studio_test_")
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
from keyrings.alt.file import PlaintextKeyring  # noqa: E402

from backend.app import (  # noqa: E402
    app,
    get_controller,
    reset_chat_test_rate_limits,
    reset_launch_validate_rate_limits,
    reset_login_rate_limits,
    reset_model_inspect_rate_limits,
    reset_oauth_rate_limits,
)
from backend.auth import UserCreate, UserManager  # noqa: E402
from backend.colab_engine import (  # noqa: E402
    COLAB_KEYRING_SERVICE,
    COLAB_KEYRING_USERNAME,
    COLAB_PUBLIC_SCOPES,
    DEFAULT_MODEL,
    DEFAULT_SERVED_NAME,
    GOOGLE_AUTH_URL_PREFIX,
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
from backend.concurrency import calculate_concurrency  # noqa: E402
from backend.db import User, async_session_maker  # noqa: E402
from backend.hf_inspector import _collect_gguf_quants, sanitize_model_meta  # noqa: E402


class ConcurrencyAndEngineTests(unittest.TestCase):
    def test_concurrency_calculator_across_gpus_and_kv_types(self):
        # Default curated setup: A100-80GB + Cold-Fusion calibrated FP8 KV @ 262,144 context -> 4 users
        a100_fp8 = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=262144,
            gpu_name_or_tier="NVIDIA A100-SXM4-80GB",
            detected_vram_mib=81920.0,
        )
        self.assertEqual(a100_fp8["gpu_tier"], "A100")
        self.assertEqual(a100_fp8["recommended_seqs"], 4)
        self.assertEqual(a100_fp8["by_gpu"]["G4"], 6)
        self.assertEqual(a100_fp8["by_gpu"]["A100"], 4)
        self.assertEqual(a100_fp8["by_gpu"]["H100"], 4)

        # G4 96GB + Cold-Fusion calibrated FP8 KV @ 262,144 -> 6 users
        g4_fp8 = calculate_concurrency(
            model_id=DEFAULT_MODEL,
            max_model_len=262144,
            gpu_name_or_tier="G4",
        )
        self.assertEqual(g4_fp8["recommended_seqs"], 6)

        # A100-80GB + Qwen4-35B-A3B Heretic MoE @ 131,072 -> fits with calibrated MoE decode speed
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
        self.assertEqual(DEFAULT_SERVED_NAME, "qwen3.8-27b")
        code = build_remote_vllm_launch_code(
            model=DEFAULT_MODEL,
            served_name="qwen3.8-27b",
            max_num_seqs=4,
            cfg={"max_model_len": 262144, "extra_vllm_args": "--gpu-memory-utilization 0.92"},
        )
        self.assertIn('"--served-model-name", cfg["served_name"]', code)
        self.assertIn('"served_name": "qwen3.8-27b"', code)
        self.assertIn('"max_num_seqs": 4', code)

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


class ApiAuthAndSecurityTests(unittest.TestCase):
    def setUp(self):
        reset_login_rate_limits()
        reset_oauth_rate_limits()

    def test_full_auth_csrf_headers_persistence_and_ratelimit(self):
        with TestClient(app) as client:
            # 1. Healthz works & enforces security headers; OpenAPI docs disabled
            hz = client.get("/api/healthz")
            self.assertEqual(hz.status_code, 200)
            self.assertEqual(hz.headers.get("X-Frame-Options"), "DENY")
            self.assertEqual(hz.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertIn("default-src 'self'", hz.headers.get("Content-Security-Policy", ""))
            self.assertIn("max-age=31536000", hz.headers.get("Strict-Transport-Security", ""))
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

            # 4. Login via fastapi-users sets HttpOnly cookie and grants access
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
            token_val = client.cookies.get("llm_studio_session")
            self.assertTrue(token_val)

            # Simulate live A100-80GB GPU in controller and verify auto-concurrency = 4 & served alias = qwen3-32b
            ctrl = get_controller()
            ctrl.state["remote"]["gpu"] = {"name": "NVIDIA A100-SXM4-80GB", "mem_total_mib": 81920.0}
            st = client.get("/api/state")
            self.assertEqual(st.status_code, 200)
            body = st.json()
            self.assertEqual(body["viewer"]["email"], "admin@example.com")
            self.assertEqual(body["config"]["served_model_name"], "qwen3.8-27b")
            self.assertEqual(body["concurrency"]["recommended_seqs"], 4)
            self.assertEqual(body["config"]["max_num_seqs"], 4)

            # 5. Validation guards & DB config/audit persistence
            bad_repo = client.post("/api/config", json={"model": "invalid model id with spaces"})
            self.assertEqual(bad_repo.status_code, 400)

            upd = client.post("/api/config", json={"served_model_name": "qwen3.8-27b"})
            self.assertEqual(upd.status_code, 200)
            st2 = client.get("/api/state").json()
            self.assertTrue(any(a["action"] == "update_config" for a in st2["audits"]))

            # 6. Logout revokes token in database (replaying saved cookie value must 401!)
            lo = client.post("/api/auth/logout")
            self.assertIn(lo.status_code, (200, 204))
            client.cookies.set("llm_studio_session", token_val)
            after_logout = client.get("/api/state")
            self.assertEqual(after_logout.status_code, 401)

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
        reset_login_rate_limits()
        reset_oauth_rate_limits()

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

        with TestClient(app) as client:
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
                mock_refresh.assert_called_once_with(include_probe=False)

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
                mock_refresh_2.assert_called_once_with(include_probe=False)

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

            with patch.object(ctrl, "_run_colab", side_effect=_mock_idle_colab):
                disc = client.post("/api/colab-oauth/disconnect")
            self.assertEqual(disc.status_code, 200)
            self.assertTrue(disc.json()["disconnected"])
            self.assertEqual(disc.json()["previous_email"], "second.user@example.com")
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
        reset_login_rate_limits()
        reset_oauth_rate_limits()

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

        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                data={"username": "admin@example.com", "password": "StrongTestPass!2026"},
            )
            self.assertIn(login.status_code, (200, 204))
            ctrl = get_controller()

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

            with patch.object(ctrl, "_run_colab", side_effect=_mock_idle):
                r_idle = client.post("/api/colab-oauth/disconnect", json={})
            self.assertEqual(r_idle.status_code, 200)
            self.assertTrue(r_idle.json()["disconnected"])
            self.assertEqual(r_idle.json()["previous_email"], "idle.user@example.com")
            self.assertIsNone(kr.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USERNAME))
            self.assertEqual(ctrl.state["account"], {})


class GpuEligibilityAndGatingTests(unittest.TestCase):
    def setUp(self):
        reset_login_rate_limits()
        reset_oauth_rate_limits()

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
        with TestClient(app) as client:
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
        with TestClient(app) as client:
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

        with TestClient(app) as client:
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
        reset_login_rate_limits()
        reset_oauth_rate_limits()
        reset_chat_test_rate_limits()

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
        self.assertIn("del PROBE_KEY", probe_code)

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
        with TestClient(app) as client:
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

    def test_builtin_quick_test_chat_endpoint(self):
        with TestClient(app) as client:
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
                ctrl.env_vars["VLLM_API_KEY"] = secret_vllm_key
                ctrl._last_active_ts = 1.0

            captured: dict[str, object] = {}

            class _FakeUpstreamResp:
                status_code = 200

                @staticmethod
                def json():
                    return {
                        "model": "qwen3-32b",
                        "choices": [
                            {
                                "message": {
                                    "content": "Hello from Qwen3!",
                                    "reasoning_content": "Brief reasoning check.",
                                }
                            }
                        ],
                    }

            class _FakeAsyncClient:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def post(self, url, json=None, headers=None):
                    captured["url"] = url
                    captured["json"] = json
                    captured["headers"] = headers
                    return _FakeUpstreamResp()

            with patch("backend.app.httpx.AsyncClient", _FakeAsyncClient):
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
            self.assertEqual(captured["url"], "http://127.0.0.1:8000/v1/chat/completions")
            self.assertEqual((captured["headers"] or {}).get("Authorization"), f"Bearer {secret_vllm_key}")
            self.assertGreater(ctrl._last_active_ts or 0.0, 100.0)


class MultiEngineLaunchSecurityAndInspectTests(unittest.TestCase):
    def setUp(self):
        reset_login_rate_limits()
        reset_oauth_rate_limits()
        reset_chat_test_rate_limits()
        reset_model_inspect_rate_limits()
        reset_launch_validate_rate_limits()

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
            }
        )

    def test_launch_command_injection_and_escape_blocking_all_engines(self):
        with TestClient(app) as client:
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
            self.assertEqual(set(schema_body["engines"].keys()), {"vllm", "sglang", "llama_cpp"})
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
        with TestClient(app) as client:
            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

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

            # Verify /api/state exposes preview, schema, and all 5 GPU tiers
            st = client.get("/api/state").json()
            self.assertIn("launch_command_preview", st)
            self.assertIn("allowed_launch_args", st)
            self.assertEqual(
                set(st["state"]["gpu_availability"]["all_gpus"].keys()),
                {"G4", "H100", "A100", "L4", "T4"},
            )

            self._reset_controller_defaults(ctrl)

    def test_hf_model_inspect_endpoint_gguf_safetensors_and_errors(self):
        def _fake_resp(status_code: int, body: dict):
            r = MagicMock()
            r.status_code = status_code
            r.headers = {}
            r.content = json.dumps(body).encode("utf-8")
            r.json.return_value = body
            return r

        with TestClient(app) as client:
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
                ctrl.env_vars["HF_TOKEN"] = secret_hf

            # 2. SSRF / invalid repo ID rejected with 400 before network call
            with patch("backend.hf_inspector.httpx.get") as mock_get:
                for bad_id in (
                    "http://169.254.169.254/latest/meta-data",
                    "../etc/passwd",
                    "org/repo && id",
                    "no-slash",
                ):
                    resp = client.post("/api/model/inspect", json={"model": bad_id})
                    self.assertEqual(resp.status_code, 400, f"Should reject invalid model_id {bad_id!r}")
                mock_get.assert_not_called()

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

            def _mock_gguf_get(url, headers=None, **kwargs):
                self.assertTrue(url.startswith("https://huggingface.co/"))
                if "/api/models/unsloth/Example-27B-GGUF" in url:
                    return _fake_resp(200, gguf_api_payload)
                if "/base-org/Example-27B/raw/main/config.json" in url:
                    return _fake_resp(200, base_cfg_payload)
                return _fake_resp(404, {})

            with patch("backend.hf_inspector.httpx.get", side_effect=_mock_gguf_get):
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

                def _mock_st_get(url, headers=None, _api=st_api, _cfg=st_cfg, **kwargs):
                    if "/api/models/" in url:
                        return _fake_resp(200, _api)
                    return _fake_resp(200, _cfg)

                with patch("backend.hf_inspector.httpx.get", side_effect=_mock_st_get):
                    r_st = client.post("/api/model/inspect", json={"model": repo_id, "max_model_len": 32768})
                self.assertEqual(r_st.status_code, 200)
                st_insp = r_st.json()["inspection"]
                self.assertEqual(st_insp["format"], "safetensors")
                self.assertEqual(st_insp["recommended_engine"], "vllm")
                self.assertEqual(st_insp["detected_bits"], expected_bits)
                self.assertAlmostEqual(st_insp["weights_gib"], size_g, places=1)
                self.assertTrue(r_st.json()["concurrency"]["known"])

            # 5. 404 Not Found and 403 Gated never crash and never leak HF_TOKEN
            with patch("backend.hf_inspector.httpx.get", return_value=_fake_resp(404, {"error": "Not found"})):
                r_404 = client.post("/api/model/inspect", json={"model": "missing-org/does-not-exist"})
            self.assertEqual(r_404.status_code, 200)
            self.assertFalse(r_404.json()["inspection"]["exists"])
            self.assertFalse(r_404.json()["concurrency"]["known"])
            self.assertNotIn(secret_hf, r_404.text)

            with patch("backend.hf_inspector.httpx.get", return_value=_fake_resp(403, {"error": "Gated"})):
                r_403 = client.post("/api/model/inspect", json={"model": "gated-org/private-model"})
            self.assertEqual(r_403.status_code, 200)
            self.assertTrue(r_403.json()["inspection"]["gated"])
            self.assertFalse(r_403.json()["inspection"]["verified"])
            self.assertFalse(r_403.json()["concurrency"]["known"])
            self.assertNotIn(secret_hf, r_403.text)

            # 6. Rate limiting on /api/model/inspect (21st request within 60s -> 429)
            reset_model_inspect_rate_limits()
            with patch("backend.hf_inspector.httpx.get", return_value=_fake_resp(404, {})):
                rl_codes = [
                    client.post("/api/model/inspect", json={"model": "missing-org/rl-check"}).status_code
                    for _ in range(21)
                ]
            self.assertEqual(rl_codes[:20], [200] * 20)
            self.assertEqual(rl_codes[20], 429)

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
        with TestClient(app) as client:
            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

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

            with ctrl.lock:
                ctrl.state["remote"]["gpu"] = None
                ctrl.state["remote"]["vm"] = {}
            self._reset_controller_defaults(ctrl)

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

        for label, code in (("vllm", vllm_code), ("sglang", sglang_code), ("llama_cpp", llama_code)):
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
        self.assertIn("snapshot_download", llama_code)
        self.assertIn("hf_hub_download", llama_code)
        self.assertIn('env.pop("LLAMA_API_KEY", None)', llama_code)
        self.assertIn('"--alias", cfg["served_name"]', llama_code)
        self.assertIn('"--host", "127.0.0.1"', llama_code)
        self.assertIn('"--port", "8000"', llama_code)
        self.assertIn("safe_cmd", llama_code)
        self.assertNotIn("urlretrieve", llama_code)
        self.assertIn("timeout=120", llama_code)
        self.assertIn("max_arch_bytes = 512 * 1024 * 1024", llama_code)
        self.assertIn("if not (member.isfile() or member.isdir()):", llama_code)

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

    def test_quick_test_chat_measures_experimental_token_speed(self):
        with TestClient(app) as client:
            self._login_admin(client)
            ctrl = get_controller()
            self._reset_controller_defaults(ctrl)

            # 1. OpenAI standard usage response (vLLM / SGLang)
            class _FakeUsageResp:
                status_code = 200

                @staticmethod
                def json():
                    return {
                        "model": "qwen3-32b",
                        "choices": [{"message": {"content": "Measured response."}}],
                        "usage": {"prompt_tokens": 18, "completion_tokens": 64, "total_tokens": 82},
                    }

            class _FakeUsageClient:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def post(self, url, json=None, headers=None):
                    return _FakeUsageResp()

            with patch("backend.app.httpx.AsyncClient", _FakeUsageClient):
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
            class _FakeLlamaResp:
                status_code = 200

                @staticmethod
                def json():
                    return {
                        "model": "example-gguf",
                        "choices": [{"message": {"content": "GGUF reply."}}],
                        "timings": {"predicted_per_second": 48.62, "predicted_n": 50, "prompt_n": 12},
                    }

            class _FakeLlamaClient:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def post(self, url, json=None, headers=None):
                    return _FakeLlamaResp()

            with patch("backend.app.httpx.AsyncClient", _FakeLlamaClient):
                r2 = client.post("/api/chat/test", json={"prompt": "Test llama timings", "max_tokens": 128})
            self.assertEqual(r2.status_code, 200)
            b2 = r2.json()
            self.assertEqual(b2["tokens_per_sec"], 48.6)
            self.assertEqual(b2["completion_tokens"], 50)
            self.assertEqual(b2["prompt_tokens"], 12)
            self.assertTrue(b2["experimental"])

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
        self.assertIn("refs/pull/55182/head", sg_code)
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
        self.assertIn('n.startswith("llama-") and "bin-ubuntu-cuda-12." in n', llama_code)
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


if __name__ == "__main__":
    unittest.main()
