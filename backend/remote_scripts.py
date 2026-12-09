"""Remote Colab Python script builders for probing, stopping, and launching inference engines."""

from __future__ import annotations

import json
from typing import Any

from backend import hf_inspector as _hf_inspector
from backend.launch_args import (
    build_canonical_launch_argv,
    validate_extra_args,
    validate_gguf_file,
    validate_model_id,
    validate_served_model_name,
)

# Pinned reviewed commit SHA for SGLang Qwen4 day-0 support (PR #55182) so remote installs never pull unreviewed PR head mutations.
SGLANG_QWEN4_PR_COMMIT = "0baf6b37b473d0fd4c5479d0a5be84acae118643"

# Pinned ggml-org/llama.cpp release tag, verified git commit, and official SHA-256 digests.
LLAMA_CPP_PINNED_TAG = "b13097"
LLAMA_CPP_PINNED_COMMIT = "99cb213525c26d45af20d7706aa5ccd144365145"
LLAMA_CPP_PINNED_ASSETS: tuple[tuple[str, str, str], ...] = (
    (
        "llama-b13097-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "https://github.com/ggml-org/llama.cpp/releases/download/b13097/llama-b13097-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "e97129205b0d17df985e43b00b810cb9b6fba7cad29c0e1d532112716a2ecef9",
    ),
    (
        "cudart-llama-b13097-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "https://github.com/ggml-org/llama.cpp/releases/download/b13097/cudart-llama-b13097-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "5459b80a8a7c20f3ce7ed0255c8915c522c88674d0b920ae5455bb12d1f11905",
    ),
)

_LOCAL_GGUF_PLACEHOLDER = "/content/__LOCAL_GGUF_PLACEHOLDER__.gguf"

# Single source of truth for GGUF filtering rules shared with backend/hf_inspector.py
_GGUF_LORA_PATTERN = getattr(
    _hf_inspector,
    "_LORA_GGUF_RE",
    None,
)
_GGUF_LEGACY_PATTERN = getattr(
    _hf_inspector,
    "_LEGACY_SUBDIR_RE",
    None,
)
_GGUF_SHARD_PATTERN = getattr(
    _hf_inspector,
    "_SHARD_RE",
    None,
)
_GGUF_PREFERRED_ORDER: tuple[str, ...] = tuple(
    getattr(
        _hf_inspector,
        "_PREFERRED_GGUF_ORDER",
        ("Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS", "IQ4_NL", "Q4_0"),
    )
)

_LORA_REGEX_STR = (
    _GGUF_LORA_PATTERN.pattern
    if _GGUF_LORA_PATTERN is not None
    else r"(?:^|/)(?:lora|loras|adapter|adapters)/|(?:^|[-_.])lora(?:[-_.]|\.gguf$)"
)
_LEGACY_REGEX_STR = (
    _GGUF_LEGACY_PATTERN.pattern
    if _GGUF_LEGACY_PATTERN is not None
    else r"^(?:v1|old|legacy|archive)/"
)
_SHARD_REGEX_STR = (
    _GGUF_SHARD_PATTERN.pattern
    if _GGUF_SHARD_PATTERN is not None
    else r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$"
)

_REMOTE_PID_HELPERS = """
def _reap_zombies():
    while True:
        try:
            wpid, _ = os.waitpid(-1, os.WNOHANG)
            if wpid <= 0:
                break
        except ChildProcessError:
            break
        except Exception:
            break

def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    try:
        st = open(f"/proc/{pid}/stat").read()
        rp = st.rfind(")")
        if rp != -1:
            fields = st[rp + 2 :].split()
            if fields and fields[0] in ("Z", "X"):
                return False
    except Exception:
        pass
    return True
""".strip()

_REMOTE_KILL_HELPER = """
def _kill_pid_tree(pid, wait_steps=25, step_sec=0.4):
    if not _pid_alive(pid):
        return False
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            return False
    for _ in range(wait_steps):
        _reap_zombies()
        if not _pid_alive(pid):
            return True
        time.sleep(step_sec)
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgid(os.getpid()):
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(0.3)
    _reap_zombies()
    return True
""".strip()

_REMOTE_LOG_ROTATE_HELPER = """
def _prepare_fresh_log(path="/content/vllm.log", max_prev_bytes=2 * 1024 * 1024):
    try:
        if os.path.exists(path):
            sz = os.path.getsize(path)
            if sz > 0:
                prev_path = path + ".prev"
                if sz > max_prev_bytes:
                    with open(path, "rb") as src:
                        src.seek(sz - max_prev_bytes)
                        tail_bytes = src.read()
                    with open(prev_path, "wb") as dst:
                        dst.write(tail_bytes)
                else:
                    os.replace(path, prev_path)
    except Exception:
        pass
    try:
        with open(path, "w") as lf:
            lf.write("[bootstrap] Starting fresh engine log session.\\n")
    except Exception:
        pass
""".strip()

_REMOTE_SAFE_JSON_FETCH_HELPER = """
class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "Redirect blocked", headers, fp)

def _fetch_bounded_json(url, headers=None, timeout=12, max_bytes=1024 * 1024):
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(url, headers=headers or {})
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise RuntimeError("Remote JSON response exceeded byte cap.")
        return json.loads(raw.decode("utf-8", "replace"))
""".strip()

_REMOTE_PREFLIGHT_RESTART = """
    _reap_zombies()
    if os.path.exists("/content/vllm.pid"):
        try:
            old_pid = int(open("/content/vllm.pid").read().strip())
            if _pid_alive(old_pid):
                if cfg["force_restart"]:
                    _kill_pid_tree(old_pid)
                else:
                    print("ALREADY_RUNNING:" + str(old_pid))
                    raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass
    _prepare_fresh_log("/content/vllm.log")
""".rstrip()


def build_remote_probe_code(vllm_api_key: str = "") -> str:
    """Build secret-free remote probe script (never embeds VLLM_API_KEY in executed IPython source)."""
    _ = vllm_api_key  # Intentionally never embedded in periodic remote probe source
    header = (
        "import json, os, shutil, subprocess, time, urllib.error, urllib.request\n\n"
        f"{_REMOTE_PID_HELPERS}\n"
    )
    return header + """
res = {
    "heartbeat_ts": int(time.time()),
    "gpu": None,
    "vm": {},
    "vllm_alive": False,
    "vllm_ready": False,
    "vllm_pid": None,
    "models": [],
    "log_tail": "",
}

try:
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,compute_cap",
            "--format=csv,noheader,nounits"
        ], text=True, timeout=8).strip().splitlines()
        if out:
            def _f(v):
                try:
                    return float(v)
                except Exception:
                    return 0.0
            c = [x.strip() for x in out[0].split(",")]
            res["gpu"] = {
                "name": c[0],
                "mem_used_mib": _f(c[1]),
                "mem_total_mib": _f(c[2]),
                "util_pct": _f(c[3]),
                "mem_util_pct": _f(c[4]),
                "temp_c": _f(c[5]),
                "power_w": _f(c[6]),
                "power_limit_w": _f(c[7]),
                "compute_cap": _f(c[8]),
            }
    except Exception as e:
        res["gpu_error"] = str(e)

    try:
        mem = {}
        for line in open("/proc/meminfo"):
            parts = line.split(":")
            if len(parts) == 2:
                mem[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot_kib = mem.get("MemTotal", 0)
        avail_kib = mem.get("MemAvailable", 0)
        used_kib = max(0, tot_kib - avail_kib)
        du = shutil.disk_usage("/content" if os.path.exists("/content") else "/")
        la1, la5, _ = os.getloadavg()
        up_s = float(open("/proc/uptime").read().split()[0])
        res["vm"] = {
            "cpu_count": os.cpu_count() or 1,
            "load_1m": round(la1, 2),
            "load_5m": round(la5, 2),
            "ram_used_gib": round(used_kib / 1048576.0, 2),
            "ram_total_gib": round(tot_kib / 1048576.0, 2),
            "disk_used_gib": round(du.used / 1073741824.0, 2),
            "disk_total_gib": round(du.total / 1073741824.0, 2),
            "uptime_sec": int(up_s),
        }
    except Exception:
        pass

    _reap_zombies()

    if os.path.exists("/content/vllm.pid"):
        try:
            pid = int(open("/content/vllm.pid").read().strip())
            if _pid_alive(pid):
                res["vllm_alive"] = True
                res["vllm_pid"] = pid
        except Exception:
            pass

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as hr:
            if hr.status == 200:
                res["vllm_ready"] = True
                res["vllm_alive"] = True
    except Exception:
        pass

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
            raw_models = r.read(262144)
            data = json.loads(raw_models.decode("utf-8", "replace"))
            res["vllm_ready"] = True
            res["vllm_alive"] = True
            res["models"] = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
    except urllib.error.HTTPError as he:
        if he.code in (401, 403):
            res["vllm_ready"] = True
            res["vllm_alive"] = True
    except Exception:
        pass

    if os.path.exists("/content/vllm.log"):
        with open("/content/vllm.log", "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 6000))
            res["log_tail"] = f.read().decode("utf-8", "replace")

    print("COLAB_PROBE_JSON:" + json.dumps(res))
except Exception as outer_exc:
    res["probe_error"] = str(outer_exc)
    print("COLAB_PROBE_JSON:" + json.dumps(res))
""".strip()


def build_remote_ssh_host_key_probe_code() -> str:
    """Build remote Colab script to read existing sshd host public keys for known_hosts pinning."""
    return """
import os, re

_KEY_RE = re.compile(r"^(ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa)\\s+([A-Za-z0-9+/=]{20,2048})(?:\\s|$)")
for path in (
    "/etc/ssh/ssh_host_ed25519_key.pub",
    "/etc/ssh/ssh_host_ecdsa_key.pub",
    "/etc/ssh/ssh_host_rsa_key.pub",
):
    if not os.path.isfile(path):
        continue
    try:
        lines = open(path, "r", encoding="utf-8", errors="ignore").read().strip().splitlines()
        if not lines:
            continue
        m = _KEY_RE.match(lines[0].strip())
        if m:
            print("COLAB_SSH_HOST_KEY:" + m.group(1) + " " + m.group(2))
    except Exception:
        pass
""".strip()


def build_remote_stop_engine_code() -> str:
    """Build remote Colab script to stop only the inference engine process (never stops the GPU VM)."""
    return f"""
import os, signal, time

{_REMOTE_PID_HELPERS}

{_REMOTE_KILL_HELPER}

_reap_zombies()
stopped = []
seen = set()
my_pid = os.getpid()

for pid_file in ("/content/vllm.pid", "/content/engine.pid"):
    if os.path.exists(pid_file):
        try:
            pid = int(open(pid_file).read().strip())
            if pid > 1 and pid != my_pid and pid not in seen:
                seen.add(pid)
                if _kill_pid_tree(pid, wait_steps=15, step_sec=0.35):
                    stopped.append(pid)
        except Exception:
            pass
        try:
            os.remove(pid_file)
        except Exception:
            pass

# Also clean up any detached inference server or active engine install subprocesses
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid <= 1 or pid == my_pid or pid in seen:
        continue
    try:
        cmdline = open(f"/proc/{{pid}}/cmdline", "rb").read().replace(b"\\x00", b" ").decode("utf-8", "replace")
    except Exception:
        continue
    if any(
        needle in cmdline
        for needle in (
            "vllm serve",
            "vllm.entrypoints",
            "sglang.launch_server",
            "llama-server",
            "/opt/sglang-venv",
            "/opt/vllm-venv",
        )
    ):
        seen.add(pid)
        if _kill_pid_tree(pid, wait_steps=15, step_sec=0.35):
            stopped.append(pid)

with open("/content/vllm.log", "a") as lf:
    lf.write("[bootstrap] Engine stopped by user (pids=" + str(stopped) + "); GPU VM remains active.\\n")
print("STOPPED_ENGINE:" + ",".join(str(p) for p in stopped))
""".strip()


def build_remote_vllm_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_vllm_args", ""))
    cmd_argv = build_canonical_launch_argv(
        engine="vllm",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        include_runtime_bind=True,
        host="127.0.0.1",
        port=8000,
    )
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_name)
    extra_tokens = validate_extra_args("vllm", raw_extra)
    payload = json.dumps(
        {
            "model": clean_model,
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "extra_tokens": extra_tokens,
            "cmd_argv": cmd_argv,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
        }
    )
    return f"""
import json, os, re, shutil, signal, subprocess, time, urllib.error, urllib.request

cfg = json.loads({payload!r})
env = None
cmd = []
_hf_tok = ""
_vllm_key = ""

{_REMOTE_PID_HELPERS}

{_REMOTE_KILL_HELPER}

{_REMOTE_LOG_ROTATE_HELPER}

{_REMOTE_SAFE_JSON_FETCH_HELPER}

try:
{_REMOTE_PREFLIGHT_RESTART}

    _hf_tok = str(cfg.pop("hf_token", "") or "")
    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")
    env = os.environ.copy()
    if _hf_tok:
        env["HF_TOKEN"] = _hf_tok
    if _vllm_key:
        env["VLLM_API_KEY"] = _vllm_key

    extra_tokens = list(cfg["extra_tokens"])
    has_explicit_quant = "--quantization" in extra_tokens or "--dtype" in extra_tokens
    has_prebaked_quant = has_explicit_quant
    is_qwen4 = "qwen4" in cfg["model"].lower()
    try:
        hdrs = {{"Authorization": "Bearer " + _hf_tok}} if _hf_tok else {{}}
        remote_cfg = _fetch_bounded_json(
            "https://huggingface.co/" + cfg["model"] + "/raw/main/config.json",
            headers=hdrs,
            timeout=12,
            max_bytes=1024 * 1024,
        )
        hdrs = {{}}
        if isinstance(remote_cfg, dict):
            if not has_prebaked_quant:
                has_prebaked_quant = bool(remote_cfg.get("quantization_config"))
            archs = remote_cfg.get("architectures") or []
            mtype = str(remote_cfg.get("model_type") or "").lower()
            if mtype.startswith("qwen4") or any("qwen4" in str(a).lower() for a in archs):
                is_qwen4 = True
    except Exception:
        if not has_prebaked_quant:
            has_prebaked_quant = "fp8" in cfg["model"].lower()

    venv_dir = "/opt/vllm-venv"
    venv_py = venv_dir + "/bin/python"
    venv_vllm = venv_dir + "/bin/vllm"

    def _vllm_supports_qwen4(py_exe):
        if not os.path.exists(py_exe):
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import vllm.model_executor.models.registry as r; import inspect; src=inspect.getsource(r); raise SystemExit(0 if 'Qwen4MoeForConditionalGeneration' in src else 1)"],
                capture_output=True, text=True, timeout=20, shell=False
            )
            return chk.returncode == 0
        except Exception:
            return False

    vllm_bin = None
    if is_qwen4:
        if os.path.exists(venv_vllm) and _vllm_supports_qwen4(venv_py):
            vllm_bin = venv_vllm
        else:
            with open("/content/vllm.log", "a") as lf:
                lf.write("[bootstrap] Installing vLLM nightly (Qwen4 support) into isolated Python 3.12 venv (/opt/vllm-venv)...\\n")
                lf.flush()
                if not shutil.which("uv"):
                    subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, shell=False)
                if not os.path.exists(venv_py):
                    subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, shell=False)
                subprocess.check_call(
                    [
                        "uv", "pip", "install", "--python", venv_py, "--prerelease=allow", "-U",
                        "vllm", "tiktoken", "--torch-backend=auto",
                        "--extra-index-url", "https://wheels.vllm.ai/nightly",
                    ],
                    stdout=lf, stderr=lf, shell=False,
                )
            vllm_bin = venv_vllm
        env["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"
    else:
        if os.path.exists(venv_vllm):
            vllm_bin = venv_vllm
        elif shutil.which("vllm"):
            vllm_bin = shutil.which("vllm")
        else:
            with open("/content/vllm.log", "a") as lf:
                lf.write("[bootstrap] Installing vLLM into isolated Python 3.12 venv (/opt/vllm-venv)...\\n")
                lf.flush()
                if not shutil.which("uv"):
                    subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, shell=False)
                if not os.path.exists(venv_py):
                    subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, shell=False)
                subprocess.check_call(
                    ["uv", "pip", "install", "--python", venv_py, "-U", "vllm", "tiktoken"],
                    stdout=lf, stderr=lf, shell=False,
                )
            vllm_bin = venv_vllm

    venv_bin_dir = os.path.dirname(vllm_bin) if vllm_bin else (venv_dir + "/bin")
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for extra_bin in ("/usr/local/cuda/bin", venv_bin_dir):
        if extra_bin and os.path.isdir(extra_bin) and extra_bin not in path_parts:
            path_parts.insert(0, extra_bin)
    env["PATH"] = os.pathsep.join(path_parts)
    if not env.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda"):
        env["CUDA_HOME"] = "/usr/local/cuda"

    def _parse_ver_pair(raw_text):
        m = re.search(r"(\\d+)\\.(\\d+)", str(raw_text or ""))
        return (int(m.group(1)), int(m.group(2))) if m else None

    def _detect_cuda_ptx_mismatch(py_exe):
        driver_ver = None
        cc_ver = None
        torch_ver = None
        try:
            smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=8, shell=False)
            m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", smi.stdout or "")
            if m:
                driver_ver = (int(m.group(1)), int(m.group(2)))
        except Exception:
            pass
        try:
            cc = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=8, shell=False,
            )
            first_cc = (cc.stdout or "").strip().splitlines()
            if first_cc:
                cc_ver = _parse_ver_pair(first_cc[0])
        except Exception:
            pass
        try:
            tc = subprocess.run(
                [py_exe, "-c", "import torch; print(torch.version.cuda or '')"],
                capture_output=True, text=True, timeout=15, shell=False,
            )
            torch_ver = _parse_ver_pair(tc.stdout)
        except Exception:
            pass
        return driver_ver, torch_ver, cc_ver

    vllm_py = venv_py if (vllm_bin == venv_vllm and os.path.exists(venv_py)) else (shutil.which("python3") or "python3")
    driver_cuda, torch_cuda, gpu_cc = _detect_cuda_ptx_mismatch(vllm_py)
    ptx_mismatch_notes = []

    cmd = list(cfg["cmd_argv"])
    if cmd and cmd[0] == "vllm":
        cmd[0] = vllm_bin
    if "--tensor-parallel-size" not in cmd:
        cmd.extend(["--tensor-parallel-size", "1"])
    if "--kv-cache-dtype" not in cmd:
        cmd.extend(["--kv-cache-dtype", "auto"])
    if not has_prebaked_quant and "--quantization" not in cmd and "--dtype" not in cmd:
        cmd.extend(["--quantization", "fp8"])
    if driver_cuda and torch_cuda and driver_cuda < torch_cuda and gpu_cc and gpu_cc != (8, 0):
        cc_label = "sm_" + str(gpu_cc[0]) + str(gpu_cc[1])
        drv_label = str(driver_cuda[0]) + "." + str(driver_cuda[1])
        whl_label = str(torch_cuda[0]) + "." + str(torch_cuda[1])
        if "--mm-encoder-attn-backend" not in cmd and "--language-model-only" not in cmd:
            cmd.extend(["--mm-encoder-attn-backend", "TORCH_SDPA"])
            ptx_mismatch_notes.append(
                "[bootstrap] Detected host driver CUDA " + drv_label + " < vLLM wheel CUDA " + whl_label
                + " on " + cc_label + "; setting --mm-encoder-attn-backend TORCH_SDPA to avoid FA2 PTX mismatch.\\n"
            )
        if not is_qwen4 and "--attention-backend" not in cmd:
            cmd.extend(["--attention-backend", "TRITON_ATTN"])
            ptx_mismatch_notes.append(
                "[bootstrap] Detected host driver CUDA " + drv_label + " < vLLM wheel CUDA " + whl_label
                + " on " + cc_label + "; setting --attention-backend TRITON_ATTN to avoid FA2 PTX mismatch.\\n"
            )

    with open("/content/vllm.log", "a") as lf:
        for note in ptx_mismatch_notes:
            lf.write(note)
        lf.write("[bootstrap] Launching vllm alias=" + cfg["served_name"] + " seqs=" + str(cfg["max_num_seqs"]) + ": " + " ".join(cmd) + "\\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)
        open("/content/vllm.pid", "w").write(str(proc.pid))
        open("/content/engine.pid", "w").write(str(proc.pid))
        print("LAUNCHED_PID:" + str(proc.pid))
finally:
    if isinstance(cfg, dict):
        cfg.pop("hf_token", None)
        cfg.pop("vllm_api_key", None)
    if isinstance(env, dict):
        env.pop("HF_TOKEN", None)
        env.pop("VLLM_API_KEY", None)
    cmd = []
    _hf_tok = ""
    _vllm_key = ""
    del cfg, env, _hf_tok, _vllm_key
    for _k in ("cmd", "hdrs", "req"):
        globals().pop(_k, None)
""".strip()


def build_remote_sglang_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_sglang_args", ""))
    cmd_argv = build_canonical_launch_argv(
        engine="sglang",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        include_runtime_bind=True,
        host="127.0.0.1",
        port=8000,
    )
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_name)
    payload = json.dumps(
        {
            "model": clean_model,
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "cmd_argv": cmd_argv,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
            "qwen4_commit": SGLANG_QWEN4_PR_COMMIT,
        }
    )
    return f"""
import json, os, re, shutil, signal, subprocess, time, urllib.error, urllib.request

cfg = json.loads({payload!r})
env = None
cmd = []
_hf_tok = ""
_vllm_key = ""

{_REMOTE_PID_HELPERS}

{_REMOTE_KILL_HELPER}

{_REMOTE_LOG_ROTATE_HELPER}

{_REMOTE_SAFE_JSON_FETCH_HELPER}

try:
{_REMOTE_PREFLIGHT_RESTART}

    _hf_tok = str(cfg.pop("hf_token", "") or "")
    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")
    env = os.environ.copy()
    if _hf_tok:
        env["HF_TOKEN"] = _hf_tok
    if _vllm_key:
        env["SGLANG_API_KEY"] = _vllm_key

    is_qwen4 = "qwen4" in cfg["model"].lower()
    try:
        hdrs = {{"Authorization": "Bearer " + _hf_tok}} if _hf_tok else {{}}
        remote_cfg = _fetch_bounded_json(
            "https://huggingface.co/" + cfg["model"] + "/raw/main/config.json",
            headers=hdrs,
            timeout=12,
            max_bytes=1024 * 1024,
        )
        hdrs = {{}}
        if isinstance(remote_cfg, dict):
            archs = remote_cfg.get("architectures") or []
            mtype = str(remote_cfg.get("model_type") or "").lower()
            if mtype.startswith("qwen4") or any("qwen4" in str(a).lower() for a in archs):
                is_qwen4 = True
    except Exception:
        pass

    venv_dir = "/opt/sglang-venv"
    venv_py = venv_dir + "/bin/python"

    def _has_sglang(py_exe):
        if not os.path.exists(py_exe):
            return False
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang') else 1)"],
                capture_output=True, text=True, timeout=15, shell=False,
            )
            return chk.returncode == 0
        except Exception:
            return False

    def _sglang_has_qwen4(py_exe):
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang.srt.function_call.qwen4_detector') else 1)"],
                capture_output=True, text=True, timeout=15, shell=False,
            )
            return chk.returncode == 0
        except Exception:
            return False

    if not _has_sglang(venv_py):
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Installing SGLang into isolated Python 3.12 venv (/opt/sglang-venv)...\\n")
            lf.flush()
            if not shutil.which("uv"):
                subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, shell=False)
            if not os.path.exists(venv_py):
                subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, shell=False)
            subprocess.check_call(
                ["uv", "pip", "install", "--python", venv_py, "--prerelease=allow", "-U", "sglang[all]", "tiktoken"],
                stdout=lf, stderr=lf, shell=False,
            )

    if is_qwen4 and not _sglang_has_qwen4(venv_py):
        pinned_sha = str(cfg["qwen4_commit"])
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Applying pinned SGLang Qwen4 overlay (commit " + pinned_sha[:12] + ")...\\n")
            lf.flush()
            q4_repo = "/opt/sglang-qwen4"
            if not os.path.isdir(q4_repo + "/.git"):
                os.makedirs(q4_repo, exist_ok=True)
                subprocess.check_call(["git", "init", q4_repo], stdout=lf, stderr=lf, shell=False)
                subprocess.check_call(
                    ["git", "-C", q4_repo, "remote", "add", "origin", "https://github.com/sgl-project/sglang.git"],
                    stdout=lf, stderr=lf, shell=False,
                )
            subprocess.check_call(
                ["git", "-C", q4_repo, "fetch", "--depth", "1", "origin", pinned_sha],
                stdout=lf, stderr=lf, shell=False,
            )
            fetched_sha = subprocess.check_output(
                ["git", "-C", q4_repo, "rev-parse", "FETCH_HEAD"],
                text=True, shell=False,
            ).strip()
            if fetched_sha != pinned_sha:
                raise RuntimeError("SGLang Qwen4 commit verification failed: " + fetched_sha)
            subprocess.check_call(
                ["git", "-C", q4_repo, "checkout", "--detach", pinned_sha],
                stdout=lf, stderr=lf, shell=False,
            )
            subprocess.check_call(
                ["uv", "pip", "install", "--python", venv_py, "--no-deps", "--no-build-isolation", "-e", q4_repo + "/python"],
                stdout=lf, stderr=lf, shell=False,
            )

    safe_cmd = list(cfg["cmd_argv"])
    if safe_cmd and safe_cmd[0] == "python3":
        safe_cmd[0] = venv_py
    cmd = list(safe_cmd)

    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Launching sglang alias=" + cfg["served_name"] + " seqs=" + str(cfg["max_num_seqs"]) + ": " + " ".join(safe_cmd) + "\\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)
        open("/content/vllm.pid", "w").write(str(proc.pid))
        open("/content/engine.pid", "w").write(str(proc.pid))
        print("LAUNCHED_PID:" + str(proc.pid))
finally:
    if isinstance(cfg, dict):
        cfg.pop("hf_token", None)
        cfg.pop("vllm_api_key", None)
    if isinstance(env, dict):
        env.pop("HF_TOKEN", None)
        env.pop("SGLANG_API_KEY", None)
        env.pop("VLLM_API_KEY", None)
    cmd = []
    _hf_tok = ""
    _vllm_key = ""
    del cfg, env, cmd, _hf_tok, _vllm_key
    for _k in ("api", "hdrs", "rel_req", "req"):
        globals().pop(_k, None)
""".strip()


def build_remote_llama_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_llama_args", ""))
    raw_gguf = str(cfg.get("gguf_file") or "").strip()
    clean_gguf = validate_gguf_file(raw_gguf) if raw_gguf else ""
    cmd_argv = build_canonical_launch_argv(
        engine="llama_cpp",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        gguf_file=clean_gguf or None,
        include_runtime_bind=True,
        host="127.0.0.1",
        port=8000,
        local_model_path=_LOCAL_GGUF_PLACEHOLDER,
    )
    clean_model = validate_model_id(model)
    clean_alias = validate_served_model_name(served_name)
    payload = json.dumps(
        {
            "model": clean_model,
            "gguf_file": clean_gguf,
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "cmd_argv": cmd_argv,
            "local_model_placeholder": _LOCAL_GGUF_PLACEHOLDER,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
            "llama_tag": LLAMA_CPP_PINNED_TAG,
            "llama_commit": LLAMA_CPP_PINNED_COMMIT,
            "llama_assets": [list(item) for item in LLAMA_CPP_PINNED_ASSETS],
            "gguf_lora_re": _LORA_REGEX_STR,
            "gguf_legacy_re": _LEGACY_REGEX_STR,
            "gguf_shard_re": _SHARD_REGEX_STR,
            "gguf_preferred_order": list(_GGUF_PREFERRED_ORDER),
        }
    )
    return f"""
import hashlib, hmac, importlib.util, json, os, re, shutil, signal, stat, subprocess, tarfile, time, urllib.request, zipfile

cfg = json.loads({payload!r})
env = None
cmd = []
_hf_tok = ""
_vllm_key = ""

{_REMOTE_PID_HELPERS}

{_REMOTE_KILL_HELPER}

{_REMOTE_LOG_ROTATE_HELPER}

try:
{_REMOTE_PREFLIGHT_RESTART}

    _hf_tok = str(cfg.pop("hf_token", "") or "")
    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")
    env = os.environ.copy()
    if _hf_tok:
        env["HF_TOKEN"] = _hf_tok
    if _vllm_key:
        env["LLAMA_API_KEY"] = _vllm_key

    def _find_llama_server():
        for candidate in (
            shutil.which("llama-server"),
            "/content/llama-bin/llama-server",
            "/content/llama.cpp/build/bin/llama-server",
            "/usr/local/bin/llama-server",
        ):
            if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        for root_dir in ("/content/llama-bin", "/content/llama.cpp/build"):
            if os.path.isdir(root_dir):
                for dp, _dn, fns in os.walk(root_dir):
                    if "llama-server" in fns:
                        p = os.path.join(dp, "llama-server")
                        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                        return p
        return None

    def _collect_llama_ld_path(base_env, srv_bin):
        dirs = []
        if srv_bin:
            dirs.append(os.path.dirname(os.path.realpath(srv_bin)))
        if os.path.isdir("/content/llama-bin"):
            for dp, _dn, fns in os.walk("/content/llama-bin"):
                if any(".so" in fn for fn in fns) and dp not in dirs:
                    dirs.append(dp)
        dirs.append("/usr/local/cuda/lib64")
        existing = base_env.get("LD_LIBRARY_PATH", "")
        if existing:
            dirs.append(existing)
        return ":".join(p for p in dirs if p)

    llama_bin = _find_llama_server()
    if not llama_bin:
        with open("/content/vllm.log", "a") as lf:
            pinned_tag = str(cfg["llama_tag"])
            pinned_commit = str(cfg["llama_commit"])
            lf.write("[bootstrap] Installing pinned llama-server (llama.cpp " + pinned_tag + ") on Colab runtime...\\n")
            lf.flush()
            installed_prebuilt = False
            try:
                chosen_items = list(cfg["llama_assets"])
                if chosen_items:
                    shutil.rmtree("/content/llama-bin", ignore_errors=True)
                    os.makedirs("/content/llama-bin", exist_ok=True)
                    target_root = os.path.realpath("/content/llama-bin")
                    max_arch_bytes = 768 * 1024 * 1024
                    for idx, (aname, aurl, expected_sha256) in enumerate(chosen_items):
                        if not str(aurl).startswith("https://github.com/ggml-org/llama.cpp/releases/download/" + pinned_tag + "/"):
                            raise RuntimeError("Unexpected llama.cpp asset URL: " + str(aurl))
                        arch_path = "/content/llama-bin/release_" + str(idx) + (".tar.gz" if aname.endswith(".tar.gz") else ".zip")
                        lf.write("[bootstrap] Downloading pinned llama.cpp release (" + pinned_tag + "): " + aname + "\\n")
                        lf.flush()
                        dl_req = urllib.request.Request(
                            aurl,
                            headers={{"User-Agent": "llm-colab-studio-bootstrap/1.0"}},
                        )
                        dl_bytes = 0
                        hasher = hashlib.sha256()
                        with urllib.request.urlopen(dl_req, timeout=120) as dl_resp, open(arch_path, "wb") as out_f:
                            while True:
                                chunk = dl_resp.read(1024 * 1024)
                                if not chunk:
                                    break
                                dl_bytes += len(chunk)
                                if dl_bytes > max_arch_bytes:
                                    raise RuntimeError("Prebuilt llama.cpp archive exceeded 768 MiB cap.")
                                hasher.update(chunk)
                                out_f.write(chunk)
                        actual_sha256 = hasher.hexdigest().lower()
                        if not hmac.compare_digest(actual_sha256, str(expected_sha256).lower()):
                            if os.path.exists(arch_path):
                                os.remove(arch_path)
                            raise RuntimeError(
                                "SHA-256 verification failed for " + aname
                                + " (expected " + str(expected_sha256) + ", got " + actual_sha256 + ")."
                            )
                        if arch_path.endswith(".tar.gz"):
                            with tarfile.open(arch_path, "r:gz") as tf:
                                for member in tf.getmembers():
                                    dest = os.path.realpath(os.path.join(target_root, member.name))
                                    if not (dest.startswith(target_root + os.sep) or dest == target_root):
                                        continue
                                    if member.issym():
                                        if os.path.isabs(member.linkname):
                                            continue
                                        link_dest = os.path.realpath(os.path.join(os.path.dirname(dest), member.linkname))
                                        if not (link_dest.startswith(target_root + os.sep) or link_dest == target_root):
                                            continue
                                    elif not (member.isfile() or member.isdir()):
                                        continue
                                    tf.extract(member, target_root)
                        else:
                            with zipfile.ZipFile(arch_path, "r") as zf:
                                for member in zf.infolist():
                                    mode_type = (member.external_attr >> 16) & 0o170000
                                    if mode_type not in (0, 0o100000, 0o040000):
                                        continue
                                    dest = os.path.realpath(os.path.join(target_root, member.filename))
                                    if dest.startswith(target_root + os.sep) or dest == target_root:
                                        zf.extract(member, target_root)
                        if os.path.exists(arch_path):
                            os.remove(arch_path)
                    llama_bin = _find_llama_server()
                    if llama_bin:
                        test_env = env.copy()
                        test_env["LD_LIBRARY_PATH"] = _collect_llama_ld_path(test_env, llama_bin)
                        chk = subprocess.run([llama_bin, "--list-devices"], env=test_env, capture_output=True, text=True, timeout=20, shell=False)
                        chk_out = (chk.stdout + "\\n" + chk.stderr).strip()
                        if chk.returncode != 0 or "cuda" not in chk_out.lower():
                            lf.write("[bootstrap] Prebuilt llama-server CUDA check failed (" + chk_out[:200] + "); falling back to pinned CUDA source build...\\n")
                            lf.flush()
                            shutil.rmtree("/content/llama-bin", ignore_errors=True)
                            llama_bin = None
                    installed_prebuilt = bool(llama_bin)
            except Exception as exc:
                lf.write("[bootstrap] Prebuilt llama-server download/verify failed (" + str(exc) + "); building pinned CUDA binary...\\n")
                lf.flush()
                shutil.rmtree("/content/llama-bin", ignore_errors=True)

            if not installed_prebuilt:
                src_repo = "/content/llama.cpp"
                if not os.path.isdir(src_repo + "/.git"):
                    os.makedirs(src_repo, exist_ok=True)
                    subprocess.check_call(["git", "init", src_repo], stdout=lf, stderr=lf, shell=False)
                    subprocess.check_call(
                        ["git", "-C", src_repo, "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp.git"],
                        stdout=lf,
                        stderr=lf,
                        shell=False,
                    )
                subprocess.check_call(
                    ["git", "-C", src_repo, "fetch", "--depth", "1", "origin", pinned_commit],
                    stdout=lf,
                    stderr=lf,
                    shell=False,
                )
                fetched_sha = subprocess.check_output(
                    ["git", "-C", src_repo, "rev-parse", "FETCH_HEAD"],
                    text=True,
                    shell=False,
                ).strip()
                if fetched_sha != pinned_commit:
                    raise RuntimeError("llama.cpp commit verification failed: " + fetched_sha)
                subprocess.check_call(
                    ["git", "-C", src_repo, "checkout", "--detach", pinned_commit],
                    stdout=lf,
                    stderr=lf,
                    shell=False,
                )
                subprocess.check_call(
                    [
                        "cmake", "-S", src_repo, "-B", src_repo + "/build",
                        "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native",
                        "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_CURL=OFF",
                    ],
                    stdout=lf,
                    stderr=lf,
                    shell=False,
                )
                subprocess.check_call(
                    ["cmake", "--build", src_repo + "/build", "--target", "llama-server", "-j"],
                    stdout=lf,
                    stderr=lf,
                    shell=False,
                )
                llama_bin = _find_llama_server()
            if not llama_bin:
                raise RuntimeError("Failed to install or locate llama-server binary.")

    env["LD_LIBRARY_PATH"] = _collect_llama_ld_path(env, llama_bin)

    if importlib.util.find_spec("huggingface_hub") is None:
        with open("/content/vllm.log", "a") as lf:
            lf.write("[bootstrap] Installing huggingface_hub...\\n")
            lf.flush()
            installer = (
                ["uv", "pip", "install", "--system", "-U", "huggingface_hub"]
                if shutil.which("uv")
                else ["pip", "install", "-qU", "huggingface_hub"]
            )
            subprocess.check_call(installer, stdout=lf, stderr=lf, shell=False)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    safe_repo_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", cfg["model"])
    local_dir = os.path.join("/content/models", safe_repo_dir)
    os.makedirs(local_dir, exist_ok=True)
    gguf_file = str(cfg.get("gguf_file") or "").strip()

    lora_re = re.compile(cfg["gguf_lora_re"], re.IGNORECASE)
    legacy_re = re.compile(cfg["gguf_legacy_re"], re.IGNORECASE)
    shard_re = re.compile(cfg["gguf_shard_re"], re.IGNORECASE)

    if not gguf_file:
        api = HfApi(token=_hf_tok or None)
        repo_files = [
            f for f in api.list_repo_files(cfg["model"])
            if f.lower().endswith(".gguf")
            and "mmproj" not in os.path.basename(f).lower()
            and not lora_re.search(f)
            and not f.startswith(("/", "-"))
            and ".." not in f
            and "//" not in f
        ]
        if not repo_files:
            raise RuntimeError("No .gguf files found in HuggingFace repository " + cfg["model"])
        modern_files = [f for f in repo_files if not legacy_re.match(f)]
        if modern_files:
            repo_files = modern_files
        # Group shards cleanly and pick primary (lowest-index) shard per group
        groups = {{}}
        for f in repo_files:
            sm = shard_re.match(f)
            if sm:
                gkey = sm.group("base").lower()
                sidx = int(sm.group("idx"))
            else:
                gkey = f[:-5].lower()
                sidx = 1
            groups.setdefault(gkey, []).append((sidx, f))
        primaries = sorted(sorted(items, key=lambda pair: (pair[0], pair[1]))[0][1] for items in groups.values())
        chosen = None
        for pref_tag in cfg["gguf_preferred_order"]:
            pref_re = re.compile(r"(?:^|[^A-Za-z0-9])" + re.escape(pref_tag) + r"(?:$|[^A-Za-z0-9])", re.IGNORECASE)
            matches = [f for f in primaries if pref_re.search(f)]
            if matches:
                chosen = matches[0]
                break
        gguf_file = chosen or primaries[0]

    shard_m = shard_re.match(gguf_file)
    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Downloading GGUF weights from " + cfg["model"] + " (" + gguf_file + ")...\\n")
        lf.flush()
    if shard_m:
        pattern = shard_m.group("base") + "-*-of-*.gguf"
        snapshot_download(
            repo_id=cfg["model"],
            allow_patterns=[pattern],
            local_dir=local_dir,
            token=_hf_tok or None,
        )
        local_gguf_path = os.path.realpath(os.path.join(local_dir, gguf_file))
    else:
        local_gguf_path = os.path.realpath(
            hf_hub_download(
                repo_id=cfg["model"],
                filename=gguf_file,
                local_dir=local_dir,
                token=_hf_tok or None,
            )
        )
    if not local_gguf_path.startswith(os.path.realpath(local_dir) + os.sep):
        raise RuntimeError("Resolved GGUF path escapes model download directory.")

    safe_cmd = list(cfg["cmd_argv"])
    if safe_cmd and safe_cmd[0] == "llama-server":
        safe_cmd[0] = llama_bin
    placeholder = str(cfg["local_model_placeholder"])
    safe_cmd = [local_gguf_path if tok == placeholder else tok for tok in safe_cmd]
    cmd = list(safe_cmd)

    with open("/content/vllm.log", "a") as lf:
        lf.write("[bootstrap] Launching llama-server alias=" + cfg["served_name"] + " parallel=" + str(cfg["max_num_seqs"]) + ": " + " ".join(safe_cmd) + "\\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)
        open("/content/vllm.pid", "w").write(str(proc.pid))
        open("/content/engine.pid", "w").write(str(proc.pid))
        print("LAUNCHED_PID:" + str(proc.pid))
finally:
    if isinstance(cfg, dict):
        cfg.pop("hf_token", None)
        cfg.pop("vllm_api_key", None)
    if isinstance(env, dict):
        env.pop("HF_TOKEN", None)
        env.pop("LLAMA_API_KEY", None)
        env.pop("VLLM_API_KEY", None)
    cmd = []
    _hf_tok = ""
    _vllm_key = ""
    del cfg, env, cmd, _hf_tok, _vllm_key
    for _k in ("api", "rel_req"):
        globals().pop(_k, None)
""".strip()
