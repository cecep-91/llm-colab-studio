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
    validate_model_subpath,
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

# Pinned simplexai-labs/PolyStrata release tag, commit SHA, prebuilt CUDA 13.0 x64 tarball, and verified SHA-256 digest.
POLYSTRATA_PINNED_TAG = "v0.2.20-poly.12"
POLYSTRATA_PINNED_COMMIT = "461eeedf3863208539302fe731624cfc2dbfd16e"
POLYSTRATA_PINNED_ASSET: tuple[str, str, str] = (
    "strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz",
    "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.12/strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz",
    "ab51d2677c1d518257a7ab624649d1370028f5e951fb27f3da0eebd3a3189e74",
)
POLYSTRATA_SUPPORTED_ARCHS: tuple[str, ...] = (
    "qwen4exp",
    "glm5-next",
    "glm5next",
    "qwen35moe",
    "clover_moe",
    "gemma4",
    "deepseek4",
    "lfm2moe",
    "flint",
    "kolibri1",
    "laguna",
    "inkling2_loop",
    "inkling2",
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

_REMOTE_SAFE_ARCHIVE_HELPER = r"""
def _download_verified_archive(url, expected_prefix, expected_sha256, dest_path, extract_root, max_bytes=768 * 1024 * 1024):
    if not str(url).startswith(expected_prefix):
        raise RuntimeError("Unexpected release asset URL: " + str(url))
    dl_req = urllib.request.Request(
        url,
        headers={"User-Agent": "llm-colab-studio-bootstrap/1.0"},
    )
    import sys as _sys, time as _time
    dl_bytes = 0
    last_log_bytes = 0
    last_log_ts = _time.monotonic()
    hasher = hashlib.sha256()
    with urllib.request.urlopen(dl_req, timeout=180) as dl_resp, open(dest_path, "wb") as out_f:
        try:
            total_bytes = int(dl_resp.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            total_bytes = 0
        while True:
            chunk = dl_resp.read(1024 * 1024)
            if not chunk:
                break
            dl_bytes += len(chunk)
            if dl_bytes > max_bytes:
                raise RuntimeError("Release archive exceeded size cap.")
            hasher.update(chunk)
            out_f.write(chunk)
            now_ts = _time.monotonic()
            if (dl_bytes - last_log_bytes) >= 64 * 1024 * 1024 or (now_ts - last_log_ts) >= 15.0:
                mib = dl_bytes / (1024 * 1024)
                if total_bytes > 0:
                    tot_mib = total_bytes / (1024 * 1024)
                    _sys.stdout.write(f"[bootstrap] Download progress: {mib:.0f} / {tot_mib:.0f} MiB ({100.0 * dl_bytes / total_bytes:.0f}%)\n")
                else:
                    _sys.stdout.write(f"[bootstrap] Download progress: {mib:.0f} MiB\n")
                _sys.stdout.flush()
                last_log_bytes = dl_bytes
                last_log_ts = now_ts
    actual_sha256 = hasher.hexdigest().lower()
    if not hmac.compare_digest(actual_sha256, str(expected_sha256).lower()):
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise RuntimeError(
            "SHA-256 verification failed (expected " + str(expected_sha256) + ", got " + actual_sha256 + ")."
        )
    target_root = os.path.realpath(extract_root)
    os.makedirs(target_root, exist_ok=True)
    if dest_path.endswith(".tar.gz") or dest_path.endswith(".tgz"):
        with tarfile.open(dest_path, "r:gz") as tf:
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
        with zipfile.ZipFile(dest_path, "r") as zf:
            for member in zf.infolist():
                mode_type = (member.external_attr >> 16) & 0o170000
                if mode_type not in (0, 0o100000, 0o040000):
                    continue
                dest = os.path.realpath(os.path.join(target_root, member.filename))
                if dest.startswith(target_root + os.sep) or dest == target_root:
                    zf.extract(member, target_root)
    if os.path.exists(dest_path):
        os.remove(dest_path)
""".strip()

_REMOTE_GIT_CHECKOUT_HELPER = r"""
def _git_checkout_pinned(repo_url, src_repo, pinned_commit, lf):
    if not os.path.isdir(os.path.join(src_repo, ".git")):
        os.makedirs(src_repo, exist_ok=True)
        subprocess.check_call(["git", "init", src_repo], stdout=lf, stderr=lf, shell=False)
        subprocess.check_call(
            ["git", "-C", src_repo, "remote", "add", "origin", repo_url],
            stdout=lf,
            stderr=lf,
            shell=False,
        )
    cur_head = subprocess.run(
        ["git", "-C", src_repo, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        shell=False,
    )
    if cur_head.returncode == 0 and cur_head.stdout.strip() == pinned_commit:
        return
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
        raise RuntimeError("Git commit verification failed: " + fetched_sha)
    subprocess.check_call(
        ["git", "-C", src_repo, "checkout", "--detach", pinned_commit],
        stdout=lf,
        stderr=lf,
        shell=False,
    )
""".strip()

_REMOTE_HF_GGUF_DOWNLOAD_HELPER = r"""
def _resolve_and_download_gguf(cfg, hf_tok, lf):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    safe_repo_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", cfg["model"])
    local_dir = os.path.join("/content/models", safe_repo_dir)
    os.makedirs(local_dir, exist_ok=True)
    gguf_file = str(cfg.get("gguf_file") or "").strip()
    model_subpath = str(cfg.get("model_subpath") or "").strip().rstrip("/")

    lora_re = re.compile(cfg["gguf_lora_re"], re.IGNORECASE)
    legacy_re = re.compile(cfg["gguf_legacy_re"], re.IGNORECASE)
    shard_re = re.compile(cfg["gguf_shard_re"], re.IGNORECASE)

    if not gguf_file:
        api = HfApi(token=hf_tok or None)
        sub_low = model_subpath.lower()
        repo_files = [
            f for f in api.list_repo_files(cfg["model"])
            if f.lower().endswith(".gguf")
            and "mmproj" not in os.path.basename(f).lower()
            and not lora_re.search(f)
            and not f.startswith(("/", "-"))
            and ".." not in f
            and "//" not in f
            and (not sub_low or f.lower() == sub_low or f.lower().startswith(sub_low + "/"))
        ]
        if not repo_files:
            scope_note = (" under '" + model_subpath + "'") if model_subpath else ""
            raise RuntimeError("No .gguf files found" + scope_note + " in HuggingFace repository " + cfg["model"])
        modern_files = [f for f in repo_files if not legacy_re.match(f)]
        if modern_files:
            repo_files = modern_files
        groups = {}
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
    lf.write("[bootstrap] Downloading GGUF weights from " + cfg["model"] + " (" + gguf_file + ")...\n")
    lf.flush()
    if shard_m:
        pattern = shard_m.group("base") + "-*-of-*.gguf"
        snapshot_download(
            repo_id=cfg["model"],
            allow_patterns=[pattern],
            local_dir=local_dir,
            token=hf_tok or None,
        )
        local_gguf_path = os.path.realpath(os.path.join(local_dir, gguf_file))
    else:
        local_gguf_path = os.path.realpath(
            hf_hub_download(
                repo_id=cfg["model"],
                filename=gguf_file,
                local_dir=local_dir,
                token=hf_tok or None,
            )
        )
    if not local_gguf_path.startswith(os.path.realpath(local_dir) + os.sep):
        raise RuntimeError("Resolved GGUF path escapes model download directory.")
    return gguf_file, local_gguf_path

def _gpu_min_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
            shell=False,
        )
        vals = []
        for raw in out.splitlines():
            tok = raw.strip().split(".")[0]
            if tok.isdigit():
                vals.append(int(tok))
        return min(vals) if vals else 0
    except Exception:
        return 0

def _resolve_and_download_mmproj(cfg, resolved_gguf_file, hf_tok, lf):
    from huggingface_hub import HfApi, hf_hub_download
    safe_repo_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", cfg["model"])
    local_dir = os.path.join("/content/models", safe_repo_dir)
    os.makedirs(local_dir, exist_ok=True)
    mmproj_file = str(cfg.get("mmproj_file") or "").strip()
    if mmproj_file:
        if (
            not mmproj_file.lower().endswith(".gguf")
            or "mmproj" not in os.path.basename(mmproj_file).lower()
            or mmproj_file.startswith(("/", "-"))
            or ".." in mmproj_file
            or "//" in mmproj_file
        ):
            raise RuntimeError("Unsafe mmproj_file rejected: " + mmproj_file)
    else:
        api = HfApi(token=hf_tok or None)
        candidates = [
            f for f in api.list_repo_files(cfg["model"])
            if f.lower().endswith(".gguf")
            and "mmproj" in os.path.basename(f).lower()
            and not f.startswith(("/", "-"))
            and ".." not in f
            and "//" not in f
        ]
        if not candidates:
            lf.write("[bootstrap] WARNING: Vision enabled, but no mmproj .gguf file was found in " + cfg["model"] + "; starting text-only.\n")
            lf.flush()
            return None, None
        pref_dir = resolved_gguf_file.rsplit("/", 1)[0].lower() if "/" in (resolved_gguf_file or "") else str(cfg.get("model_subpath") or "").strip().rstrip("/").lower()
        def _rank(path):
            pdir = path.rsplit("/", 1)[0].lower() if "/" in path else ""
            base = os.path.basename(path).lower()
            prec = 99
            for idx, tok in enumerate(("bf16", "f16", "fp16", "q8_0", "f32")):
                if tok in base:
                    prec = idx
                    break
            return (0 if pdir == pref_dir else (1 if pdir == "" else 2), prec, path.lower())
        candidates.sort(key=_rank)
        mmproj_file = candidates[0]

    lf.write("[bootstrap] Downloading vision projector (mmproj) from " + cfg["model"] + " (" + mmproj_file + ")...\n")
    lf.flush()
    local_mmproj_path = os.path.realpath(
        hf_hub_download(
            repo_id=cfg["model"],
            filename=mmproj_file,
            local_dir=local_dir,
            token=hf_tok or None,
        )
    )
    if not local_mmproj_path.startswith(os.path.realpath(local_dir) + os.sep):
        raise RuntimeError("Resolved mmproj path escapes model download directory.")
    return mmproj_file, local_mmproj_path
""".strip()

_REMOTE_HF_SAFETENSORS_SUBPATH_HELPER = r"""
def _resolve_and_download_safetensors_subpath(cfg, hf_tok, lf, env=None):
    import importlib.util as _ilu, re as _re
    subpath = str(cfg.get("model_subpath") or "").strip().rstrip("/")
    if not subpath:
        return None
    if subpath.startswith(("/", "-")) or ".." in subpath or "//" in subpath:
        raise RuntimeError("Unsafe model_subpath rejected: " + subpath)
    if _ilu.find_spec("huggingface_hub") is None:
        lf.write("[bootstrap] Installing huggingface_hub for subfolder snapshot download...\n")
        lf.flush()
        inst = (
            ["uv", "pip", "install", "--system", "-U", "huggingface_hub"]
            if shutil.which("uv")
            else ["pip", "install", "-qU", "huggingface_hub"]
        )
        subprocess.check_call(inst, stdout=lf, stderr=lf, env=env, shell=False)
    from huggingface_hub import snapshot_download
    safe_repo_dir = _re.sub(r"[^A-Za-z0-9._-]+", "_", cfg["model"])
    local_root = os.path.realpath(os.path.join("/content/models", safe_repo_dir))
    os.makedirs(local_root, exist_ok=True)
    lf.write("[bootstrap] Downloading safetensors subfolder " + cfg["model"] + "/" + subpath + "...\n")
    lf.flush()
    snapshot_download(
        repo_id=cfg["model"],
        allow_patterns=[subpath + "/**"],
        local_dir=local_root,
        token=hf_tok or None,
    )
    local_variant = os.path.realpath(os.path.join(local_root, subpath))
    if not local_variant.startswith(local_root + os.sep) or not os.path.isdir(local_variant):
        raise RuntimeError("Subfolder '" + subpath + "' was not found after downloading from " + cfg["model"])
    has_st = any(name.lower().endswith(".safetensors") for name in os.listdir(local_variant))
    if not has_st:
        raise RuntimeError("Subfolder '" + subpath + "' in " + cfg["model"] + " contains no .safetensors files.")
    if not os.path.isfile(os.path.join(local_variant, "config.json")):
        raise RuntimeError("Subfolder '" + subpath + "' in " + cfg["model"] + " is missing config.json.")
    lf.write("[bootstrap] Safetensors subfolder ready at " + local_variant + "\n")
    lf.flush()
    return local_variant
""".strip()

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
                try:
                    raw_cl = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\\x00", b" ").decode("utf-8", "replace").strip()
                    res["vllm_cmdline"] = raw_cl[:500]
                except Exception:
                    pass
        except Exception:
            pass

    _health_loaded = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as hr:
            if hr.status == 200:
                res["vllm_alive"] = True
                raw_h = hr.read(32768).decode("utf-8", "replace").strip()
                if raw_h.startswith("{"):
                    try:
                        hdata = json.loads(raw_h)
                        if isinstance(hdata, dict) and "loaded" in hdata:
                            _health_loaded = bool(hdata.get("loaded"))
                    except Exception:
                        pass
                if _health_loaded is not False:
                    res["vllm_ready"] = True
    except Exception:
        pass

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
            raw_models = r.read(262144)
            data = json.loads(raw_models.decode("utf-8", "replace"))
            res["vllm_alive"] = True
            if _health_loaded is not False:
                res["vllm_ready"] = True
            res["models"] = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
    except urllib.error.HTTPError as he:
        if he.code in (401, 403):
            res["vllm_alive"] = True
            if _health_loaded is not False:
                res["vllm_ready"] = True
    except Exception:
        pass

    if os.path.exists("/content/vllm.log"):
        with open("/content/vllm.log", "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            res["log_size_bytes"] = sz
            f.seek(max(0, sz - 24000))
            res["log_tail"] = f.read().decode("utf-8", "replace")

    if os.path.exists("/content/polystrata-engine.log"):
        with open("/content/polystrata-engine.log", "rb") as ef:
            ef.seek(0, os.SEEK_END)
            esz = ef.tell()
            res["engine_log_size_bytes"] = esz
            ef.seek(max(0, esz - 12000))
            res["engine_log_tail"] = ef.read().decode("utf-8", "replace")

    try:
        ps_lines = subprocess.check_output(
            ["ps", "-eo", "pid,pcpu,rss,etime,args", "--no-headers"],
            text=True,
            timeout=5,
        ).splitlines()
        proc_needles = (
            "llama-server",
            "llama-bootstrap",
            "polystrata-bootstrap",
            "strata-poly",
            "strata-vision",
            "serve/server.py",
            "strata_tokenizer",
            "vllm serve",
            "vllm.entrypoints",
            "sglang.launch_server",
            "/opt/vllm-venv",
            "/opt/sglang-venv",
            "/opt/polystrata-venv",
            "cmake",
            "nvcc",
            "cc1plus",
            "ninja",
            "git ",
            "git-remote-https",
            "uv ",
            "pip ",
            "huggingface",
        )
        procs = []
        my_pid = os.getpid()
        for raw_ln in ps_lines:
            parts = raw_ln.strip().split(None, 4)
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            ppid = int(parts[0])
            if ppid == my_pid:
                continue
            pcmd = parts[4].strip()
            if any(n in pcmd for n in proc_needles):
                try:
                    cpu_val = round(float(parts[1]), 1)
                except Exception:
                    cpu_val = 0.0
                try:
                    rss_mib = round(int(parts[2]) / 1024.0, 1)
                except Exception:
                    rss_mib = 0.0
                procs.append({
                    "pid": ppid,
                    "cpu_pct": cpu_val,
                    "rss_mib": rss_mib,
                    "elapsed": parts[3],
                    "cmd": pcmd[:260],
                })
                if len(procs) >= 20:
                    break
        res["active_processes"] = procs
    except Exception:
        pass

    try:
        entries = []
        if os.path.isdir("/content"):
            for name in sorted(os.listdir("/content"))[:40]:
                full = os.path.join("/content", name)
                is_dir = os.path.isdir(full)
                size_mib = None
                if not is_dir:
                    try:
                        size_mib = round(os.path.getsize(full) / 1048576.0, 2)
                    except Exception:
                        size_mib = None
                entries.append({"name": name, "type": "dir" if is_dir else "file", "size_mib": size_mib})
        models_dirs = []
        if os.path.isdir("/content/models"):
            for mname in sorted(os.listdir("/content/models"))[:20]:
                mfull = os.path.join("/content/models", mname)
                total_b = 0
                if os.path.isdir(mfull):
                    for dp, _dn, fns in os.walk(mfull):
                        for fn in fns:
                            try:
                                total_b += os.path.getsize(os.path.join(dp, fn))
                            except Exception:
                                pass
                models_dirs.append({"name": mname, "size_gib": round(total_b / 1073741824.0, 2)})
        res["workspace"] = {
            "entries": entries,
            "models": models_dirs,
            "venvs": {
                "vllm": os.path.isfile("/opt/vllm-venv/bin/python"),
                "sglang": os.path.isfile("/opt/sglang-venv/bin/python"),
                "polystrata": os.path.isfile("/opt/polystrata-venv/bin/python"),
            },
        }
    except Exception:
        pass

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
            ".sglang-exec.py",
            "llama-server",
            ".vllm-bootstrap.py",
            ".sglang-bootstrap.py",
            ".llama-bootstrap.py",
            ".polystrata-bootstrap.py",
            "serve/server.py",
            "strata-poly",
            "strata-vision",
            "/opt/sglang-venv",
            "/opt/vllm-venv",
            "/opt/polystrata-venv",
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
    raw_sub = str(cfg.get("model_subpath") or "").strip()
    clean_sub = validate_model_subpath(raw_sub) if raw_sub else ""
    clean_alias = validate_served_model_name(served_name)
    extra_tokens = validate_extra_args("vllm", raw_extra)
    payload = json.dumps(
        {
            "model": clean_model,
            "model_subpath": clean_sub,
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
    return _build_detached_launcher_code(
        payload=payload,
        api_key_env_var="VLLM_API_KEY",
        require_nonempty_api_key=False,
        runner_path="/content/.vllm-bootstrap.py",
        cfg_path="/content/.vllm-bootstrap.json",
        engine_label="vLLM",
        runner_code=_build_vllm_bootstrap_runner(),
    )


def _build_vllm_bootstrap_runner() -> str:
    body = r"""
import json, os, re, shutil, subprocess, sys, traceback, urllib.error, urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

__HELPERS__

def _clear_own_pidfiles():
    me = str(os.getpid())
    for pf in ("/content/vllm.pid", "/content/engine.pid"):
        try:
            if os.path.exists(pf) and open(pf, "r", encoding="utf-8").read().strip() == me:
                os.remove(pf)
        except Exception:
            pass

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as cf:
        cfg = json.load(cf)
    env = os.environ.copy()
    hf_tok = str(env.get("HF_TOKEN", "") or "")
    lf = sys.stdout

    extra_tokens = list(cfg["extra_tokens"])
    has_explicit_quant = "--quantization" in extra_tokens or "--dtype" in extra_tokens
    has_prebaked_quant = has_explicit_quant
    model_subpath = str(cfg.get("model_subpath") or "").strip().rstrip("/")
    cfg_rel_path = (model_subpath + "/config.json") if model_subpath else "config.json"
    is_qwen4 = "qwen4" in cfg["model"].lower()
    try:
        hdrs = {"Authorization": "Bearer " + hf_tok} if hf_tok else {}
        remote_cfg = _fetch_bounded_json(
            "https://huggingface.co/" + cfg["model"] + "/raw/main/" + cfg_rel_path,
            headers=hdrs,
            timeout=12,
            max_bytes=1024 * 1024,
        )
        hdrs = {}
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
                capture_output=True, text=True, timeout=20, shell=False,
            )
            return chk.returncode == 0
        except Exception:
            return False

    vllm_bin = None
    if is_qwen4:
        if os.path.exists(venv_vllm) and _vllm_supports_qwen4(venv_py):
            vllm_bin = venv_vllm
        else:
            lf.write("[bootstrap] Installing vLLM nightly (Qwen4 support) into isolated Python 3.12 venv (/opt/vllm-venv)...\n")
            lf.flush()
            if not shutil.which("uv"):
                subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, env=env, shell=False)
            if not os.path.exists(venv_py):
                subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, env=env, shell=False)
            subprocess.check_call(
                [
                    "uv", "pip", "install", "--python", venv_py, "--prerelease=allow", "-U",
                    "vllm", "tiktoken", "--torch-backend=auto",
                    "--extra-index-url", "https://wheels.vllm.ai/nightly",
                ],
                stdout=lf, stderr=lf, env=env, shell=False,
            )
            vllm_bin = venv_vllm
        env["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"
    else:
        if os.path.exists(venv_vllm):
            vllm_bin = venv_vllm
        elif shutil.which("vllm"):
            vllm_bin = shutil.which("vllm")
        else:
            lf.write("[bootstrap] Installing vLLM into isolated Python 3.12 venv (/opt/vllm-venv)...\n")
            lf.flush()
            if not shutil.which("uv"):
                subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, env=env, shell=False)
            if not os.path.exists(venv_py):
                subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, env=env, shell=False)
            subprocess.check_call(
                ["uv", "pip", "install", "--python", venv_py, "-U", "vllm", "tiktoken"],
                stdout=lf, stderr=lf, env=env, shell=False,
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
        m = re.search(r"(\d+)\.(\d+)", str(raw_text or ""))
        return (int(m.group(1)), int(m.group(2))) if m else None

    def _detect_cuda_ptx_mismatch(py_exe):
        driver_ver = None
        cc_ver = None
        torch_ver = None
        try:
            smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=8, shell=False)
            m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi.stdout or "")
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

    local_variant_dir = _resolve_and_download_safetensors_subpath(cfg, hf_tok, lf, env=env)
    cmd = list(cfg["cmd_argv"])
    if cmd and cmd[0] == "vllm":
        cmd[0] = vllm_bin
    if local_variant_dir and len(cmd) >= 3 and cmd[1] == "serve":
        cmd[2] = local_variant_dir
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
                + " on " + cc_label + "; setting --mm-encoder-attn-backend TORCH_SDPA to avoid FA2 PTX mismatch.\n"
            )
        if not is_qwen4 and "--attention-backend" not in cmd:
            cmd.extend(["--attention-backend", "TRITON_ATTN"])
            ptx_mismatch_notes.append(
                "[bootstrap] Detected host driver CUDA " + drv_label + " < vLLM wheel CUDA " + whl_label
                + " on " + cc_label + "; setting --attention-backend TRITON_ATTN to avoid FA2 PTX mismatch.\n"
            )

    for note in ptx_mismatch_notes:
        lf.write(note)
    lf.write("[bootstrap] Launching vllm alias=" + cfg["served_name"] + " seqs=" + str(cfg["max_num_seqs"]) + ": " + " ".join(cmd) + "\n")
    lf.flush()
    os.execvpe(cmd[0], cmd, env)

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        sys.stderr.write("[bootstrap] FATAL vLLM bootstrap error: " + str(exc) + "\n")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        _clear_own_pidfiles()
        raise SystemExit(1)
""".strip()
    return body.replace("__HELPERS__", _REMOTE_SAFE_JSON_FETCH_HELPER + "\n\n" + _REMOTE_HF_SAFETENSORS_SUBPATH_HELPER)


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
    raw_sub = str(cfg.get("model_subpath") or "").strip()
    clean_sub = validate_model_subpath(raw_sub) if raw_sub else ""
    clean_alias = validate_served_model_name(served_name)
    payload = json.dumps(
        {
            "model": clean_model,
            "model_subpath": clean_sub,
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
    return _build_detached_launcher_code(
        payload=payload,
        api_key_env_var="SGLANG_API_KEY",
        require_nonempty_api_key=False,
        runner_path="/content/.sglang-bootstrap.py",
        cfg_path="/content/.sglang-bootstrap.json",
        engine_label="SGLang",
        runner_code=_build_sglang_bootstrap_runner(),
    )


def _build_sglang_bootstrap_runner() -> str:
    body = r"""
import json, os, shutil, subprocess, sys, traceback, urllib.error, urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

__HELPERS__

def _clear_own_pidfiles():
    me = str(os.getpid())
    for pf in ("/content/vllm.pid", "/content/engine.pid"):
        try:
            if os.path.exists(pf) and open(pf, "r", encoding="utf-8").read().strip() == me:
                os.remove(pf)
        except Exception:
            pass

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as cf:
        cfg = json.load(cf)
    env = os.environ.copy()
    hf_tok = str(env.get("HF_TOKEN", "") or "")
    lf = sys.stdout

    model_subpath = str(cfg.get("model_subpath") or "").strip().rstrip("/")
    cfg_rel_path = (model_subpath + "/config.json") if model_subpath else "config.json"
    is_qwen4 = "qwen4" in cfg["model"].lower()
    try:
        hdrs = {"Authorization": "Bearer " + hf_tok} if hf_tok else {}
        remote_cfg = _fetch_bounded_json(
            "https://huggingface.co/" + cfg["model"] + "/raw/main/" + cfg_rel_path,
            headers=hdrs,
            timeout=12,
            max_bytes=1024 * 1024,
        )
        hdrs = {}
        if isinstance(remote_cfg, dict):
            archs = remote_cfg.get("architectures") or []
            mtype = str(remote_cfg.get("model_type") or "").lower()
            if mtype.startswith("qwen4") or any("qwen4" in str(a).lower() for a in archs):
                is_qwen4 = True
    except Exception:
        pass

    venv_dir = "/opt/sglang-venv"
    venv_py = venv_dir + "/bin/python"
    venv_bin_dir = venv_dir + "/bin"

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
        lf.write("[bootstrap] Installing SGLang into isolated Python 3.12 venv (/opt/sglang-venv)...\n")
        lf.flush()
        if not shutil.which("uv"):
            subprocess.check_call(["pip", "install", "-qU", "uv"], stdout=lf, stderr=lf, env=env, shell=False)
        if not os.path.exists(venv_py):
            subprocess.check_call(["uv", "venv", "--python", "3.12", venv_dir], stdout=lf, stderr=lf, env=env, shell=False)
        subprocess.check_call(
            ["uv", "pip", "install", "--python", venv_py, "--prerelease=allow", "-U", "sglang[all]", "tiktoken", "ninja"],
            stdout=lf, stderr=lf, env=env, shell=False,
        )

    if is_qwen4 and not _sglang_has_qwen4(venv_py):
        pinned_sha = str(cfg["qwen4_commit"])
        lf.write("[bootstrap] Applying pinned SGLang Qwen4 overlay (commit " + pinned_sha[:12] + ")...\n")
        lf.flush()
        q4_repo = "/opt/sglang-qwen4"
        if not os.path.isdir(q4_repo + "/.git"):
            os.makedirs(q4_repo, exist_ok=True)
            subprocess.check_call(["git", "init", q4_repo], stdout=lf, stderr=lf, env=env, shell=False)
            subprocess.check_call(
                ["git", "-C", q4_repo, "remote", "add", "origin", "https://github.com/sgl-project/sglang.git"],
                stdout=lf, stderr=lf, env=env, shell=False,
            )
        subprocess.check_call(
            ["git", "-C", q4_repo, "fetch", "--depth", "1", "origin", pinned_sha],
            stdout=lf, stderr=lf, env=env, shell=False,
        )
        fetched_sha = subprocess.check_output(
            ["git", "-C", q4_repo, "rev-parse", "FETCH_HEAD"],
            text=True, shell=False,
        ).strip()
        if fetched_sha != pinned_sha:
            raise RuntimeError("SGLang Qwen4 commit verification failed: " + fetched_sha)
        subprocess.check_call(
            ["git", "-C", q4_repo, "checkout", "--detach", pinned_sha],
            stdout=lf, stderr=lf, env=env, shell=False,
        )
        subprocess.check_call(
            ["uv", "pip", "install", "--python", venv_py, "--no-deps", "--no-build-isolation", "-e", q4_repo + "/python"],
            stdout=lf, stderr=lf, env=env, shell=False,
        )

    # Expose venv executables (notably ninja for FlashInfer JIT) and CUDA toolkit on PATH
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for extra_bin in ("/usr/local/cuda/bin", venv_bin_dir):
        if extra_bin and os.path.isdir(extra_bin) and extra_bin not in path_parts:
            path_parts.insert(0, extra_bin)
    env["PATH"] = os.pathsep.join(path_parts)
    if not env.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda"):
        env["CUDA_HOME"] = "/usr/local/cuda"

    local_variant_dir = _resolve_and_download_safetensors_subpath(cfg, hf_tok, lf, env=env)
    safe_cmd = list(cfg["cmd_argv"])
    if safe_cmd and safe_cmd[0] == "python3":
        safe_cmd[0] = venv_py
    if local_variant_dir and "--model-path" in safe_cmd:
        mp_idx = safe_cmd.index("--model-path")
        if mp_idx + 1 < len(safe_cmd):
            safe_cmd[mp_idx + 1] = local_variant_dir

    # SGLang 1.0+ replaced --disable-cuda-graph with separate decode/prefill flags
    if "--disable-cuda-graph" in safe_cmd:
        try:
            chk = subprocess.run(
                [venv_py, "-c", "import importlib.metadata as m, re; hit = re.match(r'(\\d+)', m.version('sglang')); raise SystemExit(0 if (hit and int(hit.group(1)) >= 1) else 1)"],
                capture_output=True, text=True, env=env, timeout=20, shell=False,
            )
            if chk.returncode == 0:
                translated = []
                for tok in safe_cmd:
                    if tok == "--disable-cuda-graph":
                        if "--disable-decode-cuda-graph" not in translated and "--disable-decode-cuda-graph" not in safe_cmd:
                            translated.append("--disable-decode-cuda-graph")
                        if "--disable-prefill-cuda-graph" not in translated and "--disable-prefill-cuda-graph" not in safe_cmd:
                            translated.append("--disable-prefill-cuda-graph")
                    else:
                        translated.append(tok)
                safe_cmd = translated
                lf.write("[bootstrap] Translated legacy --disable-cuda-graph to --disable-decode-cuda-graph --disable-prefill-cuda-graph for SGLang 1.0+.\n")
        except Exception:
            pass

    # SGLang 1.0 does not auto-read SGLANG_API_KEY into server_args.api_key; load it in-process
    # from the environment so bearer auth is enforced without placing the secret in /proc/pid/cmdline or on disk.
    if len(safe_cmd) >= 3 and safe_cmd[1:3] == ["-m", "sglang.launch_server"] and (env.get("SGLANG_API_KEY") or "").strip():
        exec_wrapper = "/content/.sglang-exec.py"
        wrapper_src = (
            "import os, sys\n"
            "import sglang.launch_server as _ls\n"
            "from sglang.srt.server_args import prepare_server_args\n"
            "from sglang.srt.utils import kill_process_tree\n"
            "from sglang.srt.utils.log_utils import suppress_noisy_warnings\n"
            "if __name__ == '__main__':\n"
            "    suppress_noisy_warnings()\n"
            "    if hasattr(_ls, 'load_plugins'):\n"
            "        _ls.load_plugins()\n"
            "    _args = prepare_server_args(sys.argv[1:])\n"
            "    _k = (os.environ.get('SGLANG_API_KEY') or '').strip()\n"
            "    if _k and not getattr(_args, 'api_key', None):\n"
            "        _args.api_key = _k\n"
            "    del _k\n"
            "    try:\n"
            "        _ls.run_server(_args)\n"
            "    finally:\n"
            "        kill_process_tree(os.getpid(), include_parent=False)\n"
        )
        tmp_wrap = exec_wrapper + ".tmp"
        fd_w = os.open(tmp_wrap, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
        with os.fdopen(fd_w, "w", encoding="utf-8") as wf:
            wf.write(wrapper_src)
        os.replace(tmp_wrap, exec_wrapper)
        exec_cmd = [safe_cmd[0], exec_wrapper] + safe_cmd[3:]
    else:
        exec_cmd = safe_cmd

    lf.write("[bootstrap] Launching sglang alias=" + cfg["served_name"] + " seqs=" + str(cfg["max_num_seqs"]) + ": " + " ".join(safe_cmd) + "\n")
    lf.flush()
    os.execvpe(exec_cmd[0], exec_cmd, env)

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        sys.stderr.write("[bootstrap] FATAL SGLang bootstrap error: " + str(exc) + "\n")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        _clear_own_pidfiles()
        raise SystemExit(1)
""".strip()
    return body.replace("__HELPERS__", _REMOTE_SAFE_JSON_FETCH_HELPER + "\n\n" + _REMOTE_HF_SAFETENSORS_SUBPATH_HELPER)

def _build_detached_launcher_code(
    *,
    payload: str,
    api_key_env_var: str,
    require_nonempty_api_key: bool,
    runner_path: str,
    cfg_path: str,
    engine_label: str,
    runner_code: str,
) -> str:
    """Wrap a standalone bootstrap runner so ``colab exec`` detaches and returns in <1s.

    Secrets (``hf_token`` and ``vllm_api_key``) are popped out of ``cfg`` into the
    child subprocess environment only and are never written to ``cfg_path`` or
    ``runner_path`` on disk.
    """
    if '"""' in runner_code:
        raise ValueError("Detached runner source must not contain triple double-quotes.")
    if require_nonempty_api_key:
        key_setup = (
            f'    env.pop("{api_key_env_var}", None)\n'
            f'    if _vllm_key.strip():\n'
            f'        env["{api_key_env_var}"] = _vllm_key.strip()'
        )
    else:
        key_setup = (
            f'    if _vllm_key:\n'
            f'        env["{api_key_env_var}"] = _vllm_key'
        )
    return (
        "import json, os, signal, subprocess, sys, time\n\n"
        f"cfg = json.loads({payload!r})\n"
        "env = None\n"
        "cmd = []\n"
        '_hf_tok = ""\n'
        '_vllm_key = ""\n\n'
        f"{_REMOTE_PID_HELPERS}\n\n"
        f"{_REMOTE_KILL_HELPER}\n\n"
        f"{_REMOTE_LOG_ROTATE_HELPER}\n\n"
        f'_RUNNER_CODE = r"""\n{runner_code}\n"""\n\n'
        "try:\n"
        f"{_REMOTE_PREFLIGHT_RESTART}\n\n"
        '    _hf_tok = str(cfg.pop("hf_token", "") or "")\n'
        '    _vllm_key = str(cfg.pop("vllm_api_key", "") or "")\n'
        "    env = os.environ.copy()\n"
        '    env["PYTHONUNBUFFERED"] = "1"\n'
        '    env.setdefault("TQDM_MININTERVAL", "1")\n'
        '    env.setdefault("UV_HTTP_TIMEOUT", "60")\n'
        '    env.setdefault("UV_HTTP_RETRIES", "5")\n'
        '    env.setdefault("UV_CONCURRENT_DOWNLOADS", "2")\n'
        "    if _hf_tok:\n"
        '        env["HF_TOKEN"] = _hf_tok\n'
        f"{key_setup}\n\n"
        f"    cfg_path = {cfg_path!r}\n"
        f"    runner_path = {runner_path!r}\n"
        "    tmp_cfg = cfg_path + '.tmp'\n"
        "    fd_cfg = os.open(tmp_cfg, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        '    with os.fdopen(fd_cfg, "w", encoding="utf-8") as cf:\n'
        "        json.dump(cfg, cf)\n"
        "    os.replace(tmp_cfg, cfg_path)\n\n"
        "    tmp_run = runner_path + '.tmp'\n"
        "    fd_run = os.open(tmp_run, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)\n"
        '    with os.fdopen(fd_run, "w", encoding="utf-8") as rf:\n'
        "        rf.write(_RUNNER_CODE)\n"
        "    os.replace(tmp_run, runner_path)\n\n"
        "    cmd = [sys.executable, runner_path, cfg_path]\n"
        '    with open("/content/vllm.log", "a", encoding="utf-8") as lf:\n'
        f'        lf.write("[bootstrap] Spawned detached {engine_label} runner; streaming live progress below...\\n")\n'
        "        lf.flush()\n"
        '        proc = subprocess.Popen(cmd, cwd="/content", stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, env=env, start_new_session=True, shell=False)\n'
        '        open("/content/vllm.pid", "w", encoding="utf-8").write(str(proc.pid))\n'
        '        open("/content/engine.pid", "w", encoding="utf-8").write(str(proc.pid))\n'
        '        print("LAUNCHED_PID:" + str(proc.pid))\n'
        "finally:\n"
        "    if isinstance(cfg, dict):\n"
        '        cfg.pop("hf_token", None)\n'
        '        cfg.pop("vllm_api_key", None)\n'
        "    if isinstance(env, dict):\n"
        '        env.pop("HF_TOKEN", None)\n'
        f'        env.pop("{api_key_env_var}", None)\n'
        '        env.pop("VLLM_API_KEY", None)\n'
        "    cmd = []\n"
        '    _hf_tok = ""\n'
        '    _vllm_key = ""\n'
        "    del cfg, env, _hf_tok, _vllm_key, cmd\n"
    ).strip()


def _build_llama_bootstrap_runner() -> str:
    body = r"""
import hashlib, hmac, importlib.util, json, os, re, shutil, stat, subprocess, sys, tarfile, traceback, urllib.request, zipfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

__HELPERS__

def _clear_own_pidfiles():
    me = str(os.getpid())
    for pf in ("/content/vllm.pid", "/content/engine.pid"):
        try:
            if os.path.exists(pf) and open(pf, "r", encoding="utf-8").read().strip() == me:
                os.remove(pf)
        except Exception:
            pass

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

def main():
    lf = sys.stdout
    cfg = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
    env = os.environ.copy()
    hf_tok = str(env.get("HF_TOKEN") or "")

    llama_bin = _find_llama_server()
    if not llama_bin:
        pinned_tag = str(cfg["llama_tag"])
        pinned_commit = str(cfg["llama_commit"])
        lf.write("[bootstrap] Installing pinned llama-server (llama.cpp " + pinned_tag + ") on Colab runtime...\n")
        lf.flush()
        installed_prebuilt = False
        try:
            chosen_items = list(cfg["llama_assets"])
            if chosen_items:
                shutil.rmtree("/content/llama-bin", ignore_errors=True)
                os.makedirs("/content/llama-bin", exist_ok=True)
                for idx, (aname, aurl, expected_sha256) in enumerate(chosen_items):
                    arch_path = "/content/llama-bin/release_" + str(idx) + (".tar.gz" if aname.endswith(".tar.gz") else ".zip")
                    lf.write("[bootstrap] Downloading pinned llama.cpp release (" + pinned_tag + "): " + aname + "\n")
                    lf.flush()
                    _download_verified_archive(
                        aurl,
                        "https://github.com/ggml-org/llama.cpp/releases/download/" + pinned_tag + "/",
                        expected_sha256,
                        arch_path,
                        "/content/llama-bin",
                    )
                llama_bin = _find_llama_server()
                if llama_bin:
                    test_env = env.copy()
                    test_env["LD_LIBRARY_PATH"] = _collect_llama_ld_path(test_env, llama_bin)
                    chk = subprocess.run([llama_bin, "--list-devices"], env=test_env, capture_output=True, text=True, timeout=20, shell=False)
                    chk_out = (chk.stdout + "\n" + chk.stderr).strip()
                    if chk.returncode != 0 or "cuda" not in chk_out.lower():
                        lf.write("[bootstrap] Prebuilt llama-server CUDA check failed (" + chk_out[:200] + "); falling back to pinned CUDA source build...\n")
                        lf.flush()
                        shutil.rmtree("/content/llama-bin", ignore_errors=True)
                        llama_bin = None
                installed_prebuilt = bool(llama_bin)
        except Exception as exc:
            lf.write("[bootstrap] Prebuilt llama-server download/verify failed (" + str(exc) + "); building pinned CUDA binary...\n")
            lf.flush()
            shutil.rmtree("/content/llama-bin", ignore_errors=True)

        if not installed_prebuilt:
            src_repo = "/content/llama.cpp"
            lf.write("[bootstrap] Cloning ggml-org/llama.cpp commit " + pinned_commit[:12] + "...\n")
            lf.flush()
            _git_checkout_pinned("https://github.com/ggml-org/llama.cpp.git", src_repo, pinned_commit, lf)
            lf.write("[bootstrap] Compiling llama-server with CUDA (native arch)...\n")
            lf.flush()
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
    else:
        lf.write("[bootstrap] Reusing cached llama-server at " + llama_bin + "\n")
        lf.flush()

    env["LD_LIBRARY_PATH"] = _collect_llama_ld_path(env, llama_bin)

    if importlib.util.find_spec("huggingface_hub") is None:
        lf.write("[bootstrap] Installing huggingface_hub...\n")
        lf.flush()
        installer = (
            ["uv", "pip", "install", "--system", "-U", "huggingface_hub"]
            if shutil.which("uv")
            else ["pip", "install", "-qU", "huggingface_hub"]
        )
        subprocess.check_call(installer, stdout=lf, stderr=lf, shell=False)

    _resolved_gguf_file, local_gguf_path = _resolve_and_download_gguf(cfg, hf_tok, lf)
    lf.write("[bootstrap] GGUF ready at " + local_gguf_path + "\n")
    lf.flush()

    local_mmproj_path = None
    if cfg.get("enable_vision"):
        _resolved_mmproj, local_mmproj_path = _resolve_and_download_mmproj(cfg, _resolved_gguf_file, hf_tok, lf)
        if local_mmproj_path:
            lf.write("[bootstrap] Vision projector ready at " + local_mmproj_path + "\n")
            lf.flush()

    safe_cmd = list(cfg["cmd_argv"])
    if safe_cmd and safe_cmd[0] == "llama-server":
        safe_cmd[0] = llama_bin
    placeholder = str(cfg["local_model_placeholder"])
    safe_cmd = [local_gguf_path if tok == placeholder else tok for tok in safe_cmd]
    if local_mmproj_path:
        safe_cmd.extend(["--mmproj", local_mmproj_path])
        vram_mib = _gpu_min_vram_mib()
        if 0 < vram_mib < 20000 and "--no-mmproj-offload" not in safe_cmd:
            try:
                hp = subprocess.run([llama_bin, "--help"], env=env, capture_output=True, text=True, timeout=15, shell=False)
                if "--no-mmproj-offload" in (hp.stdout + "\n" + hp.stderr):
                    safe_cmd.append("--no-mmproj-offload")
                    lf.write("[bootstrap] Low-VRAM GPU (" + str(vram_mib) + " MiB); keeping llama.cpp mmproj encoder on CPU (--no-mmproj-offload).\n")
                    lf.flush()
            except Exception:
                pass

    lf.write("[bootstrap] Launching llama-server alias=" + cfg["served_name"] + " parallel=" + str(cfg["max_num_seqs"]) + ": " + " ".join(safe_cmd) + "\n")
    lf.flush()
    os.execvpe(safe_cmd[0], safe_cmd, env)

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        sys.stderr.write("[bootstrap] FATAL llama-server bootstrap error: " + str(exc) + "\n")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        _clear_own_pidfiles()
        raise SystemExit(1)
""".strip()
    helpers = "\n\n".join((_REMOTE_SAFE_ARCHIVE_HELPER, _REMOTE_GIT_CHECKOUT_HELPER, _REMOTE_HF_GGUF_DOWNLOAD_HELPER))
    return body.replace("__HELPERS__", helpers)


def _build_polystrata_bootstrap_runner() -> str:
    body = r"""
import hashlib, hmac, importlib.util, json, os, pathlib, re, shutil, stat, subprocess, sys, tarfile, traceback, urllib.request, zipfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

__HELPERS__

def _clear_own_pidfiles():
    me = str(os.getpid())
    for pf in ("/content/vllm.pid", "/content/engine.pid"):
        try:
            if os.path.exists(pf) and open(pf, "r", encoding="utf-8").read().strip() == me:
                os.remove(pf)
        except Exception:
            pass

def _find_strata_binary(name, bin_root, src_repo, extra_build_dir=None):
    candidates = [
        os.path.join(bin_root, name),
        os.path.join(src_repo, "build", "bin", name),
        os.path.join(src_repo, "build", name),
    ]
    if extra_build_dir:
        candidates.extend([
            os.path.join(extra_build_dir, "bin", name),
            os.path.join(extra_build_dir, name),
        ])
    candidates.append(shutil.which(name))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            os.chmod(candidate, os.stat(candidate).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            return candidate
    roots = [bin_root, os.path.join(src_repo, "build")]
    if extra_build_dir:
        roots.append(extra_build_dir)
    for root_dir in roots:
        if os.path.isdir(root_dir):
            for dp, _dn, fns in os.walk(root_dir):
                if name in fns:
                    p = os.path.join(dp, name)
                    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                    return p
    return None

def _find_strata_poly(bin_root, src_repo):
    return _find_strata_binary("strata-poly", bin_root, src_repo)

def _ensure_strata_vision(bin_root, src_repo, use_gpu, lf):
    vbuild = os.path.join(src_repo, "build-vision-poly")
    vbin = _find_strata_binary("strata-vision", bin_root, src_repo, extra_build_dir=vbuild)
    if vbin:
        lf.write("[bootstrap] Reusing strata-vision binary at " + vbin + "\n")
        lf.flush()
        return vbin
    vsrc = None
    for cand in (
        os.path.join(src_repo, "terminal", "tools", "vision"),
        os.path.join(src_repo, "tools", "vision"),
    ):
        if os.path.isfile(os.path.join(cand, "CMakeLists.txt")):
            vsrc = cand
            break
    if not vsrc:
        raise RuntimeError("PolyStrata strata-vision source folder was not found in " + src_repo)
    mode_label = "CUDA GPU" if use_gpu else "CPU (0 MiB VRAM)"
    lf.write("[bootstrap] Compiling PolyStrata strata-vision for " + mode_label + "...\n")
    lf.flush()
    cmake_args = [
        "cmake",
        "-S",
        vsrc,
        "-B",
        vbuild,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_VISION_CUDA=" + ("ON" if use_gpu else "OFF"),
        "-DSTRATA_PORTABLE=OFF",
    ]
    if use_gpu:
        cmake_args.append("-DCMAKE_CUDA_ARCHITECTURES=native")
    subprocess.check_call(cmake_args, stdout=lf, stderr=lf, shell=False)
    subprocess.check_call(
        ["cmake", "--build", vbuild, "--target", "strata-vision", "-j"],
        stdout=lf,
        stderr=lf,
        shell=False,
    )
    vbin = _find_strata_binary("strata-vision", bin_root, src_repo, extra_build_dir=vbuild)
    if not vbin:
        raise RuntimeError("Failed to compile or locate strata-vision binary.")
    return vbin

def _collect_poly_lib_dirs(base_env, strata_bin, bin_root):
    dirs = []
    if strata_bin:
        dirs.append(os.path.dirname(os.path.realpath(strata_bin)))
    for root_dir in ("/opt/polystrata-venv", bin_root):
        if os.path.isdir(root_dir):
            for dp, _dn, fns in os.walk(root_dir):
                if any(".so" in fn for fn in fns) and dp not in dirs:
                    dirs.append(dp)
    dirs.append("/usr/local/cuda/lib64")
    existing = base_env.get("LD_LIBRARY_PATH", "")
    if existing:
        dirs.extend(p for p in existing.split(":") if p and p not in dirs)
    return [p for p in dirs if p and os.path.isdir(p)]

def _gpu_compute_caps():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=10,
            shell=False,
        )
        caps = []
        for raw in out.splitlines():
            txt = raw.strip()
            if not txt:
                continue
            parts = txt.split(".")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                caps.append(int(parts[0]) * 10 + int(parts[1]))
        return caps
    except Exception:
        return []

def main():
    lf = sys.stdout
    cfg = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
    env = os.environ.copy()
    hf_tok = str(env.get("HF_TOKEN") or "")

    venv_py = "/opt/polystrata-venv/bin/python"
    src_repo = "/content/polystrata-src"
    bin_root = "/content/polystrata-bin"
    pinned_commit = str(cfg["polystrata_commit"])

    lf.write("[bootstrap] Syncing PolyStrata runtime wrapper (commit " + pinned_commit[:12] + ")...\n")
    lf.flush()
    _git_checkout_pinned(
        "https://github.com/simplexai-labs/PolyStrata.git",
        src_repo,
        pinned_commit,
        lf,
    )

    if not os.path.isfile(venv_py):
        lf.write("[bootstrap] Creating /opt/polystrata-venv and installing Python + CUDA 13.0 runtime wheels...\n")
        lf.flush()
        req_file = os.path.join(src_repo, "terminal", "requirements.txt")
        if shutil.which("uv"):
            subprocess.check_call(["uv", "venv", "/opt/polystrata-venv"], stdout=lf, stderr=lf, shell=False)
            uv_args = ["uv", "pip", "install", "--python", venv_py]
            if os.path.isfile(req_file):
                uv_args.extend(["-r", req_file])
            uv_args.extend(["huggingface_hub", "nvidia-cublas==13.0.2.14", "nvidia-cuda-runtime==13.0.96"])
            subprocess.check_call(uv_args, stdout=lf, stderr=lf, shell=False)
        else:
            subprocess.check_call([sys.executable, "-m", "venv", "/opt/polystrata-venv"], stdout=lf, stderr=lf, shell=False)
            pip_args = [venv_py, "-m", "pip", "install", "-q"]
            if os.path.isfile(req_file):
                pip_args.extend(["-r", req_file])
            pip_args.extend(["huggingface_hub", "nvidia-cublas==13.0.2.14", "nvidia-cuda-runtime==13.0.96"])
            subprocess.check_call(pip_args, stdout=lf, stderr=lf, shell=False)
    else:
        lf.write("[bootstrap] Reusing cached /opt/polystrata-venv\n")
        lf.flush()

    strata_bin = _find_strata_poly(bin_root, src_repo)
    if not strata_bin:
        pinned_tag = str(cfg["polystrata_tag"])
        aname, aurl, expected_sha256 = cfg["polystrata_asset"]
        lf.write("[bootstrap] Downloading pinned PolyStrata (" + pinned_tag + ") prebuilt archive: " + aname + "\n")
        lf.flush()
        installed_prebuilt = False
        try:
            shutil.rmtree(bin_root, ignore_errors=True)
            os.makedirs(bin_root, exist_ok=True)
            arch_path = os.path.join(bin_root, "release.tar.gz")
            _download_verified_archive(
                aurl,
                "https://github.com/simplexai-labs/PolyStrata/releases/download/" + pinned_tag + "/",
                expected_sha256,
                arch_path,
                bin_root,
            )
            strata_bin = _find_strata_poly(bin_root, src_repo)
            if strata_bin:
                build_json_path = os.path.join(os.path.dirname(os.path.realpath(strata_bin)), "BUILD.json")
                caps = _gpu_compute_caps()
                if caps and os.path.isfile(build_json_path):
                    try:
                        bmeta = json.loads(open(build_json_path, "r", encoding="utf-8").read())
                        archs = [int(x) for x in (bmeta.get("archs") or [])]
                        lf.write("[bootstrap] GPU compute_cap=" + str(caps) + ", prebuilt archs=" + str(archs) + "\n")
                        lf.flush()
                        if archs and not all(cc in archs for cc in caps):
                            raise RuntimeError(
                                "Prebuilt strata-poly targets CUDA archs " + str(archs) + ", GPU has " + str(caps)
                            )
                    except ValueError:
                        pass
                test_env = env.copy()
                lib_dirs = _collect_poly_lib_dirs(test_env, strata_bin, bin_root)
                test_env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
                chk = subprocess.run([strata_bin, "--help"], env=test_env, capture_output=True, text=True, timeout=20, shell=False)
                if chk.returncode != 0:
                    chk_out = (chk.stdout + "\n" + chk.stderr).strip()
                    raise RuntimeError("strata-poly preflight failed: " + chk_out[:220])
                lf.write("[bootstrap] Prebuilt strata-poly verified at " + strata_bin + "\n")
                lf.flush()
                installed_prebuilt = True
        except Exception as exc:
            lf.write("[bootstrap] Prebuilt strata-poly unusable (" + str(exc) + "); building native CUDA binary from pinned source...\n")
            lf.flush()
            shutil.rmtree(bin_root, ignore_errors=True)
            strata_bin = None

        if not installed_prebuilt:
            engine_src = os.path.join(src_repo, "engine")
            build_dir = os.path.join(src_repo, "build")
            subprocess.check_call(
                [
                    "cmake",
                    "-S",
                    engine_src,
                    "-B",
                    build_dir,
                    "-DSTRATA_ENABLE_CUDA=ON",
                    "-DSTRATA_BUILD_POLY=ON",
                    "-DSTRATA_BUILD_TESTS=OFF",
                    "-DCMAKE_CUDA_ARCHITECTURES=native",
                ],
                stdout=lf,
                stderr=lf,
                shell=False,
            )
            subprocess.check_call(
                ["cmake", "--build", build_dir, "--target", "strata-poly", "-j"],
                stdout=lf,
                stderr=lf,
                shell=False,
            )
            strata_bin = _find_strata_poly(bin_root, src_repo)
        if not strata_bin:
            raise RuntimeError("Failed to install or locate strata-poly binary.")
    else:
        lf.write("[bootstrap] Reusing cached strata-poly binary at " + strata_bin + "\n")
        lf.flush()

    if importlib.util.find_spec("huggingface_hub") is None:
        lf.write("[bootstrap] Installing huggingface_hub into system python for weight download...\n")
        lf.flush()
        installer = (
            ["uv", "pip", "install", "--system", "-U", "huggingface_hub"]
            if shutil.which("uv")
            else ["pip", "install", "-qU", "huggingface_hub"]
        )
        subprocess.check_call(installer, stdout=lf, stderr=lf, shell=False)

    _resolved_gguf_file, local_gguf_path = _resolve_and_download_gguf(cfg, hf_tok, lf)
    lf.write("[bootstrap] GGUF ready at " + local_gguf_path + "\n")
    lf.flush()

    tools_dir = os.path.join(src_repo, "terminal", "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from gguf_reader import GGUFFile

    gguf_arch = str(GGUFFile(pathlib.Path(local_gguf_path)).metadata.get("general.architecture") or "").strip().lower()
    supported_archs = set(str(x).lower() for x in cfg["supported_archs"])
    lf.write("[bootstrap] Detected GGUF general.architecture=" + (gguf_arch or "unknown") + "\n")
    lf.flush()
    if gguf_arch not in supported_archs:
        raise RuntimeError(
            "PolyStrata does not support GGUF architecture '"
            + (gguf_arch or "unknown")
            + "' (supported: "
            + ", ".join(sorted(supported_archs))
            + "). Switch to llama.cpp for standard GGUF checkpoints."
        )

    model_key_hash = hashlib.sha256((cfg["model"] + "::" + local_gguf_path).encode("utf-8")).hexdigest()[:12]
    tok_root = "/content/polystrata-tok-" + model_key_hash
    tok_nested = os.path.join(tok_root, "tokenizer")
    if not os.path.isfile(os.path.join(tok_nested, "vocab.json")) and not os.path.isfile(os.path.join(tok_root, "vocab.json")):
        os.makedirs(tok_root, exist_ok=True)
        lf.write("[bootstrap] Extracting tokenizer pack from GGUF metadata...\n")
        lf.flush()
        subprocess.check_call(
            [venv_py, os.path.join(tools_dir, "strata_tokenizer.py"), "--gguf", local_gguf_path, "--out", tok_root],
            stdout=lf,
            stderr=lf,
            shell=False,
        )
    if os.path.isfile(os.path.join(tok_nested, "vocab.json")):
        tok_dir = tok_nested
    elif os.path.isfile(os.path.join(tok_root, "vocab.json")):
        tok_dir = tok_root
    else:
        raise RuntimeError("Tokenizer extraction completed without vocab.json under " + tok_root)

    raw_argv = list(cfg["cmd_argv"])
    extra_engine_args = []
    i = 1
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok in ("--hf-repo", "--hf-file", "--alias", "--max-context", "--ctx-size", "--parallel", "--batch", "--slots"):
            i += 2
            continue
        extra_engine_args.append(tok)
        i += 1

    lib_dirs = _collect_poly_lib_dirs(env, strata_bin, bin_root)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    os.makedirs("/content/polystrata-run", exist_ok=True)
    config_path = "/content/strata-active.json"
    active_cfg = {
        "exe": strata_bin,
        "args": ["--model", local_gguf_path, "--max-context", str(cfg["max_model_len"]), *extra_engine_args],
        "cwd": "/content/polystrata-run",
        "tokenizer": tok_dir,
        "model_name": cfg["served_name"],
        "display_name": cfg["served_name"],
        "arch": gguf_arch,
        "log": "/content/polystrata-engine.log",
        "lib_dirs": lib_dirs,
        "parallel": int(cfg["max_num_seqs"]),
    }
    if cfg.get("enable_vision"):
        _resolved_mmproj, local_mmproj_path = _resolve_and_download_mmproj(cfg, _resolved_gguf_file, hf_tok, lf)
        if local_mmproj_path:
            vram_mib = _gpu_min_vram_mib()
            use_gpu_vision = vram_mib >= 20000
            vision_bin = _ensure_strata_vision(bin_root, src_repo, use_gpu_vision, lf)
            vision_cfg = {
                "exe": vision_bin,
                "mmproj": local_mmproj_path,
                "model": local_gguf_path,
                "gpu": use_gpu_vision,
                "max_tokens": 1024 if use_gpu_vision else 300,
            }
            if not use_gpu_vision:
                vision_cfg["threads"] = max(1, (os.cpu_count() or 4) // 2)
            active_cfg["vision"] = vision_cfg
            lf.write(
                "[bootstrap] PolyStrata vision enabled ("
                + ("GPU, max_tokens=1024" if use_gpu_vision else "CPU, max_tokens=300")
                + ") using "
                + os.path.basename(local_mmproj_path)
                + "\n"
            )
            lf.flush()
    with open(config_path, "w", encoding="utf-8") as cf:
        json.dump(active_cfg, cf, indent=2)

    serve_py = os.path.join(src_repo, "terminal", "serve", "server.py")
    safe_cmd = [
        venv_py,
        serve_py,
        "--engine",
        "strata",
        "--config",
        config_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--parallel",
        str(cfg["max_num_seqs"]),
    ]
    lf.write(
        "[bootstrap] Launching PolyStrata (strata-poly) alias="
        + cfg["served_name"]
        + " arch="
        + gguf_arch
        + " parallel="
        + str(cfg["max_num_seqs"])
        + ": "
        + " ".join(safe_cmd)
        + "\n"
    )
    lf.flush()
    os.execvpe(safe_cmd[0], safe_cmd, env)

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        sys.stderr.write("[bootstrap] FATAL PolyStrata bootstrap error: " + str(exc) + "\n")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        _clear_own_pidfiles()
        raise SystemExit(1)
""".strip()
    helpers = "\n\n".join((_REMOTE_SAFE_ARCHIVE_HELPER, _REMOTE_GIT_CHECKOUT_HELPER, _REMOTE_HF_GGUF_DOWNLOAD_HELPER))
    return body.replace("__HELPERS__", helpers)


def _validate_optional_mmproj(cfg: dict[str, Any]) -> str:
    raw_mp = str(cfg.get("mmproj_file") or "").strip()
    if not raw_mp:
        return ""
    clean_mp = validate_gguf_file(raw_mp)
    if "mmproj" not in clean_mp.rsplit("/", 1)[-1].lower():
        raise ValueError("mmproj_file must reference a valid mmproj .gguf file.")
    return clean_mp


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
    raw_sub = str(cfg.get("model_subpath") or "").strip()
    clean_sub = validate_model_subpath(raw_sub) if raw_sub else ""
    clean_alias = validate_served_model_name(served_name)
    payload = json.dumps(
        {
            "model": clean_model,
            "model_subpath": clean_sub,
            "gguf_file": clean_gguf,
            "enable_vision": bool(cfg.get("enable_vision", False)),
            "mmproj_file": _validate_optional_mmproj(cfg),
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
    return _build_detached_launcher_code(
        payload=payload,
        api_key_env_var="LLAMA_API_KEY",
        require_nonempty_api_key=False,
        runner_path="/content/.llama-bootstrap.py",
        cfg_path="/content/.llama-bootstrap.json",
        engine_label="llama-server",
        runner_code=_build_llama_bootstrap_runner(),
    )


def build_remote_polystrata_launch_code(
    model: str,
    served_name: str,
    max_num_seqs: int,
    cfg: dict[str, Any],
    hf_token: str = "",
    vllm_api_key: str = "",
    force_restart: bool = False,
    extra_args_override: str | None = None,
) -> str:
    raw_extra = extra_args_override if extra_args_override is not None else str(cfg.get("extra_polystrata_args", ""))
    raw_gguf = str(cfg.get("gguf_file") or "").strip()
    clean_gguf = validate_gguf_file(raw_gguf) if raw_gguf else ""
    cmd_argv = build_canonical_launch_argv(
        engine="polystrata",
        model=model,
        served_model_name=served_name,
        max_model_len=int(cfg["max_model_len"]),
        max_num_seqs=int(max_num_seqs),
        extra_args=raw_extra,
        gguf_file=clean_gguf or None,
    )
    clean_model = validate_model_id(model)
    raw_sub = str(cfg.get("model_subpath") or "").strip()
    clean_sub = validate_model_subpath(raw_sub) if raw_sub else ""
    clean_alias = validate_served_model_name(served_name)
    payload = json.dumps(
        {
            "model": clean_model,
            "model_subpath": clean_sub,
            "gguf_file": clean_gguf,
            "enable_vision": bool(cfg.get("enable_vision", False)),
            "mmproj_file": _validate_optional_mmproj(cfg),
            "served_name": clean_alias,
            "max_model_len": int(cfg["max_model_len"]),
            "max_num_seqs": int(max_num_seqs),
            "cmd_argv": cmd_argv,
            "hf_token": hf_token,
            "vllm_api_key": vllm_api_key,
            "force_restart": force_restart,
            "polystrata_tag": POLYSTRATA_PINNED_TAG,
            "polystrata_commit": POLYSTRATA_PINNED_COMMIT,
            "polystrata_asset": list(POLYSTRATA_PINNED_ASSET),
            "supported_archs": list(POLYSTRATA_SUPPORTED_ARCHS),
            "gguf_lora_re": _LORA_REGEX_STR,
            "gguf_legacy_re": _LEGACY_REGEX_STR,
            "gguf_shard_re": _SHARD_REGEX_STR,
            "gguf_preferred_order": list(_GGUF_PREFERRED_ORDER),
        }
    )
    return _build_detached_launcher_code(
        payload=payload,
        api_key_env_var="STRATA_API_KEY",
        require_nonempty_api_key=True,
        runner_path="/content/.polystrata-bootstrap.py",
        cfg_path="/content/.polystrata-bootstrap.json",
        engine_label="PolyStrata",
        runner_code=_build_polystrata_bootstrap_runner(),
    )
