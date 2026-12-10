<p align="center">
  <img src="docs/assets/logo.png" alt="LLM Colab Studio Logo" width="96" height="96" />
</p>

<h1 align="center">LLM Colab Studio</h1>

<p align="center">
  Run dedicated open-weight LLMs (<strong>vLLM</strong>, <strong>SGLang</strong>, <strong>llama.cpp</strong>, or <strong>PolyStrata</strong>) on your own Google Colab GPU with a clean OpenAI-compatible API (default <code>Qwen/Qwen4-35B-A3B-FP8</code> served as <code>qwen4-35b-a3b</code>) and a simple web dashboard.
</p>

<p align="center">
  <img src="docs/assets/screenshot-overview.png" alt="LLM Colab Studio Overview" width="100%" />
</p>

<details>
<summary>More screenshots: Model &amp; Scaling &amp; Developer Console (Live Logs + SSH)</summary>
<br />
<p align="center">
  <img src="docs/assets/screenshot-scaling.png" alt="LLM Colab Studio Model and Scaling" width="100%" />
</p>
<p align="center">
  <img src="docs/assets/screenshot-developer.png" alt="LLM Colab Studio Developer Console and SSH Terminal" width="100%" />
</p>
</details>

## What You Get

- **One-Click Cloud GPU Serving:** Launch and manage open-weight models on Google Colab GPUs (`G4`, `H100`, `A100`, `L4`, or `T4`) and expose them locally or on your VPS under a clean model alias like `qwen4-35b-a3b`.
- **Four Inference Engines & Custom Models:** Switch between **vLLM**, **SGLang**, **llama.cpp (GGUF)**, and **PolyStrata (`strata-poly` tiered GPU/RAM GGUF)**. Defaults to the official `Qwen/Qwen4-35B-A3B-FP8`, or enter any HuggingFace Safetensors/GGUF repository with automatic quantization, hybrid linear/sparse MLA KV-cache sizing, and optional host RAM offload.
- **Developer Console & Live Colab SSH Terminal:** Inspect unfiltered `/content/vllm.log` and `/content/polystrata-engine.log` streams (detached GGUF bootstrap runners stream download, install, and tokenizer steps immediately without locking the notebook kernel), view active Colab processes, cached `/content/models`, backend `colab-cli` traces, and open a pinned interactive OpenSSH console directly to `root@colab-runtime`.
- **Browser-Based Google Colab Sign-In:** Connect your Google Colab account directly inside the dashboard, with no manual CLI setup needed.
- **GPU Availability & Region View:** See your Colab account access, which GPUs are available, live Compute Unit usage & runway, and your assigned datacenter region.
- **Automatic Concurrency Sizing:** Dynamically tunes model concurrency (`--max-num-seqs` / `--max-running-requests` / `--parallel`) for your GPU's memory so requests run smoothly without out-of-memory crashes.
- **Cost & Idle Auto-Stop Protection:** Guard your Compute Units with optional idle auto-stop, maximum session duration, and per-session CU spend limits.
- **Built-In Quick Test Chat:** Send a test prompt and check latency and estimated/measured token speed right inside the dashboard before connecting external apps.

---

## Quick Start (Windows, macOS, Linux)

**Requirements:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS) or Docker Engine with Compose (Linux), plus a Google Colab account with Compute Units.

### 1. Clone the repository

```bash
git clone https://github.com/cecep-91/llm-colab-studio.git
cd llm-colab-studio
```

### 2. Create `.env` with generated passwords

Run the snippet for your operating system to copy `.env.example` and fill in random passwords:

#### Windows (PowerShell)

```powershell
Copy-Item .env.example .env

function New-HexSecret([int]$Bytes) {
    $buf = New-Object byte[] $Bytes
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($buf)
    return ([BitConverter]::ToString($buf) -replace '-', '').ToLower()
}

$pgPass = New-HexSecret 24
$authSecret = New-HexSecret 32
$adminPass = New-HexSecret 16

$lines = (Get-Content .env) `
    -replace '^POSTGRES_PASSWORD=.*', "POSTGRES_PASSWORD=$pgPass" `
    -replace '^AUTH_SECRET=.*', "AUTH_SECRET=$authSecret" `
    -replace '^ADMIN_PASSWORD=.*', "ADMIN_PASSWORD=$adminPass"
[System.IO.File]::WriteAllLines((Join-Path (Get-Location) ".env"), $lines)

Write-Host "Login email:    admin@example.com"
Write-Host "Login password: $adminPass"
```

#### macOS / Linux (Bash)

```bash
cp .env.example .env

PG_PASS=$(openssl rand -hex 24)
AUTH_SEC=$(openssl rand -hex 32)
ADMIN_PASS=$(openssl rand -hex 16)

sed \
  -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=${PG_PASS}|" \
  -e "s|^AUTH_SECRET=.*|AUTH_SECRET=${AUTH_SEC}|" \
  -e "s|^ADMIN_PASSWORD=.*|ADMIN_PASSWORD=${ADMIN_PASS}|" \
  .env > .env.tmp && mv .env.tmp .env
chmod 600 .env

echo "Login email:    admin@example.com"
echo "Login password: ${ADMIN_PASS}"
```

*(Optional)* Edit `.env` if you want to set a custom `ADMIN_EMAIL`, add a `VLLM_API_KEY` for API protection, or provide an `HF_TOKEN` for faster model downloads.

### 3. Start the dashboard

```bash
docker compose up -d --build
```

### 4. Open, sign in, and connect Google Colab

1. Open **`http://localhost:8787`** in your browser.
2. Sign in with **`admin@example.com`** and the password printed above.
3. Click **Connect Google Colab Account** inside the dashboard and complete the Google sign-in prompt.
4. Keep the default **`Qwen/Qwen4-35B-A3B-FP8`** (or enter any custom HuggingFace / GGUF repository in **Model & Scaling** and click **Verify Model**), then launch your GPU runtime.

To stop later, run `docker compose down` (your login and settings stay saved). To completely reset local data, run `docker compose down -v`.

---

## Optional: VPS with Traefik (HTTPS)

If you already run **Traefik** on a VPS and want HTTPS access on your own domain:

1. Create `.env` using the Bash command above, then uncomment and fill in your Traefik settings in `.env`:

```dotenv
VLLM_API_KEY=replace-with-your-api-key
DASHBOARD_DOMAIN=dashboard.example.com
TRAEFIK_NETWORK=traefik
TRAEFIK_ENTRYPOINT=websecure
TRAEFIK_CERTRESOLVER=letsencrypt
PUBLIC_PROXY_URL=https://api.example.com/v1
```

2. Launch using the Traefik compose file:

```bash
docker compose -f docker-compose.traefik.yml up -d --build
```

3. Open **`https://dashboard.example.com`**, sign in, and connect your Google Colab account.

To expose the OpenAI `/v1` API through your VPS reverse proxy, forward requests on the same Docker network to **`http://colab-dashboard:8000`** (with `VLLM_API_KEY` set).

---

## Connect Your Apps

Once your runtime is serving, point any OpenAI-compatible app at your endpoint:

| Field | Local Default | VPS Example |
| :--- | :--- | :--- |
| **Base URL** | `http://localhost:8000/v1` | `https://api.example.com/v1` |
| **Model** | `qwen4-35b-a3b` | `qwen4-35b-a3b` |
| **API Key** | Your `VLLM_API_KEY` (or `not-required` if unset) | Your `VLLM_API_KEY` |

### Roo Code / Cursor

1. Choose **OpenAI Compatible** as your provider (or enable custom OpenAI Base URL in Cursor).
2. Set **Base URL** to `http://localhost:8000/v1`, **Model** to `qwen4-35b-a3b`, and enter your API key.

### Open WebUI / Continue

1. Add an **OpenAI-Compatible API** connection.
2. Set **Base URL** to `http://localhost:8000/v1`, enter your API key if set, and select **`qwen4-35b-a3b`**.

### cURL

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_VLLM_API_KEY" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128
  }'
```

*(Omit the `Authorization` header if `VLLM_API_KEY` is blank locally.)*

---

## License & Disclaimer

- Released under the [MIT License](LICENSE).
- Uses the official [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) package from PyPI under the **Apache License 2.0**.
- This project is an **independent, unofficial wrapper** and is not affiliated with, supported by, or endorsed by Google.
- Intended for **personal, single-account self-hosted use** only (no reselling or compute pooling). Please follow the Google Colab Terms of Service, and if you are using a brand-new Colab account, visit [`https://colab.research.google.com/`](https://colab.research.google.com/) once in your browser first to accept Google Colab's Terms of Service.
