# Disaggregated deployment (always-on host + GPU host(s))

The norm for this fork: the **always-on host** runs everything browser-facing and uptime-sensitive — the speech
gateway (UI, login, rate limiting, Silero VAD), the brain, optional messengers, and cloudflared. **GPU hosts** expose
the resource-intensive parts as LAN APIs: STT, TTS and the embedder. Each service has its own URL in the always-on
host's `.env`, so they may live on one GPU box or be spread across several with different cards.

The VLM is **bring-your-own serving stack**: run any multimodal server that exposes an OpenAI-compatible
`/v1/chat/completions` endpoint on the GPU host, tuned for that card. OpenAmika installs no VLM Python environment and
downloads no VLM weights in this deployment; the always-on gateway calls the endpoint directly. The bundled
`vision/vlm_service.py` remains available for the original single-host mode.

The one-click installer (`Start_OpenAmika*`, `scripts/setup_windows.ps1`, `scripts/setup_linux.sh`) is not involved,
and the legacy requirements files are left for it. Each split-deployment service has its own uv project under
`deploy/services/` with a committed `uv.lock`; a host installs only the projects it runs, and no project installs
another service's full stack or model weights. These templates use [systemd-compose](https://github.com/xflash96/systemd-compose):
host programs as systemd user units (`sc up`, `sc down`, `sc logs -f`). Both hosts are assumed to be Linux on one
trusted LAN; LAN traffic is plain HTTP/WebSocket with a shared service token where OpenAmika's own services are
concerned (TTS, the vendor engine, has no auth and is restricted by firewall). Run `loginctl enable-linger` once per
host so units start at boot.

Ports (new block): gateway 8028, brain 8029, messengers 8030, TTS 8031, embedder 8032, VLM endpoint 8033
(conventional; the external server may use any port), STT 8034.

## uv service environments

Install [uv](https://docs.astral.sh/uv/) on each host once. Sync only the services that host runs; run services from
the project `.venv` python, never `uv sync` at boot.

```
# always-on
uv sync --project deploy/services/gateway --frozen
uv sync --project deploy/services/brain --frozen
uv sync --project deploy/services/brain --frozen --extra messengers   # only if the bots are used

# GPU host: only the enabled services
uv sync --project deploy/services/stt --frozen
uv sync --project deploy/services/embedder --frozen
uv sync --project deploy/services/tts --frozen
```

The projects are independent on purpose: the gateway uses CPU PyTorch, STT/embedder use CUDA PyTorch, and TTS pins
Python 3.11, numpy 1.26 and PyTorch 2.9. TTS therefore has its own lock rather than a conflicting shared workspace.
uv's cache shares identical package files between environments, and a host never receives environments or models for
services it does not run.

## Always-on host

1. Sync the gateway and brain projects as above (plus `--extra messengers` if needed), then fetch the real path of
   each `.venv/bin/python` for the env file. Do not run `setup_core.py`/`setup_linux.sh` for this deployment. On this
   host the gateway has no FunASR/SenseVoice/CUDA stack and no embedder or VLM runtime.
2. Optional browser assets: copy the wake-word model files with `python scripts/setup_wakeword.py` only if you use
   wake-word mode. Live2D/paper-doll assets for the UI, if wanted, can be fetched on this host with
   `python scripts/setup_tts.py --assets-only --skip-voice --accept-voice-license` (no voice-server environment).
3. `cp deploy/always-on/.env.example deploy/always-on/.env` and fill it in:
   - `GATEWAY_PYTHON`, `BRAIN_PYTHON`: the two uv environments' Python paths.
   - `AMIKA_STT_URL`, `AMIKA_TTS_URL`, `AMIKA_EMBEDDING_URL`: one LAN URL per GPU service; bracket IPv6 literals
     (`http://[2001:db8::20]:8033`). The gateway/brain/messengers/cloudflared stay on IPv4 loopback `127.0.0.1` on
     this host, while IPv6 public clients reach Cloudflare and are rate-limited by their /64 prefix.
   - `AMIKA_VLM_ENDPOINT` (base URL ending in `/v1`), `AMIKA_VLM_MODEL` (served model name) and optional
     `AMIKA_VLM_API_KEY` for your external VLM server. Do not set `AMIKA_VLM_URL` at the same time.
   - `AMIKA_SERVICE_TOKEN`: one long random value shared with the GPU host(s) for STT and the embedder (TTS relies on
     the firewall). It is not sent to the external VLM, which uses its own key/firewall.
   - `OPENAMIKA_ALLOWED_HOSTS`: the single public hostname, e.g. `amika.example.com`.
   - `AMIKA_AUTH_PASSWORD_HASH` and `AMIKA_SESSION_SECRET`:
     ```
     python speech/remote_auth.py hash-password
     python speech/remote_auth.py session-secret
     ```
   - model keys can stay in `brain/.env` as before or live in this `.env` (dotenv in the brain reads `brain/.env`;
     systemd-compose passes this `.env` to the process environment too).
4. `cp deploy/always-on/cloudflared.yml.example deploy/always-on/cloudflared.yml`, fill in the tunnel id, credentials
   path and public hostname. Its ingress forwards to `http://127.0.0.1:8028` on the same host, with
   `originRequest.httpHostHeader: <public hostname>`. No Cloudflare Access or WAF rules are used: login and rate
   limits are enforced by the gateway. Remove the `cloudflared` service from `systemd-compose.yaml` if the tunnel is
   managed elsewhere; the `cloudflared` binary must be on PATH.
5. `cd deploy/always-on && sc up`. Unit logs: `sc logs -f`.
6. Firewall: allow the GPU host to reach nothing on the always-on host (all GPU→always-on traffic is outbound from
   this host's perspective) except what you want; the gateway/brain bind 127.0.0.1 only. Port 8028 is loopback for
   cloudflared; no LAN exposure needed.

## GPU host(s)

1. Check out this repository, install uv, and sync only the service projects this host runs (see above). Then fetch
   weights only for those services:
   - STT: `python scripts/download_sensevoice.py` (standard library; downloads `speech/models/`).
   - Embedder: `uv run --project deploy/services/embedder --frozen python brain/embed_server.py --download`.
   - TTS: let uv own the packages, while the existing setup script fetches the pinned GPT-SoVITS checkout, pretrained
     models and voice into `vendor/tts-engine/`:
     ```
     python scripts/setup_tts.py \
       --managed-python "$PWD/deploy/services/tts/.venv/bin/python" \
       --accept-voice-license --skip-avatar --skip-paper-doll
     ```
     `--managed-python` skips venv creation and pip installs; it still fetches and verifies the engine's vendor and
     model assets and needs the same system tools (e.g. ffmpeg) as the original setup.
   - VLM: install/start your own serving stack and download its model there. Nothing is added to this repository's
     uv environments or model caches for it.
2. `cp deploy/gpu/.env.example deploy/gpu/.env` and fill it in: only the Python paths for services this host runs,
   `GPU_BIND_ADDR` (the LAN address or comma-separated list of addresses of this host; `::` alone is a dual-stack
   wildcard for IPv4+IPv6), `GPU_HEALTH_HOST` (a loopback/address the healthchecks can reach; `localhost` works with
   `::`), `AMIKA_SERVICE_TOKEN` (same as always-on) and devices.
3. Edit `deploy/gpu/systemd-compose.yaml` (copy from `.example`) and keep only the services this host runs — one host
   can run any subset of STT, TTS and embedder, and each can live on a different GPU machine. Different cards/models
   are fine; pick devices per service. Every service accepts a comma-separated `--host` list; `::` alone accepts IPv4
   and IPv6 on the same port, while `0.0.0.0,::` binds separate per-family listeners. Healthchecks use
   `${GPU_HEALTH_HOST}` so they keep working with IPv6 literals and wildcard binds. There is no vision unit: put
   your VLM server under your own process manager.
4. `sc up` in `deploy/gpu`.
5. Firewall on the GPU host (both IPv4 and IPv6 rules):
   - 8034 (STT), 8032 (embedder): allow only the always-on host's IPv4/IPv6 address(es) (they also require the
     service token).
   - 8031 (TTS): allow only the always-on host (vendor engine has no token support).
   - The external VLM port (8033 by convention): allow the always-on host, and protect it with its own API key or
     network rules; do not expose it publicly.
6. A custom wake word ("hey amika") is a browser asset, not a GPU service: train an openWakeWord classifier and put
   it in `ui/vendor/wake/models/hey_amika.onnx` on the always-on host (see below).

## Bring-your-own VLM contract

The gateway owns camera/screen frame gating, per-source state and prompt context, and calls the endpoint only when a
frame deserves description. A compatible server needs the standard, non-streaming multimodal OpenAI chat-completions
shape:

- `POST {AMIKA_VLM_ENDPOINT}/chat/completions` with JSON `model`, `messages`, `temperature`, `max_tokens`,
  `stream: false`. `AMIKA_VLM_ENDPOINT` should end in `/v1`.
- One user message whose content has one text prompt and one `image_url` whose `url` is a
  `data:image/jpeg;base64,...` image.
- A response with `choices[0].message.content` as text (a list of text content parts is also accepted).
- Optional `Authorization: Bearer <AMIKA_VLM_API_KEY>` when `AMIKA_VLM_API_KEY` is set.

No `/models`, health endpoint, streaming, tools, multiple images or vendor-specific fields are required, and no
OpenAmika `/ws/feed` or service token is used. A text-only OpenAI-compatible server is not sufficient; it must accept
image input. If the endpoint fails, the gateway marks vision unavailable and keeps retrying at the configured rate
without blocking speech, chat or other services. `AMIKA_VLM_TIMEOUT_S`, `AMIKA_VLM_MAX_TOKENS`,
`AMIKA_VLM_MAX_DPS` and `AMIKA_VLM_CHANGE_THRESHOLD` tune the gateway side; weights, quantization, batching and GPU
memory are entirely your serving stack's concern.

## Browser wake word models

The wake-word runtime is vendored in `ui/vendor/wake/` (openWakeWord browser port + onnxruntime-web WASM). The model
files are not committed:

```
python scripts/setup_wakeword.py          # downloads melspectrogram, embedding and hey_jarvis into ui/vendor/wake/models/
```

In Use → Settings → Microphone mode → Wake word pick "Hey Jarvis (pretrained)" or "Hey Amika (custom model file)"
after training and placing `hey_amika.onnx` there. Wake detection runs in the browser; no audio is sent to the
gateway until a wake word fires. HTTPS (the Cloudflare hostname) or localhost is required for microphone access.

## What is where

| Component | Host | Address / env |
| --- | --- | --- |
| Speech gateway (UI, auth, VAD) | always-on | 127.0.0.1:8028 (`YUMEHA_PORT`) |
| Brain + memory + cloud LLM calls | always-on | 127.0.0.1:8029 (`HANE_PORT`) |
| Messengers (optional) | always-on | 127.0.0.1:8030 |
| cloudflared | always-on | tunnel → `http://127.0.0.1:8028` |
| STT API (`speech/stt_api.py`) | GPU host | :8034 (`AMIKA_STT_URL`; dual-stack `--host`) |
| TTS (`vendor/tts-engine`) | GPU host | :8031 (`AMIKA_TTS_URL`; dual-stack `--host`) |
| Embedder (`brain/embed_server.py`) | GPU host | :8032 (`AMIKA_EMBEDDING_URL`; dual-stack `--host`) |
| VLM (external serving stack) | GPU host | conventional :8033, OpenAI-compatible (`AMIKA_VLM_ENDPOINT`) |

If a GPU host is offline, the always-on host still serves the UI, login, text chat and cloud LLM turns; the
gateway's `/health` reports the STT mode and vision configuration, and the dialog `ready` payload carries live
`stt`, `tts` and `vision` availability flags that the Use page turns into notices.

## Single-host use

Nothing forces the split. With all components on one machine, the existing launcher, one-click setup and fresh
`settings.example.json` use the same 8028–8034 ports; leave `AMIKA_STT_URL` and `AMIKA_VLM_ENDPOINT` empty and the
gateway uses local SenseVoice and the bundled vision service as before. Leave the auth env vars unset for local-only
use: non-local requests are refused (fail closed), loopback use needs no login.
