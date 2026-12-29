# Disaggregated deployment (always-on host + GPU host(s))

The norm for this fork: the **always-on host** runs everything browser-facing and uptime-sensitive — the speech
gateway (UI, login, rate limiting, Silero VAD), the brain, optional messengers, and cloudflared. **GPU hosts** expose
the resource-intensive parts as LAN APIs: STT, TTS, VLM and the embedder. Each service has its own URL in the
always-on host's `.env`, so they may live on one GPU box or be spread across several with different cards.

The one-click installer (`Start_OpenAmika*`, `scripts/setup_windows.ps1`, `scripts/setup_linux.sh`) is not involved.
These templates use [systemd-compose](https://github.com/xflash96/systemd-compose): host programs as systemd user
units (`sc up`, `sc down`, `sc logs -f`). Both hosts are assumed to be Linux on one trusted LAN; LAN traffic is plain
HTTP/WebSocket with a shared service token where OpenAmika's own services are concerned (TTS, the vendor engine, has
no auth and is restricted by firewall). Run `loginctl enable-linger` once per host so units start at boot.

Ports (new block): gateway 8028, brain 8029, messengers 8030, TTS 8031, embedder 8032, vision 8033, STT 8034.

## Always-on host

1. Check out this repository and run the project's setup for the brain environment (`./scripts/setup_linux.sh`)
   as usual; the gateway needs the speech requirements' web/server parts and CPU torch+silero-vad (the GPU speech
   stack is only needed on a host that runs STT locally). On this fork set `AMIKA_STT_URL` so no SenseVoice model is
   loaded on the always-on host.
2. `cp deploy/always-on/.env.example deploy/always-on/.env` and fill it in:
   - `PYTHON`: the brain venv python (`envs/brain/bin/python`).
   - `AMIKA_STT_URL`, `AMIKA_TTS_URL`, `AMIKA_VLM_URL`, `AMIKA_EMBEDDING_URL`: one LAN URL per GPU service; bracket
     IPv6 literals (`http://[2001:db8::20]:8033`). The gateway/brain/messengers/cloudflared stay on IPv4 loopback
     `127.0.0.1` on this host, while IPv6 public clients reach Cloudflare and are rate-limited by their /64 prefix.
   - `AMIKA_SERVICE_TOKEN`: one long random value shared by both hosts.
   - `OPENAMIKA_ALLOWED_HOSTS`: the single public hostname, e.g. `amika.example.com`.
   - `AMIKA_AUTH_PASSWORD_HASH` and `AMIKA_SESSION_SECRET`:
     ```
     python speech/remote_auth.py hash-password
     python speech/remote_auth.py session-secret
     ```
   - model keys can stay in `brain/.env` as before or live in this `.env` (dotenv in the brain reads `brain/.env`;
     systemd-compose passes this `.env` to the process environment too).
3. `cp deploy/always-on/cloudflared.yml.example deploy/always-on/cloudflared.yml`, fill in the tunnel id, credentials
   path and public hostname. Its ingress forwards to `http://127.0.0.1:8028` on the same host, with
   `originRequest.httpHostHeader: <public hostname>`. No Cloudflare Access or WAF rules are used: login and rate
   limits are enforced by the gateway. Remove the `cloudflared` service from `systemd-compose.yaml` if the tunnel is
   managed elsewhere; the `cloudflared` binary must be on PATH.
4. `cd deploy/always-on && sc up`. Unit logs: `sc logs -f`.
5. Firewall: allow the GPU host to reach nothing on the always-on host (all GPU→always-on traffic is outbound from
   this host's perspective) except what you want; the gateway/brain bind 127.0.0.1 only. Port 8028 is loopback for
   cloudflared; no LAN exposure needed.

## GPU host(s)

1. Check out this repository and build only the environments this host needs (`scripts/setup_core.py`, the TTS and
   model downloads you already use).
2. `cp deploy/gpu/.env.example deploy/gpu/.env` and fill it in: the four Python paths, `GPU_BIND_ADDR` (the LAN
   address or comma-separated list of addresses of this host; `::` alone is a dual-stack wildcard for IPv4+IPv6),
   `GPU_HEALTH_HOST` (a loopback/address the healthchecks can reach; `localhost` works with `::`), `AMIKA_SERVICE_TOKEN`
   (same as always-on) and devices/models. The vision service stays in `VLM_FEED_MODE=listen`: it listens on its
   token-guarded `/ws/feed`, and the always-on gateway pushes camera/screen frames to it over LAN (`AMIKA_VLM_URL`), so
   the gateway stays loopback-only.
3. Edit `deploy/gpu/systemd-compose.yaml` (copy from `.example`) and keep only the services this host runs — one
   host can run all four, or each can live on a different GPU machine. Different cards/models are fine; pick
   devices per service. Every service accepts a comma-separated `--host` list; `::` alone accepts IPv4 and IPv6 on
   the same port, while `0.0.0.0,::` binds separate per-family listeners. Healthchecks use `${GPU_HEALTH_HOST}`
   so they keep working with IPv6 literals and wildcard binds.
4. `sc up` in `deploy/gpu`.
5. Firewall on the GPU host (both IPv4 and IPv6 rules):
   - 8034 (STT), 8033 (VLM), 8032 (embedder): allow only the always-on host's IPv4/IPv6 address(es) (they also
     require the service token).
   - 8031 (TTS): allow only the always-on host (vendor engine has no token support).
6. A custom wake word ("hey amika") is a browser asset, not a GPU service: train an openWakeWord classifier and put
   it in `ui/vendor/wake/models/hey_amika.onnx` on the always-on host (see below).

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
| Vision / VLM (`vision/vlm_service.py`) | GPU host | :8033 (`AMIKA_VLM_URL`; `--feed-mode listen`, dual-stack `--host`) |
| Embedder (`brain/embed_server.py`) | GPU host | :8032 (`AMIKA_EMBEDDING_URL`; dual-stack `--host`) |

If a GPU host is offline, the always-on host still serves the UI, login, text chat and cloud LLM turns; the
gateway's `/health` reports the STT mode and vision configuration, and the dialog `ready` payload carries live
`stt`, `tts` and `vision` availability flags that the Use page turns into notices.

## Single-host use

Nothing forces the split. With all components on one machine, the existing launcher and fresh `settings.example.json`
use the same 8028–8034 ports; leave `AMIKA_STT_URL` empty and the gateway loads SenseVoice locally as before. Leave
the auth env vars unset for local-only use: non-local requests are refused (fail closed), loopback use needs no login.
