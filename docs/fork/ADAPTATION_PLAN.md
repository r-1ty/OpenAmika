# Personal adaptation fork — implementation plan

Status: plan (not yet implemented). Scope: personal fork of OpenAmika on the `adapt` branch. The one-click
installer is intentionally left untouched.

## Locked decisions

- **Topology:** everything browser-facing and availability-sensitive runs on the always-on Linux host: speech
  gateway (UI + login + rate limiting + VAD + dialog state), brain, optional messengers service, and cloudflared.
  Resource-intensive components run as LAN APIs on one or more GPU Linux hosts: STT, TTS, VLM, embedder. Different
  GPU hosts may run different services, devices and models; there is no "same stack per GPU box" assumption.
- **Deployment:** [systemd-compose](https://github.com/xflash96/systemd-compose) host programs as systemd user
  units. No Docker. No changes to `Start_OpenAmika*`, `setup_windows.ps1`, `setup_core.py` or other one-click
  installer paths.
- **Tunnel:** Cloudflare Tunnel (no Cloudflare Access) runs only on the always-on host and forwards to the local
  gateway. Authentication and rate limiting are built into the gateway. No Cloudflare WAF / edge rate-limit rules.
- **Ports:** consecutive block starting at **8028**:
  | Service | Old default | New default |
  | --- | --- | --- |
  | Speech gateway / UI | 53000 | 8028 |
  | Brain | 5202 (code fallback 5201) | 8029 |
  | Messengers | 5215 | 8030 |
  | TTS engine | 8002 | 8031 |
  | Embedder | 8011 | 8032 |
  | Vision service | 8014 | 8033 |
  | STT API (new) | — | 8034 |
  | Reserved | — | 8035+ |

  Ollama stays on its own port (11434).
- **LAN transport:** plaintext HTTP/WebSocket with a shared service token for our services; TTS (vendor engine) is
  restricted by firewall to the always-on host. No TLS/mTLS between hosts for now.
- **LLM access:** named OpenAI-compatible providers (OpenCode Go, Vercel AI Gateway, any other OpenAI-compatible
  endpoint) selectable per role (surface, deep, memory_write, reflection). Existing OpenRouter/Alibaba presets stay.
  No accurate cost accounting for compat providers; record token usage and show token totals. VLM stays local on a
  GPU host (no cloud VLM).
- **Microphone:** three selectable modes: toggle (current behavior), push-to-talk (on-page button hold, focused-page
  key hold, global hotkey via pet), and wake word with browser-side detection (no audio uploaded before wake).
- **Fork hygiene:** `origin` = personal fork, `upstream` = original. Personal state stays gitignored. Cheap,
  upstream-friendly features are env-gated and off by default where possible.

## Target topology

```
phone / PC --HTTPS--> Cloudflare edge --tunnel--> cloudflared   (always-on host)
                                                     | 127.0.0.1:8028
                                                     v
                          always-on host:
                            speech gateway 8028  (UI, login + rate limit, VAD, dialog state)
                            brain 8029           (memory, prompts, cloud LLM calls)
                            messengers 8030      (optional)
                                                     | LAN HTTP/WS + service token
             +-----------------------+---------------+-----------------------+
             v                       v               v                       v
      GPU host (any)          GPU host (any)  GPU host (any)          GPU host (any)
      STT API 8034            TTS 8031        VLM service 8033        embedder 8032
```

Gateway and brain are loopback-only on the always-on host (`127.0.0.1`), so brain's existing `LocalOnly` policy
(`brain/f_local.py`) and `test_local_guard.py` semantics stay valid. The browser reaches the gateway only through
cloudflared on the same host (or directly via localhost).

Availability behavior: if a GPU host is offline, the always-on host still serves the UI, login, settings, text chat,
memory and cloud LLM turns. Voice capabilities that depend on an unreachable GPU service are reported as unavailable
in the UI instead of hanging or looping, and recover on the next session/probe when the service returns.

## 1. Fork and upstream workflow

- Remotes: `origin` = personal fork, `upstream` = original repository.
- Branches: local `main` mirrors `upstream/main`; `adapt` is the integration/deployment branch. Sync:
  `git fetch upstream && git switch main && git merge --ff-only upstream/main && git switch adapt && git merge main`.
- Bugfix contributions: branch from `main`, keep minimal, PR to upstream. Personal features stay on `adapt`.
- Gitignored personal/deployment state: `settings.json`, `config/*.json`, `brain/.env`, new `deploy/*/.env`,
  cloudflared credentials/config, `ui/vendor/wake/models/`.
- Keep changes upstream-friendly: new modules and env switches; core file edits limited to integration points
  (`settings.example.json`, `launch.py` port fallbacks, `speech/api.py`, `brain/f_compat.py`/`f_roles.py`,
  `ui/use.js`, `ui/setup.js`, docs/tests).

## 2. Port renumbering

Change defaults in code and examples, not just `settings.json` (bare runs/tests must not fall back to old ports).

- `settings.example.json`: `brain_port` 8029, `chat_port` 8028, `messengers_port` 8030, `embedder.port` 8032,
  `vision.port` 8033, `tts_url`/TTS service command/health 8031; add STT service config or `stt_url` field as used
  by the deployment templates.
- Code fallbacks and hardcoded URLs:
  - `launch.py`: `messengers_port()` fallback 8030, health URLs, service env defaults.
  - `speech/api.py`: `HANE_URL` default `http://127.0.0.1:8029`, `YUMEHA_PORT` default 8028, `TTS_URL` default
    `http://127.0.0.1:8031`, `AMIKA_CHAT_URL` local default, comments.
  - `brain/webui.py`: `HANE_PORT` fallback 8029, redirect target default gateway URL.
  - `brain/f_bridge.py`, `brain/migrate_embeddings.py`: embedding URL default 8032.
  - `vision/vlm_service.py`: default port 8033.
  - `speech/pet_window.py` / `pet.py`: anything derived from settings/old defaults.
- Update existing tests that assert old defaults (`tests/test_launch_ports.py`, `test_launch_helpers.py`,
  `test_local_guard.py`, `.github/linux-check/probe.py`, etc.) and add a defaults consistency test.

## 3. Disaggregated hosting

### 3.1 Always-on host deployment (`deploy/always-on/`)

- `systemd-compose.yaml.example`:
  - `gateway`: `python speech/api.py` with `YUMEHA_HOST=127.0.0.1`, `YUMEHA_PORT=8028`,
    `HANE_URL=http://127.0.0.1:8029`, `AMIKA_TTS_URL`, `AMIKA_STT_URL`, `AMIKA_VLM_URL`, `AMIKA_SERVICE_TOKEN`,
    auth env; healthcheck `/health`. Depends on brain.
  - `brain`: `python brain/webui.py` with `HANE_HOST=127.0.0.1`, `HANE_PORT=8029`,
    `AMIKA_EMBEDDING_URL=http://<embedder-host>:8032`, `AMIKA_SERVICE_TOKEN`; keys via `brain/.env`; healthcheck
    `/api/evo/health`.
  - `messengers` (optional): `python messengers/service.py` on 8030, loopback; unchanged local behavior.
  - `cloudflared`: `cloudflared tunnel --config cloudflared.yml run`, restart always. Example ingress:
    `amika.<domain>` -> `http://127.0.0.1:8028`, `originRequest.httpHostHeader: amika.<domain>`; nothing else
    exposed. Real `cloudflared.yml` and tunnel credentials are gitignored.
- `.env.example`: URLs, port, `AMIKA_SERVICE_TOKEN`, auth settings; no real hostnames/IPs/secrets.
- `deploy/README.md`: per-host setup, `loginctl enable-linger`, firewall notes, adding/changing a GPU host.

### 3.2 GPU host deployment (`deploy/gpu/`)

Independent service templates in one example compose file; enable only what a given host runs. Different hosts may
use different GPUs/devices/models.

- `stt`: new `speech/stt_api.py`, `--host <lan-ip> --port 8034 --device cuda:0`, model from `speech/models`.
  Requires service token; healthcheck `/health`.
- `tts`: existing `vendor/tts-engine` engine with `--host <lan-ip> --port 8031 --character ...`; no built-in auth,
  so restrict 8031 by firewall to the always-on host.
- `vision`: `vision/vlm_service.py --host <lan-ip> --port 8033 --model <model> --device cuda
  --feed-mode listen`; listens on its token-guarded `/ws/feed` and the always-on gateway pushes frames to it over LAN
  (the gateway itself stays loopback-only). `--feed-mode connect` keeps the same-host behaviour (the service dials the
  gateway's `/ws/vlm_feed`).
- `embedder`: `brain/embed_server.py --port 8032 --model BAAI/bge-m3 --tag bge-m3-d768 ...` bound to LAN with
  service token check.
- Per-host `.env` supplies bind addresses, device, model, token, peer URLs; all gitignored.
- Rendering: `AMIKA_SERVICE_TOKEN` shared by always-on host and GPU hosts; generated with a local command, never
  committed.
- IPv6 dual-stack: shared `net_bind.py` lets every GPU service take one address or a comma-separated list; `::` alone
  is a dual-stack wildcard (`IPV6_V6ONLY=0`), `0.0.0.0,::` binds separate per-family listeners. IPv6 literals in URLs
  are bracketed (`http://[2001:db8::20]:8033`); the gateway/brain/messengers/cloudflared stay on IPv4 loopback
  `127.0.0.1` on the always-on host. Remote auth canonicalizes IPv4-mapped/IPv6 client addresses (forwarded headers
  included) and buckets non-loopback IPv6 rate limits by `/64`; Host/Origin guards understand IPv6 spellings.
- Deployment packaging (updated after the initial plan): split hosts use independent uv projects under
  `deploy/services/{gateway,brain,stt,embedder,tts}` with committed lockfiles; the always-on host installs only gateway
  + brain (optional `messengers` extra), no FunASR/CUDA/embedder/VLM runtime, and the existing one-click setup stays
  for single-host use. Model/vendor assets are fetched separately per service. The VLM is bring-your-own: remove the
  OpenAmika vision unit from the GPU deployment, set `AMIKA_VLM_ENDPOINT` (base ending `/v1`), `AMIKA_VLM_MODEL` and
  optional `AMIKA_VLM_API_KEY` on the always-on host; the gateway owns frame gating/prompts (`speech/vlm_direct.py`)
  and calls the standard multimodal `POST /chat/completions` directly. `vision/vlm_service.py` + `AMIKA_VLM_URL`
  remain for single-host use.

### 3.3 STT as a remote service (new boundary)

Today STT is not frame-streaming: Silero VAD in the gateway segments the utterance, then SenseVoice runs on the
accumulated audio at a micro-pause (speculative partial) and at commit (`_asr_sync`/`_asr_async`, `speech/api.py`).
VAD stays in the gateway on the always-on host (small CPU work, keeps barge-in timing local). The remote boundary
is utterance-to-text.

- New shared ASR engine module (e.g. `speech/asr_engine.py`): move the SenseVoice model load and the inference part
  of `_asr_sync` out of `speech/api.py`, keeping `speech/model.py` intact. Post-processing (trivial-utterance
  filter, word map, language hints) stays in the gateway.
- New `speech/stt_api.py`:
  - `POST /asr` with raw 16 kHz s16le mono PCM body (content-type checked, size limited) -> `{text, raw, lang}`
    matching the local engine's return values; `GET /health` -> model/device/running state.
  - Loads SenseVoice once on `AMIKA_STT_DEVICE`; limits concurrent inference (lock or bounded executor); binds LAN
    IP; requires `X-Amika-Service-Token` via constant-time compare; no browser/CORS behavior needed.
  - Standalone systemd-compose unit; stateless per request so multiple workers could later sit behind a proxy.
- Gateway changes (`speech/api.py`):
  - New env `AMIKA_STT_URL` (empty = existing in-process SenseVoice behavior, preserving single-host/upstream use).
    When set, gateway skips loading SenseVoice at startup and `_asr_async` POSTs the utterance PCM to
    `<AMIKA_STT_URL>/asr` with the service token and a request timeout (e.g. 30 s); `_asr_sync` local path remains
    for empty URL.
  - Existing VAD, async partial sequencing (`_asr_seq`, stale-result drop), speculative brain turns, commit reuse
    and barge-in logic stay unchanged. Remote failures raise into the existing task/error paths; surface an STT
    error event to the UI and keep the dialog session/text chat usable (no crash, no hang).
  - Health/status: extend `/health` and the dialog `ready` payload (currently `brain`, `tts`) with `stt` and
    `vision` availability. Use short connect/read timeouts for remote probes; re-probe when mic starts.

### 3.4 TTS, VLM and embedder over LAN

- TTS already lives behind `AMIKA_TTS_URL`; only its bind address and firewall need changing. The gateway remains
  the client and streaming audio to the browser stays one hop through the gateway.
- VLM:
  - `vision/vlm_service.py`: add `--host` LAN bind and service-token checks on `/api/latest`, `/api/health`, other
    routes; allow extra headers on its feed WebSocket client.
  - Gateway `/ws/vlm_feed`: currently local-only; allow a connection carrying a valid service token from a
    configured GPU service peer (never tunneled browser callers), while keeping browser/local rules unchanged. Since
    the gateway binds loopback only, a remote vision service listens on `/ws/feed` (`--feed-mode listen`, token
    required) and the gateway's `_vlm_push_loop` connects out to it over LAN and sends the same prompt/frame messages.
  - `AMIKA_VLM_URL` points at the GPU host; frames still enter the browser->gateway pipeline and are fanned out to
    the remote vision service over LAN. When `AMIKA_VLM_URL` is empty, vision is disabled as today.
- Embedder:
  - `brain/embed_server.py`: optional LAN bind; accept loopback or valid service token; healthcheck on loopback
    still available to local checks.
  - `brain/f_bridge.py` and `brain/migrate_embeddings.py`: send `X-Amika-Service-Token` with embedding requests.
  - Keep embedding tag/model compatibility in mind when moving the embedder host (`bge-m3-d768`); mismatched tags
    must be surfaced rather than silently mixing vectors.
- Brain and messengers remain loopback-local; no remote token changes needed in `brain/f_local.py` for this
  topology.

## 4. Cloudflare Tunnel + built-in auth and rate limiting

New `speech/remote_auth.py` (Starlette/FastAPI middleware) on the always-on gateway; active when configured, and
fails closed for non-local requests if auth config is missing.

- **Password:** `AMIKA_AUTH_PASSWORD_HASH` (stdlib `hashlib.scrypt`, salt included). CLI helper
  `python speech/remote_auth.py hash-password` prompts with getpass and prints the hash. Single user, no username.
- **Sessions:** signed cookie `amika_session` (HMAC-SHA256 with `AMIKA_SESSION_SECRET`, random per install),
  HttpOnly, `SameSite=Lax`, `Path=/`, `Secure` when the request scheme is https (trusted forwarded proto from
  cloudflared), configurable expiry (default 30 days, optional "remember this device"). `/login` GET form + POST
  verify with same-origin check, `/logout`; tampered/expired cookies go to login; new session nonce per login.
- **What requires login:** every non-loopback request, and any request carrying forwarding headers or a non-local
  Host (i.e. tunnel traffic via cloudflared on loopback). Exceptions: `/login`, auth assets, and loopback
  healthchecks (`/health` for systemd-compose). `/api/*` returns 401 JSON and `/ws/dialog` closes with 1008 without
  a valid cookie; HTML navigations redirect to `/login?next=...` (local paths only).
- **Local bypass:** direct loopback client + Host `localhost`/`127.0.0.1`/`::1` + no forwarding headers stays
  unauthenticated (local desktop pet and local use). Tunnel traffic arrives from loopback but with forwarding
  headers and public Host, so it never gets the bypass.
- **Middleware order:** `LocalGuard` stays outer (Host allowlist through `OPENAMIKA_ALLOWED_HOSTS`, Origin/CSRF
  checks, body limit) and `RemoteAuth` runs inside it. The public tunnel hostname is added to
  `OPENAMIKA_ALLOWED_HOSTS`.
- **Local-only actions:** confirm `pet_window.is_local` continues to fail for tunneled requests (forwarding headers
  / public Host), including authenticated ones. Local-only buttons/routes (pet window, helpers, forget-person,
  wipe, etc.) remain local-only.
- **Rate limiting:** in-memory bounded token buckets. Client IP = `CF-Connecting-IP` only when the socket peer is
  loopback (cloudflared), otherwise the real peer address; never trust the header from LAN/remote peers. Stricter
  login bucket with backoff/lockout, general HTTP bucket (e.g. 60 burst / 120 per min), WebSocket handshake cap,
  max concurrent `/ws/dialog` sessions; 429 with `Retry-After`; periodic eviction of idle buckets.
- **UI:** minimal login page matching the UI theme; logout control on Use/Setup.
- **No Cloudflare WAF/rate-limit rules.** Optional future hardening only, not part of this plan.

## 5. LLM providers and token usage

### 5.1 Named OpenAI-compatible providers

Refactor the single compat slot (`config/openai_compat.json`, `brain/f_compat.py`, `brain/f_roles.py`) into a
provider registry while keeping old routes/UI working as migration aliases.

- **Config:** gitignored `config/providers.json`:
  ```json
  {"version": 1, "providers": [
    {"id": "opencode-go", "name": "OpenCode Go",
     "base_url": "https://opencode.ai/inference/go/openai/v1", "key_env": "OPENCODE_GO_API_KEY",
     "models": ["..."], "options": {"session_header": "x-opencode-session", "user_agent": "OpenAmika"}},
    {"id": "vercel", "name": "Vercel AI Gateway",
     "base_url": "https://ai-gateway.vercel.sh/v1", "key_env": "VERCEL_AI_GATEWAY_API_KEY", "models": ["..."]}
  ]}
  ```
  Keys stay only in `brain/.env` under each provider's `key_env`; a key is bound to the exact `base_url` it was
  entered for (existing invariant); keys are never returned to pages.
- **Role options:** `<role>:compat:<provider_id>:<model>` generated per provider/model per role in `RoleManager`;
  selections may mix providers across roles. Existing OpenRouter/Alibaba presets and validation stay unchanged;
  provider-specific presets only apply where all role options exist.
- **Client:** `CompatClient`/`compat_role_config` take the provider record. Per-provider headers are added:
  OpenCode Go requires a stable `x-opencode-session` per conversation (thread session/conversation id into the
  call) and a non-generic User-Agent. Model catalog discovery uses `GET <base_url>/models`. Only offer models that
  work through `/chat/completions` (OpenCode Go serves some models natively via Anthropic/Responses; probe or limit
  to chat-completions-capable models for now). Vercel uses `creator/model` slugs.
- **API/UI:** extend `install_compat` routes (`GET` providers without keys, add/update/delete provider, per-provider
  detect/models, save key, per-role use), update `speech/api.py`'s proxied route list, and update `ui/setup.js`
  provider panel (named provider rows/cards with base URL + key + detect; per-role model choice showing provider
  badges). Migrate an existing `openai_compat.json` as one provider; old routes remain as aliases.

### 5.2 Token usage instead of compat cost accounting

- Do not compute costs for compat providers: no `usage.opencode.list_cost` mapping, no price guessing. Existing
  OpenRouter/Alibaba ledger cost behavior stays unchanged.
- Record token counts reported by compat responses (`prompt_tokens`, `completion_tokens`, cached tokens if
  reported) in the existing usage ledger with provider/model/role identity, cost left zero/unpriced.
- Add a simple token-usage summary in the UI (Setup/Use): totals and per provider/model/role breakdown for a chosen
  period, including cached reads where provided. Tokens are what matters; no dollar estimates for compat providers.

### 5.3 VLM

- No cloud VLM and no VLM role in the provider registry. Local `vision/vlm_service.py` on a GPU host stays the only
  image captioning path; its local model/device is configured in the GPU host's service config as today.

## 6. Microphone interaction

### 6.1 Client (`ui/use.js`, new `ui/wake-worker.js`, vendored wake assets)

- Refactor capture into: acquire mic stream + AudioWorklet -> 16 kHz Int16 frames -> pluggable sink (currently
  direct `ws.send`). Add persisted per-browser settings (`localStorage`): mode `toggle | ptt | wake`, PTT key and
  enabled sources, wake sensitivity/cooldown/model; put them in a small mic popover on the Use page.
- **Toggle:** current mic button / `M` behavior, remains the default.
- **Push-to-talk:**
  - Hold on-page mic button (pointer events, touch-friendly): send frames only while held, send
    `{"type":"ptt","state":"down"}` on press and `{"type":"ptt","state":"up"}` + stop frames on release/cancel/lost
    capture.
  - Hold a focused-page key (configurable, e.g. Space/V): ignore repeats, ignore input/textarea/contenteditable
    and IME composition; keydown/keyup map to down/up; preventDefault only when active.
  - Global hotkey via `pet.py`: Windows `RegisterHotKey` via ctypes, Linux XDG GlobalShortcuts portal or optional
    backend; forwards down/up into the page (`amikaPtt("down"|"up")`). Desktop pet only; remote browsers use
    button/key.
- **Wake word (browser-side):**
  - Vendor openWakeWord browser pipeline (`onnxruntime-web` WASM + mel/embedding models + license notices) under
    `ui/vendor/wake/`, self-hosted same-origin (works under https tunnel and localhost). Keyword classifier `.onnx`
    lives in gitignored `ui/vendor/wake/models/`.
  - While armed, AudioWorklet frames go to a Worker running detection; nothing is sent over WebSocket. On
    detection (threshold + consecutive frames + cooldown), prepend a short pre-roll buffer so a phrase right after
    "Hey Amika" is not clipped, send `{"type":"wake","state":"detected"}`, then stream frames.
  - Conversation stays active until the reply ends (`ai_end`/TTS finished) or an idle timeout with no speech, then
    returns to armed and stops sending. While active, mic remains live for normal VAD/barge-in. Optional toggle-off
    disarms completely.
  - Default config for a pretrained classifier; custom "hey amika" ONNX trained with openWakeWord's automatic
    training on a Linux GPU host and placed in the models dir; setup steps documented without touching the
    one-click installer.
  - Limitation documented: Use page must stay open with mic permission; mobile/background tabs may suspend audio.

### 6.2 Server (`speech/api.py` DialogSession)

- Extend `ws_dialog` message handling with `ptt` and `wake` message types.
- PTT: `down` opens the utterance gate (include frames from press; bypass idle gating) and prevents VAD silence
  from auto-committing while held; VAD/STT partials still run. `up` forces a cut and commits immediately if speech
  or a partial exists, no-op if silent; guard against duplicate commit (release after already committed; keep
  `tests/test_commit_once.py` green). Max-utterance cap still applies.
- Wake: `detected` resets VAD/utterance state and accepts following frames as a fresh utterance; pre-roll handles
  the phrase. Idle timeout handled client-side. Existing clients that never send new messages behave exactly as
  before.

## 7. Tests and verification

- New pytest suites:
  - STT service contract + auth (ASR request/response shape matches local engine, limits, token refusal);
    gateway remote-STT path (configured URL, skipped local model load, error handling, stale partial behavior).
  - GPU service LAN guards: embedder/vision token acceptance/refusal, `/ws/vlm_feed` token peer allowed while
    browser/tunnel refused.
  - `remote_auth`: login flow, cookie flags/expiry/tamper, WS rejection/acceptance, loopback bypass, forwarded
    tunnel request not local, `CF-Connecting-IP` trust only from loopback, rate-limit buckets, logout.
  - Providers: migration from `openai_compat.json`, per-provider options per role, key binding, headers/session id,
    token usage recording without cost, old compat routes as aliases.
  - Ports: defaults consistency across example/code/tests.
- Update existing tests touching ports, local guard, compat, commit/mic behavior.
- JS checks: PTT state machine (no frames while idle, down/up semantics), wake worker offline WAV parity/threshold
  and “no WS traffic before detection”.
- Manual matrix:
  1. Existing single-host launch still works.
  2. Always-on gateway+brain with all GPU services on a separate host: voice and text turns work over LAN tokens;
     wrong token refused.
  3. GPU host offline: login/UI/text chat work; voice capabilities show unavailable and recover when GPU returns.
  4. Tunnel: public https hostname -> login -> chat/WS works; unauth API/WS refused; local-only actions denied;
     rate limits trigger; direct LAN access to gateway impossible (loopback bind).
  5. OpenCode Go and Vercel provider detect + live turns per role; token usage summary shows reported tokens.
  6. Local VLM on GPU works through remote `AMIKA_VLM_URL` and tokenized feed.
  7. PTT button/key/pet hotkey, toggle, and wake word (zero WS audio until wake, returns to armed after reply).

## 8. Implementation order

1. Fork workflow, 8028-block port defaults (including 8034), deployment templates:
   `deploy/always-on/` (gateway, brain, messengers, cloudflared) and `deploy/gpu/` (independent STT, TTS, VLM,
   embedder units).
2. STT extraction: shared ASR engine module, `speech/stt_api.py`, `AMIKA_STT_URL` gateway path, voice capability
   statuses. Verify a full voice turn with STT/TTS/VLM/embedder remote while gateway+brain stay always-on.
3. Tunnel + built-in login/rate limits on the always-on gateway.
4. GPU service LAN exposure + service tokens/firewall (VLM feed, embedder, STT, TTS).
5. Named providers with token-usage recording/summary and Setup UI.
6. Mic modes (PTT all sources, toggle, browser-local wake word) and pet hotkey.
7. Docs: `deploy/README.md`, `docs/fork/` notes, upstream sync instructions, manual test pass.

## 9. Assumptions and risks

- Ports are read as the consecutive block 8028–8034; change the mapping in one place if a different block is wanted.
- LAN links are plaintext; service tokens cross the LAN in clear text. Acceptable for a trusted LAN; WireGuard/mTLS
  can be added later without changing service contracts.
- Topology: brain+gateway are co-located on the always-on host; if gateway ever moves elsewhere, brain's
  `LocalOnly` policy would need an explicit authenticated-peer extension.
- Multiple GPU workers: STT is stateless per request; TTS/VLM/embedder are single configured endpoints per service
  unless a LAN proxy/pool is placed in front. Embedder model/tag must match memory vectors when moving hosts.
- Wake word custom phrase quality depends on the trained classifier; pretrained fallback avoids blocking; wake
  detection requires the Use page open and mic permission.
- Upstream drift: core touch points are small and env-gated so `git merge upstream/main` conflicts stay localized;
  personal configs and deployment files never enter git.
