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
trusted LAN; LAN traffic is plain HTTP/WebSocket with a shared service token (`AMIKA_SERVICE_TOKEN`, sent as
`X-Amika-Service-Token`) required by OpenAmika's own GPU services: STT, embedder and TTS. Run `loginctl enable-linger`
once per host so units start at boot.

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

# GPU host: only the enabled services, each with ONE accelerator extra (see "GPU compatibility and profiles")
uv sync --project deploy/services/stt --frozen --extra cu128    # default: NVIDIA Turing/RTX 20xx+
# uv sync --project deploy/services/stt --frozen --extra cu126  # GTX 9xx/10xx (legacy CUDA 12.6)
# uv sync --project deploy/services/stt --frozen --extra cpu    # PyTorch CPU
# uv sync --project deploy/services/stt --frozen --extra ggml   # torch-free SenseVoice.cpp Vulkan/CPU
uv sync --project deploy/services/embedder --frozen --extra cu128  # default: NVIDIA Turing/RTX 20xx+
# uv sync --project deploy/services/embedder --frozen --extra cu126  # GTX 9xx/10xx (legacy CUDA 12.6)
uv sync --project deploy/services/tts --frozen --extra cu128    # default: NVIDIA Turing/RTX 20xx+
# uv sync --project deploy/services/tts --frozen --extra cu126  # GTX 9xx/10xx (legacy CUDA 12.6)
# uv sync --project deploy/services/tts --frozen --extra cpu    # CPU (Polaris / CPU-only host)
```

The projects are independent on purpose: the gateway uses CPU PyTorch, the embedder uses CUDA PyTorch, and TTS pins
Python 3.11, numpy 1.26 and PyTorch 2.9. TTS therefore has its own lock rather than a conflicting shared workspace.
STT, the embedder and TTS select their PyTorch build through conflicting uv extras (`cu128` default, `cu126` legacy
CUDA; STT and TTS also have `cpu`); STT also has a torch-free `ggml` extra for the SenseVoice.cpp Vulkan/CPU backend.
The embedder has no CPU extra. There is no ROCm profile. uv's
cache shares identical package files between environments, and a host never receives environments or models for
services it does not run. Each project has one `uv.lock` covering every extra; sync with `--frozen`.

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
   - `AMIKA_SERVICE_TOKEN`: one long random value shared with the GPU host(s) for STT, the embedder and TTS. It is not
     sent to the external VLM, which uses its own key/firewall.
   - `OPENAMIKA_ALLOWED_HOSTS`: the single public hostname, e.g. `amika.example.com`.
   - `AMIKA_AUTH_PASSWORD_HASH` and `AMIKA_SESSION_SECRET`:
     ```
     python speech/remote_auth.py hash-password
     python speech/remote_auth.py session-secret
     ```
     Put the generated hash in single quotes in `.env` (for example `AMIKA_AUTH_PASSWORD_HASH='scrypt$...'`):
     systemd-compose expands `$` in `.env`, and the scrypt hash contains literal dollar signs.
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
   - STT (torch backend): `python scripts/download_sensevoice.py` (standard library; downloads `speech/models/`).
   - STT (ggml/Vulkan or ggml/CPU backend): `python scripts/setup_stt_ggml.py` (builds the pinned SenseVoice.cpp
     worker under `vendor/stt-ggml/` and downloads a pinned GGUF to `speech/models/ggml/`; needs git, cmake, a C++17
     compiler and for Vulkan `glslc` + Vulkan headers/loader; `--model q8_0|fp16|q5_k`, `--cpu-only`, `--skip-*`).
   - Embedder: `uv run --project deploy/services/embedder --frozen --extra cu128 python brain/embed_server.py
     --download` (use the same `--extra cu126` on Maxwell/Pascal/Volta cards).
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
   `::`), `AMIKA_SERVICE_TOKEN` (same as always-on), devices, and the STT/TTS backend + tuning values for this card
   (start from a profile with `python scripts/gpu_profile.py apply <stt-profile> <tts-profile>`).
3. Edit `deploy/gpu/systemd-compose.yaml` (copy from `.example`) and keep only the services this host runs — one host
   can run any subset of STT, TTS and embedder, and each can live on a different GPU machine. Different cards/models
   are fine; pick devices/backends per service. Every service accepts a comma-separated `--host` list; `::` alone
   accepts IPv4 and IPv6 on the same port, while `0.0.0.0,::` binds separate per-family listeners. Healthchecks use
   `${GPU_HEALTH_HOST}` so they keep working with IPv6 literals and wildcard binds. There is no vision unit: put
   your VLM server under your own process manager.
4. `sc up` in `deploy/gpu`.
5. Firewall on the GPU host (both IPv4 and IPv6 rules):
   - 8031 (TTS), 8034 (STT), 8032 (embedder): allow only the always-on host's IPv4/IPv6 address(es) (they also
     require the service token).
   - The external VLM port (8033 by convention): allow the always-on host, and protect it with its own API key or
     network rules; do not expose it publicly.
6. A custom wake word ("hey amika") is a browser asset, not a GPU service: train an openWakeWord classifier and put
   it in `ui/vendor/wake/models/hey_amika.onnx` on the always-on host (see below).

## GPU compatibility and profiles

The existing CUDA 12.8 pins stay the default for NVIDIA Turing/RTX 20xx and newer. Per-service profiles add options
for older cards and tune the runtimes; profiles can be mixed on one host (for example `stt-vulkan` + `tts-cpu` on
Polaris, or `stt-cuda126` + `tts-cuda126` on a GTX 10).

| Profile | Hardware | STT | TTS | Service extra |
| --- | --- | --- | --- | --- |
| `stt-cuda128` / `tts-cuda128` | NVIDIA Turing / RTX 20xx+ (sm_75+) | PyTorch SenseVoice CUDA 12.8 | GPT-SoVITS CUDA 12.8, fp16, batch 4, CUDA graphs | `cu128` (default) |
| `stt-cuda126` / `tts-cuda126-8g` | NVIDIA Maxwell/Pascal/Volta with 8 GB+ (GTX 1070/1080, P100; driver R560–R580) | PyTorch SenseVoice CUDA 12.6, fp32 compute, int8 weight storage | GPT-SoVITS CUDA 12.6, fp32 compute, fused CUDA FP32 fast path, batch 4 | `cu126` |
| `stt-cuda126` / `tts-cuda126` | NVIDIA Maxwell/Pascal/Volta with under 8 GB (driver R560–R580) | PyTorch SenseVoice CUDA 12.6, fp32 compute, int8 weight storage | GPT-SoVITS CUDA 12.6, fp32, fused CUDA FP32 fast path, batch 1, BERT/HuBERT prompt encoders on CPU | `cu126` |
| `stt-vulkan` | Any Vulkan GPU (Polaris gfx803, older AMD/Intel, GTX 10 alternative) | SenseVoice.cpp ggml Vulkan, q8_0 GGUF | — | `ggml` |
| `stt-cpu` | No usable GPU | SenseVoice.cpp ggml CPU (or `--backend torch --device cpu`) | — | `ggml` / `cpu` |
| `tts-cpu` | No supported GPU (Polaris gfx803, CPU-only host) | — | GPT-SoVITS CPU fp32, batch 1, tuned threads | `cpu` |

The embedder has matching `cu128` and `cu126` uv extras but no `gpu_profile.py` entry; on a GTX 10 sync it with
`uv sync --project deploy/services/embedder --frozen --extra cu126`. There is no ROCm profile (not tested). Notes:

- **GTX 10 (Pascal)**: PyTorch cu126 wheels still include sm_60/61 kernels, so both services stay on the same
  GPT-SoVITS/SenseVoice code and Amika's fine-tuned voice, with GPU acceleration. CUDA 12.6 is the last CUDA line with
  Pascal kernels, so these pins are terminal; stay on the R580 driver branch (R560 already works with cu126). The
  `pascal-fp32` runtime profile uses FP32, math SDPA and the fused CUDA fast path (Pascal fp16 is slow). On 8 GB
  cards the `tts-cuda126-8g` profile keeps the prompt encoders on the GPU and uses batch 4; the fused path stores the
  AR decoder's transformer linears as INT8 (about 1.36 GB allocated in the lab with prompt encoders on CPU, vs
  1.70 GB before it). `tts-cuda126` (under 8 GB) puts BERT/HuBERT on the CPU and uses batch 1 so the service fits a
  3 GB card; first use of a new emotion and Chinese/Japanese target text are slower there (see the measured notes
  below). Do not use cu128 on Pascal: those wheels start at sm_70.
- **Polaris gfx803** (and other Vulkan-only cards): use `stt-vulkan` with the torch-free `ggml` STT extra
  (`scripts/setup_stt_ggml.py`). TTS has no usable Vulkan GPT-SoVITS runtime for the current v2ProPlus voice, so
  `tts-cpu` runs the engine with the `cpu` runtime profile on CPU: `TTS_BATCH_SIZE=1` and `TTS_THREADS` set to
  physical cores (e.g. 4 on a 4-core/8-thread CPU). Expect slower-than-real-time output on weak CPUs.
- **Profiles and tuning env vars** (tuning resolution is CLI > env > engine profile):
  - Deployment profiles in `scripts/gpu_profiles/` choose the wheel extra, a runtime profile
    (`STT_PROFILE` / `TTS_PROFILE`) and only VRAM/device overrides. `apply` removes stale managed tuning keys when
    switching profiles.
  - STT runtime profiles (`speech/stt_profiles.py`): `torch-fp32` (default), `cuda-fp32`, `pascal-fp32` (int8-stored
    weights, FP32 compute), `vulkan`, `cpu`. Explicit overrides: `STT_BACKEND=torch|ggml`,
    `STT_DEVICE=auto|cuda:0|cpu`, `STT_PRECISION=fp32|fp16` (fp16 is slow on Pascal), `STT_WEIGHT_QUANT=off|half|int8`
    (torch only, keeps FP32 compute, requires `STT_PRECISION=fp32`), `STT_THREADS`, `STT_GGML_BIN`, `STT_GGML_MODEL`,
    `STT_GGML_GPU=1|0`, `STT_GGML_FLASH_ATTN=1|0`. `/health` reports backend, device, precision/weight quant/threads
    and ggml flags. `STT_GGML_FLASH_ATTN` is off by default (on a Polaris RX 570 it gave a small accuracy regression
    in testing); on a multi-GPU host force the ggml Vulkan card with
    `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` (or `VK_DRIVER_FILES=...`; use `nvidia_icd.json` for
    the NVIDIA card), since ggml picks the first Vulkan device.
  - TTS runtime profiles (`vendor/tts-engine/profiles.py`): `auto` (select by CUDA compute capability), `pascal-fp32`,
    `volta-fp32`, `turing-fp16`, `cpu`. Explicit overrides: `TTS_DEVICE=auto|cuda:0|cpu`, `TTS_HALF=1|0`,
    `TTS_BATCH_SIZE`, `TTS_CUDA_GRAPH=1|0`, `TTS_WEIGHT_QUANT=off|half|int8` (legacy `t2s_model` and SoVITS weights,
    FP32 compute, requires `TTS_HALF=0`), `TTS_WEIGHT_QUANT_SCOPE=all|gpt|sovits`, `TTS_SDPA=auto|math|default`,
    `TTS_FULL_STEP_GRAPH=1|0`, `TTS_CUDA_FP32_FAST_PATH=1|0`, `TTS_PROMPT_CPU=1|0`, `TTS_THREADS`, `TTS_REF_MAX_S`.
    `/api/health` reports `profile`, effective values, quantized layer counts, `prompt_cpu`, `sdpa`,
    `full_step_graph`, `cuda_fp32_fast_path` and `kernel_tuning`.
- **Measured STT notes** (GTX 1080 + RX 570, same 5.55 s sample, warmed median of 3): PyTorch cu126 fp32 on the
  GTX 1080 took 0.081 s (RTF 0.015; peak reserved 1224 MiB) without `inference_mode`; with `inference_mode` it is
  0.062 s (RTF 0.011; 1008 MiB). With `STT_WEIGHT_QUANT=int8` (FP32 compute, int8-stored Linear weights, quantized
  on the CPU before moving to the GPU) it is ~0.07 s (RTF ~0.013) at only 324 MiB peak reserved (nvidia-smi shows
  ~352 MiB total GPU use for the service, ~75% less VRAM). `STT_WEIGHT_QUANT=half` gives ~0.066 s and 540 MiB.
  ggml Vulkan q8_0 took 0.175 s on the GTX 1080 and 0.134 s on the RX 570; a doubled 11.1 s sample took about
  0.18 s on both Vulkan GPUs, so short ggml timings are dominated by fixed dispatch/graph overhead. On GTX 10,
  PyTorch cu126 with `STT_WEIGHT_QUANT=int8` is the fastest low-VRAM STT path; use ggml Vulkan where PyTorch has no
  usable GPU (Polaris or other Vulkan-only cards). The cold first PyTorch call adds ~0.6 s once.
- **Measured TTS notes** (GTX 1080, cu126, fp16 off, fixed seed 1234, warmed English line "Good morning, I slept so
  well last night.", 3.52 s clip): the live pre-change service took 0.99 s synth (GPT 0.83–0.86 s; RTF 0.28). The
  accelerated AR decoder is loaded separately by `AccelInference` and was never touched by the old
  `TTS_WEIGHT_QUANT`; that flag mostly saved VRAM and changed the waveform. After math SDPA and the first full-step
  graph, warmed RTF was ~0.17 (0.535 s for a 3.12 s sampled clip); comparing clip durations to claim an int8 speedup
  was misleading. The final `TTS_CUDA_FP32_FAST_PATH=1` path brings this 3.52 s clip to **0.269 s**
  (GPT stage 0.120 s, RTF 0.076; rest is SoVITS GPU work and post-processing) - about **3.7x** lower latency than
  the pre-change service. Other warmed clips (pre-change live -> final): happy 0.60 -> 0.19 s, Japanese 0.91 -> 0.26 s,
  sad 0.65 -> 0.20 s, whisper 0.81 -> 0.23 s, caring 0.69 -> 0.22 s, two-sentence turn 0.92 -> 0.25 s. Chinese
  warmed GPT is 0.097 s, but the lab's isolated instance had `TTS_PROMPT_CPU=1` to fit beside the live service, so
  its total (0.86 s) included a 0.65 s Chinese prompt encoding; the 8 GB profile keeps prompt encoders on GPU.
  Runtime shims also run synthesis under `torch.inference_mode()` and cache the v2ProPlus speaker embedding per
  reference. VITS weight normalization is materialized at load (removing per-request recomputation and ~0.12 GB of
  norm buffers).
  Nsight showed why the GPT decoder was the bottleneck: about 58,000 GPU kernels per 3 s request (average ~7 us),
  with GPT ~396 ms of GPU time and SoVITS actually ~123 ms (the upstream SoVITS timer only measures CPU launch,
  ~0.04 s). The Triton fast path replaces the AR decoder's 96 transformer linears with fused INT8 weight-only
  kernels (the 1025-way output head and BERT projection stay FP32 to preserve sampling quality; 2-4 row decode
  shares each weight block), fuses batched attention (KV write + QK + online softmax + PV), fuses residual add +
  LayerNorm and ReLU, combines forward and token step in one CUDA graph per batch size, uses a dequantize+cuBLAS
  GEMM for prefill, and shortlists the top 100 logits in the sampler. Prefill alone dropped from ~25 ms (per-row
  batch-1 kernel) to ~11 ms; decode linears are ~0.5 ms/token. SoVITS is still FP32 and now roughly half the request
  (cuDNN convolutions ~0.10 s); further gains there need fused conv/TensorRT or a newer GPU. All 8 warmed final clips
  were transcribed identically by the live SenseVoice STT service and are in `tts-samples-gtx1080/` for listening;
  the Triton path allocates ~1.36 GB with prompt encoders on CPU (vs 1.70 GB without it). Profiles use
  `TTS_WEIGHT_QUANT=off`. Longer single sentences keep the speedup (15.3 s clip 4.19 s live -> 1.01 s final,
  RTF 0.272 -> 0.066). Multi-sentence replies were the remaining gap: batches larger than one previously used
  upstream's token loop; with combined batch graphs and batched kernels a 4-sentence reply went from 3.31 s live
  (RTF 0.17) to 1.27 s final (RTF 0.061), and an 8-sentence reply from 3.47 s to 1.35 s (RTF 0.070), about 2.6x
  faster. All long-clip outputs had no dropout-guard retries or warnings and transcribed correctly under the live
  STT service. `weight_quant.py` still materializes VITS weight-norm hooks before compression, with a regression
  test, because copying the stale `.weight` collapses output to near silence.
- `python scripts/gpu_profile.py list` shows all profiles; `show <name>` prints their env/engine profile and sync
  command; `apply <stt> <tts> [--env-file ...]` merges the profiles into `deploy/gpu/.env` without touching
  paths/token and clears stale tuning keys for the selected services; `detect` inspects `nvidia-smi`/`vulkaninfo`
  and recommends profiles (override with `--compute-cap 6.1`).
- Adding a card generation: add its kernel launch settings in `vendor/tts-engine/accel/tuning.py`, its runtime
  profile in `vendor/tts-engine/profiles.py` (or `speech/stt_profiles.py`), and its deployment profile/target in
  `scripts/gpu_profiles/`; tests validate that the registry references real engine profiles and wheel extras.
- When switching extras in an existing `.venv`, stop the service first: `uv sync` replaces the installed torch build
  in place. STT/TTS can also live on separate GPU hosts (different extras per host).
- The single-host `scripts/setup_tts.py` keeps its existing CUDA/CPU/MPS behaviour (no cu126 option there).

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
