// Persistent SenseVoice.cpp worker for OpenAmika's STT service.
//
// Protocol (stdin/stdout, binary frames on stdin, one JSON line per reply on stdout):
//   request:  uint32 little-endian byte length, followed by that many bytes of raw 16 kHz mono s16le PCM
//   length 0: clean shutdown
//   reply:    {"raw": "<|zh|><|\u00a0NEUTRAL|>...text..."}  or  {"error": "..."}
//
// Built by scripts/setup_stt_ggml.py against a pinned SenseVoice.cpp checkout (MIT) and its ggml submodule
// (Vulkan-enabled build by default; --no-gpu runs on CPU). Model loading and inference live here; auth, HTTP,
// limits and tag handling stay in speech/stt_api.py / speech/ggml_engine.py.

#include "common.h"
#include "sense-voice.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

constexpr uint32_t MAX_PCM_BYTES = 8u * 1024u * 1024u;  // plenty for 60 s of 16-bit 16 kHz mono

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void reply_text(const std::string & raw) {
    std::string line = "{\"raw\":\"" + json_escape(raw) + "\"}\n";
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

void reply_error(const std::string & error) {
    std::string line = "{\"error\":\"" + json_escape(error) + "\"}\n";
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

bool read_exact(void * dst, size_t n) {
    if (n == 0) return true;
    return std::fread(dst, 1, n, stdin) == n;
}

std::string tokens_to_raw(const sense_voice_context * ctx) {
    std::string raw;
    if (!ctx || !ctx->state) return raw;
    const std::vector<int> & ids = ctx->state->ids;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0 && ids[i] == ids[i - 1]) continue;
        const int id = ids[i];
        if (id == 0) continue;
        auto it = ctx->vocab.id_to_token.find(id);
        if (it != ctx->vocab.id_to_token.end()) raw += it->second;
    }
    return raw;
}

}  // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string model;
    std::string language = "auto";
    int threads = std::min(4, static_cast<int>(std::thread::hardware_concurrency()));
    bool use_gpu = true;
    bool flash_attn = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) model = argv[++i];
        else if ((arg == "-l" || arg == "--language") && i + 1 < argc) language = argv[++i];
        else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--no-gpu") use_gpu = false;
        else if (arg == "--flash-attn") flash_attn = true;
        else if (arg == "-h" || arg == "--help") {
            std::fprintf(stderr,
                "usage: %s -m model.gguf [-t threads] [--no-gpu] [--flash-attn] [-l auto|zh|en|yue|ja|ko]\n",
                argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "sense-voice-worker: unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "sense-voice-worker: --model is required\n");
        return 2;
    }
    if (threads < 1) threads = 1;

    struct sense_voice_context_params cparams = sense_voice_context_default_params();
    cparams.use_gpu = use_gpu;
    cparams.flash_attn = flash_attn;
    cparams.use_itn = true;

    struct sense_voice_context * ctx = sense_voice_small_init_from_file_with_params(model.c_str(), cparams);
    if (!ctx) {
        std::fprintf(stderr, "sense-voice-worker: failed to load model %s\n", model.c_str());
        return 3;
    }
    ctx->language_id = sense_voice_lang_id(language.c_str());
    std::fprintf(stderr, "sense-voice-worker: ready (model=%s, threads=%d, gpu=%s, flash_attn=%s, language=%s)\n",
                 model.c_str(), threads, use_gpu ? "on" : "off", flash_attn ? "on" : "off", language.c_str());

    for (;;) {
        uint32_t length = 0;
        if (!read_exact(&length, sizeof(length))) break;
        if (length == 0) break;
        if (length > MAX_PCM_BYTES) {
            reply_error("PCM frame is too large");
            // Cannot safely resynchronize after a bad frame length; exit and let the service restart us.
            break;
        }
        std::vector<int16_t> pcm16(length / sizeof(int16_t));
        if (length % 2 != 0) {
            reply_error("PCM16 audio must have an even number of bytes");
            break;
        }
        if (!read_exact(pcm16.data(), length)) break;
        if (pcm16.empty()) {
            reply_text("");
            continue;
        }
        std::vector<double> samples(pcm16.size());
        for (size_t i = 0; i < pcm16.size(); ++i) samples[i] = static_cast<double>(pcm16[i]) / 32768.0;

        sense_voice_full_params wparams = sense_voice_full_default_params(SENSE_VOICE_SAMPLING_GREEDY);
        wparams.strategy = SENSE_VOICE_SAMPLING_GREEDY;
        wparams.print_progress = false;
        wparams.print_timestamps = false;
        wparams.no_timestamps = true;
        wparams.debug_mode = false;
        wparams.language = language.c_str();
        wparams.n_threads = threads;
        wparams.greedy.best_of = 1;
        wparams.beam_search.beam_size = 1;

        ctx->state->duration = static_cast<float>(samples.size()) / 16000.0f;
        ctx->state->ids.clear();
        const int rc = sense_voice_full_parallel(ctx, wparams, samples, static_cast<int>(samples.size()), 1);
        if (rc != 0) {
            reply_error("SenseVoice inference failed (code " + std::to_string(rc) + ")");
            continue;
        }
        reply_text(tokens_to_raw(ctx));
    }
    return 0;
}
