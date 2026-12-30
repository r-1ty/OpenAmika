#!/usr/bin/env python3
"""Benchmark the vendored GPT-SoVITS voice engine directly (no Socket.IO server).

Examples:
  python scripts/bench_tts.py --gpt-sovits-dir /path/to/GPT-SoVITS \
      --speakers-dir /path/to/Speakers --cache-dir /tmp/tts-bench-cache --out /tmp/tts-after
  ... -- --no-half --weight-quant int8 --weight-quant-scope gpt --no-prompt-cpu

Prints one JSON row per take and writes WAVs plus metrics.json. Uses the same clips and seed as the before/after
quality comparison, with the stage timings upstream prints after each run.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "vendor" / "tts-engine" / "main.py"
if str(ENGINE.parent) not in sys.path:
    sys.path.insert(0, str(ENGINE.parent))

CLIPS = [
    # (name, spoken text, engine language code, emotion tag); the Socket.IO server removes the tag before synth()
    ("en_neutral", "Good morning, I slept so well last night.", "en", "neutral1"),
    ("en_happy", "I'm so happy to see you today!", "en", "happy2"),
    ("zh_neutral", "今天也辛苦了，早点休息吧。", "zh", "neutral1"),
    ("ja_happy", "おかえりなさい、今日もおつかれさま。", "ja", "happy1"),
    ("en_sad", "I really miss you when you are away.", "en", "sad2"),
    ("en_whisper", "Come closer, I have a secret to tell you.", "en", "whisper1"),
    ("en_caring", "Take a deep breath and tell me what happened.", "en", "caring1"),
    ("en_turn", "Good morning. I slept so well last night.", "en", "neutral1"),
]


def load_voice_module():
    spec = importlib.util.spec_from_file_location("openamika_voice_bench", ENGINE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def save_wav(path: Path, pcm, sr: int) -> None:
    import numpy as np
    data = np.asarray(pcm, dtype=np.int16).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--character", default="MekaHime_Amika")
    ap.add_argument("--only", default="", help="comma-separated clip names (default: all)")
    ap.add_argument("--hold-vram-mb", type=int, default=0,
                    help="reserve this much GPU memory before loading (A/B under equal free-VRAM conditions)")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("engine_args", nargs="*", help="extra args after -- are passed to the voice engine")
    args = ap.parse_args()
    voice = load_voice_module()
    voice.install_stdout_router()      # lets _Quiet capture upstream's stage timing line when not --verbose
    argv = [a for a in args.engine_args]
    if argv and argv[0] == "--":
        argv = argv[1:]
    no = ["--character", args.character]
    if args.no_warmup:
        no.append("--no-warmup")
    vargs = voice.parse_args(no + argv)
    args.out = args.out.resolve()      # upstream changes its working directory during prepare_upstream()
    args.out.mkdir(parents=True, exist_ok=True)
    speakers = voice.discover_speakers(vargs.speakers_dir.resolve())
    held = None
    if args.hold_vram_mb > 0:
        import torch
        held = torch.empty(args.hold_vram_mb * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ffmpeg = voice.find_ffmpeg(vargs.ffmpeg)
    engine = voice.VoiceEngine(vargs, speakers, ffmpeg)
    t0 = time.perf_counter()
    engine.load(args.character)
    load_s = time.perf_counter() - t0
    warm_s = 0.0
    if not vargs.no_warmup:
        t1 = time.perf_counter()
        engine.warmup()
        warm_s = time.perf_counter() - t1
    print(json.dumps({"event": "loaded", "load_s": round(load_s, 3), "warmup_s": round(warm_s, 3),
                      "health": {"weight_quant": engine.weight_quant, "scope": engine.weight_quant_scope,
                                 "layers": engine.quantized_layers, "prompt_cpu": engine.prompt_cpu,
                                 "half": engine.half, "notes": engine.notes, **engine.vram()}}), flush=True)
    rows = []
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    clips = [c for c in CLIPS if not only or c[0] in only]
    for rep in range(args.repeat):
        for name, text, lang, tag in clips:
            r = engine.synth(text, tag, lang, {"seed": args.seed})
            suffix = "" if rep == 0 else f"_r{rep}"
            path = args.out / f"{name}{suffix}.wav"
            save_wav(path, r["pcm"], r["sr"])
            duration = len(r["pcm"]) / float(r["sr"])
            row = {"name": name, "repeat": rep, "file": path.name, "text": text, "language": lang,
                   "seed": args.seed, "audio_duration": round(duration, 3),
                   "synth_s": round(r["synth_s"], 4), "rtf": round(r["synth_s"] / duration, 4) if duration else None,
                   "stages": [round(x, 4) for x in r["stages"]], "retried": r["retried"],
                   "tag": r["tag"], "warning": r["warning"], **engine.vram()}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {"load_s": load_s, "warmup_s": warm_s, "weight_quant": engine.weight_quant,
               "scope": engine.weight_quant_scope, "quantized_layers": engine.quantized_layers,
               "prompt_cpu": engine.prompt_cpu, "rows": rows, "vram": engine.vram()}
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
