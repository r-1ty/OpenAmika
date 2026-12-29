/* Browser-side wake-word detector: openWakeWord (ONNX, WASM via onnxruntime-web), running in a module Worker.
 * Receives 16 kHz Int16 PCM frames from the Use page's AudioWorklet. No audio leaves the browser until a wake word
 * fires; the page then streams the pre-roll and following frames to the gateway.
 *
 * Protocol:
 *   in:  {type:"init", baseUrl, model, label, threshold, frames, wasmPaths}
 *        {type:"config", threshold, frames}
 *        {type:"pcm", buffer: ArrayBuffer}          (Int16Array of 16 kHz mono samples; any length)
 *        {type:"reset"}
 *   out: {type:"ready", models} | {type:"error", message} | {type:"detected", score, label} | {type:"score", score}
 */
import { OpenWakeWord, configureOrt } from "./vendor/wake/oww/openwakeword.js";

const TARGET = 1280;            // openWakeWord feature step: 80 ms at 16 kHz
let oww = null;
let label = "wake";
let threshold = 0.5;
let needFrames = 2;
let streak = 0;
let busy = false;
let pending = [];
let accum = new Int16Array(0);
let errorSent = false;

function fail(message) {
  if (errorSent) return;
  errorSent = true;
  self.postMessage({ type: "error", message: String(message || "wake word unavailable") });
}

self.onmessage = (event) => {
  const msg = event.data || {};
  if (msg.type === "init") { init(msg); return; }
  if (msg.type === "config") { configure(msg); return; }
  if (msg.type === "pcm") {
    if (!oww || !msg.buffer) return;
    push(new Int16Array(msg.buffer));
    pump();
    return;
  }
  if (msg.type === "reset") {
    pending = [];
    accum = new Int16Array(0);
    streak = 0;
    if (oww) oww.reset().catch(() => {});
    self.postMessage({ type: "reset" });
  }
};

function configure(msg) {
  if (Number.isFinite(Number(msg.threshold))) threshold = Math.min(0.99, Math.max(0.05, Number(msg.threshold)));
  if (Number.isFinite(Number(msg.frames))) needFrames = Math.max(1, Math.min(8, Math.round(Number(msg.frames))));
  if (msg.label) label = String(msg.label);
}

async function init(msg) {
  try {
    configureOrt({ wasmPaths: msg.wasmPaths || "/ui/vendor/wake/ort/", numThreads: 1, simd: true });
    const base = msg.baseUrl || "/ui/vendor/wake/models/";
    label = msg.label || "wake";
    configure(msg);
    oww = await OpenWakeWord.create({
      baseUrl: base,
      wakewordModels: [{ name: label, url: base + (msg.model || "hey_jarvis_v0.1.onnx") }],
      threshold: 0.99,                       // detection uses the threshold + consecutive-frames rule below
      executionProviders: ["wasm"],
    });
    self.postMessage({ type: "ready", models: oww.modelNames });
  } catch (error) {
    fail(error && error.message ? error.message : error);
  }
}

function push(pcm) {
  const merged = new Int16Array(accum.length + pcm.length);
  merged.set(accum, 0);
  merged.set(pcm, accum.length);
  accum = merged;
  while (accum.length >= TARGET) {
    pending.push(accum.slice(0, TARGET));
    accum = accum.slice(TARGET);
  }
}

async function pump() {
  if (busy || !oww) return;
  busy = true;
  try {
    while (pending.length) {
      const chunk = pending.shift();
      const predictions = await oww.predict(chunk);
      let best = 0;
      for (const key of Object.keys(predictions || {})) {
        const value = Number(predictions[key]);
        if (Number.isFinite(value) && value > best) best = value;
      }
      if (best > 0.01) self.postMessage({ type: "score", score: best });
      if (best >= threshold) {
        streak += 1;
        if (streak >= needFrames) {
          streak = 0;
          self.postMessage({ type: "detected", score: best, label });
        }
      } else {
        streak = 0;
      }
    }
  } catch (error) {
    fail(error && error.message ? error.message : error);
  } finally {
    busy = false;
  }
}
