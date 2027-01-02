// LocalNPC Web Worker wrapper — runs ONNX inference off the main game thread.
// Usage in browser (main thread):
//   import { createLocalNPCWorker } from "./localnpc-worker.js";
//   const npc = await createLocalNPCWorker({
//     modelUrl: "./model_int8.onnx",       // or prefillUrl + decodeUrl
//     tokenizerUrl: "./tokenizer.json",
//     ortScriptUrl: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js",
//   });
//   const out = await npc.generate({ type: "npc", mood: "grumpy", bestOf: 3, seed: "guard-1" });

import { LocalNPC } from "./localnpc.js";

const DEFAULT_ORT_SCRIPT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";

// Detect if running inside a dedicated Web Worker.
const isWorkerContext =
  typeof WorkerGlobalScope !== "undefined" &&
  typeof self !== "undefined" &&
  self instanceof WorkerGlobalScope;

if (isWorkerContext) {
  let instance = null;
  const activeControllers = new Map();

  async function ensureOrt(ortScriptUrl) {
    if (globalThis.ort) return globalThis.ort;
    const url = ortScriptUrl || DEFAULT_ORT_SCRIPT;
    if (typeof importScripts === "function") {
      importScripts(url);
      if (globalThis.ort) return globalThis.ort;
    }
    const mod = await import(url);
    return mod.default || mod;
  }

  self.onmessage = async (event) => {
    const msg = event.data || {};
    const { id, type } = msg;

    if (type === "load") {
      try {
        const ort = await ensureOrt(msg.ortScriptUrl);
        instance = await LocalNPC.load({
          modelUrl: msg.modelUrl,
          prefillUrl: msg.prefillUrl,
          decodeUrl: msg.decodeUrl,
          tokenizerUrl: msg.tokenizerUrl,
          wasmPaths: msg.wasmPaths,
          executionProviders: msg.executionProviders,
          banWords: msg.banWords,
          boostWords: msg.boostWords,
          boostBias: msg.boostBias,
          banSpecialTokens: msg.banSpecialTokens,
          repetitionPenalty: msg.repetitionPenalty,
          topP: msg.topP,
          bestOf: msg.bestOf,
          minChars: msg.minChars,
          maxChars: msg.maxChars,
          vars: msg.vars,
          onMissingVar: msg.onMissingVar,
          ort,
        });
        self.postMessage({
          id,
          type: "loaded",
          useKVCache: instance.useKVCache,
        });
      } catch (err) {
        self.postMessage({ id, type: "error", error: err?.message || String(err) });
      }
      return;
    }

    if (type === "cancel") {
      const ctrl = activeControllers.get(id);
      if (ctrl) ctrl.abort();
      return;
    }

    if (type === "generate") {
      if (!instance) {
        self.postMessage({ id, type: "error", error: "LocalNPC worker is not loaded yet." });
        return;
      }
      const ctrl = new AbortController();
      activeControllers.set(id, ctrl);
      try {
        const result = await instance.generate({
          ...msg.options,
          signal: ctrl.signal,
          onToken: msg.stream
            ? (tokEvent) => self.postMessage({ id, type: "token", event: tokEvent })
            : null,
        });
        self.postMessage({ id, type: "result", result });
      } catch (err) {
        self.postMessage({ id, type: "error", error: err?.message || String(err) });
      } finally {
        activeControllers.delete(id);
      }
    }
  };
}

/**
 * Spawns a LocalNPC module Web Worker and returns a Promise-based client handle.
 */
export async function createLocalNPCWorker(config = {}) {
  const workerUrl = config.workerUrl || import.meta.url;
  const worker = new Worker(workerUrl, { type: "module" });
  let nextId = 1;
  const pending = new Map();

  worker.onmessage = (event) => {
    const msg = event.data || {};
    const entry = pending.get(msg.id);
    if (!entry) return;

    if (msg.type === "token") {
      entry.onToken?.(msg.event);
      return;
    }
    if (msg.type === "loaded") {
      pending.delete(msg.id);
      entry.resolve({ useKVCache: msg.useKVCache });
      return;
    }
    if (msg.type === "result") {
      pending.delete(msg.id);
      entry.resolve(msg.result);
      return;
    }
    if (msg.type === "error") {
      pending.delete(msg.id);
      entry.reject(new Error(msg.error));
    }
  };

  worker.onerror = (err) => {
    for (const [, entry] of pending) {
      entry.reject(new Error(err.message || "Worker error"));
    }
    pending.clear();
  };

  const loadId = nextId++;
  const loadInfo = await new Promise((resolve, reject) => {
    pending.set(loadId, { resolve, reject });
    worker.postMessage({
      id: loadId,
      type: "load",
      ...config,
    });
  });

  return {
    useKVCache: loadInfo.useKVCache,
    generate(options = {}) {
      const id = nextId++;
      const { signal, onToken, ...rest } = options;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject, onToken });

        if (signal) {
          if (signal.aborted) {
            worker.postMessage({ id, type: "cancel" });
          } else {
            signal.addEventListener(
              "abort",
              () => worker.postMessage({ id, type: "cancel" }),
              { once: true },
            );
          }
        }

        worker.postMessage({
          id,
          type: "generate",
          options: rest,
          stream: typeof onToken === "function",
        });
      });
    },
    terminate() {
      for (const [, entry] of pending) {
        entry.reject(new Error("LocalNPC worker terminated."));
      }
      pending.clear();
      worker.terminate();
    },
  };
}
