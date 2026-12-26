// LocalNPC — Standalone ES module for byte-level BPE + ONNX Runtime Web inference

const DEFAULT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8", { fatal: false });

function sampleTopK(logits, temperature, topK) {
  const k = Math.min(Math.max(1, topK), logits.length);
  const temp = Math.max(1e-5, temperature);
  const scaled = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = logits[i] / temp;
  }

  const indices = new Int32Array(logits.length);
  for (let i = 0; i < logits.length; i++) indices[i] = i;
  indices.sort((a, b) => scaled[b] - scaled[a]);

  const topIdx = indices.subarray(0, k);
  const maxLogit = scaled[topIdx[0]];
  const probs = new Float64Array(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp(scaled[topIdx[i]] - maxLogit);
    probs[i] = p;
    sum += p;
  }

  let r = Math.random() * sum;
  for (let i = 0; i < k; i++) {
    r -= probs[i];
    if (r <= 0) return topIdx[i];
  }
  return topIdx[k - 1];
}

export class LocalNPC {
  constructor(session, tokenizerData) {
    this.session = session;
    this.inputName = session.inputNames[0] || "input_ids";
    this.outputName = session.outputNames[0];
    this._initTokenizer(tokenizerData);
  }

  static async load(modelUrl, tokenizerUrl, options = {}) {
    const ort = options.ort || globalThis.ort;
    if (!ort) {
      throw new Error("onnxruntime-web (global `ort`) is not loaded.");
    }
    ort.env.wasm.wasmPaths = options.wasmPaths || DEFAULT_WASM_PATHS;

    const [tokResp, session] = await Promise.all([
      fetch(tokenizerUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch tokenizer (${tokenizerUrl}): HTTP ${r.status}`);
        return r.json();
      }),
      ort.InferenceSession.create(modelUrl, {
        executionProviders: options.executionProviders || ["wasm"],
      }),
    ]);

    return new LocalNPC(session, tokResp);
  }

  _initTokenizer(tok) {
    const merges = (tok.merges || []).map((m) => [m[0], m[1]]);
    const rawSpecial = tok.special_tokens;

    if (Array.isArray(rawSpecial)) {
      const baseId = 256 + merges.length;
      this.special = {};
      rawSpecial.forEach((s, i) => {
        this.special[s] = baseId + i;
      });
    } else {
      this.special = rawSpecial || {};
    }

    this.revSpecial = {};
    for (const [k, v] of Object.entries(this.special)) {
      this.revSpecial[v] = k;
    }

    this.idToBytes = new Map();
    for (let i = 0; i < 256; i++) {
      this.idToBytes.set(i, new Uint8Array([i]));
    }

    this.mergeRank = new Map();
    merges.forEach(([a, b], idx) => {
      const bytesA = this.idToBytes.get(a);
      const bytesB = this.idToBytes.get(b);
      const combined = new Uint8Array(bytesA.length + bytesB.length);
      combined.set(bytesA, 0);
      combined.set(bytesB, bytesA.length);
      this.idToBytes.set(256 + idx, combined);
      this.mergeRank.set(`${a},${b}`, idx);
    });
  }

  encode(text) {
    const ids = [];
    const specialEntries = Object.entries(this.special);
    let i = 0;

    while (i < text.length) {
      let matched = null;
      for (const [sStr, sId] of specialEntries) {
        if (text.startsWith(sStr, i)) {
          matched = [sStr, sId];
          break;
        }
      }
      if (matched) {
        ids.push(matched[1]);
        i += matched[0].length;
        continue;
      }

      let j = i + 1;
      while (j < text.length && !specialEntries.some(([s]) => text.startsWith(s, j))) {
        j++;
      }

      let chunk = Array.from(utf8Encoder.encode(text.slice(i, j)));
      while (chunk.length >= 2) {
        let bestPair = null;
        let bestRank = Infinity;
        for (let k = 0; k < chunk.length - 1; k++) {
          const rank = this.mergeRank.get(`${chunk[k]},${chunk[k + 1]}`);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestPair = [chunk[k], chunk[k + 1]];
          }
        }
        if (!bestPair) break;

        const newId = 256 + bestRank;
        const out = [];
        let k = 0;
        while (k < chunk.length) {
          if (k < chunk.length - 1 && chunk[k] === bestPair[0] && chunk[k + 1] === bestPair[1]) {
            out.push(newId);
            k += 2;
          } else {
            out.push(chunk[k]);
            k += 1;
          }
        }
        chunk = out;
      }

      ids.push(...chunk);
      i = j;
    }

    return ids;
  }

  decode(ids) {
    let byteBuf = [];
    const out = [];

    for (const idx of ids) {
      if (this.revSpecial[idx] !== undefined) {
        if (byteBuf.length > 0) {
          out.push(utf8Decoder.decode(new Uint8Array(byteBuf)));
          byteBuf = [];
        }
        out.push(this.revSpecial[idx]);
      } else if (this.idToBytes.has(idx)) {
        const bytes = this.idToBytes.get(idx);
        for (let i = 0; i < bytes.length; i++) {
          byteBuf.push(bytes[i]);
        }
      }
    }

    if (byteBuf.length > 0) {
      out.push(utf8Decoder.decode(new Uint8Array(byteBuf)));
    }

    return out.join("");
  }

  async generate({
    type = "npc",
    mood = "grumpy",
    prefix = "",
    prompt = null,
    temperature = 0.65,
    topK = 30,
    maxNewTokens = 64,
    contextWindow = 256,
    signal = null,
    onToken = null,
  } = {}) {
    const resolvedPrompt =
      prompt !== null
        ? prompt
        : `<|type:${type}|> <|mood:${mood}|>${prefix ? ` ${prefix}` : ""}`;

    const ids = this.encode(resolvedPrompt);
    const endId = this.special["<|end|>"];
    const ort = globalThis.ort;
    const generated = [];
    const t0 = performance.now();
    let stopped = false;

    for (let step = 0; step < maxNewTokens; step++) {
      if (signal && signal.aborted) {
        break;
      }

      const windowIds = ids.slice(-contextWindow);
      const inputData = BigInt64Array.from(windowIds, (v) => BigInt(v));
      const tensor = new ort.Tensor("int64", inputData, [1, windowIds.length]);
      const results = await this.session.run({ [this.inputName]: tensor });
      const output = results[this.outputName];

      const vocabSize = output.dims[output.dims.length - 1];
      const seqLen = output.dims[1];
      const offset = (seqLen - 1) * vocabSize;
      const lastLogits = output.data.subarray(offset, offset + vocabSize);

      const nxt = sampleTopK(lastLogits, temperature, topK);
      ids.push(nxt);

      if (nxt === endId) {
        stopped = true;
        if (onToken) {
          onToken({
            tokenId: nxt,
            tokenText: "<|end|>",
            text: this.decode(generated).trimStart(),
            isEnd: true,
            step,
            tokens: generated,
          });
        }
        break;
      }

      generated.push(nxt);
      const currentText = this.decode(generated).trimStart();
      if (onToken) {
        onToken({
          tokenId: nxt,
          tokenText: this.decode([nxt]),
          text: currentText,
          isEnd: false,
          step,
          tokens: generated,
        });
      }

      await new Promise((r) => setTimeout(r, 0));
    }

    const elapsedMs = performance.now() - t0;
    return {
      prompt: resolvedPrompt,
      text: this.decode(generated).trimStart(),
      tokens: generated,
      stopped,
      elapsedMs,
      msPerTok: elapsedMs / Math.max(1, generated.length),
    };
  }
}
