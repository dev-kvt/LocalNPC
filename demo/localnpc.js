// LocalNPC — Standalone ES module for byte-level BPE + ONNX Runtime Web inference
// Zero-finetuning game steering: seeded PRNG, repetition penalty, logit bias/ban,
// top-K/top-P sampling, best-of-N reranking, and slot template substitution.

const DEFAULT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8", { fatal: false });

// Matches Python src/tokenizer.py _PRETOKEN_RE for exact BPE parity.
const PRETOKEN_RE = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/gi;
const LEAKED_TAG_RE = /<\|[a-zA-Z0-9_:-]+\|>/;
const SENTENCE_END_RE = /[.!?…]["')\]]*$/;
const TEMPLATE_VAR_RE = /\{([A-Za-z0-9_]+)\}/g;

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function normalizeWordList(words) {
  if (!words) return [];
  const raw = Array.isArray(words) ? words : String(words).split(",");
  const seen = new Set();
  const out = [];
  for (const item of raw) {
    const cleaned = String(item).trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
  }
  return out;
}

function wordVariants(word, { includeBare = false } = {}) {
  const lower = word.toLowerCase();
  const cap = lower.charAt(0).toUpperCase() + lower.slice(1);
  const upper = word.toUpperCase();
  const set = new Set([` ${word}`, ` ${lower}`, ` ${cap}`, ` ${upper}`]);
  if (includeBare) {
    set.add(word);
    set.add(lower);
    set.add(cap);
    set.add(upper);
  }
  return Array.from(set);
}

/**
 * Hash a numeric or string seed into an unsigned 32-bit integer (FNV-1a for strings).
 */
export function hashSeed(seed) {
  if (typeof seed === "number" && Number.isFinite(seed)) {
    return (Math.floor(seed) >>> 0);
  }
  const str = String(seed);
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/**
 * Returns a deterministic PRNG (Mulberry32) when seed is provided, else Math.random.
 */
export function createRng(seed = null) {
  if (seed === null || seed === undefined || seed === "") {
    return Math.random;
  }
  let state = hashSeed(seed);
  return function nextRandom() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Returns true if any n-gram token sequence repeats.
 */
export function hasNgramRepetition(tokens, n = 4) {
  if (!tokens || tokens.length < n) return false;
  const seen = new Set();
  for (let i = 0; i <= tokens.length - n; i++) {
    let key = "";
    for (let j = 0; j < n; j++) {
      key += (j === 0 ? "" : ",") + tokens[i + j];
    }
    if (seen.has(key)) return true;
    seen.add(key);
  }
  return false;
}

/**
 * Compiles whole-word case-insensitive match regexes for a word list.
 */
export function buildWordPatterns(words) {
  return normalizeWordList(words).map((word) => ({
    word,
    regex: new RegExp(`\\b${escapeRegex(word)}\\b`, "i"),
  }));
}

/**
 * Replaces {KEY} placeholders in generated text using the provided vars map.
 */
export function applyTemplateVars(text, vars = null, { onMissing = "keep" } = {}) {
  if (!vars || typeof vars !== "object") return text;
  const lookup = {};
  for (const [k, v] of Object.entries(vars)) {
    lookup[k] = v;
    lookup[k.toLowerCase()] = v;
  }
  return text.replace(TEMPLATE_VAR_RE, (match, key) => {
    if (Object.prototype.hasOwnProperty.call(lookup, key) && lookup[key] != null) {
      return String(lookup[key]);
    }
    const lower = key.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(lookup, lower) && lookup[lower] != null) {
      return String(lookup[lower]);
    }
    if (onMissing === "empty") return "";
    return match;
  });
}

/**
 * Lists unresolved {KEY} placeholders remaining in text.
 */
export function findMissingVars(text) {
  const missing = new Set();
  let m;
  TEMPLATE_VAR_RE.lastIndex = 0;
  while ((m = TEMPLATE_VAR_RE.exec(text)) !== null) {
    missing.add(m[1]);
  }
  return Array.from(missing);
}

/**
 * Applies repetition penalty, token bans, and decayed boost biases without mutating rawLogits.
 */
export function applyLogitPipeline(
  rawLogits,
  {
    generatedIds = null,
    repetitionPenalty = 1.0,
    banTokenIds = null,
    boostTokenIds = null,
    boostBias = 1.5,
    out = null,
  } = {},
) {
  const n = rawLogits.length;
  const logits = out && out.length === n ? out : new Float32Array(n);
  logits.set(rawLogits);

  let seen = null;
  if (generatedIds && generatedIds.length > 0 && (repetitionPenalty !== 1.0 || (boostTokenIds && boostTokenIds.size > 0))) {
    seen = new Set(generatedIds);
  }

  if (seen && repetitionPenalty !== 1.0) {
    for (const id of seen) {
      if (id < 0 || id >= n) continue;
      const score = logits[id];
      logits[id] = score > 0 ? score / repetitionPenalty : score * repetitionPenalty;
    }
  }

  // Decay boost after a token has already appeared once to prevent word spam.
  if (boostTokenIds && boostTokenIds.size > 0 && boostBias !== 0) {
    for (const id of boostTokenIds) {
      if (id < 0 || id >= n) continue;
      if (seen && seen.has(id)) continue;
      logits[id] += boostBias;
    }
  }

  if (banTokenIds && banTokenIds.size > 0) {
    for (const id of banTokenIds) {
      if (id < 0 || id >= n) continue;
      logits[id] = -Infinity;
    }
  }

  return logits;
}

/**
 * Fast partial top-K + optional top-P (nucleus) sampling with injectable RNG.
 */
export function sampleFromLogits(
  logits,
  { temperature = 0.65, topK = 30, topP = 1.0, rng = Math.random } = {},
) {
  const vocabSize = logits.length;
  const effectiveK = topK > 0 ? Math.min(topK, vocabSize) : vocabSize;
  const temp = Math.max(1e-5, temperature);

  let topIdx;
  let topVals;

  if (effectiveK < vocabSize && effectiveK <= 256) {
    // Insertion-maintained descending top-K arrays avoid sorting the entire vocabulary.
    topIdx = new Int32Array(effectiveK);
    topVals = new Float32Array(effectiveK);
    let filled = 0;

    for (let i = 0; i < vocabSize; i++) {
      const val = logits[i];
      if (!Number.isFinite(val)) continue;
      if (filled < effectiveK) {
        let pos = filled;
        while (pos > 0 && val > topVals[pos - 1]) {
          topVals[pos] = topVals[pos - 1];
          topIdx[pos] = topIdx[pos - 1];
          pos--;
        }
        topVals[pos] = val;
        topIdx[pos] = i;
        filled++;
      } else if (val > topVals[effectiveK - 1]) {
        let pos = effectiveK - 1;
        while (pos > 0 && val > topVals[pos - 1]) {
          topVals[pos] = topVals[pos - 1];
          topIdx[pos] = topIdx[pos - 1];
          pos--;
        }
        topVals[pos] = val;
        topIdx[pos] = i;
      }
    }

    if (filled === 0) return 0;
    if (filled < effectiveK) {
      topIdx = topIdx.subarray(0, filled);
      topVals = topVals.subarray(0, filled);
    }
  } else {
    const indices = new Int32Array(vocabSize);
    let valid = 0;
    for (let i = 0; i < vocabSize; i++) {
      if (Number.isFinite(logits[i])) {
        indices[valid++] = i;
      }
    }
    if (valid === 0) return 0;
    const validIndices = indices.subarray(0, valid);
    validIndices.sort((a, b) => logits[b] - logits[a]);
    const k = Math.min(effectiveK, valid);
    topIdx = validIndices.subarray(0, k);
    topVals = new Float32Array(k);
    for (let i = 0; i < k; i++) topVals[i] = logits[topIdx[i]];
  }

  const maxScaled = topVals[0] / temp;
  const count = topVals.length;
  const probs = new Float64Array(count);
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const p = Math.exp(topVals[i] / temp - maxScaled);
    probs[i] = p;
    sum += p;
  }

  let limit = count;
  let sampleSum = sum;
  if (topP > 0 && topP < 1.0 && sum > 0) {
    let cumulative = 0;
    sampleSum = 0;
    for (let i = 0; i < count; i++) {
      cumulative += probs[i] / sum;
      sampleSum += probs[i];
      if (cumulative >= topP) {
        limit = i + 1;
        break;
      }
    }
  }

  let r = rng() * sampleSum;
  for (let i = 0; i < limit; i++) {
    r -= probs[i];
    if (r <= 0) return topIdx[i];
  }
  return topIdx[limit - 1];
}

/**
 * Deterministic quality scorer used by bestOf reranking.
 */
export function scoreCandidate(
  candidate,
  {
    boostPatterns = [],
    banPatterns = [],
    minChars = 12,
    maxChars = 280,
    rejectMissingVars = false,
    customScorer = null,
  } = {},
) {
  let score = 0;
  const reasons = [];
  const text = (candidate.text || "").trim();
  const rawText = (candidate.rawText ?? text).trim();

  if (candidate.stopped) {
    score += 3.0;
    reasons.push("+stop");
  } else {
    score -= 1.0;
    reasons.push("-truncated");
  }

  if (text && SENTENCE_END_RE.test(text)) {
    score += 1.5;
    reasons.push("+punct");
  }

  let boostHits = 0;
  for (const { word, regex } of boostPatterns) {
    if (regex.test(rawText) || regex.test(text)) {
      boostHits++;
      if (boostHits <= 3) {
        score += 1.0;
        reasons.push(`+boost:${word}`);
      }
    }
  }

  for (const { word, regex } of banPatterns) {
    if (regex.test(rawText) || regex.test(text)) {
      score -= 5.0;
      reasons.push(`-ban:${word}`);
    }
  }

  if (LEAKED_TAG_RE.test(rawText)) {
    score -= 5.0;
    reasons.push("-leaked_tag");
  }

  if (hasNgramRepetition(candidate.tokens, 4)) {
    score -= 3.0;
    reasons.push("-rep4");
  }

  if (text.length < minChars) {
    score -= 2.0;
    reasons.push("-short");
  } else if (text.length > maxChars) {
    score -= 2.0;
    reasons.push("-long");
  }

  if (rejectMissingVars && candidate.missingVars && candidate.missingVars.length > 0) {
    score -= 2.5;
    reasons.push("-missing_var");
  }

  if (typeof customScorer === "function") {
    const extra = Number(customScorer(candidate));
    if (Number.isFinite(extra)) {
      score += extra;
      reasons.push(`${extra >= 0 ? "+" : ""}custom:${extra.toFixed(1)}`);
    }
  }

  return { score, reasons };
}

export class LocalNPC {
  constructor(session, tokenizerData, options = {}) {
    this.session = session;
    this.decodeSession = options.decodeSession || null;
    this.ort = options.ort || globalThis.ort || null;
    this.inputName = session.inputNames[0] || "input_ids";
    this.outputName = session.outputNames[0];
    this.kvNames = session.outputNames.filter((name) => name.startsWith("present_"));
    this.pastNames = this.decodeSession
      ? this.decodeSession.inputNames.filter((name) => name.startsWith("past_"))
      : [];
    this.useKVCache = Boolean(
      this.decodeSession &&
      this.kvNames.length > 0 &&
      this.pastNames.length === this.kvNames.length,
    );
    this.decodeInputName = this.decodeSession
      ? (this.decodeSession.inputNames[0] || "input_ids")
      : this.inputName;
    this.decodeOutputName = this.decodeSession
      ? this.decodeSession.outputNames[0]
      : this.outputName;
    this.defaults = {
      banSpecialTokens: options.banSpecialTokens ?? true,
      banWords: options.banWords ?? [],
      banTokenIds: options.banTokenIds ?? [],
      boostWords: options.boostWords ?? [],
      boostBias: options.boostBias ?? 1.5,
      repetitionPenalty: options.repetitionPenalty ?? 1.0,
      topP: options.topP ?? 1.0,
      bestOf: options.bestOf ?? 1,
      minChars: options.minChars ?? 12,
      maxChars: options.maxChars ?? 280,
      vars: options.vars ?? null,
      onMissingVar: options.onMissingVar ?? "keep",
      scorer: options.scorer ?? null,
    };
    this._logitBuf = null;
    this._initTokenizer(tokenizerData);
  }

  static async load(modelUrlOrConfig, tokenizerUrl = null, options = {}) {
    let modelUrl = modelUrlOrConfig;
    let tokUrl = tokenizerUrl;
    let opts = options;
    let decodeUrl = options.decodeUrl || null;

    if (modelUrlOrConfig && typeof modelUrlOrConfig === "object") {
      modelUrl = modelUrlOrConfig.prefillUrl || modelUrlOrConfig.modelUrl;
      decodeUrl = modelUrlOrConfig.decodeUrl || null;
      tokUrl = modelUrlOrConfig.tokenizerUrl;
      opts = modelUrlOrConfig;
    }

    const ort = opts.ort || globalThis.ort;
    if (!ort) {
      throw new Error("onnxruntime-web (global `ort` or `options.ort`) is not loaded.");
    }
    if (opts.wasmPaths !== false) {
      ort.env.wasm.wasmPaths = opts.wasmPaths || DEFAULT_WASM_PATHS;
    }

    const sessionOpts = {
      executionProviders: opts.executionProviders || ["wasm"],
    };

    const promises = [
      fetch(tokUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch tokenizer (${tokUrl}): HTTP ${r.status}`);
        return r.json();
      }),
      ort.InferenceSession.create(modelUrl, sessionOpts),
    ];
    if (decodeUrl) {
      promises.push(ort.InferenceSession.create(decodeUrl, sessionOpts));
    }

    const [tokResp, session, decodeSession = null] = await Promise.all(promises);
    return new LocalNPC(session, tokResp, { ...opts, ort, decodeSession });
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

    // Sort longest-first to match Python BPETokenizer special-token splitting.
    this.specialEntries = Object.entries(this.special).sort((a, b) => b[0].length - a[0].length);
    this.endId = this.special["<|end|>"];
    this.nonEndSpecialIds = new Set(
      Object.entries(this.special)
        .filter(([tokStr]) => tokStr !== "<|end|>")
        .map(([, id]) => id),
    );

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

  _encodePlainSegment(segment) {
    if (!segment) return [];
    const chunks = segment.match(PRETOKEN_RE) || [];
    const ids = [];

    for (const piece of chunks) {
      let chunk = Array.from(utf8Encoder.encode(piece));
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
    }

    return ids;
  }

  encode(text) {
    if (!text) return [];
    const ids = [];
    const specialEntries = this.specialEntries;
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

      ids.push(...this._encodePlainSegment(text.slice(i, j)));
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

  /**
   * Compiles a word list into single-token exact logit targets + whole-word regex patterns.
   * Using leading-space variants prevents short subwords from accidentally banning/boosting inside unrelated words.
   */
  compileWordRules(words, { includeBare = false } = {}) {
    const normalized = normalizeWordList(words);
    const tokenIds = new Set();
    for (const word of normalized) {
      for (const variant of wordVariants(word, { includeBare })) {
        const encoded = this.encode(variant);
        if (encoded.length === 1 && encoded[0] !== this.endId && !this.nonEndSpecialIds.has(encoded[0])) {
          tokenIds.add(encoded[0]);
        }
      }
    }
    return {
      words: normalized,
      tokenIds,
      patterns: buildWordPatterns(normalized),
    };
  }

  _disposeKV(kv) {
    if (!kv) return;
    for (const tensor of Object.values(kv)) {
      tensor?.dispose?.();
    }
  }

  _extractNextKV(results) {
    const next = {};
    for (const presentName of this.kvNames) {
      next[presentName] = results[presentName];
    }
    return next;
  }

  _sampleNextFromOutput(output, { generated, repetitionPenalty, banTokenIds, boostTokenIds, boostBias, temperature, topK, topP, rng }) {
    const vocabSize = output.dims[output.dims.length - 1];
    const seqLen = output.dims[1];
    const offset = (seqLen - 1) * vocabSize;
    const lastLogits = output.data.subarray(offset, offset + vocabSize);

    if (!this._logitBuf || this._logitBuf.length !== vocabSize) {
      this._logitBuf = new Float32Array(vocabSize);
    }

    const steered = applyLogitPipeline(lastLogits, {
      generatedIds: generated,
      repetitionPenalty,
      banTokenIds,
      boostTokenIds,
      boostBias,
      out: this._logitBuf,
    });

    return sampleFromLogits(steered, { temperature, topK, topP, rng });
  }

  async _generateSingle({
    ort,
    promptIds,
    temperature,
    topK,
    topP,
    repetitionPenalty,
    boostTokenIds,
    boostBias,
    banTokenIds,
    maxNewTokens,
    contextWindow,
    rng,
    signal,
    onToken,
    emitStream,
  }) {
    const ids = promptIds.slice();
    const generated = [];
    let stopped = false;

    const sampleOpts = {
      generated,
      repetitionPenalty,
      banTokenIds,
      boostTokenIds,
      boostBias,
      temperature,
      topK,
      topP,
      rng,
    };

    let kv = null;
    let cachedLen = 0;

    try {
      for (let step = 0; step < maxNewTokens; step++) {
        if (signal && signal.aborted) {
          break;
        }

        let nxt;
        if (this.useKVCache) {
          let inputTensor = null;
          let output = null;
          let prevKv = null;
          try {
            if (!kv || cachedLen >= contextWindow) {
              if (kv) {
                this._disposeKV(kv);
                kv = null;
              }
              const windowIds = ids.slice(-contextWindow);
              const inputData = BigInt64Array.from(windowIds, (v) => BigInt(v));
              inputTensor = new ort.Tensor("int64", inputData, [1, windowIds.length]);
              const results = await this.session.run({ [this.inputName]: inputTensor });
              output = results[this.outputName];
              kv = this._extractNextKV(results);
              cachedLen = windowIds.length;
            } else {
              const lastId = ids[ids.length - 1];
              const inputData = BigInt64Array.from([BigInt(lastId)]);
              inputTensor = new ort.Tensor("int64", inputData, [1, 1]);
              const feeds = { [this.decodeInputName]: inputTensor };
              for (const pastName of this.pastNames) {
                const presentName = pastName.replace(/^past_/, "present_");
                feeds[pastName] = kv[presentName];
              }
              prevKv = kv;
              const results = await this.decodeSession.run(feeds);
              output = results[this.decodeOutputName];
              kv = this._extractNextKV(results);
              cachedLen += 1;
            }
            nxt = this._sampleNextFromOutput(output, sampleOpts);
          } finally {
            inputTensor?.dispose?.();
            output?.dispose?.();
            this._disposeKV(prevKv);
          }
        } else {
          const windowIds = ids.slice(-contextWindow);
          const inputData = BigInt64Array.from(windowIds, (v) => BigInt(v));
          const tensor = new ort.Tensor("int64", inputData, [1, windowIds.length]);
          let output = null;
          try {
            const results = await this.session.run({ [this.inputName]: tensor });
            output = results[this.outputName];
            nxt = this._sampleNextFromOutput(output, sampleOpts);
          } finally {
            tensor?.dispose?.();
            output?.dispose?.();
          }
        }

        ids.push(nxt);

        if (nxt === this.endId) {
          stopped = true;
          if (emitStream && onToken) {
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
        if (emitStream && onToken) {
          onToken({
            tokenId: nxt,
            tokenText: this.decode([nxt]),
            text: this.decode(generated).trimStart(),
            isEnd: false,
            step,
            tokens: generated,
          });
        }

        if (emitStream) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }
    } finally {
      this._disposeKV(kv);
    }

    return {
      rawText: this.decode(generated).trimStart(),
      tokens: generated,
      stopped,
    };
  }

  async generate(options = {}) {
    const {
      type = "npc",
      mood = "grumpy",
      prefix = "",
      prompt = null,
      temperature = 0.65,
      topK = 30,
      topP = this.defaults.topP,
      repetitionPenalty = this.defaults.repetitionPenalty,
      maxNewTokens = 64,
      contextWindow = 256,
      seed = null,
      bestOf = this.defaults.bestOf,
      boostWords = this.defaults.boostWords,
      boostBias = this.defaults.boostBias,
      banWords = this.defaults.banWords,
      banTokenIds: extraBanTokenIds = this.defaults.banTokenIds,
      banSpecialTokens = this.defaults.banSpecialTokens,
      vars = this.defaults.vars,
      onMissingVar = this.defaults.onMissingVar,
      minChars = this.defaults.minChars,
      maxChars = this.defaults.maxChars,
      scorer = this.defaults.scorer,
      returnCandidates = false,
      signal = null,
      onToken = null,
    } = options;

    const ort = this.ort || globalThis.ort;
    if (!ort) {
      throw new Error("onnxruntime-web (global `ort` or `options.ort`) is not loaded.");
    }

    const resolvedPrompt =
      prompt !== null
        ? prompt
        : `<|type:${type}|> <|mood:${mood}|>${prefix ? ` ${prefix}` : ""}`;
    const promptIds = this.encode(resolvedPrompt);

    const banRules = this.compileWordRules(banWords, { includeBare: false });
    const boostRules = this.compileWordRules(boostWords, { includeBare: false });

    const banTokenIds = new Set(banRules.tokenIds);
    if (banSpecialTokens) {
      for (const id of this.nonEndSpecialIds) banTokenIds.add(id);
    }
    if (extraBanTokenIds) {
      for (const id of extraBanTokenIds) banTokenIds.add(id);
    }

    const nCandidates = Math.max(1, Math.floor(bestOf || 1));
    const hasSeed = seed !== null && seed !== undefined && seed !== "";
    const baseSeed = hasSeed ? hashSeed(seed) : null;
    const emitStream = nCandidates === 1;

    const t0 = performance.now();
    const candidates = [];

    for (let i = 0; i < nCandidates; i++) {
      if (signal && signal.aborted) break;
      const candSeed = hasSeed ? ((baseSeed + i) >>> 0) : null;
      const rng = createRng(candSeed);

      const raw = await this._generateSingle({
        ort,
        promptIds,
        temperature,
        topK,
        topP,
        repetitionPenalty,
        boostTokenIds: boostRules.tokenIds,
        boostBias,
        banTokenIds,
        maxNewTokens,
        contextWindow,
        rng,
        signal,
        onToken,
        emitStream,
      });

      const substituted = applyTemplateVars(raw.rawText, vars, { onMissing: onMissingVar });
      const missingVars = vars ? findMissingVars(applyTemplateVars(raw.rawText, vars, { onMissing: "keep" })) : [];
      const candidate = {
        ...raw,
        text: substituted,
        missingVars,
        seed: candSeed,
      };
      const scored = scoreCandidate(candidate, {
        boostPatterns: boostRules.patterns,
        banPatterns: banRules.patterns,
        minChars,
        maxChars,
        rejectMissingVars: onMissingVar === "reject",
        customScorer: scorer,
      });
      candidate.score = scored.score;
      candidate.scoreReasons = scored.reasons;
      candidates.push(candidate);
    }

    const elapsedMs = performance.now() - t0;
    const totalTokens = candidates.reduce((acc, c) => acc + c.tokens.length, 0);

    let winner = candidates[0] || {
      rawText: "",
      text: "",
      tokens: [],
      stopped: false,
      missingVars: [],
      seed: baseSeed,
      score: 0,
      scoreReasons: [],
    };
    for (let i = 1; i < candidates.length; i++) {
      if (candidates[i].score > winner.score) {
        winner = candidates[i];
      }
    }

    // When bestOf > 1, emit the chosen winner once so streaming UIs display it cleanly.
    if (!emitStream && onToken && !(signal && signal.aborted)) {
      const winnerTokens = winner.tokens;
      for (let i = 0; i < winnerTokens.length; i++) {
        onToken({
          tokenId: winnerTokens[i],
          tokenText: this.decode([winnerTokens[i]]),
          text: this.decode(winnerTokens.slice(0, i + 1)).trimStart(),
          isEnd: false,
          step: i,
          tokens: winnerTokens.slice(0, i + 1),
        });
      }
      if (winner.stopped) {
        onToken({
          tokenId: this.endId,
          tokenText: "<|end|>",
          text: winner.text,
          isEnd: true,
          step: winnerTokens.length,
          tokens: winnerTokens,
        });
      }
    }

    const result = {
      prompt: resolvedPrompt,
      text: winner.text,
      rawText: winner.rawText,
      tokens: winner.tokens,
      stopped: winner.stopped,
      seed: winner.seed,
      score: winner.score,
      scoreReasons: winner.scoreReasons,
      missingVars: winner.missingVars,
      elapsedMs,
      msPerTok: elapsedMs / Math.max(1, totalTokens),
      totalTokens,
      candidateCount: candidates.length,
    };
    if (returnCandidates) {
      result.candidates = candidates;
    }
    return result;
  }
}
