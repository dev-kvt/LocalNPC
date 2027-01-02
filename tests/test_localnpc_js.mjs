import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  LocalNPC,
  applyLogitPipeline,
  applyTemplateVars,
  buildWordPatterns,
  createRng,
  findMissingVars,
  hasNgramRepetition,
  hashSeed,
  sampleFromLogits,
  scoreCandidate,
} from "../runtime/js/localnpc.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DEMO_TOK = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "demo/tokenizer.json"), "utf8"));

function createMockOrt(stepLogitFn) {
  let disposedInputs = 0;
  let disposedOutputs = 0;

  class MockTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
    dispose() {
      disposedInputs++;
    }
  }

  const session = {
    inputNames: ["input_ids"],
    outputNames: ["logits"],
    async run(feeds) {
      const inp = feeds.input_ids;
      const ids = Array.from(inp.data, Number);
      const logits = stepLogitFn(ids);
      const vocabSize = logits.length;
      return {
        logits: {
          dims: [1, 1, vocabSize],
          data: logits,
          dispose() {
            disposedOutputs++;
          },
        },
      };
    },
  };

  return {
    ort: { Tensor: MockTensor },
    session,
    getDisposedCounts: () => ({ disposedInputs, disposedOutputs }),
  };
}

test("demo/localnpc.js matches runtime/js/localnpc.js byte-for-byte", () => {
  const runtimeSrc = fs.readFileSync(path.join(REPO_ROOT, "runtime/js/localnpc.js"), "utf8");
  const demoSrc = fs.readFileSync(path.join(REPO_ROOT, "demo/localnpc.js"), "utf8");
  assert.equal(demoSrc, runtimeSrc);
});

test("tokenizer pre-tokenization matches Python BPETokenizer edge cases", () => {
  const npc = new LocalNPC({ inputNames: ["input_ids"], outputNames: ["logits"] }, DEMO_TOK);
  assert.deepEqual(npc.encode("sword\n\nshield"), [3494, 10, 10, 1128, 1264]);
  assert.deepEqual(npc.encode("hello.world"), [257, 1233, 46, 1864, 320]);
  assert.deepEqual(npc.encode("Don't open the chest!"), [2403, 407, 960, 262, 2697, 33]);
});

test("special tokens match longest-first", () => {
  const tok = {
    type: "bpe",
    vocab_size: 258,
    merges: [],
    special_tokens: ["<|type|>", "<|type:npc|>"],
  };
  const npc = new LocalNPC({ inputNames: ["input_ids"], outputNames: ["logits"] }, tok);
  assert.deepEqual(npc.encode("<|type:npc|>"), [257]);
  assert.deepEqual(npc.encode("<|type|>"), [256]);
});

test("seeded RNG is deterministic and differentiates seeds", () => {
  assert.equal(hashSeed("chest-42"), hashSeed("chest-42"));
  assert.notEqual(hashSeed("chest-42"), hashSeed("chest-43"));

  const r1 = createRng("tavern-1");
  const r2 = createRng("tavern-1");
  const r3 = createRng("tavern-2");
  const seq1 = [r1(), r1(), r1(), r1()];
  const seq2 = [r2(), r2(), r2(), r2()];
  const seq3 = [r3(), r3(), r3(), r3()];
  assert.deepEqual(seq1, seq2);
  assert.notDeepEqual(seq1, seq3);
});

test("applyLogitPipeline applies repPenalty, ban, and decayed boost without mutating input", () => {
  const raw = new Float32Array([2.0, -2.0, 1.0, 5.0]);
  const copy = new Float32Array(raw);

  const step1 = applyLogitPipeline(raw, {
    generatedIds: [0, 1],
    repetitionPenalty: 2.0,
    banTokenIds: new Set([3]),
    boostTokenIds: new Set([2]),
    boostBias: 1.5,
  });
  assert.deepEqual(Array.from(raw), Array.from(copy));
  assert.equal(step1[0], 1.0); // positive divided by 2
  assert.equal(step1[1], -4.0); // negative multiplied by 2
  assert.equal(step1[2], 2.5); // boosted once
  assert.equal(step1[3], -Infinity); // banned

  // Once token 2 has been generated, boost is decayed away so it doesn't spam.
  const step2 = applyLogitPipeline(raw, {
    generatedIds: [2],
    repetitionPenalty: 1.0,
    boostTokenIds: new Set([2]),
    boostBias: 1.5,
  });
  assert.equal(step2[2], 1.0);
});

test("sampleFromLogits respects topK, topP, and ignores -Infinity", () => {
  const logits = new Float32Array([-Infinity, 10, 9.9, 1, 0, -5]);
  const rng = createRng(7);
  for (let i = 0; i < 50; i++) {
    const id = sampleFromLogits(logits, { temperature: 0.8, topK: 2, topP: 1.0, rng });
    assert.ok(id === 1 || id === 2, `unexpected token id ${id}`);
  }
  const greedy = sampleFromLogits(logits, { temperature: 0.1, topK: 1, rng });
  assert.equal(greedy, 1);
});

test("options.ort works without globalThis.ort and disposes tensors every step", async () => {
  const tok = { type: "bpe", vocab_size: 257, merges: [], special_tokens: ["<|end|>"] };
  const prevGlobal = globalThis.ort;
  delete globalThis.ort;

  try {
    const { ort, session, getDisposedCounts } = createMockOrt((ids) => {
      const logits = new Float32Array(257);
      logits.fill(-10);
      // Emit "Hi!" then <|end|>
      const seq = [72, 105, 33, 256];
      const step = ids.length - 2; // prompt "ok" = 2 tokens
      logits[seq[Math.min(Math.max(step, 0), seq.length - 1)]] = 10;
      return logits;
    });

    const npc = new LocalNPC(session, tok, { ort });
    const out = await npc.generate({
      prompt: "ok",
      maxNewTokens: 10,
      temperature: 0.1,
      topK: 1,
    });
    assert.equal(out.text, "Hi!");
    assert.equal(out.stopped, true);
    assert.deepEqual(getDisposedCounts(), { disposedInputs: 4, disposedOutputs: 4 });
  } finally {
    if (prevGlobal !== undefined) globalThis.ort = prevGlobal;
  }
});

test("banSpecialTokens suppresses non-end special tokens during generation", async () => {
  const tok = {
    type: "bpe",
    vocab_size: 258,
    merges: [],
    special_tokens: ["<|end|>", "<|type:npc|>"],
  };
  const { ort, session } = createMockOrt((ids) => {
    const logits = new Float32Array(258);
    logits.fill(-5);
    logits[257] = 50; // tries to leak <|type:npc|>
    logits[65] = 1; // 'A'
    if (ids.length > 2) logits[256] = 20; // <|end|>
    return logits;
  });

  const npc = new LocalNPC(session, tok, { ort, banSpecialTokens: true });
  const out = await npc.generate({ prompt: "ok", temperature: 0.1, topK: 1, maxNewTokens: 5 });
  assert.equal(out.text, "A");
  assert.equal(out.stopped, true);
});

test("compileWordRules restricts exact logit bans to leading-space single tokens", () => {
  const npc = new LocalNPC({ inputNames: ["input_ids"], outputNames: ["logits"] }, DEMO_TOK);
  const rules = npc.compileWordRules(["ass", "the"]);
  const bareAss = npc.encode("ass");
  const spaceThe = npc.encode(" the");
  assert.equal(spaceThe.length, 1);
  assert.ok(rules.tokenIds.has(spaceThe[0]));
  if (bareAss.length === 1 && !npc.encode(" ass").includes(bareAss[0])) {
    assert.ok(!rules.tokenIds.has(bareAss[0]));
  }
  assert.equal(rules.patterns.length, 2);
});

test("template variable substitution and missing variable detection", () => {
  const raw = "Take the {ITEM} to {CITY}, {PLAYER}.";
  assert.equal(
    applyTemplateVars(raw, { ITEM: "Plasma Coil", CITY: "Sector 9" }, { onMissing: "keep" }),
    "Take the Plasma Coil to Sector 9, {PLAYER}.",
  );
  assert.equal(
    applyTemplateVars(raw, { ITEM: "Plasma Coil", CITY: "Sector 9" }, { onMissing: "empty" }),
    "Take the Plasma Coil to Sector 9, .",
  );
  assert.deepEqual(
    findMissingVars(applyTemplateVars(raw, { ITEM: "Plasma Coil" })),
    ["CITY", "PLAYER"],
  );
});

test("bestOf reranker chooses clean stopped candidate over banned/repeating/leaked drafts", async () => {
  assert.equal(hasNgramRepetition([1, 2, 3, 4, 1, 2, 3, 4], 4), true);
  assert.equal(hasNgramRepetition([1, 2, 3, 4, 5, 6], 4), false);

  const boostPatterns = buildWordPatterns(["flame"]);
  const banPatterns = buildWordPatterns(["feast"]);

  const good = scoreCandidate(
    { text: "A cold flame burns in the dark.", rawText: "A cold flame burns in the dark.", tokens: [1, 2, 3, 4, 5], stopped: true },
    { boostPatterns, banPatterns },
  );
  const bad = scoreCandidate(
    { text: "A feast <|type:npc|> feast feast", rawText: "A feast <|type:npc|> feast feast", tokens: [1, 2, 3, 4, 1, 2, 3, 4], stopped: false },
    { boostPatterns, banPatterns },
  );
  assert.ok(good.score > bad.score + 10);

  // Verify end-to-end deterministic bestOf selection + winner-only onToken emission
  const tok = { type: "bpe", vocab_size: 257, merges: [], special_tokens: ["<|end|>"] };
  let callIndex = 0;
  const { ort, session } = createMockOrt(() => {
    const logits = new Float32Array(257);
    logits.fill(-10);
    // Make first candidate miss <|end|>, second candidate hit <|end|> immediately after "Ok."
    callIndex++;
    if (callIndex <= 4) {
      logits[88] = 5; // 'X' (truncated)
    } else {
      const seq = [79, 107, 46, 256]; // "Ok.<|end|>"
      logits[seq[Math.min(callIndex - 5, 3)]] = 10;
    }
    return logits;
  });

  const emitted = [];
  const npc = new LocalNPC(session, tok, { ort });
  const res = await npc.generate({
    prompt: "p",
    bestOf: 2,
    seed: "room-1",
    maxNewTokens: 4,
    temperature: 0.1,
    topK: 1,
    minChars: 2,
    returnCandidates: true,
    onToken: (ev) => emitted.push(ev),
  });

  assert.equal(res.candidateCount, 2);
  assert.equal(res.text, "Ok.");
  assert.equal(res.stopped, true);
  assert.equal(emitted.at(-1).isEnd, true);
  assert.equal(emitted.length, 4); // only winner emitted ("O", "k", ".", "<|end|>")
});

test("LocalNPC auto-detects split KV-cache sessions, slides window, and disposes all KV tensors", async () => {
  const tok = { type: "bpe", vocab_size: 257, merges: [], special_tokens: ["<|end|>"] };
  let prefillCalls = 0;
  let decodeCalls = 0;
  let createdTensors = 0;
  let disposedTensors = 0;

  class TrackedTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
      this.disposed = false;
      createdTensors++;
    }
    dispose() {
      if (!this.disposed) {
        this.disposed = true;
        disposedTensors++;
      }
    }
  }

  function makeOut(seqLen, nextToken) {
    const logits = new Float32Array(257);
    logits.fill(-10);
    logits[nextToken] = 10;
    const outLogits = new TrackedTensor("float32", logits, [1, 1, 257]);
    const k0 = new TrackedTensor("float32", new Float32Array([seqLen]), [1, 1, seqLen, 1]);
    const v0 = new TrackedTensor("float32", new Float32Array([seqLen]), [1, 1, seqLen, 1]);
    return { logits: outLogits, present_k_0: k0, present_v_0: v0 };
  }

  const prefillSession = {
    inputNames: ["input_ids"],
    outputNames: ["logits", "present_k_0", "present_v_0"],
    async run(feeds) {
      prefillCalls++;
      const seqLen = feeds.input_ids.dims[1];
      const next = prefillCalls === 1 ? 65 : 256; // 'A' on first prefill, <|end|> on slide re-prefill
      return makeOut(seqLen, next);
    },
  };

  const decodeSession = {
    inputNames: ["input_ids", "past_k_0", "past_v_0"],
    outputNames: ["logits", "present_k_0", "present_v_0"],
    async run(feeds) {
      decodeCalls++;
      assert.equal(feeds.input_ids.dims[1], 1);
      const pastLen = feeds.past_k_0.dims[2];
      const next = decodeCalls === 1 ? 66 : 67; // 'B', 'C'
      return makeOut(pastLen + 1, next);
    },
  };

  const npc = new LocalNPC(prefillSession, tok, {
    ort: { Tensor: TrackedTensor },
    decodeSession,
  });
  assert.equal(npc.useKVCache, true);

  // prompt "ok" (2 tokens) + contextWindow=4:
  // step 0: prefill(2)->'A' (cachedLen=2), step 1: decode->'B' (cachedLen=3),
  // step 2: decode->'C' (cachedLen=4), step 3: re-prefill(4)-><|end|>
  const out = await npc.generate({
    prompt: "ok",
    contextWindow: 4,
    maxNewTokens: 5,
    temperature: 0.1,
    topK: 1,
  });

  assert.equal(prefillCalls, 2);
  assert.equal(decodeCalls, 2);
  assert.equal(out.text, "ABC");
  assert.equal(out.stopped, true);
  assert.equal(disposedTensors, createdTensors);
});

