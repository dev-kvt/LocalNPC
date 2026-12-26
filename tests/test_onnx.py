import json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"

# 1. Load ONNX model
sess = ort.InferenceSession(str(DEMO_DIR / "model_int8.onnx"), providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
print("Loaded model_int8.onnx | input:", inp_name, sess.get_inputs()[0].shape)

# 2. Load tokenizer (supports LocalNPC custom JSON format)
tok = json.load(open(DEMO_DIR / "tokenizer.json"))
merges = [tuple(m) for m in tok.get("merges", [])]
raw_special = tok.get("special_tokens", {})
if isinstance(raw_special, list):
    base_id = 256 + len(merges)
    special = {s: base_id + i for i, s in enumerate(raw_special)}
else:
    special = raw_special

id_to_bytes = {i: bytes([i]) for i in range(256)}
for (a, b), idx in zip(merges, range(256, 256 + len(merges))):
    id_to_bytes[idx] = id_to_bytes[a] + id_to_bytes[b]
merge_rank = {pair: i for i, pair in enumerate(merges)}

def encode(text: str) -> list[int]:
    ids = []
    i = 0
    while i < len(text):
        matched = None
        for s_str, s_id in special.items():
            if text.startswith(s_str, i):
                matched = (s_str, s_id)
                break
        if matched:
            ids.append(matched[1])
            i += len(matched[0])
            continue
        # Collect plain chunk until next special token
        j = i + 1
        while j < len(text) and not any(text.startswith(s, j) for s in special):
            j += 1
        chunk = list(text[i:j].encode("utf-8"))
        while len(chunk) >= 2:
            pairs = [(chunk[k], chunk[k+1]) for k in range(len(chunk)-1)]
            best = min(pairs, key=lambda p: merge_rank.get(p, float("inf")))
            if best not in merge_rank:
                break
            new_id = 256 + merge_rank[best]
            out, k = [], 0
            while k < len(chunk):
                if k < len(chunk) - 1 and (chunk[k], chunk[k+1]) == best:
                    out.append(new_id)
                    k += 2
                else:
                    out.append(chunk[k])
                    k += 1
            chunk = out
        ids.extend(chunk)
        i = j
    return ids

def decode(ids: list[int]) -> str:
    rev_special = {v: k for k, v in special.items()}
    buf = bytearray()
    out = []
    for idx in ids:
        if idx in rev_special:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
            out.append(rev_special[idx])
        elif idx in id_to_bytes:
            buf.extend(id_to_bytes[idx])
    if buf:
        out.append(buf.decode("utf-8", errors="replace"))
    return "".join(out)

def generate(prompt: str, max_new: int = 64, temp: float = 0.65, top_k: int = 30):
    ids = encode(prompt)
    end_id = special.get("<|end|>")
    t0 = time.perf_counter()
    gen = []
    for _ in range(max_new):
        x = np.array([ids[-256:]], dtype=np.int64)
        logits = sess.run(None, {inp_name: x})[0][0, -1]
        logits = logits / temp
        top_idx = np.argpartition(logits, -top_k)[-top_k:]
        top_logits = logits[top_idx]
        probs = np.exp(top_logits - top_logits.max())
        probs /= probs.sum()
        nxt = int(np.random.choice(top_idx, p=probs))
        ids.append(nxt)
        if nxt == end_id:
            break
        gen.append(nxt)
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(gen))
    return decode(gen).strip(), ms, (ids[-1] == end_id)

prompts = [
    "<|type:npc|> <|mood:grumpy|>",
    "<|type:npc|> <|mood:friendly|>",
    "<|type:item|> <|mood:cursed|>",
    "<|type:lore|> <|mood:mysterious|>",
]

for p in prompts:
    text, ms, stopped = generate(p)
    tag = "END" if stopped else "MAX"
    print(f"\n[{tag} | {ms:.1f} ms/tok] {p}\n  -> {text}")
