"""Pre-bake a deduplicated JSON bank of game flavor lines using LocalNPC ONNX models.

Supports both single-graph ONNX (model_int8.onnx / model.onnx) and split KV-cache
ONNX graphs (prefill[_int8].onnx + decode[_int8].onnx).
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort

from src.tokenizer import BPETokenizer


_LEAKED_TAG_RE = re.compile(r"<\|[a-zA-Z0-9_:-]+\|>")
_SENTENCE_END_RE = re.compile(r"[.!?…][\"')\]]*$")
_TEMPLATE_VAR_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")


def has_4gram_repetition(tokens: list[int]) -> bool:
    if len(tokens) < 4:
        return False
    seen: set[tuple[int, int, int, int]] = set()
    for i in range(len(tokens) - 3):
        gram = (tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def apply_template_vars(text: str, vars_map: dict | None, on_missing: str = "keep") -> str:
    if not vars_map:
        return text
    lookup = {}
    for k, v in vars_map.items():
        lookup[k] = v
        lookup[k.lower()] = v

    def _repl(match: re.Match) -> str:
        key = match.group(1)
        if key in lookup and lookup[key] is not None:
            return str(lookup[key])
        if key.lower() in lookup and lookup[key.lower()] is not None:
            return str(lookup[key.lower()])
        return "" if on_missing == "empty" else match.group(0)

    return _TEMPLATE_VAR_RE.sub(_repl, text)


def _normalize_words(words: list[str] | str | None) -> list[str]:
    if not words:
        return []
    raw = words if isinstance(words, list) else str(words).split(",")
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        w = str(item).strip()
        if w and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


def _compile_word_rules(tokenizer: BPETokenizer, words: list[str] | str | None) -> tuple[set[int], list[tuple[str, re.Pattern]]]:
    normalized = _normalize_words(words)
    end_id = tokenizer.token_to_id("<|end|>")
    non_end = {v for k, v in tokenizer.special_tokens.items() if k != "<|end|>"}
    token_ids: set[int] = set()
    for word in normalized:
        lower = word.lower()
        variants = {f" {word}", f" {lower}", f" {lower.capitalize()}", f" {word.upper()}"}
        for v in variants:
            enc = tokenizer.encode(v)
            if len(enc) == 1 and enc[0] != end_id and enc[0] not in non_end:
                token_ids.add(enc[0])
    patterns = [(w, re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE)) for w in normalized]
    return token_ids, patterns


def score_candidate(
    text: str,
    raw_text: str,
    tokens: list[int],
    stopped: bool,
    boost_patterns: list[tuple[str, re.Pattern]],
    ban_patterns: list[tuple[str, re.Pattern]],
    min_chars: int = 12,
    max_chars: int = 280,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    stripped = text.strip()
    raw_stripped = raw_text.strip()

    if stopped:
        score += 3.0
        reasons.append("+stop")
    else:
        score -= 1.0
        reasons.append("-truncated")

    if stripped and _SENTENCE_END_RE.search(stripped):
        score += 1.5
        reasons.append("+punct")

    boost_hits = 0
    for word, pat in boost_patterns:
        if pat.search(raw_stripped) or pat.search(stripped):
            boost_hits += 1
            if boost_hits <= 3:
                score += 1.0
                reasons.append(f"+boost:{word}")

    for word, pat in ban_patterns:
        if pat.search(raw_stripped) or pat.search(stripped):
            score -= 5.0
            reasons.append(f"-ban:{word}")

    if _LEAKED_TAG_RE.search(raw_stripped):
        score -= 5.0
        reasons.append("-leaked_tag")

    if has_4gram_repetition(tokens):
        score -= 3.0
        reasons.append("-rep4")

    if len(stripped) < min_chars:
        score -= 2.0
        reasons.append("-short")
    elif len(stripped) > max_chars:
        score -= 2.0
        reasons.append("-long")

    return score, reasons


class ONNXRunner:
    """Runs either single-graph or split KV-cache LocalNPC ONNX models."""

    def __init__(self, model_dir: Path, prefer_int8: bool = True):
        self.model_dir = model_dir
        self.tokenizer = BPETokenizer.from_dict(
            json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        )
        self.end_id = self.tokenizer.token_to_id("<|end|>")
        self.non_end_special_ids = {
            v for k, v in self.tokenizer.special_tokens.items() if k != "<|end|>"
        }

        prefill_int8 = model_dir / "prefill_int8.onnx"
        decode_int8 = model_dir / "decode_int8.onnx"
        prefill_fp32 = model_dir / "prefill.onnx"
        decode_fp32 = model_dir / "decode.onnx"

        if prefer_int8 and prefill_int8.is_file() and decode_int8.is_file():
            self.use_kv_cache = True
            self.session = ort.InferenceSession(str(prefill_int8), providers=["CPUExecutionProvider"])
            self.decode_session = ort.InferenceSession(str(decode_int8), providers=["CPUExecutionProvider"])
        elif prefill_fp32.is_file() and decode_fp32.is_file():
            self.use_kv_cache = True
            self.session = ort.InferenceSession(str(prefill_fp32), providers=["CPUExecutionProvider"])
            self.decode_session = ort.InferenceSession(str(decode_fp32), providers=["CPUExecutionProvider"])
        else:
            self.use_kv_cache = False
            self.decode_session = None
            model_int8 = model_dir / "model_int8.onnx"
            model_fp32 = model_dir / "model.onnx"
            model_path = model_int8 if (prefer_int8 and model_int8.is_file()) else model_fp32
            if not model_path.is_file():
                raise FileNotFoundError(f"No ONNX model found in {model_dir}")
            self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        self.input_name = self.session.get_inputs()[0].name
        self.kv_out_names = [
            o.name for o in self.session.get_outputs() if o.name.startswith("present_")
        ]
        self.past_in_names = (
            [i.name for i in self.decode_session.get_inputs() if i.name.startswith("past_")]
            if self.decode_session
            else []
        )

    def _sample(
        self,
        raw_logits: np.ndarray,
        generated: list[int],
        rng: np.random.Generator,
        temperature: float,
        top_k: int,
        repetition_penalty: float,
        ban_ids: set[int],
        boost_ids: set[int],
        boost_bias: float,
    ) -> int:
        logits = raw_logits.astype(np.float32, copy=True)
        seen = set(generated)

        if repetition_penalty != 1.0 and seen:
            for tid in seen:
                if 0 <= tid < logits.shape[0]:
                    logits[tid] = (
                        logits[tid] / repetition_penalty
                        if logits[tid] > 0
                        else logits[tid] * repetition_penalty
                    )

        if boost_ids and boost_bias != 0.0:
            for tid in boost_ids:
                if 0 <= tid < logits.shape[0] and tid not in seen:
                    logits[tid] += boost_bias

        for tid in ban_ids:
            if 0 <= tid < logits.shape[0]:
                logits[tid] = -np.inf

        temp = max(1e-5, temperature)
        finite_idx = np.flatnonzero(np.isfinite(logits))
        if finite_idx.size == 0:
            return 0
        k = min(max(1, top_k), finite_idx.size)
        sub_logits = logits[finite_idx] / temp
        if k < finite_idx.size:
            top_local = np.argpartition(sub_logits, -k)[-k:]
            top_idx = finite_idx[top_local]
            top_vals = sub_logits[top_local]
        else:
            top_idx = finite_idx
            top_vals = sub_logits

        probs = np.exp(top_vals - top_vals.max())
        probs /= probs.sum()
        return int(rng.choice(top_idx, p=probs))

    def generate_one(
        self,
        prompt_ids: list[int],
        rng: np.random.Generator,
        max_new_tokens: int = 64,
        context_window: int = 256,
        temperature: float = 0.65,
        top_k: int = 30,
        repetition_penalty: float = 1.15,
        ban_ids: set[int] | None = None,
        boost_ids: set[int] | None = None,
        boost_bias: float = 1.5,
    ) -> tuple[str, list[int], bool]:
        ids = list(prompt_ids)
        generated: list[int] = []
        stopped = False
        ban_set = ban_ids or set()
        boost_set = boost_ids or set()

        kv_tensors: dict[str, np.ndarray] | None = None
        cached_len = 0

        for _ in range(max_new_tokens):
            if self.use_kv_cache and self.decode_session is not None:
                if kv_tensors is None or cached_len >= context_window:
                    window = np.array([ids[-context_window:]], dtype=np.int64)
                    outputs = self.session.run(None, {self.input_name: window})
                    last_logits = outputs[0][0, -1]
                    kv_tensors = {
                        name: outputs[idx + 1] for idx, name in enumerate(self.kv_out_names)
                    }
                    cached_len = window.shape[1]
                else:
                    tok_inp = np.array([[ids[-1]]], dtype=np.int64)
                    feeds = {self.decode_session.get_inputs()[0].name: tok_inp}
                    for past_name in self.past_in_names:
                        present_name = past_name.replace("past_", "present_", 1)
                        feeds[past_name] = kv_tensors[present_name]
                    outputs = self.decode_session.run(None, feeds)
                    last_logits = outputs[0][0, -1]
                    kv_tensors = {
                        name: outputs[idx + 1] for idx, name in enumerate(self.kv_out_names)
                    }
                    cached_len += 1
            else:
                window = np.array([ids[-context_window:]], dtype=np.int64)
                last_logits = self.session.run(None, {self.input_name: window})[0][0, -1]

            nxt = self._sample(
                last_logits,
                generated,
                rng,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                ban_ids=ban_set,
                boost_ids=boost_set,
                boost_bias=boost_bias,
            )
            ids.append(nxt)
            if self.end_id is not None and nxt == self.end_id:
                stopped = True
                break
            generated.append(nxt)

        return self.tokenizer.decode(generated).strip(), generated, stopped


def bake_bank(
    runner: ONNXRunner,
    specs: list[dict],
    count_per_spec: int = 5,
    best_of: int = 3,
    seed: int = 42,
    temperature: float = 0.65,
    top_k: int = 30,
    repetition_penalty: float = 1.15,
    max_new_tokens: int = 64,
    boost_bias: float = 1.5,
    min_chars: int = 12,
    max_chars: int = 280,
) -> dict:
    entries: list[dict] = []
    t0 = time.perf_counter()

    for spec_idx, spec in enumerate(specs):
        rtype = str(spec.get("type", "npc"))
        mood = str(spec.get("mood", "grumpy"))
        prefix = str(spec.get("prefix", "")).strip()
        vars_map = spec.get("vars")
        ban_ids, ban_patterns = _compile_word_rules(runner.tokenizer, spec.get("ban_words"))
        ban_ids.update(runner.non_end_special_ids)
        boost_ids, boost_patterns = _compile_word_rules(runner.tokenizer, spec.get("boost_words"))

        prompt = f"<|type:{rtype}|> <|mood:{mood}|>" + (f" {prefix}" if prefix else "")
        prompt_ids = runner.tokenizer.encode(prompt)

        seen_texts: set[str] = set()
        accepted: list[dict] = []
        attempts = 0
        max_attempts = max(count_per_spec * 3, count_per_spec)

        while len(accepted) < count_per_spec and attempts < max_attempts:
            best = None
            for cand_i in range(max(1, best_of)):
                cand_seed = seed + spec_idx * 10000 + attempts * 100 + cand_i
                rng = np.random.default_rng(cand_seed)
                raw_text, tokens, stopped = runner.generate_one(
                    prompt_ids,
                    rng=rng,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    ban_ids=ban_ids,
                    boost_ids=boost_ids,
                    boost_bias=boost_bias,
                )
                text = apply_template_vars(raw_text, vars_map)
                score, reasons = score_candidate(
                    text,
                    raw_text,
                    tokens,
                    stopped,
                    boost_patterns=boost_patterns,
                    ban_patterns=ban_patterns,
                    min_chars=min_chars,
                    max_chars=max_chars,
                )
                cand = {
                    "text": text,
                    "raw_text": raw_text,
                    "stopped": stopped,
                    "score": round(score, 2),
                    "reasons": reasons,
                    "seed": cand_seed,
                }
                if best is None or cand["score"] > best["score"]:
                    best = cand

            attempts += 1
            if best is None:
                continue
            dedupe_key = best["text"].strip().lower()
            if not dedupe_key or dedupe_key in seen_texts:
                continue
            seen_texts.add(dedupe_key)
            accepted.append(best)

        entries.append(
            {
                "type": rtype,
                "mood": mood,
                "prefix": prefix,
                "prompt": prompt,
                "lines": accepted,
            }
        )

    elapsed_s = time.perf_counter() - t0
    return {
        "meta": {
            "model_dir": str(runner.model_dir),
            "use_kv_cache": runner.use_kv_cache,
            "seed": seed,
            "count_per_spec": count_per_spec,
            "best_of": best_of,
            "elapsed_sec": round(elapsed_s, 2),
        },
        "entries": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-bake a JSON bank of game flavor lines.")
    parser.add_argument("--model-dir", type=Path, default=Path("demo"))
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON list of spec dicts.")
    parser.add_argument("--out", type=Path, default=Path("baked_bank.json"))
    parser.add_argument("--types", type=str, default="npc,item,lore")
    parser.add_argument("--moods", type=str, default="grumpy,friendly,mysterious,cursed,heroic")
    parser.add_argument("--count", type=int, default=5, help="Unique lines per (type, mood) spec.")
    parser.add_argument("--best-of", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--boost-words", type=str, default="")
    parser.add_argument("--ban-words", type=str, default="")
    parser.add_argument("--fp32", action="store_true", help="Prefer FP32 ONNX over INT8.")
    args = parser.parse_args()

    if args.config:
        specs = json.loads(args.config.read_text(encoding="utf-8"))
    else:
        types = [t.strip() for t in args.types.split(",") if t.strip()]
        moods = [m.strip() for m in args.moods.split(",") if m.strip()]
        specs = [
            {
                "type": t,
                "mood": m,
                "boost_words": args.boost_words,
                "ban_words": args.ban_words,
            }
            for t in types
            for m in moods
        ]

    runner = ONNXRunner(args.model_dir, prefer_int8=not args.fp32)
    bank = bake_bank(
        runner,
        specs,
        count_per_spec=args.count,
        best_of=args.best_of,
        seed=args.seed,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    total_lines = sum(len(e["lines"]) for e in bank["entries"])
    print(
        f"Baked {total_lines} lines across {len(bank['entries'])} specs "
        f"(kv_cache={runner.use_kv_cache}) -> {args.out} ({bank['meta']['elapsed_sec']}s)"
    )


if __name__ == "__main__":
    main()
