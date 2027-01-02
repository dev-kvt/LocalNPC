import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import GPTconfig as GPTConfig
from src.dataset import TextDataset
from src.model import GPT
from src.tokenizer import BPETokenizer


DEFAULT_TYPES = ("npc", "item", "lore")
DEFAULT_MOODS = ("grumpy", "friendly", "mysterious", "cursed", "heroic")
_TAG_RE = re.compile(r"<\|[a-zA-Z0-9_:-]+\|>")
_SENTENCE_END_RE = re.compile(r"[.!?…][\"')\]]*$")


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


def distinct_ngram_ratio(token_sequences: list[list[int]], n: int = 2) -> float:
    total = 0
    unique: set[tuple[int, ...]] = set()
    for seq in token_sequences:
        if len(seq) < n:
            continue
        for i in range(len(seq) - n + 1):
            total += 1
            unique.add(tuple(seq[i : i + n]))
    return (len(unique) / total) if total > 0 else 0.0


def has_leaked_tag(text: str) -> bool:
    return bool(_TAG_RE.search(text))


def ends_with_punctuation(text: str) -> bool:
    return bool(_SENTENCE_END_RE.search(text.strip()))


def check_atomic_prompt_tags(tokenizer: BPETokenizer, prompts: list[str]) -> list[str]:
    """Return prompt tags that are NOT atomic single special tokens in tokenizer."""
    tags = sorted({t for p in prompts for t in _TAG_RE.findall(p)})
    fragmented = [t for t in tags if tokenizer.token_to_id(t) is None]
    return fragmented


def build_prompts(tokenizer: BPETokenizer, target_count: int) -> list[str]:
    types = [t for t in tokenizer.special_tokens if t.startswith("<|type:")]
    moods = [m for m in tokenizer.special_tokens if m.startswith("<|mood:")]
    if not types:
        types = [f"<|type:{t}|>" for t in DEFAULT_TYPES]
    if not moods:
        moods = [f"<|mood:{m}|>" for m in DEFAULT_MOODS]

    prompts: list[str] = []
    while len(prompts) < target_count:
        for t in types:
            for m in moods:
                prompts.append(f"{t} {m}")
                if len(prompts) >= target_count:
                    break
            if len(prompts) >= target_count:
                break
    return prompts


@torch.inference_mode()
def compute_dataset_perplexity(
    model: GPT,
    tokenizer: BPETokenizer,
    dataset_path: Path,
    batch_size: int = 16,
    num_batches: int = 20,
    seed: int = 42,
) -> tuple[float, float]:
    text = dataset_path.read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text)
    if len(token_ids) <= model.cfg.context_len:
        raise ValueError(
            f"Dataset {dataset_path} too short ({len(token_ids)} tokens) "
            f"for context_len={model.cfg.context_len}"
        )
    ds = TextDataset(token_ids, context_len=model.cfg.context_len)
    torch.manual_seed(seed)
    losses: list[float] = []
    for _ in range(num_batches):
        x, y = ds.get_batch(batch_size, device="cpu")
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    mean_loss = sum(losses) / len(losses)
    return mean_loss, math.exp(min(20.0, mean_loss))


@torch.inference_mode()
def evaluate(
    ckpt_path: Path,
    num_prompts: int = 120,
    max_new_tokens: int = 80,
    temperature: float = 0.65,
    top_k: int = 30,
    repetition_penalty: float = 1.15,
    seed: int = 42,
    dataset_path: Path | None = None,
    json_out: Path | None = None,
) -> dict:
    with torch.serialization.safe_globals([GPTConfig]):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    cfg: GPTConfig = ckpt["cfg"]
    tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
    model = GPT(cfg).to("cpu").eval()
    model.load_state_dict(ckpt["model"])

    torch.manual_seed(seed)
    stop_id = tokenizer.token_to_id("<|end|>")
    prompts = build_prompts(tokenizer, num_prompts)
    fragmented_tags = check_atomic_prompt_tags(tokenizer, prompts)

    stopped_cleanly = 0
    punct_clean = 0
    repeated_outputs = 0
    leaked_outputs = 0
    total_tokens = 0
    total_chars = 0
    all_generated: list[list[int]] = []
    by_tag: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "stop": 0, "punct": 0})
    samples: list[tuple[str, str, bool]] = []

    t0 = time.perf_counter()
    for idx_prompt, prompt in enumerate(prompts):
        tokens = tokenizer.encode(prompt) or tokenizer.encode("\n")
        context = torch.tensor([tokens], dtype=torch.long)[:, -cfg.context_len :]
        generated: list[int] = []
        hit_stop = False

        logits, _, past_kv = model(context, use_cache=True)
        for step in range(max_new_tokens):
            next_logits = logits[:, -1, :].clone()
            if repetition_penalty != 1.0 and generated:
                for seen_id in set(generated):
                    score = next_logits[0, seen_id]
                    next_logits[0, seen_id] = (
                        score / repetition_penalty
                        if score > 0
                        else score * repetition_penalty
                    )

            next_logits = next_logits / temperature
            if top_k > 0:
                vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < vals[:, [-1]]] = float("-inf")
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_id = next_token.item()

            if stop_id is not None and token_id == stop_id:
                hit_stop = True
                break
            generated.append(token_id)

            if step + 1 == max_new_tokens:
                continue
            context = torch.cat((context, next_token), dim=1)
            if context.size(1) <= cfg.context_len:
                logits, _, past_kv = model(
                    next_token, past_key_values=past_kv, use_cache=True
                )
            else:
                context = context[:, -cfg.context_len :]
                logits, _, past_kv = model(context, use_cache=True)

        decoded = tokenizer.decode(generated).strip()
        is_punct = ends_with_punctuation(decoded)
        is_rep = has_4gram_repetition(generated)
        is_leaked = has_leaked_tag(decoded)

        total_tokens += len(generated)
        total_chars += len(decoded)
        all_generated.append(generated)
        if hit_stop:
            stopped_cleanly += 1
        if is_punct:
            punct_clean += 1
        if is_rep:
            repeated_outputs += 1
        if is_leaked:
            leaked_outputs += 1

        for tag in _TAG_RE.findall(prompt):
            bucket = by_tag[tag]
            bucket["n"] += 1
            bucket["stop"] += int(hit_stop)
            bucket["punct"] += int(is_punct)

        if idx_prompt < 10:
            samples.append((prompt, decoded, hit_stop))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = max(1, len(prompts))
    report: dict = {
        "num_prompts": len(prompts),
        "stop_rate_pct": round(100.0 * stopped_cleanly / n, 1),
        "punct_rate_pct": round(100.0 * punct_clean / n, 1),
        "rep4_rate_pct": round(100.0 * repeated_outputs / n, 1),
        "leaked_tag_rate_pct": round(100.0 * leaked_outputs / n, 1),
        "distinct_1": round(distinct_ngram_ratio(all_generated, 1), 3),
        "distinct_2": round(distinct_ngram_ratio(all_generated, 2), 3),
        "avg_tokens": round(total_tokens / n, 1),
        "avg_chars": round(total_chars / n, 1),
        "ms_per_token": round(elapsed_ms / max(1, total_tokens), 2),
        "fragmented_prompt_tags": fragmented_tags,
        "by_tag": {
            tag: {
                "n": b["n"],
                "stop_rate_pct": round(100.0 * b["stop"] / max(1, b["n"]), 1),
                "punct_rate_pct": round(100.0 * b["punct"] / max(1, b["n"]), 1),
            }
            for tag, b in sorted(by_tag.items())
        },
        "samples": [
            {"prompt": p, "text": txt, "stopped": st} for p, txt, st in samples
        ],
    }

    if dataset_path is not None:
        loss, ppl = compute_dataset_perplexity(model, tokenizer, dataset_path)
        report["eval_loss"] = round(loss, 4)
        report["eval_perplexity"] = round(ppl, 2)

    print(f"Evaluated {len(prompts)} prompts on CPU:")
    print(f"  Stop-token rate (<|end|>):  {report['stop_rate_pct']:.1f}%")
    print(f"  Sentence punctuation rate:  {report['punct_rate_pct']:.1f}%")
    print(f"  4-gram repetition rate:     {report['rep4_rate_pct']:.1f}%")
    print(f"  Leaked <|...|> tag rate:    {report['leaked_tag_rate_pct']:.1f}%")
    print(f"  Diversity (dist-1 / dist-2):{report['distinct_1']:.3f} / {report['distinct_2']:.3f}")
    print(f"  Avg length:                 {report['avg_tokens']:.1f} tok / {report['avg_chars']:.1f} chars")
    print(f"  CPU latency:                {report['ms_per_token']:.2f} ms/token")
    if "eval_loss" in report:
        print(f"  Eval loss / perplexity:     {report['eval_loss']:.4f} / {report['eval_perplexity']:.2f}")
    if fragmented_tags:
        print(f"  WARNING non-atomic tags:    {', '.join(fragmented_tags)}")
    print("\nPer-tag breakdown:")
    for tag, stats in report["by_tag"].items():
        print(
            f"  {tag:<22} n={stats['n']:3d} | stop={stats['stop_rate_pct']:5.1f}% | punct={stats['punct_rate_pct']:5.1f}%"
        )
    print("\nSample outputs (10):")
    for i, (prompt, out, stopped) in enumerate(samples, 1):
        flag = "END" if stopped else "MAX"
        print(f"  [{i:2d}] ({flag}) {prompt} -> {out}")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved eval report to {json_out}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate a decoder-gpt checkpoint on CPU.")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt.pt"))
    parser.add_argument("--num-prompts", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=None, help="Optional text file for held-out loss/perplexity.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()
    evaluate(
        args.ckpt,
        num_prompts=args.num_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        dataset_path=args.dataset,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
