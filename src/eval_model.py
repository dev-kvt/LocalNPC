import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import GPTconfig as GPTConfig
from src.model import GPT
from src.tokenizer import BPETokenizer


DEFAULT_TYPES = ("npc", "item", "lore", "story")
DEFAULT_MOODS = ("grumpy", "friendly", "mysterious", "cursed", "heroic")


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
def evaluate(
    ckpt_path: Path,
    num_prompts: int = 120,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
) -> None:
    with torch.serialization.safe_globals([GPTConfig]):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    cfg: GPTConfig = ckpt["cfg"]
    tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
    model = GPT(cfg).to("cpu").eval()
    model.load_state_dict(ckpt["model"])

    stop_id = tokenizer.token_to_id("<|end|>")
    prompts = build_prompts(tokenizer, num_prompts)

    stopped_cleanly = 0
    repeated_outputs = 0
    total_tokens = 0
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

        total_tokens += len(generated)
        if hit_stop:
            stopped_cleanly += 1
        if has_4gram_repetition(generated):
            repeated_outputs += 1
        if idx_prompt < 10:
            samples.append((prompt, tokenizer.decode(generated).strip(), hit_stop))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_tok = elapsed_ms / max(1, total_tokens)
    stop_rate = 100.0 * stopped_cleanly / max(1, len(prompts))
    rep_rate = 100.0 * repeated_outputs / max(1, len(prompts))

    print(f"Evaluated {len(prompts)} prompts on CPU:")
    print(f"  Stop-token rate (<|end|>): {stop_rate:.1f}%")
    print(f"  4-gram repetition rate:    {rep_rate:.1f}%")
    print(f"  CPU latency:               {ms_per_tok:.2f} ms/token")
    print("\nSample outputs (10):")
    for i, (prompt, out, stopped) in enumerate(samples, 1):
        flag = "END" if stopped else "MAX"
        print(f"  [{i:2d}] ({flag}) {prompt} -> {out}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a decoder-gpt checkpoint on CPU.")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt.pt"))
    parser.add_argument("--num-prompts", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    args = parser.parse_args()
    evaluate(
        args.ckpt,
        num_prompts=args.num_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )


if __name__ == "__main__":
    main()
