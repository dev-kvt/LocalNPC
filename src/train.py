import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import GPTconfig as GPTConfig
from src.dataset import TextDataset
from src.model import GPT
from src.tokenizer import BPETokenizer


_TAG_RE = re.compile(r"<\|[a-zA-Z0-9_:-]+\|>")
_LEADING_TAGS_RE = re.compile(r"^\s*(?:<\|[a-zA-Z0-9_:-]+\|>\s*)+")


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    lr_schedule: str = "cosine",
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if lr_schedule == "constant":
        return max_lr
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(
    model: GPT, lr: float, weight_decay: float = 0.1
) -> torch.optim.AdamW:
    decay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() >= 2
    ]
    no_decay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() < 2
    ]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


def encode_docs_with_mask(
    docs: list[str],
    sep: str,
    tokenizer: BPETokenizer,
    mask_prompt: bool = False,
) -> tuple[list[int], list[int]]:
    """Encode documents into flat token_ids and aligned labels (-100 on leading prompt tags when enabled)."""
    if not mask_prompt:
        ids = tokenizer.encode(sep.join(docs))
        return ids, ids

    sep_ids = tokenizer.encode(sep) if sep else []
    token_ids: list[int] = []
    labels: list[int] = []
    for i, doc in enumerate(docs):
        if i > 0 and sep_ids:
            token_ids.extend(sep_ids)
            labels.extend([-100] * len(sep_ids))
        match = _LEADING_TAGS_RE.match(doc)
        if match:
            prefix = match.group(0)
            body = doc[len(prefix) :]
            # Keep <|end|> in the body even if a doc was somehow only tags.
            if body:
                prefix_ids = tokenizer.encode(prefix)
                body_ids = tokenizer.encode(body)
                token_ids.extend(prefix_ids)
                labels.extend([-100] * len(prefix_ids))
                token_ids.extend(body_ids)
                labels.extend(body_ids)
                continue
        doc_ids = tokenizer.encode(doc)
        token_ids.extend(doc_ids)
        labels.extend(doc_ids)
    return token_ids, labels


def split_documents(
    text: str,
    tokenizer: BPETokenizer,
    seed: int = 42,
    mask_prompt: bool = False,
) -> tuple[list[int], list[int]]:
    train_ids, val_ids, _, _ = split_documents_with_labels(
        text, tokenizer, seed=seed, mask_prompt=mask_prompt
    )
    return train_ids, val_ids


def split_documents_with_labels(
    text: str,
    tokenizer: BPETokenizer,
    seed: int = 42,
    mask_prompt: bool = False,
) -> tuple[list[int], list[int], list[int], list[int]]:
    if "<|end|>" in text:
        docs = [doc + "<|end|>" for doc in text.split("<|end|>") if doc.strip()]
        sep = "\n"
    else:
        docs = [doc for doc in text.split("\n\n") if doc.strip()]
        sep = "\n\n"

    if len(docs) >= 2:
        random.Random(seed).shuffle(docs)
        split_idx = max(1, min(len(docs) - 1, int(0.9 * len(docs))))
        train_ids, train_labels = encode_docs_with_mask(
            docs[:split_idx], sep, tokenizer, mask_prompt=mask_prompt
        )
        val_ids, val_labels = encode_docs_with_mask(
            docs[split_idx:], sep, tokenizer, mask_prompt=mask_prompt
        )
        return train_ids, val_ids, train_labels, val_labels

    ids, labels = encode_docs_with_mask([text], "", tokenizer, mask_prompt=mask_prompt)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:], labels[:n], labels[n:]


def collect_special_tokens(
    text: str, explicit_tokens: str, auto_detect: bool
) -> list[str]:
    tokens: list[str] = []
    if explicit_tokens:
        tokens.extend(t.strip() for t in explicit_tokens.split(",") if t.strip())
    if auto_detect:
        found = sorted(set(_TAG_RE.findall(text)))
        if "<|end|>" not in found and found:
            found.append("<|end|>")
        tokens.extend(found)
    return list(dict.fromkeys(tokens))


def save_checkpoint(
    path: Path,
    model: GPT,
    cfg: GPTConfig,
    tokenizer: BPETokenizer,
    optimizer: torch.optim.Optimizer,
    step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": cfg,
            "tokenizer": tokenizer.to_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
        },
        path,
    )


def train(args: argparse.Namespace | None = None):
    if args is None:
        args = parse_args([])

    device = get_device()
    project_dir = Path(__file__).resolve().parent.parent
    input_path = args.input if args.input.is_absolute() else project_dir / args.input
    out_path = args.out if args.out.is_absolute() else project_dir / args.out

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Training text not found at {input_path}. "
            "Place input.txt next to train.py or pass --input."
        )

    text = input_path.read_text(encoding="utf-8")
    start_step = 0

    if args.resume:
        resume_path = (
            args.resume if args.resume.is_absolute() else project_dir / args.resume
        )
        with torch.serialization.safe_globals([GPTConfig]):
            ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        cfg = ckpt["cfg"]
        tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
        model = GPT(cfg).to(device)
        model.load_state_dict(ckpt["model"])

        if args.finetune and (args.special_tokens or args.auto_special_tokens):
            requested_specials = collect_special_tokens(
                text, args.special_tokens, args.auto_special_tokens
            )
            added = tokenizer.add_special_tokens(requested_specials)
            if added:
                model.resize_token_embeddings(tokenizer.vocab_size)
                cfg = model.cfg
                print(
                    f"Added {len(added)} new atomic special tokens "
                    f"(vocab_size -> {tokenizer.vocab_size}): {added}"
                )

        optimizer = build_optimizer(model, lr=args.max_lr, weight_decay=0.1)
        if not args.finetune:
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0))
            print(f"Resumed from {resume_path} at step {start_step}")
        else:
            print(f"Finetuning from {resume_path} with fresh optimizer at step 0")
    else:
        special_tokens = collect_special_tokens(
            text, args.special_tokens, args.auto_special_tokens
        )
        tokenizer = BPETokenizer.train(
            text,
            vocab_size=args.vocab_size,
            special_tokens=special_tokens or None,
        )
        print(
            f"Trained BPE tokenizer: vocab_size={tokenizer.vocab_size} "
            f"(special_tokens={len(tokenizer.special_tokens)})"
        )
        cfg = GPTConfig(vocab_size=tokenizer.vocab_size, context_len=args.context_len)
        model = GPT(cfg).to(device)
        optimizer = build_optimizer(model, lr=args.max_lr, weight_decay=0.1)

    train_ids, val_ids, train_labels, val_labels = split_documents_with_labels(
        text, tokenizer, seed=42, mask_prompt=args.mask_prompt
    )
    total_tokens = len(train_ids) + len(val_ids)
    masked_count = sum(1 for lbl in train_labels if lbl == -100) if args.mask_prompt else 0
    mask_note = f", masked_prompt_tokens={masked_count:,}" if args.mask_prompt else ""
    print(
        f"Encoded {len(text):,} chars -> {total_tokens:,} tokens "
        f"(train={len(train_ids):,}, val={len(val_ids):,}, "
        f"{len(text) / max(1, total_tokens):.2f}x compression{mask_note}) on {device}"
    )
    train_ds = TextDataset(train_ids, context_len=cfg.context_len, labels=train_labels)
    val_ds = TextDataset(val_ids, context_len=cfg.context_len, labels=val_labels)

    use_amp = device == "cuda"
    amp_dtype = (
        torch.bfloat16
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )

    for step in range(start_step, args.max_steps):
        lr = get_lr(
            step,
            args.max_steps,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            lr_schedule=args.lr_schedule,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = train_ds.get_batch(args.batch_size, device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                _, loss = model(x, y)
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            total_loss += loss.item() / args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = val_ds.get_batch(args.batch_size, device)
                _, val_loss = model(vx, vy)
            model.train()
            print(
                f"step {step:4d} | lr {lr:.2e} | train {total_loss:.4f} | val {val_loss.item():.4f}"
            )

        if args.save_every > 0 and step > start_step and step % args.save_every == 0:
            save_checkpoint(out_path, model, cfg, tokenizer, optimizer, step + 1)
            print(f"Saved periodic checkpoint to {out_path} at step {step + 1}")

    save_checkpoint(out_path, model, cfg, tokenizer, optimizer, args.max_steps)
    print(f"Training complete. Saved final checkpoint to {out_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train decoder-gpt.")
    parser.add_argument("--input", type=Path, default=Path("input.txt"))
    parser.add_argument("--out", type=Path, default=Path("ckpt.pt"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="When resuming, load model/tokenizer/cfg but reset optimizer and step=0.",
    )
    parser.add_argument("--vocab-size", type=int, default=GPTConfig().vocab_size)
    parser.add_argument("--context-len", type=int, default=GPTConfig().context_len)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument(
        "--lr-schedule",
        choices=["cosine", "constant"],
        default="cosine",
    )
    parser.add_argument("--special-tokens", type=str, default="")
    parser.add_argument(
        "--auto-special-tokens",
        action="store_true",
        help="Auto-detect <|...|> control tags in the training text.",
    )
    parser.add_argument(
        "--mask-prompt",
        action="store_true",
        help="Completion-only loss: mask leading <|...|> prompt tag tokens with -100.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
