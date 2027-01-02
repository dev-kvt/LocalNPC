import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import GPTconfig as GPTConfig
from src.dataset import TextDataset
from src.eval_model import (
    check_atomic_prompt_tags,
    distinct_ngram_ratio,
    ends_with_punctuation,
    has_leaked_tag,
)
from src.model import GPT
from src.prepare_data import (
    format_record_tags,
    load_synthetic_jsonl,
    preserve_or_default_tags,
)
from src.tokenizer import BPETokenizer
from src.train import encode_docs_with_mask, parse_args, train


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_add_special_tokens_and_resize_embeddings():
    tok = BPETokenizer.train("hello world hello world", vocab_size=265, special_tokens=["<|end|>", "<|type:npc|>"])
    old_ids = tok.encode("<|type:npc|> hello <|end|>")
    old_vocab = tok.vocab_size

    cfg = GPTConfig(vocab_size=old_vocab, context_len=16, d_model=32, n_heads=4, n_layers=1, dropout=0.0)
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    x_old = torch.tensor([old_ids], dtype=torch.long)
    with torch.no_grad():
        old_logits, _ = model(x_old)

    added = tok.add_special_tokens(["<|end|>", "<|mood:grumpy|>", "<|genre:scifi|>"])
    assert added == ["<|mood:grumpy|>", "<|genre:scifi|>"]
    assert tok.vocab_size == old_vocab + 2
    assert tok.encode("<|type:npc|> hello <|end|>") == old_ids
    assert len(tok.encode("<|mood:grumpy|>")) == 1
    assert len(tok.encode("<|genre:scifi|>")) == 1

    model.resize_token_embeddings(tok.vocab_size)
    assert model.cfg.vocab_size == tok.vocab_size
    assert model.token_embedding.weight is model.lm_head.weight

    with torch.no_grad():
        new_logits, _ = model(x_old)
    assert torch.allclose(new_logits[:, :, :old_vocab], old_logits, atol=1e-6)

    # New token IDs work in forward + backward pass.
    x_new = torch.tensor([[tok.token_to_id("<|mood:grumpy|>"), 72, 105]], dtype=torch.long)
    _, loss = model(x_new, x_new)
    loss.backward()
    assert torch.isfinite(loss)


def test_completion_only_loss_masking():
    tok = BPETokenizer(special_tokens=["<|end|>", "<|type:npc|>", "<|mood:grumpy|>"])
    docs = [
        "<|type:npc|> <|mood:grumpy|> Stay out.<|end|>",
        "<|type:npc|> <|mood:grumpy|> Move along.<|end|>",
    ]
    ids, labels = encode_docs_with_mask(docs, "\n", tok, mask_prompt=True)
    assert len(ids) == len(labels)
    # First 4 tokens are <|type:npc|>, ' ', <|mood:grumpy|>, ' ' -> all masked
    assert labels[0] == -100
    assert labels[2] == -100
    # <|end|> token must remain supervised
    end_id = tok.token_to_id("<|end|>")
    assert end_id in labels

    ds = TextDataset(ids, context_len=8, labels=labels)
    x, y = ds.get_batch(4, "cpu")
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert (y == -100).any()


def test_finetune_expands_special_tokens_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        s1_path = tmp_dir / "stage1.txt"
        s2_path = tmp_dir / "stage2.txt"
        s1_ckpt = tmp_dir / "s1.pt"
        s2_ckpt = tmp_dir / "s2.pt"

        s1_path.write_text(
            ("<|type:npc|> Hello traveler, welcome to the gate.<|end|>\n" * 40),
            encoding="utf-8",
        )
        s2_path.write_text(
            (
                "<|type:npc|> <|mood:grumpy|> Keep your muddy boots off my hearth, {PLAYER}.<|end|>\n"
                "<|type:item|> <|mood:cursed|> {ITEM}: Grants {STAT}, costs double in {CITY}.<|end|>\n"
            )
            * 30,
            encoding="utf-8",
        )

        train(
            parse_args(
                [
                    "--input", str(s1_path),
                    "--out", str(s1_ckpt),
                    "--vocab-size", "300",
                    "--context-len", "16",
                    "--max-steps", "2",
                    "--batch-size", "4",
                    "--save-every", "0",
                    "--auto-special-tokens",
                ]
            )
        )
        train(
            parse_args(
                [
                    "--input", str(s2_path),
                    "--resume", str(s1_ckpt),
                    "--finetune",
                    "--out", str(s2_ckpt),
                    "--max-steps", "2",
                    "--batch-size", "4",
                    "--save-every", "0",
                    "--auto-special-tokens",
                    "--mask-prompt",
                ]
            )
        )

        with torch.serialization.safe_globals([GPTConfig]):
            ckpt = torch.load(s2_ckpt, map_location="cpu", weights_only=True)
        tok = BPETokenizer.from_dict(ckpt["tokenizer"])
        assert tok.token_to_id("<|mood:grumpy|>") is not None
        assert tok.token_to_id("<|mood:cursed|>") is not None
        assert tok.token_to_id("<|type:item|>") is not None
        assert ckpt["cfg"].vocab_size == tok.vocab_size


def test_prepare_data_schema_and_replay_tag_preservation():
    tags = format_record_tags(
        {"mood": "Grumpy", "type": "NPC", "genre": "SciFi", "role": "Bounty Hunter"}
    )
    assert tags == "<|type:npc|> <|genre:scifi|> <|role:bounty_hunter|> <|mood:grumpy|>"

    npc_doc = "<|type:npc|> Hello there! <|end|>"
    assert preserve_or_default_tags(npc_doc) == npc_doc
    untagged = "A forgotten stone tower."
    assert preserve_or_default_tags(untagged) == "<|type:lore|> A forgotten stone tower. <|end|>"

    docs = load_synthetic_jsonl(None, dry_run=True)
    assert any("{ITEM}" in d and "{PLAYER}" in d for d in docs)
    assert any("<|genre:scifi|>" in d for d in docs)


def test_eval_metrics_and_atomic_tag_check():
    assert distinct_ngram_ratio([[1, 2, 3, 4], [1, 2, 3, 5]], n=2) == 4 / 6
    assert has_leaked_tag("Hello <|type:npc|> world") is True
    assert has_leaked_tag("Hello world.") is False
    assert ends_with_punctuation("Stay back!") is True
    assert ends_with_punctuation("Stay back...") is True
    assert ends_with_punctuation("Stay back") is False

    demo_tok = BPETokenizer.from_dict(
        json.loads((REPO_ROOT / "demo/tokenizer.json").read_text(encoding="utf-8"))
    )
    fragmented = check_atomic_prompt_tags(
        demo_tok, ["<|type:npc|> <|mood:grumpy|>", "<|type:item|> <|mood:cursed|>"]
    )
    assert "<|mood:grumpy|>" in fragmented
    assert "<|mood:cursed|>" in fragmented
    assert "<|type:npc|>" not in fragmented


if __name__ == "__main__":
    test_add_special_tokens_and_resize_embeddings()
    test_completion_only_loss_masking()
    test_finetune_expands_special_tokens_end_to_end()
    test_prepare_data_schema_and_replay_tag_preservation()
    test_eval_metrics_and_atomic_tag_check()
    print("All Phase 4 tests passed.")
