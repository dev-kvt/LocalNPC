import sys
from pathlib import Path
from threading import Lock

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import GPTconfig as GPTConfig
from src.generate import TextGenerator
from src.blocks import RMSNorm
from src.model import GPT
from src.tokenizer import BPETokenizer
from src.train import build_optimizer, get_lr, split_documents

def test_shapes():
    cfg = GPTConfig(vocab_size=65, context_len=32, d_model=64, n_heads=4, n_layers=2)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    logits, loss = model(x, y)
    assert logits.shape == (2, 16, 65), f"Unexpected shape: {logits.shape}"
    assert loss is not None and loss.ndim == 0

def test_causal_mask():
    cfg = GPTConfig(vocab_size=65, context_len=32, d_model=64, n_heads=4, n_layers=2, dropout=0.0)
    model = GPT(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (1, 16))
    x2 = x1.clone()
    x2[0, 10:] = (x2[0, 10:] + 1) % cfg.vocab_size  # Corrupt future tokens from index 10 onward

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Predictions for positions 0..9 must be identical despite changing 10..15
    assert torch.allclose(logits1[:, :10, :], logits2[:, :10, :], atol=1e-6), "Future token leakage!"

def test_cached_logits_match_full_forward():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=65, context_len=32, d_model=64, n_heads=4, n_layers=2, dropout=0.0)
    model = GPT(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 12))

    with torch.no_grad():
        full_logits, _ = model(tokens)
        _, _, past_key_values = model(tokens[:, :7], use_cache=True)
        cached_logits, _, _ = model(
            tokens[:, 7:], past_key_values=past_key_values, use_cache=True
        )

    assert torch.allclose(
        cached_logits, full_logits[:, 7:, :], atol=1e-5
    ), "Cached logits differ from full-sequence logits"

def test_generation_cache_handles_context_window():
    class RecordingTokenizer(BPETokenizer):
        decoded_token_count = 0

        def decode(self, tokens: list[int]) -> str:
            self.decoded_token_count = len(tokens)
            return super().decode(tokens)

    cfg = GPTConfig(vocab_size=256, context_len=4, d_model=16, n_heads=4, n_layers=1, dropout=0.0)
    generator = TextGenerator.__new__(TextGenerator)
    generator.device = torch.device("cpu")
    generator.tokenizer = RecordingTokenizer()
    generator.model = GPT(cfg).eval()
    generator.generation_lock = Lock()

    generator.generate("hello", 7, 1.0, 1)

    assert generator.tokenizer.decoded_token_count == 7

def test_overfit_single_batch():
    cfg = GPTConfig(vocab_size=65, context_len=32, d_model=64, n_heads=4, n_layers=2, dropout=0.0)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.randint(0, cfg.vocab_size, (4, 32))

    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()

    assert loss.item() < 0.1, f"Model failed to overfit one batch: loss={loss.item():.4f}"

def test_rmsnorm():
    torch.manual_seed(0)
    norm = RMSNorm(dim=16, eps=1e-6)
    x = torch.randn(2, 5, 16, requires_grad=True)
    y = norm(x)

    expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert torch.allclose(y, expected, atol=1e-6), "RMSNorm output mismatch"

    rms = torch.sqrt(y.pow(2).mean(dim=-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4), f"Unexpected RMS: {rms}"

    y.sum().backward()
    assert x.grad is not None and norm.weight.grad is not None

    cfg = GPTConfig(vocab_size=256, context_len=32, d_model=64, n_heads=4, n_layers=2)
    model = GPT(cfg)
    assert not any(isinstance(m, nn.LayerNorm) for m in model.modules())
    assert sum(isinstance(m, RMSNorm) for m in model.modules()) == 2 * cfg.n_layers + 1

def test_bpe_tokenizer():
    corpus = (
        "First Citizen:\nBefore we proceed any further, hear me speak.\n"
        "All:\nSpeak, speak.\n"
        "First Citizen:\nYou are all resolved rather to die than to famish?\n"
    ) * 5
    tok = BPETokenizer.train(corpus, vocab_size=320)
    assert 256 < tok.vocab_size <= 320

    encoded = tok.encode(corpus)
    assert len(encoded) < len(corpus.encode("utf-8")), "BPE failed to compress corpus"
    assert tok.decode(encoded) == corpus

    samples = [
        "",
        "Hello, world!",
        "I'm sure we'll know — don't worry's\n\n  indented.",
        "Unicode: café, naïve, 日本語, 🚀✨",
        "12345 67890   \n\t",
    ]
    for sample in samples:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample, f"Round-trip failed for {sample!r}"

    restored = BPETokenizer.from_dict(tok.to_dict())
    assert restored.vocab_size == tok.vocab_size
    assert restored.merges == tok.merges
    assert restored.encode(samples[3]) == tok.encode(samples[3])
    assert restored.decode(restored.encode(samples[3])) == samples[3]

    # Partial multi-byte UTF-8 sequence should decode safely without raising.
    partial_utf8 = list("🚀".encode("utf-8"))[:2]
    assert isinstance(tok.decode(partial_utf8), str)

def test_bpe_special_tokens():
    corpus = (
        "<|npc:guard|><|mood:alert|>Halt! Who goes there?<|end|>\n"
        "<|npc:merchant|><|mood:friendly|>Fresh potions, half price!<|end|>\n"
    ) * 5
    specials = ["<|npc:guard|>", "<|npc:merchant|>", "<|mood:alert|>", "<|mood:friendly|>", "<|end|>"]
    tok = BPETokenizer.train(corpus, vocab_size=320, special_tokens=specials)

    for s in specials:
        assert tok.token_to_id(s) is not None, f"Missing special token {s}"
        assert tok.encode(s) == [tok.token_to_id(s)]

    sample = "<|npc:guard|><|mood:alert|>Halt!<|end|>"
    ids = tok.encode(sample)
    assert ids[0] == tok.token_to_id("<|npc:guard|>")
    assert ids[1] == tok.token_to_id("<|mood:alert|>")
    assert ids[-1] == tok.token_to_id("<|end|>")
    assert tok.decode(ids) == sample

    restored = BPETokenizer.from_dict(tok.to_dict())
    assert restored.special_tokens == tok.special_tokens
    assert restored.encode(sample) == ids
    assert restored.decode(ids) == sample

def test_generation_stop_token_and_repetition_penalty():
    tok = BPETokenizer(special_tokens=["<|end|>"])
    end_id = tok.token_to_id("<|end|>")
    assert end_id is not None

    cfg = GPTConfig(vocab_size=tok.vocab_size, context_len=16, d_model=16, n_heads=4, n_layers=1, dropout=0.0)
    generator = TextGenerator.__new__(TextGenerator)
    generator.device = torch.device("cpu")
    generator.tokenizer = tok
    generator.model = GPT(cfg).eval()
    generator.generation_lock = Lock()

    # Force lm_head bias so <|end|> is overwhelmingly likely on every step.
    with torch.no_grad():
        generator.model.lm_head.weight.zero_()
        # Set token embedding / norm so output logits are 0, then bias via a tiny hook or weight
        # Since lm_head has bias=False, make token_embedding[end_id] align with norm_f output.
        for p in generator.model.parameters():
            p.zero_()
        generator.model.norm_f.weight.fill_(1.0)
        generator.model.token_embedding.weight[end_id].fill_(10.0)
        # Ensure position_embedding adds a constant along dim 0 so norm_f(x) has positive dot with end_id
        generator.model.position_embedding.weight[:, 0] = 1.0
        generator.model.token_embedding.weight[end_id, 0] = 20.0

    out = generator.generate("hi", max_new_tokens=10, temperature=0.1, top_k=1, repetition_penalty=1.2, stop_token="<|end|>")
    assert out == "", f"Expected early stop at <|end|>, got {out!r}"

def test_ignore_index_and_optimizer_and_lr():
    cfg = GPTConfig(vocab_size=65, context_len=16, d_model=64, n_heads=4, n_layers=2)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.full((2, 8), -100, dtype=torch.long)
    y[:, -1] = 1
    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss)

    opt = build_optimizer(model, lr=6e-4, weight_decay=0.1)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)
    assert all(p.dim() >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.dim() < 2 for p in opt.param_groups[1]["params"])

    assert get_lr(1000, 500, 6e-4, 3e-5, 200, "cosine") == 3e-5
    assert get_lr(250, 500, 6e-4, 3e-5, 200, "constant") == 6e-4

    tok = BPETokenizer(special_tokens=["<|end|>"])
    docs_text = "".join(f"doc {i} content<|end|>\n" for i in range(20))
    tr_ids, va_ids = split_documents(docs_text, tok, seed=42)
    assert len(tr_ids) > 0 and len(va_ids) > 0
    assert tok.token_to_id("<|end|>") in va_ids

if __name__ == "__main__":
    test_shapes()
    test_causal_mask()
    test_cached_logits_match_full_forward()
    test_generation_cache_handles_context_window()
    test_overfit_single_batch()
    test_rmsnorm()
    test_bpe_tokenizer()
    test_bpe_special_tokens()
    test_generation_stop_token_and_repetition_penalty()
    test_ignore_index_and_optimizer_and_lr()
    print("All tests passed.")