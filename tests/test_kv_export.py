import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bake import ONNXRunner, bake_bank
from src.config import GPTconfig as GPTConfig
from src.export_onnx import export_checkpoint
from src.model import GPT
from src.tokenizer import BPETokenizer


def test_kv_cache_export_and_parity():
    torch.manual_seed(0)
    tok = BPETokenizer(special_tokens=["<|end|>", "<|type:npc|>", "<|mood:grumpy|>"])
    cfg = GPTConfig(vocab_size=tok.vocab_size, context_len=24, d_model=32, n_heads=4, n_layers=2, dropout=0.0)
    model = GPT(cfg).eval()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ckpt_path = tmp_dir / "tiny.pt"
        out_dir = tmp_dir / "export"
        torch.save(
            {
                "model": model.state_dict(),
                "cfg": cfg,
                "tokenizer": tok.to_dict(),
                "step": 0,
            },
            ckpt_path,
        )

        export_checkpoint(
            ckpt_path,
            out_dir / "model.onnx",
            out_dir / "tokenizer.json",
            quantize_int8=True,
            with_kv_cache=True,
        )

        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["kv_cache"] is True
        assert meta["n_layers"] == 2
        for fname in ("prefill.onnx", "decode.onnx", "prefill_int8.onnx", "decode_int8.onnx", "tokenizer.json"):
            assert (out_dir / fname).is_file(), f"Missing exported file: {fname}"

        # Compare PyTorch full forward against ONNX prefill + step-by-step decode KV cache.
        prompt_ids = [tok.token_to_id("<|type:npc|>"), tok.token_to_id("<|mood:grumpy|>"), 72, 105]
        extra_ids = [32, 116, 104, 101]
        full_seq = prompt_ids + extra_ids

        with torch.no_grad():
            pt_logits, _ = model(torch.tensor([full_seq], dtype=torch.long))
            pt_logits_np = pt_logits.numpy()

        prefill_sess = ort.InferenceSession(str(out_dir / "prefill.onnx"), providers=["CPUExecutionProvider"])
        decode_sess = ort.InferenceSession(str(out_dir / "decode.onnx"), providers=["CPUExecutionProvider"])

        kv_out_names = [o.name for o in prefill_sess.get_outputs() if o.name.startswith("present_")]
        past_in_names = [i.name for i in decode_sess.get_inputs() if i.name.startswith("past_")]

        # Prefill
        pre_out = prefill_sess.run(None, {"input_ids": np.array([prompt_ids], dtype=np.int64)})
        assert pre_out[0].shape == (1, 1, cfg.vocab_size)
        max_diff = float(np.max(np.abs(pre_out[0][0, 0] - pt_logits_np[0, len(prompt_ids) - 1])))
        assert max_diff < 1e-4, f"Prefill logit mismatch: max_diff={max_diff}"

        kv = {name: pre_out[idx + 1] for idx, name in enumerate(kv_out_names)}

        # Step-by-step decode
        for step, tok_id in enumerate(extra_ids):
            feeds = {"input_ids": np.array([[tok_id]], dtype=np.int64)}
            for past_name in past_in_names:
                feeds[past_name] = kv[past_name.replace("past_", "present_", 1)]
            dec_out = decode_sess.run(None, feeds)
            assert dec_out[0].shape == (1, 1, cfg.vocab_size)
            pos = len(prompt_ids) + step
            diff = float(np.max(np.abs(dec_out[0][0, 0] - pt_logits_np[0, pos])))
            assert diff < 1e-4, f"Decode step {step} logit mismatch: diff={diff}"
            kv = {name: dec_out[idx + 1] for idx, name in enumerate(kv_out_names)}

        # Verify ONNXRunner (bake.py) auto-detects KV cache and is deterministic.
        runner = ONNXRunner(out_dir, prefer_int8=True)
        assert runner.use_kv_cache is True
        bank1 = bake_bank(runner, [{"type": "npc", "mood": "grumpy"}], count_per_spec=2, best_of=2, seed=7, max_new_tokens=6, min_chars=1)
        bank2 = bake_bank(runner, [{"type": "npc", "mood": "grumpy"}], count_per_spec=2, best_of=2, seed=7, max_new_tokens=6, min_chars=1)
        assert bank1["meta"]["use_kv_cache"] is True
        assert bank1["entries"] == bank2["entries"]

        print(f"KV-cache ONNX export parity passed (max_diff={max_diff:.2e}).")


if __name__ == "__main__":
    test_kv_cache_export_and_parity()
