import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from src.config import GPTconfig as GPTConfig
from src.model import GPT
from src.tokenizer import BPETokenizer


class ONNXGPTWrapper(nn.Module):
    """Wraps GPT forward(idx) -> logits for clean single-graph ONNX export."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(idx)
        return logits


class ONNXPrefillWrapper(nn.Module):
    """Prefill graph: input_ids [B, T] -> (last_logits [B, 1, V], present_k_0, present_v_0, ...)."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor):
        logits, _, presents = self.model(input_ids, use_cache=True)
        last_logits = logits[:, -1:, :]
        flat_kv = [t for pair in presents for t in pair]
        return (last_logits, *flat_kv)


class ONNXDecodeWrapper(nn.Module):
    """Decode graph: (input_ids [B, T], past_k_0, past_v_0, ...) -> (last_logits [B, 1, V], present_k_0, present_v_0, ...)."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model
        self.n_layers = model.cfg.n_layers

    def forward(self, input_ids: torch.Tensor, *past_kv: torch.Tensor):
        past_key_values = tuple(
            (past_kv[2 * i], past_kv[2 * i + 1]) for i in range(self.n_layers)
        )
        logits, _, presents = self.model(
            input_ids, past_key_values=past_key_values, use_cache=True
        )
        last_logits = logits[:, -1:, :]
        flat_kv = [t for pair in presents for t in pair]
        return (last_logits, *flat_kv)


def _size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _quantize_if_requested(onnx_path: Path, quantize_int8: bool) -> Path | None:
    if not quantize_int8:
        return None
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = onnx_path.with_name(f"{onnx_path.stem}_int8{onnx_path.suffix}")
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    print(
        f"Exported INT8 ONNX model to {int8_path} ({_size_mb(int8_path):.2f} MB) "
        f"[FP32: {_size_mb(onnx_path):.2f} MB -> INT8: {_size_mb(int8_path):.2f} MB]"
    )
    return int8_path


def _torch_onnx_export(wrapper: nn.Module, args: tuple, onnx_path: Path, **kwargs) -> None:
    # Prefer legacy TorchScript exporter on PyTorch 2.6+ so dynamic KV tuples stay stable.
    export_kwargs = dict(kwargs)
    try:
        torch.onnx.export(wrapper, args, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, args, str(onnx_path), **export_kwargs)


def export_kv_cache_models(
    model: GPT,
    cfg: GPTConfig,
    out_dir: Path,
    quantize_int8: bool = False,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_layers = cfg.n_layers
    present_names = [
        name
        for i in range(n_layers)
        for name in (f"present_k_{i}", f"present_v_{i}")
    ]
    past_names = [
        name
        for i in range(n_layers)
        for name in (f"past_k_{i}", f"past_v_{i}")
    ]

    # 1. Prefill graph
    prefill_path = out_dir / "prefill.onnx"
    prefill_wrapper = ONNXPrefillWrapper(model)
    dummy_prefill = torch.zeros((1, min(8, cfg.context_len)), dtype=torch.long)
    prefill_dynamic = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size"},
    }
    for name in present_names:
        prefill_dynamic[name] = {0: "batch_size", 2: "total_seq_len"}

    _torch_onnx_export(
        prefill_wrapper,
        (dummy_prefill,),
        prefill_path,
        input_names=["input_ids"],
        output_names=["logits", *present_names],
        dynamic_axes=prefill_dynamic,
        opset_version=17,
    )
    print(f"Exported FP32 prefill ONNX to {prefill_path} ({_size_mb(prefill_path):.2f} MB)")
    prefill_int8 = _quantize_if_requested(prefill_path, quantize_int8)

    # 2. Decode graph
    decode_path = out_dir / "decode.onnx"
    decode_wrapper = ONNXDecodeWrapper(model)
    dummy_tok = torch.zeros((1, 1), dtype=torch.long)
    dummy_past_len = min(4, max(1, cfg.context_len - 1))
    dummy_past = tuple(
        torch.zeros((1, cfg.n_heads, dummy_past_len, cfg.head_dim), dtype=torch.float32)
        for _ in range(2 * n_layers)
    )
    decode_dynamic = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size"},
    }
    for name in past_names:
        decode_dynamic[name] = {0: "batch_size", 2: "past_seq_len"}
    for name in present_names:
        decode_dynamic[name] = {0: "batch_size", 2: "total_seq_len"}

    _torch_onnx_export(
        decode_wrapper,
        (dummy_tok, *dummy_past),
        decode_path,
        input_names=["input_ids", *past_names],
        output_names=["logits", *present_names],
        dynamic_axes=decode_dynamic,
        opset_version=17,
    )
    print(f"Exported FP32 decode ONNX to {decode_path} ({_size_mb(decode_path):.2f} MB)")
    decode_int8 = _quantize_if_requested(decode_path, quantize_int8)

    result = {
        "prefill": prefill_path,
        "decode": decode_path,
    }
    if prefill_int8:
        result["prefill_int8"] = prefill_int8
    if decode_int8:
        result["decode_int8"] = decode_int8
    return result


def export_checkpoint(
    checkpoint_path: Path,
    onnx_path: Path,
    tokenizer_path: Path,
    quantize_int8: bool = False,
    with_kv_cache: bool = False,
) -> None:
    with torch.serialization.safe_globals([GPTConfig]):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    cfg: GPTConfig = ckpt["cfg"]
    tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path.write_text(
        json.dumps(tokenizer.to_dict(), indent=2), encoding="utf-8"
    )
    print(f"Exported tokenizer to {tokenizer_path}")

    meta = {
        "vocab_size": cfg.vocab_size,
        "context_len": cfg.context_len,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "head_dim": cfg.head_dim,
        "kv_cache": with_kv_cache,
    }

    if with_kv_cache:
        files = export_kv_cache_models(
            model, cfg, onnx_path.parent, quantize_int8=quantize_int8
        )
        meta["files"] = {k: v.name for k, v in files.items()}
    else:
        wrapper = ONNXGPTWrapper(model)
        dummy_input = torch.zeros((1, min(16, cfg.context_len)), dtype=torch.long)

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        _torch_onnx_export(
            wrapper,
            (dummy_input,),
            onnx_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size", 1: "seq_len"},
            },
            opset_version=17,
        )
        print(f"Exported FP32 ONNX model to {onnx_path} ({_size_mb(onnx_path):.2f} MB)")
        int8_path = _quantize_if_requested(onnx_path, quantize_int8)
        meta["files"] = {"model": onnx_path.name}
        if int8_path:
            meta["files"]["model_int8"] = int8_path.name

    meta_path = onnx_path.parent / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported metadata to {meta_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Export a decoder-gpt checkpoint to ONNX + tokenizer JSON."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("ckpt.pt"))
    parser.add_argument("--onnx-out", type=Path, default=Path("export/model.onnx"))
    parser.add_argument(
        "--tokenizer-out", type=Path, default=Path("export/tokenizer.json")
    )
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="Also output dynamic INT8 quantized ONNX model(s).",
    )
    parser.add_argument(
        "--with-kv-cache",
        action="store_true",
        help="Export split prefill.onnx + decode.onnx graphs with KV cache and last-token logits.",
    )
    args = parser.parse_args()
    export_checkpoint(
        args.checkpoint,
        args.onnx_out,
        args.tokenizer_out,
        quantize_int8=args.quantize_int8,
        with_kv_cache=args.with_kv_cache,
    )


if __name__ == "__main__":
    main()