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
    """Wraps GPT forward(idx) -> logits for clean ONNX export."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(idx)
        return logits


def _size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def export_checkpoint(
    checkpoint_path: Path,
    onnx_path: Path,
    tokenizer_path: Path,
    quantize_int8: bool = False,
) -> None:
    with torch.serialization.safe_globals([GPTConfig]):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    cfg: GPTConfig = ckpt["cfg"]
    tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    wrapper = ONNXGPTWrapper(model)
    dummy_input = torch.zeros((1, min(16, cfg.context_len)), dtype=torch.long)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=17,
    )

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path.write_text(
        json.dumps(tokenizer.to_dict(), indent=2), encoding="utf-8"
    )
    print(f"Exported FP32 ONNX model to {onnx_path} ({_size_mb(onnx_path):.2f} MB)")
    print(f"Exported tokenizer to {tokenizer_path}")

    if quantize_int8:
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
        help="Also output a dynamic INT8 quantized ONNX model (model_int8.onnx).",
    )
    args = parser.parse_args()
    export_checkpoint(
        args.checkpoint,
        args.onnx_out,
        args.tokenizer_out,
        quantize_int8=args.quantize_int8,
    )


if __name__ == "__main__":
    main()
