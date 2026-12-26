# LocalNPC

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Demo-Cloudflare%20Workers-F38020?logo=cloudflare&logoColor=white)](https://localnpc-demo.dvnsh-work.workers.dev)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Space-localnpc--demo-FFD21E)](https://huggingface.co/spaces/devkvt2304/localnpc-demo)
[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-localnpc--11m--onnx-FFD21E)](https://huggingface.co/devkvt2304/localnpc-11m-onnx)

An 11M-parameter GPT-2 style decoder-only Transformer trained from scratch in PyTorch and quantized to INT8 ONNX. Runs 100% offline in the browser via WebAssembly (`onnxruntime-web`) for procedural RPG flavor text (`npc`, `item`, `lore`) with zero API calls.

## Live Demo & Hugging Face

- **Live Browser Demo (Cloudflare):** https://localnpc-demo.dvnsh-work.workers.dev
- **Hugging Face Space (Interactive Demo):** https://huggingface.co/spaces/devkvt2304/localnpc-demo
- **Hugging Face Model (`model_int8.onnx` + `tokenizer.json`):** https://huggingface.co/devkvt2304/localnpc-11m-onnx

Run the 2D tavern/dungeon demo locally:

```bash
cd demo
python3 -m http.server 8000
# Open http://localhost:8000
```

## Benchmarks

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Model Footprint** | `53.04 MB` (FP32) → `13.45 MB` (INT8) | `3.94×` compression via dynamic `QUInt8` |
| **Native CPU Speed** | `1.5–1.8 ms/tok` | `onnxruntime` `CPUExecutionProvider` |
| **Browser WASM Speed** | `~15.9 ms/tok` | `112–239 ms` cold load (`onnxruntime-web@1.20.1`) |
| **Reliability** | `100%` `<\|end\|>` stop-rate, `0.0%` 4-gram rep | Evaluated at `temp=0.65, top_k=30` |

## Architecture & Training Data

- **Model:** 6 layers, 6 heads, `d_model=384`, `context_len=256`, `vocab_size=4096` (~11M params).
- **Blocks:** Pre-LN `RMSNorm` (`float32`), `F.scaled_dot_product_attention` with causal masking, `GELU` MLP (`4×` expansion), weight-tied embeddings, and GPT-2 residual projection scaling.
- **Tokenizer:** Custom byte-level BPE with atomic `<|type:...|>` / `<|mood:...|>` control tokens and `<|end|>` stop token.
- **2-Stage Training Corpus:** Stage 1 pretraining on TinyStories + LIGHT (`dap-exp/light_dialog`) + Open5e D&D 5e SRD (CC-BY-4.0), followed by Stage 2 fine-tuning on tagged synthetic game dialogue/items/lore with Stage 1 replay.

## Prompt Schema

Every generation is conditioned on structured control tags and terminated by `<|end|>`:

```text
<|type:npc|> <|mood:grumpy|>
Keep your muddy boots off the hearth, stranger. <|end|>
```

- **Types:** `npc`, `item`, `lore`
- **Moods:** `grumpy`, `friendly`, `mysterious`, `cursed`, `heroic`
- **Recommended Sampling:** `temperature=0.65`, `top_k=30`, `max_new_tokens=64`

> **Scope:** `LocalNPC` is purpose-built for short, 1–2 sentence procedural RPG flavor text. It is not a general-knowledge or open-ended chat model.

## Quickstart

### Browser (JS ES Module)

Drop `runtime/js/localnpc.js` alongside `demo/model_int8.onnx` and `demo/tokenizer.json` (with `onnxruntime-web@1.20.1` loaded):

```js
import { LocalNPC } from "./localnpc.js";

const npc = await LocalNPC.load("./model_int8.onnx", "./tokenizer.json");
const out = await npc.generate({ type: "npc", mood: "grumpy", temperature: 0.65, topK: 30 });
console.log(out.text);
```

### Python (Download from Hugging Face & Run ONNX)

```bash
uv run --with huggingface_hub hf download devkvt2304/localnpc-11m-onnx --local-dir ./hf_model
uv run --with onnxruntime --with numpy python tests/test_onnx.py
```

## Repository Structure

```text
LocalNPC/
├── src/                  # PyTorch model, BPE tokenizer, dataset prep, 2-stage trainer, eval, ONNX export
├── runtime/js/           # Standalone ES module (localnpc.js) for browser/WASM inference
├── demo/                 # Self-contained 2D tavern/dungeon demo + model_int8.onnx (13.45 MB) + tokenizer.json
├── tests/                # Unit tests (test_model.py) and ONNX runtime verification (test_onnx.py)
├── TRAIN.md              # Step-by-step AMD ROCm / Kaggle / Colab training & export runbook
└── LICENSE               # MIT License
```

## Training, Evaluation & Export

```bash
# 1. Build Stage 1 (foundation) + Stage 2 (tagged game) datasets
python src/prepare_data.py --out-dir data

# 2. Pretrain Stage 1 (constant LR) and fine-tune Stage 2 (cosine decay)
python src/train.py --input data/stage1_foundation.txt --out ckpt_stage1.pt --vocab-size 4096 --max-steps 8000 --lr-schedule constant --auto-special-tokens
python src/train.py --input data/stage2_tagged_game.txt --resume ckpt_stage1.pt --finetune --out ckpt.pt --lr-schedule cosine --warmup-steps 20 --max-lr 3e-4 --min-lr 1e-5 --max-steps 400

# 3. Evaluate and export quantized INT8 ONNX
python src/eval_model.py --ckpt ckpt.pt --num-prompts 120
python src/export_onnx.py --checkpoint ckpt.pt --onnx-out export/model.onnx --tokenizer-out export/tokenizer.json --quantize-int8
```

## Tests

```bash
python tests/test_model.py
uv run --with onnxruntime --with numpy python tests/test_onnx.py
```

See [TRAIN.md](TRAIN.md) for the full AMD ROCm / Kaggle / Colab runbook.

## License

MIT License — see [LICENSE](LICENSE).
