# LocalNPC

LocalNPC is a small, local-first decoder-only GPT implementation for generating
text and NPC-style game content. It includes byte-pair encoding, RMSNorm
transformer blocks, cached inference, dataset preparation, checkpoint training,
CPU/GPU evaluation, a browser UI, and ONNX export.

## Features

- Byte-level BPE tokenizer with optional special control tokens
- Decoder-only GPT with grouped attention, KV caching, and RMSNorm
- CUDA, MPS, and CPU device detection
- Two-stage training data preparation
- Cosine or constant learning-rate schedules
- Fine-tuning from an existing checkpoint
- Local HTTP server and browser-based generation UI
- FP32 ONNX and dynamic INT8 ONNX export

## Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- Optional GPU support: CUDA or Apple MPS

The repository includes a `pyproject.toml` and `uv.lock`; [uv](https://docs.astral.sh/uv/)
is the recommended environment manager.

## Installation

```bash
git clone https://github.com/dev-kvt/LocalNPC.git
cd LocalNPC

uv sync
source .venv/bin/activate
```

For a standard virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

## Quick Start

Train a model on the included `input.txt`:

```bash
python train.py \
  --input input.txt \
  --out ckpt.pt \
  --vocab-size 1024 \
  --max-steps 5000
```

Serve the checkpoint and open `http://127.0.0.1:8000`:

```bash
python generate.py --checkpoint ckpt.pt --host 127.0.0.1 --port 8000
```

The included web UI supports prompt text, output length, temperature, and
top-k sampling.

## Training

Train from a text file:

```bash
python train.py \
  --input input.txt \
  --out ckpt.pt \
  --vocab-size 1024 \
  --context-len 256 \
  --batch-size 32 \
  --max-steps 5000 \
  --max-lr 6e-4 \
  --warmup-steps 200 \
  --lr-schedule cosine
```

Control tokens can be registered explicitly or detected automatically:

```bash
python train.py --input input.txt --auto-special-tokens
```

To resume with the saved optimizer and continue from the checkpoint step:

```bash
python train.py \
  --input input.txt \
  --resume ckpt.pt \
  --out ckpt.pt \
  --max-steps 6000
```

To fine-tune with a fresh optimizer and learning-rate schedule:

```bash
python train.py \
  --input data/stage2_tagged_game.txt \
  --resume ckpt_stage1.pt \
  --finetune \
  --out ckpt.pt \
  --lr-schedule cosine \
  --warmup-steps 20 \
  --max-lr 3e-4 \
  --min-lr 1e-5 \
  --max-steps 400
```

Run `python train.py --help` for all options.

## Dataset Preparation

Build the two-stage training datasets:

```bash
python prepare_data.py --out-dir data
```

This creates:

- `data/stage1_foundation.txt`
- `data/stage2_tagged_game.txt`

The preparation pipeline mixes TinyStories, LIGHT dialogue data, Open5E
monster/spell/item/section content, and optional synthetic JSONL records.

For an offline, small-scale verification run:

```bash
python prepare_data.py --out-dir data --dry-run
```

Custom synthetic records can be provided as JSONL:

```json
{"type":"npc","mood":"grumpy","text":"Keep your muddy boots off the hearth."}
{"type":"item","mood":"cursed","text":"Ashen Ring of Debt: +2 strength, but merchants charge double."}
```

```bash
python prepare_data.py \
  --out-dir data \
  --synthetic-jsonl synthetic.jsonl
```

## Evaluation

Measure stop-token behavior, 4-gram repetition, CPU latency, and sample output:

```bash
python eval_model.py --ckpt ckpt.pt --num-prompts 120
```

Common overrides include `--temperature`, `--top-k`,
`--repetition-penalty`, and `--max-new-tokens`.

## ONNX Export

Export a checkpoint to FP32 ONNX and JSON tokenizer metadata:

```bash
python export_onnx.py \
  --checkpoint ckpt.pt \
  --onnx-out export/model.onnx \
  --tokenizer-out export/tokenizer.json
```

Include dynamic INT8 quantization:

```bash
python export_onnx.py \
  --checkpoint ckpt.pt \
  --onnx-out export/model.onnx \
  --tokenizer-out export/tokenizer.json \
  --quantize-int8
```

The quantized output is written to `export/model_int8.onnx`.

## Tests

Run the built-in test module:

```bash
python test/test_model.py
```

The tests cover forward shapes, causal masking, cached decoding, context-window
handling, tokenizer round trips, RMSNorm, optimization helpers, and generation
stop behavior.

## HTTP API

### Health

```text
GET /api/health
```

Returns model readiness, active device, vocabulary size, and context length.

### Generate

```text
POST /api/generate
Content-Type: application/json
```

```json
{
  "prompt": "<|type:npc|> <|mood:grumpy|>",
  "max_new_tokens": 160,
  "temperature": 0.8,
  "top_k": 40,
  "repetition_penalty": 1.0,
  "stop_token": "<|end|>"
}
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"First Citizen:","max_new_tokens":160,"temperature":0.8,"top_k":40}'
```

## Cloud Training

For a staged ROCm, Kaggle, and ONNX export workflow, see [TRAIN.md](TRAIN.md).
