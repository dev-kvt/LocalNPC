# Cloud Training & Export Runbook

End-to-end workflow to prepare datasets, pretrain Stage 1, fine-tune Stage 2 (with atomic special tags + completion-only loss masking), evaluate, and export **INT8 ONNX** models (single-graph or split KV-cache).

> **One-notebook Colab option:** upload [notebooks/localnpc_colab.ipynb](notebooks/localnpc_colab.ipynb) to Google Colab, select `Runtime → Change runtime type → GPU`, and run the cells top to bottom.

---

## Step 1: Prepare Data & Pretrain Stage 1 (Colab / AMD Cloud / ROCm)

Use the preinstalled GPU PyTorch environment (do **not** overwrite `torch` from `requirements.txt`).

```bash
git clone https://github.com/dev-kvt/LocalNPC.git
cd LocalNPC
pip install -r requirements.txt

# 1. Build Stage 1 + Stage 2 datasets (pass --synthetic-jsonl for custom structured game JSONL)
# Record schema: {"type":"npc","genre":"fantasy","role":"blacksmith","mood":"grumpy","text":"...{ITEM}...{PLAYER}..."}
python src/prepare_data.py --out-dir data

# 2. Pretrain Stage 1 (constant LR, 4096 vocab, auto-detected <|...|> tags)
python src/train.py \
  --input data/stage1_foundation.txt \
  --out ckpt_stage1.pt \
  --vocab-size 4096 \
  --max-steps 8000 \
  --max-lr 6e-4 \
  --lr-schedule constant \
  --batch-size 64 \
  --save-every 1000 \
  --auto-special-tokens

# 3. (Optional) Upload Stage 1 checkpoint and Stage 2 dataset to Hugging Face Hub
huggingface-cli login
python -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('<your-hf-user>/decoder-gpt-game', exist_ok=True)
api.upload_file(path_or_fileobj='ckpt_stage1.pt', path_in_repo='ckpt_stage1.pt', repo_id='<your-hf-user>/decoder-gpt-game')
api.upload_file(path_or_fileobj='data/stage2_tagged_game.txt', path_in_repo='stage2_tagged_game.txt', repo_id='<your-hf-user>/decoder-gpt-game')
"
```

---

## Step 2: Fine-Tune Stage 2 (Colab / Kaggle T4 / P100)

`--auto-special-tokens` automatically expands the tokenizer + tied embeddings for any new `<|mood:...|>`, `<|genre:...|>`, or `<|role:...|>`, and `--mask-prompt` applies completion-only `-100` loss masking on leading prompt tags.

```bash
python src/train.py \
  --input data/stage2_tagged_game.txt \
  --resume ckpt_stage1.pt \
  --finetune \
  --out ckpt.pt \
  --lr-schedule cosine \
  --warmup-steps 20 \
  --max-lr 3e-4 \
  --min-lr 1e-5 \
  --max-steps 400 \
  --batch-size 64 \
  --save-every 100 \
  --auto-special-tokens \
  --mask-prompt
```

---

## Step 3: Evaluate & Export Quantized INT8 ONNX (Colab or Local)

```bash
# 1. Measure stop rate, punctuation rate, 4-gram rep, leaked tags, diversity, atomic tag check & perplexity
python src/eval_model.py \
  --ckpt ckpt.pt \
  --num-prompts 120 \
  --temperature 0.65 \
  --top-k 30 \
  --repetition-penalty 1.15 \
  --dataset data/stage2_tagged_game.txt \
  --json-out export/eval_report.json

# 2. Export split KV-cache ONNX (prefill + decode, FP32 + INT8) + meta.json + tokenizer.json
python src/export_onnx.py \
  --checkpoint ckpt.pt \
  --onnx-out export/model.onnx \
  --tokenizer-out export/tokenizer.json \
  --with-kv-cache \
  --quantize-int8

# 3. (Optional) Pre-bake a deduplicated JSON dialogue bank
python src/bake.py --model-dir export --types npc,item,lore --count 10 --best-of 3 --out export/baked_bank.json
```

Deliverables in `export/`:
- `export/prefill_int8.onnx` + `export/decode_int8.onnx` (auto-detected by `runtime/js/localnpc.js` and `src/bake.py`)
- `export/meta.json` + `export/tokenizer.json`
- `export/eval_report.json`
