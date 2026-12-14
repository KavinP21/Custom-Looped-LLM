# Finishing Training & Post-Training on Colab Pro+ (G4 / H100 / A100)

Use free **PACE ICE** to run as far as possible through the full 20B Path A-lite pre-training schedule before **December 17**, then finish any remaining phases (`context_8k`, `instruction_2k`, `instruction_8k`) plus **DPO** and **verifiable GRPO/RLVR** on **Colab Pro+** using your Compute Units (`G4 RTX PRO 6000 96GB` gives the best CU/hour value; `H100` / `A100` also work out of the box).

---

## 1. ICE Backup Checklist (Do This Dec 15–16, Before Dec 17 Cutoff)

From ICE login node (`/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b`), archive what you need off ICE to a staging folder (or push directly via `rclone` / Open OnDemand / `scp`):

### Always Download
- `runs/20b/exports/*.pt` (`foundation.pt`, `anneal.pt`, `context_8k.pt` — ~1.7 GB each)
- `runs/20b/latest.json`, `runs/20b/campaign.json`, `runs/20b/data_audit.json`, `runs/20b/metrics.jsonl`, `runs/20b/*.baseline.json`
- Latest full training snapshot named in `runs/20b/latest.json` (`runs/20b/step-*.pt`, ~10 GB)
- `assets/tokenizer/` (~5 MB)
- `training20b/`, `colab_train.py` (or keep `ice-path-a-lite-fast.zip` unpacked in Drive)

### Which Data Shards to Download (`data/20b/`)
- **If ICE finished `context_8k.pt`:** You only need the **6 SFT datasets** (~1–2 GB total, skipping the 50 GB pre-training shards):
  ```bash
  cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
  mkdir -p backup_for_colab/data_sft
  cp data/20b/{chat,code_sft,constraints,math_cot,math_sft,writing}.{train,validation}* backup_for_colab/data_sft/
  ```
- **If ICE stopped during `anneal` or before `context_8k` finished:** Also copy the shards needed for those remaining phases:
  - For `context_8k`: `books`, `python`, `web` (`*.{train,validation}*`)
  - For `anneal` + `context_8k`: all 10 pre-training sources + 6 SFT sources (`data/20b/*`)

Put your downloaded files in Google Drive, e.g. `/MyDrive/recurrent850m-colab/`:
- `/MyDrive/recurrent850m-colab/ice-path-a-lite-fast.zip`
- `/MyDrive/recurrent850m-colab/assets/tokenizer/...`
- `/MyDrive/recurrent850m-colab/data/20b/...`
- `/MyDrive/recurrent850m-colab/runs_backup/...` (your `exports/`, `latest.json`, `step-*.pt`, etc.)

---

## 2. Colab Pro+ Setup (Run on G4 / H100 / A100)

Copy your data from Drive to fast local NVMe (`/content/work/`) at the start of a session—never stream multi-GB binary shards directly over `/content/drive` FUSE:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%%bash
set -euo pipefail
mkdir -p /content/work/runs/20b
unzip -q /content/drive/MyDrive/recurrent850m-colab/ice-path-a-lite-fast.zip -d /content/work
cp -r /content/drive/MyDrive/recurrent850m-colab/assets /content/work/
cp -rn /content/drive/MyDrive/recurrent850m-colab/data /content/work/

# Copy latest backup run state (exports, latest.json, step-*.pt, data_audit.json)
cp -ru /content/drive/MyDrive/recurrent850m-colab/runs_backup/. /content/work/runs/20b/

nvidia-smi
```

---

## 3. Case A — ICE Finished `context_8k.pt` (Run SFT on Colab)

```bash
cd /content/work/ice-path-a-lite-fast

python colab_train.py make-config \
  --mode sft-only \
  --checkpoint /content/work/runs/20b/exports/context_8k.pt \
  --data-root /content/work/data/20b \
  --tokenizer /content/work/assets/tokenizer \
  --output /content/work/runs/sft_20b \
  --out /content/work/colab_sft.json

python colab_train.py qualify --config /content/work/colab_sft.json

python colab_train.py train \
  --config /content/work/colab_sft.json \
  --segment-seconds 41400 \
  --drive-dir /content/drive/MyDrive/recurrent850m-colab/runs_sft
```

*Note:* If Colab disconnects mid-run, re-run the exact same `colab_train.py train` command after copying `/content/drive/.../runs_sft` back into `/content/work/runs/sft_20b` — it resumes from `latest.json` automatically.

---

## 4. Case B — ICE Stopped Mid-`anneal` or Before `context_8k`

```bash
cd /content/work/ice-path-a-lite-fast

python colab_train.py make-config \
  --mode resume-full \
  --checkpoint /content/work/runs/20b/exports/foundation.pt \
  --data-root /content/work/data/20b \
  --tokenizer /content/work/assets/tokenizer \
  --output /content/work/runs/20b \
  --out /content/work/colab_full.json

python colab_train.py qualify --config /content/work/colab_full.json

python colab_train.py train \
  --config /content/work/colab_full.json \
  --segment-seconds 41400 \
  --drive-dir /content/drive/MyDrive/recurrent850m-colab/runs_backup
```

*Tip:* If the ICE `data_audit.json` contains paths from `/storage/ice1/...` for unused pre-training shards, `colab_train.py train` automatically runs a fresh SHA-256 `audit()` against `/content/work/data/20b` so every checkpoint cursor stays verified.

---

## 5. Maximum-Quality Post-Training Stack (`SFT+` → `RPO-DPO` → Batched `Dr. GRPO`)

Once `instruction_8k.pt` (or `context_8k.pt`) is ready, unpack **`dist/colab-posttrain-kit.zip`** in `/content/work` and run this 3-stage quality + KV-efficiency stack (every stage syncs checkpoints back to Drive automatically):

```bash
cd /content/work/colab-posttrain-kit

# Stage 1 — SFT+ / Verified Teacher-Trace Distillation:
#   • Zero-init per-loop LoRA (rank 16) breaks loop weight-sharing contention
#   • Single-pass multi-depth supervision (R=4/6/8) + O(1) learned HaltingGate
#   • NEFTune embedding noise (alpha=5.0) for stronger writing/chat quality
#   • Optional --kv-share-interval 2 cuts core KV cache 2x (4x total with INT8 KV!)
#   • Optional --learned-init-state learned replaces random Gaussian s_0
#   • Optional --verify-traces filters teacher CoT/code traces by exact verifier (STaR)
python colab_train.py sft-plus \
  --checkpoint /content/work/runs/sft_20b/exports/instruction_8k.pt \
  --dataset /content/work/distilled_sft.jsonl \
  --output /content/work/runs/sft_plus \
  --tokenizer /content/work/assets/tokenizer \
  --loop-lora-rank 16 --depths 4 6 8 --depth-weights 0.2 0.3 0.5 \
  --kv-share-interval 2 --neftune-alpha 5.0 --verify-traces \
  --batch-size 8 --epochs 1 --lr 1e-5 \
  --drive-dir /content/drive/MyDrive/recurrent850m-colab/runs_sft_plus

# Stage 2 — RPO-Anchored DPO (sft_coef=0.1 prevents math/code likelihood collapse):
python colab_train.py dpo \
  --checkpoint /content/work/runs/sft_plus/sft_plus_final.pt \
  --dataset /content/work/dpo_pairs.jsonl \
  --output /content/work/runs/dpo \
  --tokenizer /content/work/assets/tokenizer \
  --beta 0.1 --sft-coef 0.1 --batch-size 8 --epochs 1 --lr 5e-7 \
  --drive-dir /content/drive/MyDrive/recurrent850m-colab/runs_dpo

# Stage 3 — Batched Verifiable Dr. GRPO / RLVR (math + Python tests + writing constraints):
python colab_train.py grpo \
  --checkpoint /content/work/runs/dpo/dpo_final.pt \
  --dataset /content/work/verifiable_prompts.jsonl \
  --output /content/work/runs/grpo \
  --tokenizer /content/work/assets/tokenizer \
  --group-size 8 --steps 400 --dr-grpo --kv-cache-type int8 --lr 5e-7 \
  --drive-dir /content/drive/MyDrive/recurrent850m-colab/runs_grpo
```

## 6. Fast, Low-Memory Inference (INT8 KV + Shared Loops + Learned Halting + Best-of-N)

```python
from training20b.inference import Generator

gen = Generator(
    "/content/work/runs/grpo/grpo_final.pt",
    tokenizer_path="/content/work/assets/tokenizer",
    device="cuda",
    context=8192,
    kv_cache_type="int8",   # ~2x smaller KV cache (up to ~4x with kv_share_interval=2)
    compile_decode=True,
)

# Fast single response with O(1) learned early-exit gate (skips intermediate coda/lm_head!)
out = gen.generate(
    [{"role": "user", "content": "Write a concise Python function for Dijkstra's algorithm."}],
    depth=8, min_depth=4, halt_threshold=0.85, max_new_tokens=512,
)
print(out["text"], "avg depth:", sum(out["depths_used"]) / len(out["depths_used"]))

# Parallel test-time scaling (8 batched samples + majority vote for hard math):
best = gen.best_of_n(
    [{"role": "user", "content": "Solve 3x + 7 = 28. Put your final answer in \\boxed{}."}],
    n=8, depth=8, temperature=0.7, max_new_tokens=384,
)
print(best["majority_answer"], f"({best['votes']}/8 votes)")
```

### Keeping Post-Training Strictly Non-Benchmaxxed
- Only build `distilled_sft.jsonl`, `dpo_pairs.jsonl`, and `verifiable_prompts.jsonl` from **training splits** (`NuminaMath-CoT`, `MATH` train, `APPS`/`MBPP` train, `UltraFeedback`/`HelpSteer2`) with 13-gram deduplication against test sets.
- Report evaluation on held-out / unseen benchmarks alongside standard suites (e.g. **GSM-Symbolic**, **LiveCodeBench / BigCodeBench**, **WildBench / AlpacaEval**) rather than tuning hyperparameters on GSM8K-test / HumanEval-test / IFEval.
