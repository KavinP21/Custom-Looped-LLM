# Upgrade the Active ICE Chain to Path A-lite

This package (`dist/ice-path-a-lite.zip`) transitions your running single-H100 chain from `ice-efficiency-upgrade-v4` seamlessly at the next pending job (or segment boundary) with **zero lost weights, AdamW optimizer state, data cursor position, or sampler seeds**.

## What Path A-lite Changes

1. **Productive Full-BPTT Recurrence (`R ∈ {4, 6, 8}`, `backprop_depth=8`):**
   - Drops `R=16` and `R=24` where your own checkpoint probes (`step-000014097`) showed loss saturates (`≤0.005` nats improvement) while costing 2×–3× the H100 FLOPs and running 8–16 `no_grad` loop passes.
   - All loops in `foundation` (`[0.50, 0.35, 0.15]`, `R̄=5.3`) and `anneal`/`SFT` (`R̄=6.1`) receive 100% full backpropagation.
2. **20B Campaign Schedule Reallocated for Maximum Capability (`campaign-path-a-lite.json`):**
   - **`foundation` (15.0B @ 2K):** Preserves exact 10-source mixture & alphabetical key order (`peak_lr=1e-4` WSD plateau — zero discontinuity from your current checkpoint).
   - **`anneal` (4.25B @ 2K):** High-density STEM/Code/Prose anneal (`36%` FineMath-4+, `22%` Python, `12%` Cosmopedia, `20%` FineWeb-Edu, `8%` multi-lang code, `2%` books) with smooth cosine decay (`1e-4 → 1e-5`).
   - **`context_8k` (0.5B @ 8K):** 8K YaRN context adaptation with 35% 2K replay (drops slow 16K/32K PG-19 phases).
   - **`instruction_2k` (200M @ 2K) + `instruction_8k` (50M @ 8K):** Expanded full-model SFT across math CoT, code, writing, chat, and constraints.
3. **Runtime & Post-Training Readiness:**
   - Re-runs bounded runtime selection at `R=[4, 6, 8]` (also probing `compile-no-recompute-8` now that max depth is 8).
   - Adds adaptive KL early-exit support in [`training20b/inference.py`](../training20b/inference.py) (`early_exit_kl`) and full H100 DPO + verifiable GRPO/RLVR post-training in [`training20b/posttrain.py`](training20b/posttrain.py).

## Install & Arm Right Now on ICE

Upload **`dist/ice-path-a-lite.zip`** into `/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/` via PACE Open OnDemand Files, then run in the ICE login terminal:

```bash
cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
unzip -q ice-path-a-lite.zip
.venv-ice/bin/python ice-path-a-lite/ice-path-a-lite.py arm
```

> **Note for your PENDING job:** Because the next job in your chain is `PENDING`, `arm` inserts an immediate redirect into `ice-efficiency-upgrade-v4/ice-efficiency.py` (or the previous `ice-path-a-lite/ice-path-a-lite.py` if chaining `ice-path-a-lite-fast.zip`) so **that pending job itself** switches immediately when Slurm starts it — no `scancel`, no manual resubmission, and your data audit is revalidated on the login node before anything is patched. Keep the previous code directory on disk until the new job saves its first snapshot.

### Overhead-Speedup Hot-Swap (`dist/ice-path-a-lite-fast.zip`)
`campaign_path_a_lite.json` uses `eval_every_tokens = 250_000_000` and `save_every_seconds = 1800` (keeping the full 20B token budget, source mixtures, `R=[4,6,8]` depths, and LR schedule untouched for ~15% higher wall-clock throughput with zero training-math change) plus Colab Pro+ (`G4 / H100 / A100`) support via [`docs/COLAB-PRO-PLUS.md`](COLAB-PRO-PLUS.md):

```bash
cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
unzip -q ice-path-a-lite-fast.zip
.venv-ice/bin/python ice-path-a-lite-fast/ice-path-a-lite.py arm
```

## Monitor Progress

```bash
cat logs/ice-chain.json
squeue -u "$USER"
tail -n 30 runs/20b/metrics.jsonl
```

If an upgraded job ever fails and leaves the queue, inspect its log in `logs/`, fix the issue, and resume using the handoff directory printed by `arm`:

```bash
.venv-ice/bin/python ice-path-a-lite/ice-path-a-lite.py resume --work runs/ice-speed/path-a-lite-REPLACE_SUFFIX
```

## Post-Training After `instruction_8k.pt` Completes

Run DPO (for writing/constraints/multi-turn adherence) followed by verifiable GRPO/RLVR (for math & Python code) on an H100 allocation:

```bash
.venv-ice/bin/python -m training20b.posttrain dpo \
  --checkpoint runs/20b/exports/instruction_8k.pt \
  --dataset path/to/dpo_pairs.jsonl \
  --output runs/20b/dpo

.venv-ice/bin/python -m training20b.posttrain grpo \
  --checkpoint runs/20b/dpo/dpo_final.pt \
  --dataset path/to/verifiable_prompts.jsonl \
  --output runs/20b/grpo
```
