# Recurrent-Depth 850M (`850M-Looped`)

An 850M-parameter Huginn-style looped-depth language model (`2 prelude + 4 weight-shared core × R + 2 coda` layers) pre-trained through **21.85B tokens** (`2K → 8K` YaRN context) and post-trained with **multi-depth SFT+, RPO-DPO, and verifiable Dr. GRPO** on a NVIDIA H100.

**Final weights:** [`huggingface.co/kavin251/850M-Looped`](https://huggingface.co/kavin251/850M-Looped) (`model.safetensors`, compact BF16, ~1.74 GB, native `AutoModelForCausalLM` with `trust_remote_code=True`)
**Custom C++20/CUDA & MLX inference engine:** [`github.com/KavinP21/LLM-Inference`](https://github.com/KavinP21/LLM-Inference/tree/looped-850m-cuda) (`looped-850m-cuda` branch)

![850M-Looped Architecture](docs/architecture-850m-looped.svg)

---

## Architecture & Systems Highlights

| Component | Configuration |
| --- | --- |
| **Unique base parameters** | 849.3M (weight-tied embeddings, SmolLM2 49,152-vocab BPE) |
| **Dimensions** | `d_model = 2816`, `d_ff = 7936` (SwiGLU), `44` Q / `11` KV GQA heads (`head_dim = 64`), sandwich RMSNorm |
| **Recurrent topology** | `2` prelude + `4` weight-shared core (`× R` loops) + `2` coda (`20 / 28 / 36 / 68` effective layers at `R = 4 / 6 / 8 / 16`) |
| **Context length** | `8,192` tokens (`2,048` native + YaRN `factor = 4.0`) |
| **Looped post-training modules** | Per-loop rank-16 LoRA (`alpha = 32`, `max_loops = 8`), self-supervised `HaltingGate`, cross-loop KV sharing (`kv_share_interval = 2`) |
| **Inference & KV efficiency** | Preallocated `O(1)` static BF16 / INT8 KV cache + `2×` cross-loop KV sharing (`~4×` smaller KV footprint), O(1) learned early exit, position-offset causal masking |

### Training & Post-Training Pipeline (1× H100, PACE ICE)

1. **Pre-training & Context Extension (`21.85B` total tokens seen):**
   - `foundation` (`16.90B` @ 2K, WSD plateau) → `anneal` (`4.25B` @ 2K, high-density FineMath-4+ / code / STEM cosine decay) → `context_8k` (`0.50B` @ 8K YaRN with 35% 2K replay) → `instruction_2k` (`0.20B` @ 2K ChatML SFT).
   - Trained over a fault-tolerant rolling Slurm chain (`ice-path-a-lite.py`) with zero-downtime checkpoint-boundary code upgrades and an automated **FP32-parity-gated runtime selector** (`training20b/runtime_select.py`) that more than doubled H100 update throughput (`~13.2k → 29.3k tok/s` at `R=4`, full BPTT `R ∈ {4, 6, 8}`, achieving **~361–365 TFLOP/s = ~36.7% causal / 38.8% PaLM MFU on H100 SXM5**, or **~48.0% on H100 PCIe**) while rejecting any compiled/kernel config that exceeded FP32 gradient/loss tolerance.
2. **Strictly Decontaminated 3-Stage Post-Training (`prepare_posttrain_data.py`, `training20b/posttrain.py`):**
   - Exact word-level **13-gram decontamination** against GSM8K test (`1,319`), HumanEval (`164`), MBPP test (`257`), MATH-500 (`500`), and IFEval (`541`) (`26` contaminated rows dropped before training).
   - **Stage 1 — Multi-Depth `SFT+`:** `12,000` curated math/code/chat examples with single-pass multi-depth supervision (`R ∈ {4, 6, 8}`, weights `0.2 / 0.3 / 0.5`), per-loop rank-16 LoRA, `HaltingGate` BCE supervision, `kv_share_interval = 2`, and NEFTune (`alpha = 5.0`).
   - **Stage 2 — `RPO-DPO`:** `6,000` UltraFeedback preference pairs (`beta = 0.1`, `sft_coef = 0.1`).
   - **Stage 3 — Batched Verifiable `Dr. GRPO`:** `400` RL steps (`group_size = 8`, INT8 KV rollouts) over `954` math, Python code-execution, and constraint-following verifiers (`mean_reward` rising from `0.375` over the first 5 steps to `0.450` over the final 20 / `0.650` at step 400).

---

## Full Official Benchmark Results (`grpo_final.pt`)

Evaluated on full official benchmark splits (`R = 8`, BF16, NVIDIA L4) using [`evaluation/colab_full_benchmark.py`](evaluation/colab_full_benchmark.py). Raw JSON: [`results/850m_looped_full_benchmark.json`](results/850m_looped_full_benchmark.json).

| Category | Benchmark | Split Size | Metric | `grpo_final.pt` (`R=8`) |
| --- | --- | ---: | --- | :---: |
| **Reasoning** | **PIQA** | 1,838 | norm / raw | **68.3%** / 67.6% |
| **Reasoning** | **ARC-Easy** | 2,376 | norm / raw | **52.5%** / 56.4% |
| **Reasoning** | **ARC-Challenge** | 1,172 | norm / raw | **31.8%** / 29.2% *(R=16: 31.7% / 29.6%)* |
| **Reasoning** | **HellaSwag** | 10,042 | norm / raw | **44.5%** / 36.1% |
| **Reasoning** | **OpenBookQA** | 500 | norm / raw | **35.2%** / 20.8% |
| **Knowledge** | **MMLU (5-shot)** | 14,042 | 57 subjects | **25.3%** *(25.1% STEM)* |
| **Math** | **GSM8K** | 1,319 | exact match (ChatML) | **16.9%** *(223 / 1,319)* |
| **Math** | **MATH-500** | 500 | symbolic match (ChatML) | **9.6%** *(48 / 500; L1 18.6%, L2 21.1%)* |
| **Coding** | **HumanEval** | 164 | Pass@1 (ChatML) | **18.9%** *(31 / 164)* |
| **Instruction** | **IFEval** | 541 | strict prompt / inst | **18.5%** / **28.1%** *(loose: 19.8% / 30.6%)* |

### Test-Time Compute & Decode Throughput Scaling (`grpo_final.pt`)

ARC-Challenge evaluated on the full `1,172`-question test split (`NVIDIA L4`, BF16). Single-stream decode speeds measured in BF16 on Apple M3 Max ([`results/grpo_final_benchmark_results.json`](results/grpo_final_benchmark_results.json)) and NVIDIA L4 ([`results/850m_looped_full_benchmark.json`](results/850m_looped_full_benchmark.json)) with `kv_share_interval = 2`.

| Recurrence (`R`) | Effective Layers | ARC-Challenge Raw (`N=1,172`) | ARC-Challenge Norm (`N=1,172`) | Decode (M3 Max) | Decode (NVIDIA L4) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`R=1`** | 8 | 22.5% | 27.0% | — | — |
| **`R=2`** | 12 | 24.5% | 26.9% | — | — |
| **`R=4`** | 20 | 28.7% | 31.1% | **48.9 tok/s** | 31.9 tok/s |
| **`R=6`** | 28 | 29.4% | 31.3% | **35.1 tok/s** | 22.9 tok/s |
| **`R=8`** | 36 | 29.2% | **31.8%** | **27.9 tok/s** | 17.8 tok/s |
| **`R=16`** | 68 | **29.6%** | 31.7% | **15.1 tok/s** | 9.5 tok/s |

*Scope & limitations:* At 21.85B total tokens on 850M unique parameters, factual recall (MMLU) remains data-limited relative to trillion-token models like Qwen 3.5 0.8B; test-time depth scaling gains saturate past `R = 8` because pre-training and post-training focused compute on full-BPTT depths `R ∈ {4, 6, 8}`.

### Controlled 4-Arm OPD / AOPD vs. Dr. GRPO Ablation (A100 80GB)

To test recent on-policy distillation objectives (`arXiv:2605.06387` Asymmetric AOPD and `arXiv:2610.31563` Advantage-Based AOPD) against verifiable `Dr. GRPO` and `Vanilla OPD` on `850M-Looped`, we ran a strictly matched-rollout ablation (**400 decontaminated NuminaMath-CoT prompt groups = 1,600 on-policy rollouts** per arm, `R=8`, `<1.02%` mean BF16 replay log-prob diff, evaluated on 500 GSM8K + 500 MATH-500):

| Arm | Teacher / KL / LR | Updates | Train Time | Tail Entropy | GSM8K (N=500) | MATH-500 (N=500) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`850M-Looped`)** | — | — | — | — | `14.8%` | `8.0%` |
| **`dr_grpo`** *(RLVR)* | — / `kl=0` / `2e-6` | 12 *(~91% skipped)* | 94.3 min | `1.21` | `15.0%` (+0.2) | `8.0%` (+0.0) |
| **`vanilla_opd`** *(unanchored)* | moving self / `kl=0` / `2e-6` | 100 | 58.3 min | `3.42` *(peak `8.73`)* | `0.0%` *(collapsed)* | `0.0%` *(collapsed)* |
| **`vanilla_opd`** *(frozen)* | frozen / `kl=0.02` / `5e-7` | 100 | 58.7 min | `2.01` | `15.4%` (+0.6) | `8.8%` (+0.8) |
| **`asymmetric_aopd`** *(frozen)* | frozen / `kl=0.02` / `5e-7` | 100 | 58.9 min | `2.24` | `15.4%` (+0.6) | `8.4%` (+0.4) |
| **`advantage_aopd`** *(frozen)* | frozen / `kl=0.02` / `5e-7` | 9 *(~91% skipped)* | 99.1 min | `1.24` | `15.6%` (+0.8) | `7.8%` (-0.2) |

Key takeaways: (1) using the live student weights as an unanchored moving self-teacher (`kl=0, lr=2e-6`) triggers a feedback-loop entropy explosion at step 30 (`1.3 → 8.73`) and total collapse (`p = 1e-22`), whereas pinning a frozen privileged teacher + `kl=0.02` stabilizes training cleanly; (2) on Olympiad-heavy NuminaMath at 850M scale, sparse RLVR skips ~91% of groups (`9–12` updates in ~95 min) while dense OPD/AOPD extracts 100 updates in 59 min; (3) with a conservative `lr=5e-7` over 100 steps from an 850M self-teacher, the `+0.4%` to `+0.8%` gains stay within paired McNemar noise (`p = 0.54–0.86`).

### Custom C++20 / CUDA (SM 8.6) & MLX Serving Performance

Served without PyTorch in the generation loop via [`KavinP21/LLM-Inference`](https://github.com/KavinP21/LLM-Inference/tree/looped-850m-cuda) (Format v4 `.engine` / safetensors). Verified on an **NVIDIA RTX 3070 Ti** (8 GB GDDR6X, 608.1 GB/s, CUDA 13.5) with `cos = 0.999961` prefill logit parity against PyTorch BF16 (`R=8`) and exact token-for-token agreement between naive `Iter 0` and CUDA Graphs `Iter 4`:

| Workload (RTX 3070 Ti, BF16 weights) | `Iter 0` Naive | `Iter 2` KV-Share + Split-K GQA | `Iter 4` + CUDA Graphs | Speedup | Peak BW |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B=1, R=4` (20 layers, 256 ctx) | 55.9 tok/s | 103.7 tok/s | **112.9 tok/s** | 2.02× | 71.1% |
| `B=1, R=6` (28 layers, 256 ctx) | 40.1 tok/s | 72.0 tok/s | **81.8 tok/s** | 2.04× | 70.5% |
| `B=1, R=8` (36 layers, 256 ctx) | 31.3 tok/s | 59.0 tok/s | **64.8 tok/s** | 2.07× | 70.9% |
| `B=8, R=8` (36 layers, 256 ctx) | 208.3 tok/s | 310.2 tok/s | **345.2 tok/s** | 1.66× | 50.0% |
| `B=4, R=8` (36 layers, 1536 ctx) | 36.9 tok/s | 134.7 tok/s | **142.3 tok/s** | 3.86× | 39.9% |

On Apple M3 Max (MLX/Metal backend with `mx.compile`-fused Sandwich RMSNorm/SwiGLU/YaRN RoPE and hoisted split-adapter `Q = H W_h^T`), single-stream decode reaches **~39 tok/s** at `R=4` and **~34 tok/s** at `R=8` with `0.038` mean BF16 logit diff vs. PyTorch.

---

## Quickstart

Run commands from the repository root (`.venv/`). Download `grpo_final.pt` from [`kavin251/850M-Looped`](https://huggingface.co/kavin251/850M-Looped) into `checkpoints/grpo_final.pt`.

```bash
# Terminal or browser chat (supports grpo_final.pt loop adapters, kv_share_interval=2, INT8 KV cache)
.venv/bin/python chat/chat.py --checkpoint checkpoints/grpo_final.pt
.venv/bin/python chat/chat.py --web --checkpoint checkpoints/grpo_final.pt --kv-cache int8

# Full official benchmark suite (CUDA / MPS / CPU)
.venv/bin/python evaluation/colab_full_benchmark.py \
  --checkpoint checkpoints/grpo_final.pt \
  --tokenizer assets/tokenizer \
  --device mps \
  --output results/full_local.json
```

### Verification & Tests (CPU only, no GPU needed)

```bash
.venv/bin/python -m unittest discover -s training20b/tests      # model, training, post-training, runtime selection
.venv/bin/python -m unittest discover -s tests -t .              # ICE chain & post-training launchers
.venv/bin/python -m unittest discover -s chat -p "test_chat_*.py" # KV cache & inference numerics
```

---

## Repository Map

| Path | What it is |
| --- | --- |
| [`training20b/`](training20b/) | **Core library.** Model (`model.py`), enhancements (`enhancements.py`), static/INT8 KV cache (`cache.py`), inference (`inference.py`), pre-training (`train.py`), FP32-parity runtime selector (`runtime_select.py`), and 3-stage post-training (`posttrain.py`). |
| [`chat/`](chat/) | Local inference engine (`chat_engine.py`, including `EnhancedRecurrentAdapter` for `grpo_final.pt`), terminal CLI, and Gradio/web UI (`http://127.0.0.1:7860`). |
| [`evaluation/`](evaluation/) | Full official benchmark harness (`colab_full_benchmark.py`), local GRPO evaluator (`eval_grpo_final.py`), and earlier checkpoint comparison scripts. |
| [`results/`](results/) | Saved benchmark JSONs from `step-22944` (`4.91B`) through `foundation.pt` (`16.90B`) and `grpo_final.pt` (`21.85B`). |
| [`prepare_posttrain_data.py`](prepare_posttrain_data.py) | 13-gram decontaminated dataset builder for `SFT+`, `RPO-DPO`, and verifiable `Dr. GRPO`. |
| [`colab_train.py`](colab_train.py) / [`ice_posttrain.py`](ice_posttrain.py) | Single-GPU (Colab Pro+ / PACE ICE H100) runners for the 3-stage post-training stack. |
| [`ice-chain.py`](ice-chain.py), [`ice-efficiency.py`](ice-efficiency.py), [`ice-path-a-lite.py`](ice-path-a-lite.py) | Rolling Slurm job-chaining and checkpoint-boundary upgrade launchers deployed on PACE ICE. |
| [`docs/`](docs/) | Write-ups: [model audit](docs/MODEL_AUDIT.md), [Path A-lite](docs/ICE-PATH-A-LITE.md), [efficiency v4](docs/ICE-EFFICIENCY-UPGRADE.md), [ICE post-training](docs/ICE-POSTTRAIN.md), [Colab Pro+](docs/COLAB-PRO-PLUS.md). |
| [`tests/`](tests/) | Unit tests for ICE chain upgrades, Slurm handoffs, and post-training scripts. |
