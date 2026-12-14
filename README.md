# Recurrent-Depth 850M

An 850M-parameter recurrent-depth language model (Huginn-style: a prelude, a
weight-shared core block applied R times in latent space, and a coda). The model
is trained on a single NVIDIA H100 on Georgia Tech ICE for a 20B-token campaign,
and evaluated and chatted with locally on an Apple M3 Max.

## Where to look

| Path | What it is |
|---|---|
| [`training20b/`](training20b/) | **Main code.** Model, data pipeline, training loop, checkpointing, runtime selection, evaluation and post-training. Start with [`training20b/README.md`](training20b/README.md), then `model.py` and `train.py`. Campaign settings are in `training20b/configs/`. |
| [`chat/`](chat/) | Local inference engine and chat interfaces (terminal and browser). See [`chat/README.md`](chat/README.md). |
| [`evaluation/`](evaluation/) | Benchmark scripts comparing checkpoints with Qwen 3.5 0.8B (ARC, HellaSwag, GSM8K, HumanEval, depth scaling). |
| [`results/`](results/) | Benchmark outputs (JSON) for each evaluated checkpoint. |
| [`benchmarks/chat_pilot/`](benchmarks/chat_pilot/) | A blind, matched chat-quality comparison with its prompts, generations, scores and README. |
| [`diagnostics/`](diagnostics/) | Audits and verification records (data, checkpoint, compute and chat-quality checks). |
| [`docs/`](docs/) | Write-ups: [model audit and improvement plan](docs/MODEL_AUDIT.md), and the ICE training upgrades ([efficiency v4](docs/ICE-EFFICIENCY-UPGRADE.md), [Path A-lite](docs/ICE-PATH-A-LITE.md)). |
| [`tests/`](tests/) | Tests for the ICE chain launchers (checkpoint-boundary upgrades and Slurm handoff). |
| [`checkpoints/`](checkpoints/) | Model weights (see below). Not code; large. |
| [`assets/`](assets/) | Tokenizer, held-out evaluation sets and NLTK data used by training and evaluation. |
| [`data/`](data/) | `data_sft_5000.json`, a 5,000-example SFT dataset from the early local experiments (no current script reads it). |
| [`dist/`](dist/) | Built upgrade packages that were deployed to ICE, with SHA-256 files. |
| [`latentReasoning/`](latentReasoning/) | The earlier research codebase (September 2026) for the original pretraining run. It has its own README, environment and tests. |

### Files that stay at the top level

These mirror the layout deployed on ICE, where each launcher runs next to `training20b/`.
Moving them would break the deployed chain or the configs that point to them.

- `ice-chain.py`: original launcher for the rolling Slurm chain (see `START_TRAINING.md`).
- `ice-efficiency.py`, `ice-path-a-lite.py`: checkpoint-boundary upgrades of the running chain.
- `speed-job.sh`: sets up the ICE environment for each GPU job started by the upgrade launchers.
- `step-00014500.pt`: the base checkpoint the 20B campaign starts from
  (referenced as `../../step-00014500.pt` by `training20b/configs/*.json`).
- `START_TRAINING.md`: original ICE upload instructions (bundled by `training20b/build_bundle.py`).

## Checkpoints

| File | Description |
|---|---|
| `step-00014500.pt` | Base model (1.9B tokens). Start of the 20B campaign. |
| `checkpoints/step-000007285-inference.pt` | Earlier inference export (2.86B tokens). |
| `checkpoints/step-000022944-phase-00.pt` | 20B-campaign foundation-phase snapshot (4.91B tokens). Default for chat and the latest evaluation. |
| `checkpoints/adapter_sft/`, `deep_alignment/`, `aligned_rlvr/` | Earlier local post-training experiments (adapter SFT, alignment, RLVR). |

## Running things

Run every command from the repository root; scripts resolve `assets/`,
`checkpoints/` and `results/` relative to it. The local environment is `.venv/`.

```bash
.venv/bin/python chat/chat.py            # terminal chat
.venv/bin/python chat/chat.py --web      # browser chat on http://127.0.0.1:7860
.venv/bin/python evaluation/eval_phase0_22944.py --help
```

Tests (CPU only, no GPU needed):

```bash
.venv/bin/python -m unittest discover -s training20b/tests      # model, training, runtime selection
.venv/bin/python -m unittest discover -s tests -t .              # ICE launchers
cd chat && ../.venv/bin/python -m unittest test_chat_correctness # inference numerics
```

`chat/test_harness.py` is an end-to-end check that loads the real checkpoint.

ICE training is launched and upgraded from the ICE login node, not from this
machine. See `training20b/README.md` and the documents in `docs/`.
