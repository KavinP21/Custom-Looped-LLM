# Matched 850M chat pilot

Run from the repository root with the repository Python environment. `run.py` uses the existing checkpoint-compatible chat engine and the bundled evaluation datasets and scorers. The comparison uses batch-one Apple GPU inference in bfloat16. Each answer starts with a fresh cache so it includes the cost of prefilling the complete conversation. No model training is involved.

```sh
.venv/bin/python benchmarks/chat_pilot/run.py prompts
.venv/bin/python benchmarks/chat_pilot/run.py generate
NLTK_DATA="$PWD/benchmarks/chat_pilot/nltk_data" .venv/bin/python benchmarks/chat_pilot/run.py score --image sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
.venv/bin/python benchmarks/chat_pilot/run.py blind
```

Put the exact pinned Hugging Face snapshot in `benchmarks/chat_pilot/models/qwen/` as ordinary model files, or pass `--qwen` with the snapshot directory. With Docker running, pull `python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b` if the image is missing. The score command uses its immutable local image ID. `generate --output <directory>` starts a separate run, and running the same command again safely resumes a matching run. The reviewer uses only the shuffled packet and records scores before opening the key. Prompts and output caps are fixed by `prompts.json`.

## Run details

The release is `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17`. The run uses the local model's ChatML contract and Qwen's native Jinja template with `enable_thinking=False`. The local recurrent state seed is 42. Decoding is greedy for all prompts, with the native EOS IDs. Output limits are 768 for instruction following and writing, 384 for GSM8K, 512 for HumanEval, and 128 for the typo correction, within the 2,048-token prompt-plus-output cap. The 32K context lies outside this checkpoint's tested scope.

The fixed set comes from the repo's seed-713 sampler, its six writing prompts and typo-correction conversation, and four supplied role-play histories. HumanEval uses a chat wrapper, shared code extraction, and the original tests in Docker. IFEval uses strict prompt-level accuracy in the comparison. The per-item files also include loose and per-instruction checks. The writing rubric lives in `blind_rubric.md`.

Latency includes prefill and autoregressive generation after a separate warm-up. Decode throughput divides the number of emitted tokens after the first by total decode time. Both measures use the 70 benchmark and writing items and exclude the correction sanity check. The tokenizer is model-specific, so tokens per second may also reflect differences in how the models encode the same text. Single-request timings describe the two measured PyTorch MPS paths.

`results/contract.json` pins file hashes, precisions, software versions and hardware. `results/prompts.json` contains messages, fixed dataset IDs, expected outputs and code tests. The three model JSONL files preserve serialized prompts, exact output token IDs, raw decoded responses, timing, and stop reasons. The matching score files hold scores for each item. `results/ram.jsonl` records sampled system peaks including file cache, with a 100 GB stop threshold and 105 GB ceiling. MPS allocations are limited to 10 GB per generation process.

For a new 850M checkpoint with the same architecture and tokenizer, select its path and a fresh output directory. Copy the existing `prompts.json` into that directory first to use the same inputs even if datasets or prompt definitions have changed.

```sh
.venv/bin/python -c 'from pathlib import Path; from benchmarks.chat_pilot import run; run.CHECKPOINT = Path("path/to/new_checkpoint.pt"); run.main()' generate --output benchmarks/chat_pilot/next_run
NLTK_DATA="$PWD/benchmarks/chat_pilot/nltk_data" .venv/bin/python benchmarks/chat_pilot/run.py score --image sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b --output benchmarks/chat_pilot/next_run
.venv/bin/python benchmarks/chat_pilot/run.py blind --output benchmarks/chat_pilot/next_run
```

IFEval sentence-count checks use NLTK 3.10.4 and the English `punkt_tab` files included here. The source is [NLTK data](https://github.com/nltk/nltk_data/blob/gh-pages/packages/tokenizers/punkt_tab.zip). The archived zip SHA-256 is `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106`. The language checks use `langdetect` 1.0.9 with the seed set by the repository.

After writing `blind_ratings.json` in the format shown in the original `results/` directory, run `.venv/bin/python benchmarks/chat_pilot/unblind.py --output benchmarks/chat_pilot/next_run` to join the writing outcomes with the objective scores.
