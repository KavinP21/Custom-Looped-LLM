# Train the recurrent 850M model on ICE

This is an Open OnDemand upload package for **one H100**, starting from the supplied base checkpoint. It rebuilds the missing corpus, qualifies the CUDA implementation, and trains on exactly **20,000,000,000 additional non-padding input positions**. Assistant-supervised targets are counted separately. The base reports 1,900,544,000 positions; successful completion reports 21,900,544,000 total. Repeated exposures and SFT prompts are included in this accounting; it is not a claim of 20B unique documents or assistant targets.

The package is locally tested, but **has not run on an H100**. Speed, memory fit, and CUDA correctness must pass its qualification job. More training can improve this model, but neither competitiveness nor broad 32K quality can be guaranteed in advance.

## What to upload

Use `recurrent850m-ice20b.zip`, containing this package, the 3.4 GB base checkpoint, tokenizer, held-out benchmark assets, and source provenance. It contains no training corpus; CPU jobs build that on ICE. The smaller `recurrent850m-ice20b-code.zip` is for updating a deployment that already has the base checkpoint.

Use the ICE Open OnDemand service provided by your Georgia Tech course/account. In **Files**, upload the archive into an allocated project/scratch directory, then open the portal's terminal. Keep the working directory on shared storage visible to compute nodes. Allow **at least 200 GB free** for data, temporary files, environment, snapshots, and exports; this is a planning allowance, not a guarantee of your quota. Do not use a small home-directory quota. Preserve important checkpoints outside purgeable scratch according to your allocation's policy.

```bash
unzip recurrent850m-ice20b.zip
cd recurrent850m-ice20b
python3 -m training20b.verify_bundle
python3 -m training20b.pace.submit discover
```

Discovery saves the cluster's current partitions, GPU types, and accessible account associations to `environment/discovery.json`. It creates `training20b/pace/cluster.local.json`. Edit that file in Open OnDemand:

- Set `cpu_partition` and `gpu_partition` from your accessible partitions.
- Set `gpu_gres` to the advertised single-H100 resource (often `gpu:h100:1`; confirm it).
- Set `account` and `qos` only if your allocation requires them; otherwise leave `null`.
- Set `modules` to the Python module your installation provides, such as the actual Python **3.12** module name shown by `module spider python`. Leave it empty if `python3` already means Python 3.12. Set `python` if its executable has another name.
- Keep the default 7h55 wall time and 7h30 training segments unless your actual allocation has a shorter limit. The submitter caps requests at eight hours and leaves checkpoint time.

Partition names and permissions are discovered because older PACE documentation does not establish your current allocation. The package cannot supply your account-specific choices.

## Submit setup and CPU preparation

All commands below run from the extracted package directory. `--dry-run` prints a submission without sending it.

```bash
python3 -m training20b.pace.submit setup
```

Wait for that job to finish successfully. Its `logs/rd20b-setup-JOBID.log` must end with the environment/test success message. The setup job installs the pinned CUDA PyTorch environment and runs the CPU test suite; it does not request a GPU.

```bash
python3 -m training20b.pace.submit sources
python3 -m training20b.pace.submit prepare --count 3
```

The first command checks small real samples from all sources. The second queues three dependent CPU preparation segments. Each segment resumes the previous one's exact stream position. If the corpus is unfinished after those jobs, submit more `prepare` segments, using `--after LAST_JOB_ID` if a previous chain is still pending. Do not run two preparation chains simultaneously. There is one corpus writer lock.

Follow progress in `data/20b/progress.json` and the preparation logs. Source manifests appear as each source completes. SFT sources are prepared first so the early chat pilot can start while the larger web/code corpus continues. The final `data/20b/complete.json` lists completed sources; all 16 must be present for the full campaign. If a public source runs out before its requested quota, its actual capacity is recorded and the audit decides whether the training recipe is still feasible.

## Get an early quality result

Once `writing`, `constraints`, `math_sft`, `math_cot`, `code_sft`, and `chat` each have both a train and validation manifest:

```bash
python3 -m training20b.pace.submit pilot --count 1
```

This submits a CPU data audit, an H100 qualification job, and one resumable training segment. The pilot is a **separate 20M-position instruction-tuning experiment**, starting from the base checkpoint; it is additional experimental compute, outside the main 20B budget. It does not change the base or the full campaign. Its output is `runs/instruction-pilot`.

If needed, continue it with:

```bash
python3 -m training20b.pace.submit train --config training20b/configs/instruction_pilot.json --count 1
```

After `runs/instruction-pilot/complete.json` appears:

```bash
python3 -m training20b.pace.submit evaluate --config training20b/configs/instruction_pilot.json
```

This runs a short behavioral evaluation, including the arithmetic/typo/correction failure shown in the original conversation. Inspect `runs/instruction-pilot/evaluation/summary.json` and the actual responses. The pilot is a fast diagnostic; SFT alone may not repair an undertrained base. Do not interpret its small benchmark subset as a published competitive score.

## Start the exact 20B campaign

After all data sources are complete:

```bash
python3 -m training20b.pace.submit campaign --count 3
```

The chain is **CPU integrity/coverage audit → H100 numerical and throughput qualification → three training segments**. Failures stop dependent jobs. It does not resubmit indefinitely. The submitter respects a conservative cap of 50 currently queued/running jobs and supports at most 40 segments per request; a stricter allocation limit still takes precedence.

The profiler measures batch sizes, checkpoint modes, and compilation on the actual H100. It checks the original full checkpoint's forward outputs and small-model gradients, then selects the fastest passing configuration with memory headroom for each sequence length. A compiler failure falls back to a passing eager configuration; a numerical mismatch or no fitting configuration prevents training.

Once qualified, inspect the measured estimate:

```bash
.venv-ice/bin/python -m training20b.estimate --config training20b/configs/campaign.json --queue-hours 4
```

Change the queue-hour assumption to your experience. The profiler measures synthetic R16 throughput; actual logs account for the sampled recurrence depth and SFT padding. Re-estimate after real training has started. Queue delay, CPU data preparation, validation, and checkpointing extend calendar time.

Continue without rerunning qualification:

```bash
python3 -m training20b.pace.submit train --count 3
```

Use `--after LAST_JOB_ID` to append to a still-active chain. Check `squeue -u "$USER"` and the logs first; never start two writers for the same run. Jobs automatically stop at the exact budget. Completed campaigns exit without further updates.

## Training recipe

| Phase | Additional positions | Context | Purpose |
|---|---:|---:|---|
| Foundation | 18.0B | 2,048 | General knowledge, mathematical text, code, books and explanations |
| Context extension | 0.8B | 8,192 | First YaRN extension with 25% short-context replay |
| Context extension | 0.5B | 16,384 | Longer contiguous documents with short replay |
| Context extension | 0.5B | 32,768 | Long-context adaptation with short replay |
| Instruction tuning | 0.15B | 2,048 | Chat, constraints, math, code and creative-writing requests |
| Instruction tuning | 0.05B | 8,192 | Longer complete conversations |

The base's original recurrent-state distribution, tensor names, tied weights, tokenizer, and eight-step truncated backpropagation are preserved. Foundation/long phases train depths 8/16/24 with probabilities .2/.6/.2. SFT trains R8/R16 equally. Use R8 or R16 for the final chat model; the SFT phases do not explicitly retrain R24.

The foundation token mixture is 45% FineWeb-Edu, 25% FineMath, 20% code across six languages, 7.5% Cosmopedia, and 2.5% PG-19 books. Long phases use 70% books, 20% web and 10% Python, with 25% of updates using 2K replay. SFT assigns 20% writing, 15% constraints, 25% math, 20% code and 20% general chat. Mixtures balance consumed tokens, not example counts.

The prepared pretraining pool targets 24B positions to give the 20B campaign coverage headroom. Quotas are ceilings with whole-document overshoot; small sources can exhaust earlier. Each phase limits source reuse, and the audit checks available complete conversations/long documents before GPU training. It does not silently repeat a tiny source indefinitely.

Optimization uses FP32 master weights/AdamW state, BF16 CUDA compute, native Flash SDPA/GQA, activation checkpointing, and chunked vocabulary loss. The original optimizer was not supplied: continuation starts a fresh optimizer with a gradual learning-rate warmup. This is explicit continuation from weights, not an exact resume of the historical run.

## Quality and 32K checks

Held-out loss is checked at R8 and R16 during training. Long phases check both 2K and their long preset. At phase boundaries, earlier domains and all earlier context presets are revisited, including 32K retention after SFT. A loss increase greater than 0.2 against its recorded baseline writes `quality_gate_failed.json` and stops the chain. This is a small diagnostic gate, not statistical proof of retained capability. Investigate the data and samples rather than deleting the marker and continuing blindly.

A 32K allocation is not a validated 32K model. The package uses explicit 2K/8K/16K/32K YaRN presets, progressive adaptation, short replay, and post-SFT retention checks. Export metadata keeps `context_quality_validated=false` until behavioral assessment establishes useful quality. Run retrieval and real long-document tasks before advertising 32K capability:

```bash
.venv-ice/bin/python -m training20b.long_eval --checkpoint runs/20b/exports/instruction_8k.pt --output runs/20b/long-retrieval.json
```

Run that command **inside an H100 allocation**, not on the login node. It is a fresh-key retrieval smoke test, not the full RULER benchmark. Also assess multi-document questions, multi-hop reasoning, and narrative continuity. Short-context performance alone does not establish long-context competence.

## Evaluation and deployment

```bash
python3 -m training20b.pace.submit evaluate
```

By default this produces sanity results, 50-example deterministic subsets of GSM8K, IFEval and HumanEval, and six creative-writing samples. IFEval uses pinned official scoring code. GSM8K uses zero-shot brief reasoning with final numeric extraction; HumanEval uses greedy raw function completion. These protocols must be reported with scores. HumanEval generation is **not** a code correctness score.

For full suites, run the following in an H100 allocation, using a new output directory for every checkpoint/depth/protocol:

```bash
.venv-ice/bin/python -m training20b.evaluate --checkpoint runs/20b/exports/instruction_8k.pt --output runs/20b/evaluation-full-r16 --limit 0
```

Compare the base, early pilot, intermediate SFT branches and final model with identical settings. For writing, blind the checkpoint names and score instruction adherence, coherence, specificity, voice and originality on a 1–5 rubric; keep actual samples, not only average numbers. No paid judge or teacher API is required.

For code correctness, download the evaluation JSONL and run `training20b.score_code` on a machine with Docker and an already-pulled Python image. It executes each candidate only inside a restricted, network-disabled container and records the immutable image ID:

```bash
python3 -m training20b.score_code --input runs/20b/evaluation/humaneval.jsonl --output humaneval-scored.json --image python:3.12-slim
```

The short 10-second container wall timeout and greedy protocol are recorded. Generated programs are never executed in the ICE training/evaluation process.

Use the matching inference implementation for new exports:

```bash
.venv-ice/bin/python -m training20b.chat --checkpoint runs/20b/exports/instruction_8k.pt --context 2048 --depth 16
```

On a Mac with the listed Python dependencies, use `--device mps`. Start with the 2K preset and use 32K only after validation. Chat rebuilds a correct per-conversation cache and refuses silent overflow. `/reset` clears history. It does not reuse the old application's reconstructed state initialization.

## Intermediate results and recovery

Training saves two rotating, atomic full snapshots containing weights, optimizer, data cursors and random state. `latest.json` binds a snapshot to its checksum, configuration and code identity. A shutdown signal requests saving at the next optimizer-step boundary. An abrupt node failure can lose work since the last 15-minute save; resume replays from that complete checkpoint without mismatching weights and data position. Keep the package path, source code, configurations and published corpus unchanged while resuming.

Each completed phase exports a compact BF16 model. To test a newer foundation checkpoint before the 18B phase finishes, create an independent 20M SFT branch from the latest complete snapshot. Run the conversion on a CPU compute node with sufficient RAM, then submit its pilot chain:

```bash
.venv-ice/bin/python -m training20b.fork_pilot --output-config training20b/configs/milestone_pilot.json --output-dir runs/milestone-pilot
python3 -m training20b.pace.submit pilot --config training20b/configs/milestone_pilot.json --count 1
```

A corrupt snapshot or changed data/configuration fails closed. Do not reuse a run directory for an altered experiment. Preserve the failed logs and create a separate recovery campaign from a known-good snapshot when making substantive changes.

## Evidence and limitations

See `artifacts/` for local tests and small real-source checks. A real-source preparation rehearsal verifies that interrupted and uninterrupted packed tokens/labels match. The CUDA/PyTorch 2.14.1 environment and H100 jobs remain unexecuted here; the local environment uses Apple/CPU PyTorch 2.15.0.

Exact normalized-text deduplication and held-out prompt 13-gram filtering are implemented. Semantic duplicates, same-repository code leakage and historical benchmark contamination are not fully eliminated. Validation splits group normalized documents or first user prompts; they are not repository-held-out code evaluations. SFT conversations longer than 32K are rejected; shorter-length phases select complete fitting conversations. Packing does not mask attention between conversations/documents; headers/EOS boundaries are preserved and padding targets are masked. SFT prompts receive no direct loss. A small final budget slice carries remaining assistant targets to the next update rather than discarding them.

Data revisions and licensing provenance are pinned in `configs/data_recipe.json`. PG-19 uses a pinned Parquet conversion by `emozilla` of the DeepMind corpus. Code files retain per-file license metadata. Dataset availability and usable long-document capacity can only be fully established by preparation/audit on ICE. This is a reproducible starting recipe with measurable stop conditions, not an empirically optimized guarantee for this checkpoint.

References: [PACE](https://pace.gatech.edu/), [Slurm sbatch](https://slurm.schedmd.com/sbatch.html), [PyTorch installation versions](https://pytorch.org/get-started/previous-versions/), [YaRN](https://arxiv.org/abs/2309.00071), [LongRoPE2](https://arxiv.org/abs/2502.20082), [RULER](https://github.com/NVIDIA/RULER), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath), [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu), [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), [PG-19 upstream](https://github.com/google-deepmind/pg19), [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
