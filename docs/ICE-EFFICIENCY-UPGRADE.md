# Upgrade the active efficiency chain at a checkpoint boundary (v4)

This package (v4) targets the already-running one-H100 chain that efficiency v3
upgraded. It adds an fp32-reference accuracy check so compiled runtimes can
qualify (see "What v4 changes" below). It does
not reset weights, AdamW, the learning-rate schedule, token counts, data cursor,
or the 20B-token campaign. The normal checkpoint checksum and strict model-state
checks remain in place. Architecture, recurrence distribution, backprop depth,
global tokens per update, datasets, and validation gates are unchanged.

## Install now while the current segment is running

Upload **ice-efficiency-upgrade-v4.zip** into:

`/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/`

Then run on the login node:

```bash
cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
unzip -q ice-efficiency-upgrade-v4.zip
.venv-ice/bin/python ice-efficiency-upgrade-v4/ice-efficiency.py arm
```

Use a fresh extraction directory. Do not overwrite an armed or active package,
and do not delete `ice-efficiency-upgrade-v3/`: queued v3 jobs start from it and
are redirected to v4 by a hook in its launcher. The default previous code
directory is `ice-efficiency-upgrade-v3/`. If you deliberately used another
directory, append `--previous-code /absolute/path/to/that/package`.

If the chain's next job is still PENDING when you arm, `arm` says so and that
job runs v4 when it starts. If a job is RUNNING, it finishes its segment on v3
and the following job runs v4. A running v3 job may finish its own runtime
selection after arming; v4 accepts that change (only the selected foundation
runtime may differ) and starts from v3's selected runtime as its incumbent.

The helper verifies the active source identity, configuration and qualification.
It backs up and patches only the old package's entry point for future workers
(`ice-efficiency.py` of v3; `ice-speed.py` when upgrading a direct-upgrade chain). The already-running controller has loaded its Python code and
finishes normally. The original training package is untouched. Arming does not
cancel a job, launch a second active chain, or contend with the old controller's
end-of-segment lock. It prints a handoff directory under
`runs/ice-speed/efficiency-...`.

The next worker that reads the patched entry point switches packages inside its
normal allocation. If a successor already loaded the old launcher before arming,
the switch occurs at the following boundary. Uploading alone does not activate
anything. If no chain job is active, `arm` submits one continuation from the
latest saved checkpoint. A stopped/failed job should be investigated before
restarting; a recorded quality-gate failure or completed campaign is refused.

## What v4 changes

Efficiency v3 measured compiled no-recompute batch 2 at 12,633 tokens/s against
9,141 for the selected eager runtime, but rejected it: its sampled-gradient
difference from the baseline was 4.0% at R24 against a 3.5% limit. The
uncompiled settings that passed were at 3.4-3.5%, and a per-parameter breakdown
showed the same RMSNorm-weight gradients dominate the difference for compiled
and uncompiled changes alike. Comparing two bf16 runs cannot say which one is
less accurate, so v4 adds an independent reference:

- **fp32 reference probe.** After the baseline, one extra disposable probe runs
  the three gradient sweeps with autocast off (fp32 activations and outputs;
  matmuls may use TF32; memory-efficient or math SDPA, since Flash has no fp32
  kernel), recompute on, microbatch 2, on the same rows and initial states.
  It takes no timing sweeps and is never selectable.
- **Additional acceptance path, fixed before any fp32 data was seen.** A
  candidate that fails the unchanged bf16-vs-baseline limits still qualifies if,
  at every depth and for each metric (loss, global norm, per-parameter norm,
  sampled gradients), its distance from fp32 is at most 1.25 x the baseline's
  own distance from fp32 plus a floor (1e-4 loss; 0.5 percentage points for the
  relative metrics), and its loss and global-norm differences from the baseline
  still meet the bf16 limits (0.01 and 3.5%). In words: no less accurate than
  the runtime already in use. The report records which rule a winner passed
  (`rule`), the per-depth `fp32_parity`, and the baseline's distance under
  `fp32_reference`.
- **If the reference probe fails**, behaviour matches v3, except that a
  candidate missing only the fine gradient limits stays pending for the retry
  instead of being discarded.
- **Candidate order** puts the v3 measurements first: compiled no-recompute
  batch 2, compiled no-recompute batch 4, compiled baseline, then the rest.
  A candidate whose runtime equals one already measured in the same attempt is
  skipped and listed under `duplicates`.
- Fresh handoff directory and a fresh two-attempt selection budget. Nothing
  else about training, data, checkpoints or validation changes.

Probe timings and the fp32 comparison cover half-update probes, not end-to-end
throughput, and they do not prove downstream quality. Watch loss and
validation after the switch.

## What changes during the first upgraded allocation

The migration is bound to the latest checkpoint at the actual boundary. It
restores all training state. Before production updates, runtime selection has a
**600-second budget per allocation, with at most two attempts total**. A failed
baseline, interrupted/incomplete search or compile timeout can retry during the
following normal segment (or a manually resumed segment after cancellation).
Completed settings persist; unfinished candidates are recorded. The retry starts
with fresh baseline/incumbent measurements on the new snapshot rather than mixing
timings from different segments. Total automatic selection budgets are at most
20 minutes across the two allocations, including candidate startup. A persistent
attempt counter also prevents a crashed selector from retrying every job.

Per-candidate time limits: the baseline, fp32-reference and incumbent probes get 240 seconds
(they pay the cold snapshot read and run at the slowest settings), compiled
candidates get 400 seconds, and other candidates get 150 seconds, always capped
by the allocation's remaining selection budget.

On a retry, a previously selected winner (the incumbent) is re-measured against
a fresh baseline. If the incumbent cannot be measured at all (crash or timeout),
it is **kept** and the report records `kept_incumbent: true`; a transient failure
never reverts an earlier winner. If it is measured and fails the numerical
agreement checks, or is no longer faster by over 2% in both sweeps, the baseline
is restored.

Slow filesystem calls or process cleanup
can extend wall time slightly. This is a short on-GPU correctness/performance
check, not a separate Slurm benchmark job. Its time is subtracted from the
segment's normal training allowance, preserving checkpoint/shutdown headroom.

Candidates address the identified gaps:

- Output-loss chunks of 1,024 and 2,048 instead of 256 token positions.
- Microbatches of 16 and 32, with the same global 131,072 positions per update.
- Compilation immediately after the required baseline, with up to 400 seconds
  per compiled candidate (within the allocation's remaining selection budget).
- No activation recomputation at batches 2 and 4; block checkpointing at 16.
- A combined compiled batch-2/no-recompute/larger-loss-chunk candidate and a
  combined larger-loss-chunk/batch-16 candidate, even if individual gains are small.
- Linear cross entropy only if this PyTorch build exposes the required API.

Candidates run in separate disposable processes, using a hard link to the
immutable full snapshot. They use matching real rows and row-seeded recurrent
initial states at R8/R16/R24. The first sweep compares loss, global gradient norm,
per-parameter gradient norms and sampled gradients; two further sweeps supply timing.
Each probe uses 65,536 positions, half a production update, to keep startup bounded.
These checks do not establish a bitwise-identical future trajectory or prove
downstream model quality. Existing production validation gates still apply.

Selection requires numerical agreement (bf16-vs-baseline, or the fp32-reference
rule above), at least 15% GPU memory headroom, and a
measured improvement of over 2% over the current best in **both** warmed timing
sweeps. This does not assume a universal 1% timing-noise level. Failed, out-of-memory,
slow-to-compile, or unavailable candidates are skipped. The budget can expire
before every candidate is attempted. If no candidate qualifies, the inherited
runtime remains available. No candidate saves its experimental optimizer updates
or advances the production data cursor. Production reloads the untouched full
checkpoint after selection.

Selected settings are stored separately in `foundation_recommendations`; all
other phases keep their original qualified settings. There is no universal 2x
speedup guarantee. `runtime-report.json` records the scope, results and selection;
`runtime-a*-*.log` explains failures, including compilation failures. Finished
selection is reused; retries are limited to the allowance above. Optional selector
exceptions (including malformed candidate JSON) fall back to the saved runtime.
Missing snapshots, mismatched identities/migrations, or checksum corruption remain
fatal. Training performs its normal validations before any updates; "fallback"
never means ignoring integrity checks or starting a fresh campaign.

## Chaining and recovery

The first switched allocation retains its old job name. Later jobs are named
`rd20b-efficient-train`. Each upgraded worker queues **one dependent successor at
startup**, leaving the current job as chain owner until its saved progress is
confirmed. Success transfers the ledger to that successor. Completion cancels
the unused successor. A training failure cancels it, and Slurm's `afterok` and
`--kill-on-invalid-dep` provide an additional dependency guard.

This keeps a successor queued without submitting an unbounded chain. Scheduling
delays and resource availability remain controlled by ICE; earlier submission
does not guarantee immediate GPU availability. If early submission fails, the
worker continues training and retries submission at segment end. Persistent
scheduler errors require intervention; they cannot be fixed by the trainer.

Inspect without requesting another GPU:

```bash
cat logs/ice-chain.json
squeue -u "$USER"
.venv-ice/bin/python - <<'PY'
import json
from pathlib import Path
state = json.loads(Path('logs/ice-chain.json').read_text())
work = Path(state['upgrade'])
path = work / 'runtime-report.json'
if path.exists():
    report = json.loads(path.read_text())
    print(json.dumps({k: v for k, v in report.items() if k != 'candidates'}, indent=2))
else:
    print('Selection has not finished in the upgraded allocation yet.')
PY
```

Metrics now include the actual runtime settings, batch-preparation time, update
time, timestamps, and segment wall throughput. `runs/20b/timing.jsonl` records
validation, checkpoint-save durations, allocation start/end and segment start/end.
Use allocation timestamps and cumulative token counts to measure actual elapsed
progress including selection/startup and the gaps between allocations. Snapshot
frequency and validation coverage remain unchanged; overhead is measured before
making changes that could weaken recovery or quality checks.

If an upgraded job fails, inspect its error. After it and its dependent successor
have left the queue, resume using the exact handoff directory printed by `arm`:

```bash
.venv-ice/bin/python ice-efficiency-upgrade-v4/ice-efficiency.py resume --work runs/ice-speed/efficiency-REPLACE_WITH_PRINTED_SUFFIX
```

Do not restart with the original launcher, edit code/configuration inside an
active package, manually change checkpoint receipts, or submit a second chain.
If arming is refused, the current training job remains the intended owner; inspect
the reported mismatch rather than bypassing the identity checks.

## Validation scope

Local CPU checks cover the fp32-reference acceptance rule, deferral when the
reference is unavailable, duplicate skipping, arming from v3 (redirecting its
pending worker but not a running one), accepting v3's own selection update
while rejecting other tuning changes, exact interrupted training resume, numerical agreement
across batching/checkpoint/loss-chunk choices, candidate rejection, preservation
of later-phase settings, snapshot-bound migration, arming while the live chain
lock is held, and successor lifecycle on success/completion/failure. The package
has not been executed on ICE during preparation. CUDA performance and numerical
agreement are established only by the bounded check in the real allocation.
