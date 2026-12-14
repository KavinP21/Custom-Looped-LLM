# Compatible improvements and post-training plan

Prepared November 16, 2026. The reported campaign progress is approximately 6%, or 1.2B of the planned 20B additional input positions. The remote job and its exact checkpoint have not been inspected in this session.

## Implemented changes

- Campaign inference uses a bounded KV allocation for each layer and recurrent iteration. New tokens write into that allocation, avoiding a copy of all earlier keys and values at every step. It allocates for the requested prompt plus output budget, retains grouped KV heads, and checks position and capacity. Reset releases storage. This serves `training20b.chat`, `training20b.evaluate`, and `training20b.long_eval` through their shared Generator.
- Cached inference now uses the optimized attention path, including native grouped query attention on CUDA. Cached chunks use an offset causal mask. CPU and Apple GPU retain the portable SDPA path.
- SFT projects only supervised assistant positions into the vocabulary. The transformer still processes the complete prompt and response. Loss remains a sum normalized by the existing global supervised-target count. Foundation training keeps its dense loss path.
- Chat sampling applies repetition penalties with a single tensor operation, removing per-token GPU synchronizations. ChatSession exposes an optional n-gram blocker and defaults it to zero so repeated Python syntax or required phrases remain possible. Existing repetition penalties still apply.
- The original chat engine requests only the final vocabulary logits during prefill, history rebuild, and generation. Its default forward method continues to return full logits for existing callers.
- Intermediate SFT branching pins and checksums an immutable parent snapshot before loading it. Export can use a snapshot from an earlier source revision and records its parent identity. Snapshot rotation can proceed while the export reads the pinned file.

These changes preserve tensor names and shapes, recurrent dynamics, tokenizer, optimizer groups and snapshot format. CPU tests check cached/full-prefix agreement, sparse/dense loss and gradients, and exact interrupted training resume. CUDA throughput and numerical agreement require the existing H100 qualification on ICE. Six paired 24-token greedy decodes at R8/R16 matched on the real local checkpoint. Last-position vocabulary projection had BF16 rounding differences up to 0.03125 in the checked logits. The local Apple GPU check is recorded separately in `diagnostics/compatible_upgrade.jsonl`.

## Applying the package to the existing campaign

The small archive installs under `ice-compatible-upgrade/`. Upload and extract it beside the existing `ice-chain.py` on ICE. The source is isolated from the files used by the active job.

The existing `ice-speed.py` launcher is included, with its existing checkpoint-specific migration and resumable handoff. If adopting the trainer during foundation, run its benchmark from this isolated directory and switch only after it produces a qualifying result. Follow the included `ICE-SPEED-UPGRADE.md`, substituting `ice-compatible-upgrade` for `ice-speed-upgrade`. The launcher resumes saved weights, optimizer, data cursor, learning-rate position, and RNG state. Its measured speed threshold may reject an upgrade whose benefits primarily occur during SFT or inference. In that case, use the new code for inference and subsequent SFT branches and let the foundation run continue.

Do not copy the package over a running trainer or edit its code ID in an existing tuning file. The current trainer binds both resume and H100 qualification to source hashes. An overwrite would cause its next segment to fail that check. An existing active speed-upgrade chain also requires a handoff from its actual deployed revision, so inspect that chain before switching directories.

For an intermediate SFT branch, from the parent campaign directory run

```sh
.venv-ice/bin/python ice-compatible-upgrade/ice-speed.py --help
bash ice-compatible-upgrade/speed-job.sh -m training20b.fork_pilot \
  --parent-config /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/training20b/configs/campaign.json \
  --output-config /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/runs/sft-probe.json \
  --output-dir /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/runs/sft-probe \
  --tokens 20000000
```

Adjust the parent path to the actual deployed campaign if it differs. Use a new output directory for each branch. Run the branch with the same isolated source directory and the existing audit/qualification/train entry points. The 20M budget counts input positions, including prompts. Track the separately logged supervised assistant tokens when comparing SFT efficiency.

## Post-training sequence

The campaign already contains 150M input positions of 2K SFT and 50M of 8K SFT after foundation and context extension. Treat those phases as part of the post-training budget. The quantities below are starting experiments, with continuation contingent on held-out improvement.

### 1. Establish learnability while foundation continues

At the current milestone, create one 20M-position SFT branch. Use R8 initially by setting its depth list and weight to `[8]` and `[1.0]` in the new branch configuration. Keep backprop depth 8. Reuse the existing FP32 weights/AdamW state, BF16 compute, clipping and assistant-only labels. Start with peak LR 1e-5, warmup 1M positions, 32,768 positions/update and decay toward 2e-6. The complete model is trainable in this trainer. An 850M full-SFT branch is a practical first experiment on the H100. LoRA becomes useful if measured activation/optimizer costs justify the added implementation.

Before a large run, overfit 64 clean complete conversations for roughly 50–100 optimizer updates. Include answer-only arithmetic, one JSON response, one simple executable function, correction of a mistaken premise and a role-play state update. Stop this diagnostic when these examples are learned. Its purpose is to check the training path. Evaluate generalization on a different small development set.

### 2. Build a complete, verified instruction mixture

Start with 30K–50K conversations and target approximately 10M–25M supervised assistant tokens. Suggested shares by assistant tokens are 25% math, 25% code, 20% writing, 15% role-play/multi-turn and 15% constraints/general chat. The existing source names cover broad domains but role-play/corrections need explicit curation inside chat and writing. Count these categories after tokenization.

Math should cover arithmetic, fractions, units, ratios, percentages, simple algebra and word-problem composition. Generate new templates and numeric variants, and verify final answers with exact arithmetic or symbolic solvers. Include short worked solutions and answer-only responses. Reject any worked solution with a correct result reached by invalid intermediate steps.

Code should include small functions with hidden edge-case tests, specification-to-code, bug repair and multi-turn requirement changes. Verify outputs in the isolated runner. Include empty inputs, boundaries, duplicates, negative values and type constraints as appropriate. Split by source repository and problem family before synthesizing variants.

Writing should include complete scenes, arguments, dialogue, poems and constrained rewrites across voices and lengths. Favor 100–500 word examples initially. Include examples that finish deliberately and emit the assistant terminator. Have reviewers assess distinctiveness and adherence as well as fluency.

Role-play should contain 3–8 turns with explicit state, revisions, mistaken assumptions and later callbacks. Preserve speaker roles. Include cases where the last user instruction supersedes earlier instructions. Also include corrections that are themselves false so the model learns to check facts.

Deduplicate before splitting. Exclude the fixed pilot and evaluation benchmark families from training. Keep complete answers within the selected context, preserving EOS targets. A longer response belongs in a later context bucket. Use additional independent development prompts for iteration, then evaluate the fixed pilot at meaningful checkpoints.

### 3. Select the SFT checkpoint and serving depth

Save and evaluate around 5M, 10M and 20M input positions for the first branch. Measure exact constraints, math, isolated code pass@1, repetition, EOS termination and blind writing preference. Use 20 items/domain for quick rejection, then at least 100/domain plus 30–50 writing/role-play cases to select a candidate against pinned Qwen. Evaluate R8 and R16 at identical limits, plus equal elapsed-time budgets. Require repeatable gains before paying for R16 broadly.

After R8 learns the tasks, try the existing mixed R8/R16 SFT schedule. Keep short complete-answer data in the later 8K phase. If foundation improves significantly, repeat the same SFT probe from the newer milestone rather than judging an untuned base with chat benchmarks.

### 4. Preference optimization for writing and conversation

Create approximately 3K–5K high-quality preference pairs from the SFT policy. Sample two candidates per prompt initially and spend manual review on clear, actionable differences. Include repetition versus a finished answer, ignored versus applied correction, broken versus sustained voice, and generic versus specific prose. Balance preferred-answer lengths and include pairs where the shorter answer wins.

Start DPO with a frozen SFT reference, beta 0.1, peak LR 5e-7, one epoch and R8. These are provisional settings for this architecture. Evaluate halfway and at the end. Train only the intended assistant continuation in both chosen and rejected log probabilities. Include EOS and use identical recurrent initial states for paired/reference scoring to avoid rewarding random-state differences. Preserve math/code and short-form instruction checks during selection. A learned reward model and PPO-based RLHF add substantial engineering and rollout expense, so consider them after DPO has a demonstrated limitation.

### 5. Verified improvement for math and code

Start with rejection-sampled SFT. For 1K–2K fresh training problems, sample 4 completions at temperature around 0.7 with a 512-token cap. Keep test/solver-verified successes and remove duplicates. Record acceptance by difficulty. If almost no outputs succeed, add verified teacher demonstrations for that skill before increasing rollout count.

Then pilot RLVR with 2K–5K solvable training problems, four rollouts per prompt, R8, a 512-token initial response cap, and roughly 100–300 updates. A GRPO-style learner with LR around 5e-7 and a frozen SFT reference is a starting point. Log success rate, reward variance, KL, entropy, response length and truncation. Skip policy updates for groups with no reward variation. Use exact final-answer correctness and hidden-code-test success as the primary rewards. Formatting can have a small auxiliary weight after correctness. Keep replay of successful SFT examples and regularly evaluate writing and role-play retention. Increase difficulty or rollout length only when the current distribution produces usable learning signal.

DPO and RLVR require additional trainer implementation. The current package implements supervised continuation and SFT. Its optimized vocabulary loss helps those supported paths.

### 6. Architecture experiments after the current checkpoint has a strong SFT baseline

Gated DeltaNet changes the attention computation and cache state, requiring adaptation of newly initialized components. A function-preserving residual gate or depth embedding also needs training evidence that it benefits this model. Put such changes in a separately budgeted branch after measuring the SFT baseline. A small pilot with attention-to-recurrent distillation could establish feasibility, but importing DeltaNet layers into this live run would introduce an unmeasured recovery cost.

The best evidence for spending additional compute is a learning curve from the existing checkpoint. The completed 70-item pilot diagnoses the old aligned checkpoint, which predates the ongoing continuation. Beating Qwen across all requested tasks remains an empirical target.

Sources include [Tülu 3](https://arxiv.org/abs/2411.15124), [DPO](https://arxiv.org/abs/2305.18290) and [Gated DeltaNet](https://arxiv.org/abs/2412.06464). Numeric budgets and hyperparameters above are proposed starting points for this model, not results established by those papers.
