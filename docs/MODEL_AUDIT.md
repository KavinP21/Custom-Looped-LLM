# Recurrent-Depth 850M: diagnosis and improvement plan

Audited 2026-11-13. Target: general conversation, instruction following, math,
code, and creative writing. No new model training was performed and no checkpoint
was overwritten. Runtime fixes are not a claim of competitive model quality.

## What caused the observed behavior

There are two separate problems: a broken multi-turn attention mask and weak
instruction-following behavior in the checkpoint. The former is repaired in the
maintained `chat/chat.py` / `chat/chat_engine.py` path; the latter remains.

### 1. Cached multi-token attention ignored the new turn

Previously, `Attention.forward` passed `is_causal=True` whenever the incoming
chunk had more than one token. With P cached tokens and S new tokens, PyTorch's
upper-left causal mask permits query i to attend only through key i, rather than
through key P+i. A short second turn after a long first answer therefore attends
to the start of the old conversation. The two-token assistant terminator was
also affected. Single-token decoding alone did not exercise this bug.

The repair uses `key_position <= past_length + query_position` for cached
multi-token chunks. This matches the documented SDPA mask semantics:
[PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).

A small float32 attention regression failed before the fix (maximum absolute
output error up to 0.7208) and passes afterward. This number describes the
small numerical test, not the trained model's logits.

Actual MPS/bfloat16 model probes isolate the mask correction at R=16:

| Probe | Before | After changing only the mask |
| --- | --- | --- |
| Change instruction from red to blue | Still describes red | Describes blue |
| Correct `2 pus 2` to the math problem | Repeats the invented medical explanation | Includes `2 + 2 = 4`, with an incorrect explanation |
| Reply with exactly `banana` in a fresh session | Describes a banana | Still describes a banana |

Exact transcripts are in `diagnostics/chat_quality_before.json` and
`diagnostics/chat_quality_mask_fixed.json`. All five strictly scored instruction
checks still fail before and after. The unscored typo turn is diagnostic context.
These six-turn development probes are not a representative benchmark.

### 2. The foundation has seen relatively little training

Direct checkpoint inspection confirms:

| Item | Value |
| --- | ---: |
| Unique base parameters | 849,336,576 |
| Pretraining step | 14,500 |
| Tokens seen | 1,900,544,000 |
| Tokens per unique parameter | 2.24 |
| Training sequence length | 2,048 |
| Mean pretraining recurrence | 16 |
| Tokenizer | HuggingFaceTB/SmolLM2-360M |

The tokenizer name does **not** mean this model inherited SmolLM2's pretrained
weights. The token count alone cannot diagnose data quality or original trainer
correctness. The referenced packed-data manifest and original trainer are not
present here, so their implementation and corpus cannot be audited from this
folder. Reconstructed local model code still needs logit/loss parity against
the original trainer before another expensive training run.

For scale, SmolLM2-1.7B reports about 11 trillion pretraining tokens, and the
Huginn recurrent-depth proof of concept reports 800 billion tokens for 3.5B
parameters. These are reference points, not minimum requirements or scaling
predictions for this model. Neither extra recurrence nor a long-context RoPE
table supplies missing learned capabilities.
[SmolLM2 paper](https://arxiv.org/abs/2502.02737),
[Huginn paper](https://arxiv.org/abs/2502.05171).

### 3. The instruction tuning pass is too limited to establish broad alignment

The fast training script uses one epoch, R=5, a maximum length of 384, and nominally
trains only the existing recurrent injection adapter and final norm. It freezes
attention, MLPs, embeddings, and output weights. This architectural adapter is
not a set of LoRA adapters distributed across the transformer.

Comparing the saved aligned model to the base cast to bfloat16 shows that **only
`adapter.weight` differs**. The final norm is unchanged. The script optimizes
bfloat16 parameters directly; use float32 trainable/master weights and optimizer
states in a replacement trainer, particularly for small normalization updates.
The unchanged norm is observed; the precise cause was not proven with a replay
of the original training run.

Replaying the script's seed-42 split and tokenization gives:

| Training-data measure | Value |
| --- | ---: |
| Original training pairs | 4,750 |
| Pairs exceeding 384 tokens | 2,610 (54.9%) |
| Pairs dropped because prompt fills the window | 133 |
| Usable training pairs | 4,617 |
| Pairs retaining the complete response | 2,140 |
| Retained assistant tokens | 1,117,501 |
| Original assistant tokens | 1,636,298 |
| Shared instruction strings between train and validation | 2 |

Many long solutions lose their conclusion and end-of-turn supervision. The
script keeps partial response prefixes rather than selecting complete examples.
The local dataset contains one instruction/response pair per record, so this
training path supplies no genuine multi-turn conversation structure. Its final
validation loss of 1.519 is not evidence of instruction compliance, especially
on a truncated, small validation set. Details: `diagnostics/data_audit.json` and
`diagnostics/checkpoint_audit.json`.

The model trains at R=5 but was served at R=4, 8, or 16 through keyword routing.
That mismatch should be measured, not called optimal. The repaired interface
defaults to R=5 for this checkpoint; the small probe provides no evidence that
any tested depth solves its instruction-following deficiencies.

### 4. Previous context and quality claims exceeded the evidence

The UI's opening greeting was hardcoded, not a demonstration of the model's
self-understanding. Its 32K claim was based on allocating a RoPE table; the base
checkpoint specifies 2K. The position-dependent extrapolation was unvalidated,
and cached keys at different positions did not share a single rescaled frequency
basis. The maintained chat path now stays within 2K using standard RoPE.

The old harness checked growing token counts, HTTP responses, and reset behavior,
not whether the model followed the conversation. Historical benchmark results
also use small custom evaluations: the reported ARC depth difference of 46% to
48% is one answer out of 50. They do not establish meaningful depth scaling.

## Runtime changes and verification

- Corrected offset-aware attention for appended prompts and terminators.
- Made seeded recurrent initialization invariant to prefill chunking; seed zero
  is valid. This preserves the normal initialization distribution, with a
  deterministic per-position CPU RNG for reproducibility.
- Kept RoPE tables in float32 through model dtype conversion.
- Restored shared embedding/output storage when the checkpoint tensors agree.
- Added cache-depth/position validation and context-budget checks.
- Exposed R=5, made it the default, and labeled keyword routing experimental.
- Corrected context labels and added readable context-limit errors.
- Synchronized MPS timing and committed generated tokens to KV before emitting
  their streaming event.

Eight CPU numerical/session regression tests pass, including multi-token chunks,
token-at-a-time decode, several recurrent depths, future-token isolation, depth
rebuilds, terminators, and overflow. Actual MPS checkpoint probes were rerun at
R=5 and R=16: both still score **0/5** strict instruction checks. The result file
is `diagnostics/chat_quality_after.json`. These checks validate the repair's
scope, not broad model quality or CUDA behavior. Legacy standalone inference
and test scripts still contain old model copies; use the maintained chat path.

## Recommended route for the requested broad capabilities

### Stage 1: establish trustworthy evaluation before more training

Create a versioned, held-out suite with separate scores for all four requested
capabilities. Keep these debugging prompts as development tests. Use explicit
instruction checks for formatting, answer-only requests, corrections, role
boundaries, and several-turn conversations. Add arithmetic with exact answer
parsing, GSM8K, and executable code tests. Evaluate creative writing with a fixed
rubric for requested style, continuity, specificity, and unnecessary repetition,
plus blinded human comparisons; do not let response length determine the winner.

Use established task implementations where available, including IFEval and the
LM Evaluation Harness. Freeze dataset versions, templates, prompts, sampling,
depth, and output budgets. Track per-domain results and uncertainty rather than
one average. Keep code execution isolated.
[IFEval](https://arxiv.org/abs/2311.07911),
[LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).

Run the same suite on nearby pretrained instruction-model baselines such as
[SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), plus a larger comparison
model. These are reference baselines, not asserted current leaderboard leaders
or measured winners here. Use each model's correct template; explicitly control
thinking mode where supported. Compare both quality at a fixed output budget
and quality at similar elapsed time.

### Stage 2: run a bounded SFT rescue experiment on this checkpoint

First prove the new trainer can overfit 64-128 clean examples, including correct
end tokens and several-turn corrections. Use a separate small holdout to catch
template or loss-mask bugs; memorizing this tiny set is a trainer check only.

Then start with approximately 20K-50K complete, deduplicated examples. This is a
pilot budget, not a threshold guaranteed to produce a good model. A proposed
initial mixture by **supervised assistant tokens** is 35% chat/instructions,
20% math, 20% code, 15% creative writing, and 10% multi-turn corrections and
context tracking. Include constraints throughout the mixture. Adjust shares
based on held-out failures, not training loss alone.

Use a shared training/inference ChatML serializer and retain system/user/assistant
roles in real conversations. Mask non-assistant loss, supervise the assistant
terminator, and reject or re-bucket examples that cannot fit complete answers.
Use 1K-2K sequences where needed within the current training window. Deduplicate
before splitting, group related prompts/solutions, and exclude benchmark content.
Short, complete answers are valuable; do not train everything as a long essay.
[Smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) is one
candidate source for short conversations; inspect suitability rather than blindly
copying its mixture.

Compare the old adapter-only setup with LoRA on attention QKV/output projections
and MLP projections across prelude, shared core, and coda, while training the
recurrent injection adapter and norms. Keep shared core weights shared across
iterations. Rank 16-32, LoRA learning rate around 1e-4, smaller norm learning
rates, gradient clipping, and float32 trainable/optimizer state are starting
experiment settings, not tuned recommendations for this architecture. Count
actual supervised tokens and retain model, optimizer, RNG, data, and tokenizer
metadata in resumable checkpoints.

Choose one depth for a clean initial experiment and evaluate at that same depth.
Only then introduce a training mixture of serving depths, such as R=4/8/16, with
separate held-out scores at every depth. Confirm gradients flow through the
intended recurrent steps. Treat full-model SFT as a separate, more expensive
ablation if broad LoRA plateaus.

Stop or redesign if held-out instruction checks do not improve, base language
loss regresses materially, code/math gains harm chat and writing, or more depth
adds latency without a repeatable quality gain. Do not keep repeating this same
5K truncated dataset as a substitute for better data and foundation training.

### Stage 3: improve the foundation or change the starting point

For broad competitive quality with limited compute, the most practical route is
to start with a strong pretrained small model and distill/fine-tune it on the
chosen mixture. That changes the model starting point; it is not a drop-in
conversion to this recurrent architecture, and no such replacement was made.

If retaining this exact recurrent model is the objective, treat it as a research
training project. Recover and audit the original trainer and data, then run a
measured continued-pretraining pilot on high-quality text/math/code. Estimate
larger token budgets from actual training throughput and held-out scaling curves.
There is no defensible wall-clock estimate or guaranteed required token count
from this folder alone. Larger training should follow evidence from the pilot.

Teacher distillation can help: use verified teacher answers and concise worked
solutions, target the student's actual mistakes, and use tests or exact solvers
to filter math/code examples. For writing, retain variety and requested style.
Text-based distillation works across tokenizers; direct logit KL needs compatible
token vocabularies or an explicit mapping. On-policy distillation is a later
experiment once ordinary SFT works, not a fix for a broken foundation.
[MiniLLM](https://arxiv.org/abs/2306.08543).

Preference tuning and verifiable-reward RL belong after reliable SFT. Avoid
rewarding verbosity, blind teacher agreement, or a superficial format match.
Long-context training and retrieval/tools should also be evaluated separately
from the model's unassisted capability.

### Stage 4: demonstrate what recurrence buys

Sweep R=4/5/8/16/32 on a held-out development set with matched sampling and output
budgets; deploy only depths supported by the trained checkpoint and runtime.
The current chat UI exposes 4/5/8/16. Record accuracy, instruction compliance,
writing preference, latency, memory, and energy if measured. Calibrate any depth
router on these results; the presence of the word `why` is not evidence that
extra iterations help.

At R=16, this implementation applies roughly 6.30 billion weight elements per
output token across its repeated blocks, injection adapters, and output head,
despite having 849M unique parameters. This is an approximate compute proxy,
not a FLOP count, an equivalent 6.3B model, or a latency prediction. Report wins
at equal parameter storage and at comparable runtime separately. Strong results
on both would support a claim that it punches above its size; effective layer
count and KV memory alone do not.

## Follow-up: a reliable 32K window and another 20B tokens

A 32K window is a feasible research/engineering target, not an inherent violation
of the architecture. The current 2K cap is conservative because the checkpoint
was trained at that length and the previous extension was not validated. A 16x
extension cannot be promised to preserve capability without adaptation and tests.

Use a principled RoPE rescaling method such as YaRN as a starting experiment,
then consider LongRoPE-style searched scaling if needed. Progress through 4K/8K,
16K, and 32K with complete long documents, code, and conversations, while mixing
short examples to retain short-context performance. LongRoPE2 provides evidence
for mixed short/long training on other model families; its results do not establish
success for this custom 850M recurrent model.
[YaRN](https://arxiv.org/abs/2309.00071),
[LongRoPE2](https://arxiv.org/abs/2502.20082).

Keep the positional mapping consistent for a cached conversation. If the mapping
changes as a conversation grows, rebuild the cached history; do not reuse keys
and hidden-state-derived values from a different mapping. Include cache parity
tests across the former length boundaries. Evaluate short-context math, code,
instructions, and writing alongside long-context retrieval, multi-hop reasoning,
document QA, and conversation continuity. A single needle-retrieval test is not
enough to establish useful context length.
[RULER](https://github.com/NVIDIA/RULER).

At batch size one, unquantized BF16 KV storage for 32,768 tokens is approximately
2.06 GiB at R=5, 3.09 GiB at R=8, or 5.84 GiB at R=16. These are cache-only sizes,
excluding model weights, attention intermediates, and training activations.
The 128GB M3 Max has room for the cache, but the present attention implementation
needs separate long-prefill memory/performance work. Dense attention has 16x more
attention work per token at 32K than 2K; total model cost per token need not grow
16x because projection and MLP work is unchanged. Efficient tiled attention reduces
memory use without removing the quadratic attention arithmetic.
[FlashAttention](https://arxiv.org/abs/2205.14135).

### Measured local training-time probe

`benchmark_training_cost.py` ran one warmup and two measured steps on the local
40-core-GPU M3 Max with 128GB memory. It loads disposable weights from the base
checkpoint and never saves model weights. Configuration:

- Batch 1, 2,048 tokens, fixed recurrence R=16, backpropagation through the final
  eight recurrent iterations, matching the base configuration's depth settings.
- All parameters trainable, tied embeddings, float32 master weights and AdamW
  state, BF16 autocast, gradient clipping, activation checkpointing.
- Synthetic token batch; a reconstructed trainer, not the missing original
  training code. No claim of training correctness parity or optimized throughput.
- Timing includes forward, backward, clipping, and optimizer update, with GPU
  synchronization; excludes data loading, validation, saving, and interruptions.

Measured steps took 10.79 and 11.15 seconds: **186.64 tokens/second** combined.
At that rate, 20 billion additional tokens take **1,240 continuous days, or about
3.4 years**. Short benchmarking does not establish sustained thermal performance.
Different batching, kernels, MLX, and training recipes may change throughput;
this is a projection of the measured path, not a hardware upper bound.
Raw evidence: `diagnostics/training_cost_mps.json`.

For other hardware, use `days = 20,000,000,000 / (tokens_per_second * 86,400)`:

| Sustained training throughput | Continuous time for 20B |
| ---: | ---: |
| 4,000 tokens/s | 57.9 days |
| 8,000 tokens/s | 28.9 days |
| 12,000 tokens/s | 19.3 days |
| 32,000 tokens/s | 7.2 days |

These rows are scenarios, not measured H100 results. For an optimized single
H100 run at short context, weeks to months is a provisional planning scale, to
be replaced by a CUDA pilot. A rough operation count for R=16 / backprop=8 with
checkpoint recomputation is 32.7 billion linear-layer FLOPs/token, plus attention
and other operations; weight sharing saves parameter storage but repeats work.
The H100's published BF16 figure is explicitly sparsity-enhanced and must not be
used as sustained dense training throughput.
[NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/).

If original training logs are available, the same-hardware, same-recipe shortcut
is particularly useful: **20B is 10.52 times the checkpoint's 1.900544B tokens**.
Scale the original active training time by 10.52, then account for changed context
length, recurrence, evaluation, and restart/queue costs. The local probe is at 2K,
not 32K. Use most of a new 20B-token budget to improve the foundation at efficient
lengths, then run a separately measured mixed-length context-extension phase.
