# Recurrent-Depth 850M chat harness

Local terminal and browser interfaces for the experimental recurrent model.
The current checkpoint does not reliably follow instructions. See
[docs/MODEL_AUDIT.md](../docs/MODEL_AUDIT.md) for measured failures and the training plan.

## Run

```bash
.venv/bin/python chat/chat.py
.venv/bin/python chat/chat.py --web
```

The browser interface serves `http://127.0.0.1:7860`. Restart an already-running
server to load code changes, then start a new conversation.

## Runtime behavior

- Context is capped at **2,048 tokens**, matching the base checkpoint's training
  configuration. The old 32K Dynamic NTK claim was not validated. A larger RoPE
  table does not establish usable long-context capability.
- Default recurrence is **R=5**, matching the supplied fast SFT recipe. This is
  a conservative starting setting, not a measured quality optimum. R=4, 8, and
  16 remain available; auto uses an uncalibrated keyword heuristic.
- KV caches retain token history at every recurrent iteration. This is cached
  conversation context, not online learning or persistent memory after reset.
- Cached multi-token chunks use a position-offset causal mask. Seeded initial
  recurrent states are stable across full prefills and incremental decoding.
- RoPE tables stay float32, and equal input/output embedding weights share
  storage. The supplied model's parameter values are not changed.
- Generation reserves room for the assistant terminator. When no room remains,
  reset the conversation or shorten the prompt. History is not silently removed.
- Chat sampling allows repeated token sequences by default, including repeated code syntax. The Python session API accepts `no_repeat_ngram_size` for an explicit hard blocker. Repetition penalties still apply.
- Prefill projects only the final position into vocabulary logits.
- MPS timing synchronizes GPU work. Throughput depends on depth and context;
  effective layer count is not a capability score.

## Terminal commands

| Command | Action |
| --- | --- |
| `/reset` | Start a new conversation |
| `/depth 4\|5\|8\|16\|auto` | Set recurrent depth |
| `/temp 0.0` | Use deterministic token selection (penalties still apply) |
| `/min_p 0.05` | Set sampling threshold |
| `/max_tokens 256` | Set requested response length |
| `/stats` | Show conversation statistics |
| `/exit` | Exit |

## Verification

```bash
# Fast numerical and session regressions; no checkpoint needed
./.venv/bin/python -m unittest test_chat_correctness -v

# Actual checkpoint behavior, including corrections and topic changes
./.venv/bin/python evaluate_chat_quality.py --depths 5 16

# Existing backend and HTTP-handler smoke checks; loads the model
./.venv/bin/python test_harness.py
```

The behavioral probes report failures rather than treating token generation as
instruction-following success. They are development probes, not held-out quality
benchmarks. Use `chat/chat.py` for the maintained interactive path.
