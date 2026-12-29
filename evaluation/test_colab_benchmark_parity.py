"""Automated parity test verifying FastExactEngine batched inference matches B=1 reference.

Checks:
  1. Right-padded batched MCQA (`score_continuations_batched`) at multiple depths (R=1, 4, 8)
     matches B=1 `GRPOEngine.compute_log_likelihood` across mixed sequence lengths.
  2. Right-padded batched MMLU (`score_next_token_batched`) matches B=1 `GRPOEngine.next_token_logprobs`.
  3. Left-padded batched KV-cached generation (`generate_batch_greedy` with dynamic compaction)
     matches B=1 `training20b.inference.Generator.generate` token-for-token across widely varying
     prompt lengths and early-EOS stopping.
  4. Math & GSM8K answer grading edge cases.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'evaluation'))

from colab_full_benchmark import (
    FastExactEngine,
    extract_boxed,
    extract_gsm8k_numeric,
    math_answers_equal,
)
from eval_grpo_final import GRPOEngine
from training20b.inference import Generator


def test_graders():
    assert extract_gsm8k_numeric("Step 1... #### 1,234.50") == "1234.5"
    assert extract_gsm8k_numeric("No marker, answer is -42.") == "-42"
    assert extract_boxed("Therefore the answer is \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert math_answers_equal("\\dfrac{1}{2}", "0.5")
    assert math_answers_equal("42.", "42")
    assert math_answers_equal("2\\sqrt{3}", "2 \\sqrt{3}")
    assert not math_answers_equal("1/2", "1/3")
    assert not math_answers_equal("42", "43")
    print("[PASS] Grader unit tests (GSM8K & MATH-500)", flush=True)


def run_parity(device: str, dtype_override: str | None = None):
    ckpt = REPO_ROOT / 'checkpoints' / 'grpo_final.pt'
    tok = REPO_ROOT / 'assets' / 'tokenizer'

    print(f"\n[Parity] Testing on device={device}, dtype_override={dtype_override}...", flush=True)
    fast = FastExactEngine(ckpt, tok, device=device, context=2048, dtype_override=dtype_override)
    ref_gen = Generator(str(ckpt), tokenizer_path=str(tok), device=device, context=2048)
    # Use ref_gen inside a lightweight GRPOEngine-like wrapper to avoid loading checkpoint 3 times
    ref_eng = object.__new__(GRPOEngine)
    ref_eng.device = device
    ref_eng.gen = ref_gen
    ref_eng.model = ref_gen.model
    ref_eng.tokenizer = ref_gen.tokenizer

    if dtype_override == 'float32':
        ref_eng.model.to(torch.float32)
        ref_eng.model.set_rope(2048, 1.0)

    # ------------------------------------------------------------------
    # 1. Right-padded MCQA parity across mixed sequence lengths & depths
    # ------------------------------------------------------------------
    pairs = [
        ("Question: What color is the sky?\nAnswer:", " Blue"),
        ("Question: Which planet in our solar system is known for having prominent rings made mostly of ice particles and rocky debris?\nAnswer:", " Saturn"),
        ("Question: 2 + 2?\nAnswer:", " Four"),
        ("Question: Water boils at what temperature at standard atmospheric pressure (1 atm) in degrees Celsius?\nAnswer:", " 100 degrees Celsius"),
    ]
    enc_pairs = [
        (fast.tokenizer.encode(ctx), fast.tokenizer.encode(cont, add_special_tokens=False))
        for ctx, cont in pairs
    ]

    batched_mc = fast.score_continuations_batched(enc_pairs, depths=(1, 4, 8), max_batch_tokens=4096, max_batch_size=4)
    tol = 1e-3 if fast.dtype == torch.float32 else 0.15
    max_diff = 0.0
    for d in (1, 4, 8):
        for i, (ctx_ids, cont_ids) in enumerate(enc_pairs):
            ctx_t = torch.tensor([ctx_ids], device=device)
            cont_t = torch.tensor([cont_ids], device=device)
            ref_sum, ref_mean = ref_eng.compute_log_likelihood(ctx_t, cont_t, num_steps=d)
            got_sum, got_mean = batched_mc[d][i]
            diff = max(abs(ref_sum - got_sum), abs(ref_mean - got_mean))
            max_diff = max(max_diff, diff)
            assert diff <= tol, f"MCQA parity mismatch at R={d}, i={i}: ref=({ref_sum:.5f},{ref_mean:.5f}) vs got=({got_sum:.5f},{got_mean:.5f})"
    print(f"[PASS] Batched MCQA multi-depth parity (R=1,4,8) | max_abs_diff={max_diff:.6f} <= {tol}", flush=True)

    # ------------------------------------------------------------------
    # 2. Right-padded MMLU next-token logprobs parity
    # ------------------------------------------------------------------
    cand_ids = [fast.tokenizer.encode(f" {l}", add_special_tokens=False)[-1] for l in ('A', 'B', 'C', 'D')]
    mmlu_prompts = [
        "Question: Capital of France?\nA. Berlin\nB. Paris\nC. Rome\nD. Madrid\nAnswer:",
        "The following is a chemistry question.\n\nWhich element has atomic number 6 and forms the backbone of all known organic molecules on Earth?\nA. Nitrogen\nB. Oxygen\nC. Carbon\nD. Hydrogen\nAnswer:",
        "2+2=?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer:",
    ]
    mmlu_enc = [fast.tokenizer.encode(p, add_special_tokens=False) for p in mmlu_prompts]
    batched_nt = fast.score_next_token_batched(mmlu_enc, cand_ids, depth=8, max_batch_tokens=4096, max_batch_size=4)
    max_nt_diff = 0.0
    for i, seq in enumerate(mmlu_enc):
        ref_lp = ref_eng.next_token_logprobs(torch.tensor([seq], device=device), cand_ids, num_steps=8)
        got_lp = batched_nt[i]
        diff = max(abs(a - b) for a, b in zip(ref_lp, got_lp))
        max_nt_diff = max(max_nt_diff, diff)
        assert diff <= tol, f"MMLU parity mismatch i={i}: ref={ref_lp} vs got={got_lp}"
        assert max(range(4), key=lambda j: ref_lp[j]) == max(range(4), key=lambda j: got_lp[j])
    print(f"[PASS] Batched MMLU next-token parity | max_abs_diff={max_nt_diff:.6f} <= {tol}", flush=True)

    # ------------------------------------------------------------------
    # 3. Left-padded KV-cached generation + compaction vs B=1 Generator
    # ------------------------------------------------------------------
    # Deliberately vary prompt lengths AND expected completion lengths (so short one stops early & triggers compaction!)
    gen_prompts = [
        "What is 2 plus 2? Reply with only the number.",
        "Reply with exactly this word and nothing else: lantern",
        "Janet has 3 apples and buys 5 more apples at the store, then gives 2 apples to her friend. How many apples does she have now? Explain your reasoning briefly, then write the final numeric answer after ####.",
        "Write a Python function `def add(a, b):` that returns the sum of two numbers. Return only the function in a Python code block.",
    ]
    gen_enc = [fast.encode_chat_prompt(p) for p in gen_prompts]
    print(f"  Prompt token lengths: {[len(x) for x in gen_enc]}", flush=True)

    batched_gen = fast.generate_batch_greedy(gen_enc, depth=8, max_new_tokens=32, seed=42, compact=True)
    exact_matches = 0
    for i, prompt in enumerate(gen_prompts):
        ref_res = ref_gen.generate([{'role': 'user', 'content': prompt}], depth=8, max_new_tokens=32, temperature=0.0, seed=42)
        got_text = batched_gen[i]['text']
        ref_text = ref_res['text']
        same = (got_text == ref_text)
        if same:
            exact_matches += 1
        print(f"  Prompt {i} (len={len(gen_enc[i])}): exact_match={same} | got={got_text[:70]!r} | ref={ref_text[:70]!r}", flush=True)
        if fast.dtype == torch.float32:
            assert same, f"Generation mismatch in fp32 on prompt {i}!\nGOT: {got_text!r}\nREF: {ref_text!r}"

    assert exact_matches == len(gen_prompts), f"Only {exact_matches}/{len(gen_prompts)} prompts matched B=1 exactly!"
    print(f"[PASS] Batched left-padded KV generation + compaction: {exact_matches}/{len(gen_prompts)} 100% TOKEN-EXACT!", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--dtype', default=None, choices=[None, 'float32', 'bfloat16'])
    args = parser.parse_args()
    test_graders()
    run_parity(args.device, args.dtype)
