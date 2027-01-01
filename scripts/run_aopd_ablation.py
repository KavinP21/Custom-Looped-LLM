#!/usr/bin/env python3
"""Controlled 3-way RL/Distillation ablation on 850M-Looped for Colab Pro+ H100/A100.

Compares three post-training objectives from the exact same starting checkpoint,
prompt stream, and compute budget:
  1. dr_grpo      : Sparse verifiable outcome RLVR (Dr. GRPO)
  2. vanilla_opd  : Symmetric reverse-KL On-Policy Self-Distillation (OPSD)
  3. aopd         : Asymmetric + Advantage-Weighted On-Policy Self-Distillation
                    (arXiv:2605.06387 + arXiv:2610.31563)

All training prompts are drawn strictly from public training splits (NuminaMath-CoT train +
MBPP train/val) and filtered with exact word-level 13-gram decontamination against held-out
GSM8K test, MATH-500, HumanEval, MBPP test, and IFEval.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prepare_posttrain_data import build_decontaminator
from training20b.formatting import encode_chat
from training20b.posttrain import (
    _extract_boxed,
    _parse_math_number,
    _sample_rollout_batch,
    _verify_code,
    _verify_math,
    load_policy_only,
    run_aopd,
    run_grpo,
)
from training20b.model import attention_context
from training20b.utils import atomic_json


def _resolve_checkpoint(ckpt_arg: str, cache_dir: Path) -> tuple[Path, Path]:
    """Accept a local .pt / model dir or a HuggingFace repo ID (e.g. kavin251/850M-Looped)."""
    local = Path(ckpt_arg)
    if local.exists():
        tok_dir = local if (local.is_dir() and (local / 'tokenizer.json').is_file()) else REPO_ROOT / 'assets/tokenizer'
        return local, tok_dir
    from huggingface_hub import snapshot_download
    dl_dir = cache_dir / ckpt_arg.replace('/', '__')
    snapshot_download(
        repo_id=ckpt_arg,
        local_dir=str(dl_dir),
        allow_patterns=['model.safetensors', 'config.json', 'tokenizer*.json', 'generation_config.json'],
    )
    tok_dir = dl_dir if (dl_dir / 'tokenizer.json').is_file() else REPO_ROOT / 'assets/tokenizer'
    return dl_dir, tok_dir


def build_aopd_dataset(output_path: Path, *, math_count: int = 400, code_count: int = 200, seed: int = 42) -> Path:
    """Build 13-gram-decontaminated verifiable prompts WITH privileged reference traces."""
    if output_path.is_file() and output_path.stat().st_size > 1024:
        print(f"[data] Reusing existing {output_path}", flush=True)
        return output_path

    from datasets import load_dataset
    decontam = build_decontaminator(load_dataset)
    rng = random.Random(seed)
    rows: list[dict] = []
    dropped = 0

    # 1. Math with verified CoT reference solution + numeric answer (NuminaMath-CoT train)
    m_added = 0
    for row in load_dataset('AI-MO/NuminaMath-CoT', split='train', streaming=True):
        if m_added >= math_count:
            break
        problem = (row.get('problem') or '').strip()
        solution = (row.get('solution') or '').strip()
        if not problem or not solution or len(problem) > 1200 or len(solution) > 2200:
            continue
        boxed = _extract_boxed(solution)
        if boxed is None or _parse_math_number(boxed) is None:
            continue
        if decontam.is_contaminated(problem, solution):
            dropped += 1
            continue
        rows.append({
            'kind': 'math',
            'prompt': problem + '\nShow your reasoning step by step and put your final answer in \\boxed{}.',
            'teacher_response': solution,
            'answer': boxed,
        })
        m_added += 1

    # 2. Coding with verified reference solution + unit tests (MBPP train/val only)
    c_added = 0
    for split_name in ('train', 'validation'):
        for row in load_dataset('google-research-datasets/mbpp', 'full', split=split_name):
            if c_added >= code_count:
                break
            desc = (row.get('text') or row.get('prompt') or '').strip()
            code = (row.get('code') or '').strip()
            tests = row.get('test_list') or []
            if not desc or not code or not tests:
                continue
            if decontam.is_contaminated(desc, code):
                dropped += 1
                continue
            test_code = '\n'.join(tests)
            prompt = f"Write a Python function to solve the following task. Return code inside a ```python block.\n\n{desc}"
            rows.append({
                'kind': 'code',
                'prompt': prompt,
                'teacher_response': f"```python\n{code}\n```",
                'test': test_code,
            })
            c_added += 1

    rng.shuffle(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + '\n')
    print(f"[data] Built {len(rows)} decontaminated AOPD prompts (math={m_added}, code={c_added}, dropped={dropped}) -> {output_path}", flush=True)
    return output_path


@torch.no_grad()
def eval_checkpoint(
    checkpoint_path: Path,
    tokenizer_path: Path,
    *,
    device: str = 'cuda',
    depths: tuple[int, ...] = (4, 8),
    gsm8k_n: int = 100,
    math500_n: int = 100,
    humaneval_n: int = 40,
    max_new_tokens: int = 384,
) -> dict:
    from datasets import load_dataset

    dev = torch.device(device)
    policy, tokenizer, _ = load_policy_only(checkpoint_path, tokenizer_path, dev, context=2048)
    policy.eval()

    gsm_rows = list(load_dataset('openai/gsm8k', 'main', split=f'test[:{gsm8k_n}]'))
    math_rows = list(load_dataset('HuggingFaceH4/MATH-500', split=f'test[:{math500_n}]'))
    he_rows = list(load_dataset('openai/openai_humaneval', split=f'test[:{humaneval_n}]'))

    results: dict[str, dict] = {}
    for depth in depths:
        # GSM8K
        gsm_hits = 0
        for i, r in enumerate(gsm_rows):
            gold = r['answer'].split('####')[-1].strip()
            msg = [{'role': 'user', 'content': r['question'] + '\nShow your reasoning step by step and put your final answer in \\boxed{}.'}]
            pids, _ = encode_chat(msg, tokenizer, generation=True)
            with attention_context(dev), torch.autocast('cuda', dtype=torch.bfloat16):
                out = _sample_rollout_batch(policy, tokenizer, pids, 1, depth, max_new_tokens, 0.0, 1.0, [100 + i], dev, kv_cache_type='bf16')
            gsm_hits += int(_verify_math(out[0][2], gold) >= 0.5)

        # MATH-500
        math_hits = 0
        for i, r in enumerate(math_rows):
            msg = [{'role': 'user', 'content': r['problem'] + '\nShow your reasoning step by step and put your final answer in \\boxed{}.'}]
            pids, _ = encode_chat(msg, tokenizer, generation=True)
            with attention_context(dev), torch.autocast('cuda', dtype=torch.bfloat16):
                out = _sample_rollout_batch(policy, tokenizer, pids, 1, depth, max_new_tokens, 0.0, 1.0, [200 + i], dev, kv_cache_type='bf16')
            math_hits += int(_verify_math(out[0][2], r['answer']) >= 0.5)

        # HumanEval
        he_hits = 0
        for i, r in enumerate(he_rows):
            msg = [{'role': 'user', 'content': f"Complete the following Python function. Return the full function inside a ```python block.\n\n```python\n{r['prompt']}\n```"}]
            pids, _ = encode_chat(msg, tokenizer, generation=True)
            with attention_context(dev), torch.autocast('cuda', dtype=torch.bfloat16):
                out = _sample_rollout_batch(policy, tokenizer, pids, 1, depth, max_new_tokens, 0.0, 1.0, [300 + i], dev, kv_cache_type='bf16')
            he_hits += int(_verify_code(out[0][2], {'test': r['test'], 'entry_point': r['entry_point']}) >= 0.5)

        results[f'R={depth}'] = {
            'gsm8k': round(100.0 * gsm_hits / max(1, len(gsm_rows)), 2),
            'math500': round(100.0 * math_hits / max(1, len(math_rows)), 2),
            'humaneval': round(100.0 * he_hits / max(1, len(he_rows)), 2),
        }

    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _read_final_entropy(metrics_file: Path) -> float | None:
    if not metrics_file.is_file():
        return None
    rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
    ents = [r['entropy'] for r in rows[-20:] if 'entropy' in r]
    return round(sum(ents) / len(ents), 4) if ents else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='kavin251/850M-Looped',
                        help='Local .pt, local HF dir, or HF repo ID (default: kavin251/850M-Looped)')
    parser.add_argument('--output', default='runs/aopd_ablation')
    parser.add_argument('--arms', nargs='+', default=['dr_grpo', 'vanilla_opd', 'aopd'],
                        choices=('dr_grpo', 'vanilla_opd', 'asymmetric_aopd', 'aopd'))
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-7)
    parser.add_argument('--teacher-depth', type=int, default=8)
    parser.add_argument('--student-depths', type=int, nargs='+', default=[4, 8])
    parser.add_argument('--eval-gsm8k', type=int, default=100)
    parser.add_argument('--eval-math500', type=int, default=100)
    parser.add_argument('--eval-humaneval', type=int, default=40)
    parser.add_argument('--skip-baseline-eval', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_path, tok_path = _resolve_checkpoint(args.checkpoint, out_root / 'hf_cache')
    dataset_path = build_aopd_dataset(out_root / 'aopd_prompts.jsonl', seed=args.seed)

    summary: dict[str, dict] = {}
    if not args.skip_baseline_eval:
        print("\n=== Evaluating Baseline ===", flush=True)
        summary['baseline'] = {
            'wall_seconds': 0.0,
            'scores': eval_checkpoint(
                ckpt_path, tok_path, depths=(4, 8),
                gsm8k_n=args.eval_gsm8k, math500_n=args.eval_math500, humaneval_n=args.eval_humaneval,
            ),
        }

    for arm in args.arms:
        arm_dir = out_root / arm
        print(f"\n=== Running Arm: {arm} ({args.steps} steps, G={args.group_size}) ===", flush=True)
        t0 = time.perf_counter()
        if arm == 'dr_grpo':
            final_ckpt = run_grpo(
                ckpt_path, dataset_path, arm_dir,
                tokenizer_path=tok_path, group_size=args.group_size, lr=args.lr,
                depths=tuple(args.student_depths), steps=args.steps, dr_grpo=True,
                kv_cache_type='int8', seed=args.seed, save_every=args.steps,
            )
            mfile = arm_dir / 'grpo_metrics.jsonl'
        else:
            final_ckpt = run_aopd(
                ckpt_path, dataset_path, arm_dir,
                tokenizer_path=tok_path, mode=arm, group_size=args.group_size, lr=args.lr,
                student_depths=tuple(args.student_depths), teacher_depth=args.teacher_depth,
                steps=args.steps, kv_cache_type='int8', seed=args.seed, save_every=args.steps,
            )
            mfile = arm_dir / f'{arm}_metrics.jsonl'
        wall_s = round(time.perf_counter() - t0, 1)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"=== Evaluating Arm: {arm} ({wall_s:.0f}s train) ===", flush=True)
        scores = eval_checkpoint(
            final_ckpt, tok_path, depths=(4, 8),
            gsm8k_n=args.eval_gsm8k, math500_n=args.eval_math500, humaneval_n=args.eval_humaneval,
        )
        summary[arm] = {
            'wall_seconds': wall_s,
            'tail_entropy': _read_final_entropy(mfile),
            'checkpoint': str(final_ckpt),
            'scores': scores,
        }
        atomic_json(out_root / 'ablation_results.json', summary)

    print("\n### 850M-Looped RL/Distillation Ablation Summary\n")
    print("| Arm | Train Time | Tail Entropy | GSM8K (R=4 / R=8) | MATH-500 (R=4 / R=8) | HumanEval (R=4 / R=8) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for arm_name, data in summary.items():
        s4 = data['scores'].get('R=4', {})
        s8 = data['scores'].get('R=8', {})
        ent = f"{data.get('tail_entropy'):.3f}" if data.get('tail_entropy') is not None else "—"
        print(
            f"| {arm_name} | {data['wall_seconds']:.0f}s | {ent} | "
            f"{s4.get('gsm8k', 0):.1f}% / {s8.get('gsm8k', 0):.1f}% | "
            f"{s4.get('math500', 0):.1f}% / {s8.get('math500', 0):.1f}% | "
            f"{s4.get('humaneval', 0):.1f}% / {s8.get('humaneval', 0):.1f}% |"
        )


if __name__ == '__main__':
    main()
