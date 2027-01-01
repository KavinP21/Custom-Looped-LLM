#!/usr/bin/env python3
"""Controlled RL / OPD / AOPD ablation on 850M-Looped (tuned for Colab G4 96GB / A100 / H100).

Compares four paper-faithful post-training objectives from the exact same starting checkpoint,
prompt stream, and matched optimizer-update budget:
  1. dr_grpo         : Centered verifiable RLVR (Dr. GRPO, leave-one-out baseline)
  2. vanilla_opd     : Pure sampled-token reverse-KL OPD (no terminal reward, no ref KL)
  3. asymmetric_aopd : Asymmetric OPD (arXiv:2605.06387 eq. 6-10: teacher-preference routing,
                       published top-K=32 localized forward KL without biased renormalization)
  4. advantage_aopd  : Advantage-Based OPD (arXiv:2610.31563 eq. 3.5-3.8: leave-one-out
                       centered reward with matched c=4 truncation across both terms)

Defaults to math-only (`--domain math`) so no untrusted LLM-generated Python executes on a
Google-Drive-mounted Colab runtime, and uses fixed depth (`R=8 -> R=8`) by default so objective
differences are isolated from cross-depth transfer (pass `--student-depths 4 8` for Stage D).
"""
from __future__ import annotations

import argparse
import ast
import copy
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.colab_full_benchmark import FastExactEngine
from prepare_posttrain_data import build_decontaminator
from training20b.formatting import encode_chat
from training20b.model import attention_context
from training20b.posttrain import (
    _extract_boxed,
    _parse_math_number,
    _resolve_checkpoint_mode,
    _sample_multi_prompt_batch,
    _sample_rollout_batch,
    _supervised_hidden,
    _verify_code,
    _verify_math,
    load_policy_only,
    run_aopd,
    run_grpo,
)
from training20b.utils import atomic_json, sha256_file


def _resolve_checkpoint_and_tokenizer(
    ckpt_arg: str,
    tokenizer_arg: str | None,
    cache_dir: Path,
    *,
    revision: str | None = None,
) -> tuple[Path, Path, dict]:
    """Resolve checkpoint & tokenizer deterministically without relying on untracked assets/."""
    prov: dict[str, str | None] = {'checkpoint_arg': ckpt_arg, 'hf_revision': revision}
    local = Path(ckpt_arg)
    if local.exists():
        ckpt_path = local.resolve()
        candidates = []
        if tokenizer_arg:
            candidates.append(Path(tokenizer_arg))
        if ckpt_path.is_dir():
            candidates.append(ckpt_path)
        else:
            candidates.append(ckpt_path.parent)
        candidates.append(REPO_ROOT / 'assets/tokenizer')
        tok_path = next((c.resolve() for c in candidates if (c / 'tokenizer.json').is_file()), None)
        if tok_path is None:
            raise FileNotFoundError(
                'Could not locate tokenizer.json; pass --tokenizer explicitly or download kavin251/850M-Looped.'
            )
        if ckpt_path.is_file():
            prov['checkpoint_sha256'] = sha256_file(ckpt_path)
        elif (ckpt_path / 'model.safetensors').is_file():
            prov['checkpoint_sha256'] = sha256_file(ckpt_path / 'model.safetensors')
        return ckpt_path, tok_path, prov

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(ckpt_arg, revision=revision)
    pinned_rev = info.sha
    prov['hf_revision'] = pinned_rev

    dl_dir = cache_dir / f"{ckpt_arg.replace('/', '__')}_{pinned_rev[:12]}"
    snapshot_download(
        repo_id=ckpt_arg,
        revision=pinned_rev,
        local_dir=str(dl_dir),
        allow_patterns=['model.safetensors', 'config.json', 'tokenizer*.json', 'generation_config.json'],
    )
    tok_path = Path(tokenizer_arg).resolve() if tokenizer_arg else dl_dir.resolve()
    if not (tok_path / 'tokenizer.json').is_file():
        raise FileNotFoundError(f'Missing tokenizer.json in {tok_path}')
    if (dl_dir / 'model.safetensors').is_file():
        prov['checkpoint_sha256'] = sha256_file(dl_dir / 'model.safetensors')
    return dl_dir.resolve(), tok_path, prov


def _extract_mbpp_signature(code: str, tests: list[str] | None = None) -> str | None:
    """AST-based top-level signature builder (never picks class methods or leaks inline bodies)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    top_funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not top_funcs:
        return None
    test_blob = '\n'.join(tests or [])
    chosen = None
    for fn in top_funcs:
        if re.search(rf'\b{re.escape(fn.name)}\s*\(', test_blob):
            chosen = fn
            break
    if chosen is None:
        chosen = top_funcs[-1]
    args_src = ast.unparse(chosen.args)
    ret_src = f' -> {ast.unparse(chosen.returns)}' if chosen.returns is not None else ''
    return f'def {chosen.name}({args_src}){ret_src}:'


def build_aopd_dataset(
    output_dir: Path,
    *,
    domain: str = 'math',
    math_count: int = 1200,
    code_count: int = 250,
    stream_pool: int = 25000,
    seed: int = 42,
    strict_decontam: bool = True,
) -> tuple[Path, dict]:
    """Build reservoir-sampled, fail-closed decontaminated verifiable prompts with reference traces."""
    cfg_sig = {
        'domain': domain,
        'math_count': math_count,
        'code_count': code_count,
        'stream_pool': stream_pool,
        'seed': seed,
        'strict_decontam': strict_decontam,
        'schema_version': 3,
    }
    data_path = output_dir / 'aopd_prompts.jsonl'
    manifest_path = output_dir / 'dataset_manifest.json'
    if data_path.is_file() and manifest_path.is_file():
        prev = json.loads(manifest_path.read_text())
        if prev.get('config') == cfg_sig and prev.get('sha256') == sha256_file(data_path):
            print(f'[data] Verified existing dataset manifest ({prev["counts"]}) -> {data_path}', flush=True)
            return data_path, prev

    from datasets import load_dataset

    decontam = build_decontaminator(load_dataset, strict=strict_decontam)
    rng = random.Random(seed)
    rows: list[dict] = []
    dropped = 0
    seen_hashes: set[bytes] = set()

    # 1. Reservoir-sampled math from project-numina/NuminaMath-CoT (strict numeric gold answers).
    math_reservoir: list[dict] = []
    seen_valid_math = 0
    try:
        numina = load_dataset('project-numina/NuminaMath-CoT', split='train', streaming=True)
        math_source_repo = 'project-numina/NuminaMath-CoT'
    except Exception:
        numina = load_dataset('AI-MO/NuminaMath-CoT', split='train', streaming=True)
        math_source_repo = 'AI-MO/NuminaMath-CoT'

    for idx, row in enumerate(numina):
        if idx >= stream_pool:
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
        ph = hashlib.blake2b(problem.lower().encode('utf-8'), digest_size=8).digest()
        if ph in seen_hashes:
            continue
        seen_hashes.add(ph)

        item = {
            'id': f'numina_{idx}',
            'source': row.get('source', 'numina'),
            'kind': 'math',
            'prompt': problem + '\nShow your reasoning step by step and put your final answer in \\boxed{}.',
            'teacher_response': solution,
            'answer': boxed,
        }
        seen_valid_math += 1
        if len(math_reservoir) < math_count:
            math_reservoir.append(item)
        else:
            j = rng.randrange(seen_valid_math)
            if j < math_count:
                math_reservoir[j] = item
    rows.extend(math_reservoir)

    # 2. Optional coding prompts (MBPP train/val with explicit signature + verified reference code).
    code_added = 0
    if domain == 'math+code':
        mbpp_candidates: list[dict] = []
        for split_name in ('train', 'validation'):
            for row in load_dataset('google-research-datasets/mbpp', 'full', split=split_name):
                desc = (row.get('text') or row.get('prompt') or '').strip()
                code = (row.get('code') or '').strip()
                setup = (row.get('test_setup_code') or '').strip()
                tests = row.get('test_list') or []
                if not desc or not code or not tests:
                    continue
                sig = _extract_mbpp_signature(code, tests)
                if sig is None:
                    continue
                if decontam.is_contaminated(desc, code):
                    dropped += 1
                    continue
                test_code = '\n'.join(tests)
                cand = {
                    'id': f'mbpp_{split_name}_{row.get("task_id", len(mbpp_candidates))}',
                    'kind': 'code',
                    'prompt': (
                        f'Write a Python function with signature `{sig}` to solve the following task. '
                        f'Return only the implementation inside a ```python block.\n\n{desc}'
                        + (f'\n\nSetup code available at test time:\n```python\n{setup}\n```' if setup else '')
                    ),
                    'teacher_response': f'```python\n{code}\n```',
                    'test': test_code,
                    'test_setup_code': setup,
                }
                # Only keep rows whose reference solution actually passes all tests.
                if _verify_code(cand['teacher_response'], cand) >= 0.5:
                    mbpp_candidates.append(cand)
        rng.shuffle(mbpp_candidates)
        kept_code = mbpp_candidates[:code_count]
        code_added = len(kept_code)
        rows.extend(kept_code)

    rng.shuffle(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_path.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + '\n')
    os.replace(tmp, data_path)

    manifest = {
        'config': cfg_sig,
        'math_source_repo': math_source_repo,
        'decontam_suites': decontam.indexed_suites,
        'contaminated_dropped': dropped,
        'counts': {'total': len(rows), 'math': len(math_reservoir), 'code': code_added},
        'sha256': sha256_file(data_path),
    }
    atomic_json(manifest_path, manifest)
    print(f'[data] Built {len(rows)} decontaminated prompts ({manifest["counts"]}, dropped={dropped}) -> {data_path}', flush=True)
    return data_path, manifest


def _wrap_fast_engine(model, tokenizer, *, device: str, context: int = 2048, dtype: torch.dtype = torch.bfloat16):
    """Attach the proven length-bucketed masked FastExactEngine to an existing model."""
    ev = FastExactEngine.__new__(FastExactEngine)
    ev.device = torch.device(device)
    ev.dtype = dtype
    ev.context = context
    ev.model = model
    ev.tokenizer = tokenizer
    ev._encode_chat = encode_chat
    ev.stop_tokens = {0, 1, 2}
    return ev


def _generate_chat_all_raw(
    evaluator: FastExactEngine,
    user_prompts: list[str],
    *,
    depth: int,
    max_new_tokens: int,
    batch_size: int,
    seed: int,
    strip_output: bool = True,
) -> list[str]:
    """Length-sorted batched greedy generation preserving leading indentation when strip_output=False."""
    n = len(user_prompts)
    encoded = [evaluator.encode_chat_prompt(p) for p in user_prompts]
    max_prompt_len = evaluator.context - max_new_tokens
    for i, ids in enumerate(encoded):
        if len(ids) > max_prompt_len:
            encoded[i] = ids[:max_prompt_len]
    order = sorted(range(n), key=lambda i: len(encoded[i]))
    outputs: list[str] = [''] * n
    for start in range(0, n, batch_size):
        chunk_idx = order[start:start + batch_size]
        chunk_ids = [encoded[i] for i in chunk_idx]
        res_list = evaluator.generate_batch_greedy(
            chunk_ids, depth=depth, max_new_tokens=max_new_tokens, seed=seed, compact=True,
        )
        for idx, res in zip(chunk_idx, res_list):
            outputs[idx] = res['text'].strip() if strip_output else res['text'].rstrip()
    return outputs


def eval_model_batched(
    model,
    tokenizer,
    *,
    device: str = 'cuda',
    context: int = 2048,
    eval_dtype: torch.dtype | None = None,
    depths: tuple[int, ...] = (8,),
    domain: str = 'math',
    gsm8k_n: int = 250,
    math500_n: int = 500,
    humaneval_n: int = 164,
    max_new_tokens: int = 512,
    batch_size: int = 32,
    predictions_dir: Path | None = None,
    tag: str = 'model',
) -> tuple[dict, dict[str, dict[str, list[int]]]]:
    """Exact batched greedy evaluation without mutating master FP32 weights or RoPE buffers."""
    from datasets import load_dataset

    dev = torch.device(device)
    orig_dtype = model.embedding.weight.dtype
    target_dtype = eval_dtype if eval_dtype is not None else (torch.bfloat16 if dev.type == 'cuda' else torch.float32)

    # Never cast an FP32 master model in place; evaluate on a separate copy when dtypes differ.
    owns_copy = (orig_dtype != target_dtype)
    if owns_copy:
        eval_model = copy.deepcopy(model).to(device=dev, dtype=target_dtype)
    else:
        eval_model = model
    was_training = eval_model.training
    eval_model.eval()

    # Preserve loaded rope_factor cleanly outside inference_mode (avoids 8K block_size=8192/8192 bug
    # and avoids attaching inference-mode tensors to a model that might continue training).
    saved_rope_factor = float(getattr(eval_model, 'rope_factor', 1.0))
    saved_block_size = int(eval_model.config.block_size)
    eval_model.set_rope(context, saved_rope_factor)
    evaluator = _wrap_fast_engine(eval_model, tokenizer, device=device, context=context, dtype=target_dtype)

    gsm_rows = list(load_dataset('openai/gsm8k', 'main', split=f'test[:{gsm8k_n}]')) if gsm8k_n > 0 else []
    math_rows = list(load_dataset('HuggingFaceH4/MATH-500', split=f'test[:{math500_n}]')) if math500_n > 0 else []
    he_rows = list(load_dataset('openai/openai_humaneval', split=f'test[:{humaneval_n}]')) if (domain == 'math+code' and humaneval_n > 0) else []

    if predictions_dir is not None:
        predictions_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    per_item_correct: dict[str, dict[str, list[int]]] = {}

    try:
        with torch.no_grad():
            for depth in depths:
                dkey = f'R={depth}'
                results[dkey] = {}
                per_item_correct[dkey] = {}

                if gsm_rows:
                    prompts = [r['question'] + '\nShow your reasoning step by step and put your final answer in \\boxed{}.' for r in gsm_rows]
                    outs = _generate_chat_all_raw(evaluator, prompts, depth=depth, max_new_tokens=max_new_tokens, batch_size=batch_size, seed=42, strip_output=True)
                    hits = []
                    log_rows = []
                    for idx, (r, out) in enumerate(zip(gsm_rows, outs)):
                        gold = r['answer'].split('####')[-1].strip()
                        ok = int(_verify_math(out, gold) >= 0.5)
                        hits.append(ok)
                        log_rows.append({'id': idx, 'gold': gold, 'correct': ok, 'output': out})
                    results[dkey]['gsm8k'] = round(100.0 * sum(hits) / len(hits), 2)
                    per_item_correct[dkey]['gsm8k'] = hits
                    if predictions_dir is not None:
                        (predictions_dir / f'{tag}_gsm8k_{dkey}.jsonl').write_text('\n'.join(json.dumps(x) for x in log_rows) + '\n')

                if math_rows:
                    prompts = [r['problem'] + '\nShow your reasoning step by step and put your final answer in \\boxed{}.' for r in math_rows]
                    outs = _generate_chat_all_raw(evaluator, prompts, depth=depth, max_new_tokens=max_new_tokens, batch_size=batch_size, seed=42, strip_output=True)
                    hits = []
                    log_rows = []
                    for idx, (r, out) in enumerate(zip(math_rows, outs)):
                        ok = int(_verify_math(out, r['answer']) >= 0.5)
                        hits.append(ok)
                        log_rows.append({'id': r.get('unique_id', idx), 'gold': r['answer'], 'correct': ok, 'output': out})
                    results[dkey]['math500'] = round(100.0 * sum(hits) / len(hits), 2)
                    per_item_correct[dkey]['math500'] = hits
                    if predictions_dir is not None:
                        (predictions_dir / f'{tag}_math500_{dkey}.jsonl').write_text('\n'.join(json.dumps(x) for x in log_rows) + '\n')

                if he_rows:
                    prompts = [
                        f"Complete the following Python function. Return the full function inside a ```python block.\n\n```python\n{r['prompt']}\n```"
                        for r in he_rows
                    ]
                    outs = _generate_chat_all_raw(evaluator, prompts, depth=depth, max_new_tokens=min(384, max_new_tokens), batch_size=batch_size, seed=42, strip_output=False)
                    hits = []
                    log_rows = []
                    for r, out in zip(he_rows, outs):
                        ok = int(_verify_code(out, {'prompt_code': r['prompt'], 'test': r['test'], 'entry_point': r['entry_point']}) >= 0.5)
                        hits.append(ok)
                        log_rows.append({'task_id': r['task_id'], 'correct': ok, 'output': out})
                    results[dkey]['humaneval'] = round(100.0 * sum(hits) / len(hits), 2)
                    per_item_correct[dkey]['humaneval'] = hits
                    if predictions_dir is not None:
                        (predictions_dir / f'{tag}_humaneval_{dkey}.jsonl').write_text('\n'.join(json.dumps(x) for x in log_rows) + '\n')
    finally:
        if owns_copy:
            del eval_model
        else:
            if saved_block_size != int(eval_model.config.block_size):
                eval_model.set_rope(saved_block_size, saved_rope_factor)
            if was_training:
                eval_model.train()
    return results, per_item_correct


def _exact_mcnemar_p(base_hits: list[int], arm_hits: list[int]) -> float:
    """Overflow-safe two-sided exact binomial McNemar p-value using log-gamma."""
    if len(base_hits) != len(arm_hits):
        raise ValueError(f'Mismatched paired prediction lengths: {len(base_hits)} vs {len(arm_hits)}')
    b = sum(1 for x, y in zip(base_hits, arm_hits) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(base_hits, arm_hits) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_n_fact = math.lgamma(n + 1)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m_log = max(log_terms)
    tail = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def qualify_gpu_runtime(
    ckpt_path: Path,
    tok_path: Path,
    *,
    depth: int = 8,
    checkpoint_mode: str = 'auto',
    max_replay_tol: float = 0.60,
    max_mean_replay_tol: float = 0.05,
) -> dict:
    """Qualify actual enhanced 850M-Looped checkpoint on Colab A100 / G4 / H100.

    Tests heterogeneous-length multi-prompt batched rollout generation against B=1
    Flash SDPA training replay, verifies finite gradients under the active checkpoint_mode,
    and exercises masked batched evaluation.
    """
    from training20b.posttrain import _assert_zero_dropout, _deterministic_state

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cap = torch.cuda.get_device_capability(0) if dev.type == 'cuda' else (0, 0)
    gpu_name = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if dev.type == 'cuda' else False
    if dev.type == 'cuda':
        if not bf16_ok:
            raise RuntimeError(f'GPU {gpu_name} does not support native BF16 required by this ablation')
        torch.cuda.reset_peak_memory_stats()

    policy, tok, _ = load_policy_only(ckpt_path, tok_path, dev, context=2048)
    _assert_zero_dropout(policy)
    eff_ckpt_mode = _resolve_checkpoint_mode(checkpoint_mode, dev, 2048)
    policy.configure_runtime(eff_ckpt_mode, False)
    policy.eval()

    # Heterogeneous prompt lengths explicitly exercise left-padding masks + multi-prompt batching.
    p1, _ = encode_chat([{'role': 'user', 'content': 'What is 17 * 23?'}], tok, generation=True)
    p2, _ = encode_chat([{'role': 'user', 'content': 'Solve 3x + 7 = 28 step by step and put your final answer in \\boxed{}.'}], tok, generation=True)
    r_seeds = [[42, 43], [142, 143]]
    t_seeds = [[542, 543], [642, 643]]
    with (torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else torch.no_grad()):
        grouped = _sample_multi_prompt_batch(
            policy, tok, [p1, p2], 2, depth, 32, 1.0, 1.0, r_seeds, dev,
            aligned_tail_seeds_per_prompt=t_seeds,
        )

    policy.train()
    max_replay = 0.0
    mean_diffs = []
    grad_finite = True
    for prompt_ids, p_out, p_tseeds in zip([p1, p2], grouped, t_seeds):
        for (gen_ids, r_seed, _, old_lps), t_seed in zip(p_out, p_tseeds):
            if not gen_ids:
                continue
            full = prompt_ids + gen_ids
            lbl = [-100] * len(prompt_ids) + gen_ids
            s_state = _deterministic_state(
                policy, len(full), policy.config.d_model, dev, policy.embedding.weight.dtype, r_seed,
                aligned_tail_len=len(gen_ids) + 1, tail_seed=t_seed,
            )
            with attention_context(dev):
                with (torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else torch.enable_grad()):
                    h_sup, y_sup = _supervised_hidden(policy, torch.tensor([full], device=dev), torch.tensor([lbl], device=dev), depth=depth, initial_state=s_state)
                    logits = torch.nn.functional.linear(h_sup, policy.lm_head.weight).float()
                    lp = torch.nn.functional.log_softmax(logits, dim=-1).gather(-1, y_sup.unsqueeze(-1)).squeeze(-1)
                    loss = -lp.mean()
                loss.backward()
            if not math.isfinite(float(loss.detach().item())):
                grad_finite = False
            for p in policy.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    grad_finite = False
                    break
            abs_diff = (lp.detach() - torch.tensor(old_lps, device=dev)).abs()
            mean_diffs.append(float(abs_diff.mean().item()))
            max_replay = max(max_replay, float(abs_diff.max().item()))
            policy.zero_grad(set_to_none=True)

    mean_replay = (sum(mean_diffs) / len(mean_diffs)) if mean_diffs else 0.0
    if not grad_finite:
        raise RuntimeError('Qualification failed: nonfinite loss or gradient during Flash SDPA backward')
    if mean_replay > max_mean_replay_tol:
        raise RuntimeError(f'Qualification failed: multi-prompt rollout-vs-training mean replay diff {mean_replay:.4f} > {max_mean_replay_tol}')
    if max_replay > max_replay_tol:
        raise RuntimeError(f'Qualification failed: multi-prompt rollout-vs-training max replay diff {max_replay:.4f} > {max_replay_tol}')

    eval_copy = copy.deepcopy(policy).to(device=dev, dtype=torch.bfloat16 if dev.type == 'cuda' else torch.float32).eval()
    eval_copy.set_rope(2048, float(getattr(eval_copy, 'rope_factor', 1.0)))
    ev = _wrap_fast_engine(eval_copy, tok, device=str(dev), context=2048, dtype=eval_copy.embedding.weight.dtype)
    with torch.no_grad():
        outs = _generate_chat_all_raw(ev, ['Hi', 'Solve 2x + 5 = 19 step by step.'], depth=depth, max_new_tokens=8, batch_size=2, seed=42)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if dev.type == 'cuda' else 0.0
    del eval_copy, policy
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    info = {
        'gpu': gpu_name,
        'compute_capability': f'{cap[0]}.{cap[1]}',
        'bf16_supported': bf16_ok,
        'checkpoint_mode': eff_ckpt_mode,
        'depth': depth,
        'mean_replay_diff': round(mean_replay, 6),
        'max_replay_diff': round(max_replay, 6),
        'grad_finite': grad_finite,
        'masked_batched_eval_ok': len(outs) == 2,
        'peak_cuda_gib': peak_gib,
    }
    print(f'[qualify] {json.dumps(info)}', flush=True)
    return info


def _read_arm_diagnostics(metrics_file: Path) -> dict:
    if not metrics_file.is_file():
        return {}
    rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
    active = [r for r in rows if not r.get('skipped')]
    ents = [r['entropy'] for r in active[-20:] if 'entropy' in r]
    replays = [r['max_replay_diff'] for r in active if 'max_replay_diff' in r]
    mean_replays = [r['mean_replay_diff'] for r in active if 'mean_replay_diff' in r]
    return {
        'updates': active[-1].get('update', len(active)) if active else 0,
        'attempted_groups': rows[-1].get('attempted_group', len(rows)) if rows else 0,
        'tail_entropy': round(sum(ents) / len(ents), 4) if ents else None,
        'mean_replay_diff': round(sum(mean_replays) / len(mean_replays), 6) if mean_replays else None,
        'max_replay_diff': round(max(replays), 6) if replays else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='kavin251/850M-Looped',
                        help='Local .pt, local HF dir, or HF repo ID (default: kavin251/850M-Looped)')
    parser.add_argument('--tokenizer', default=None, help='Optional explicit tokenizer directory')
    parser.add_argument('--hf-revision', default=None, help='Optional pinned HF commit SHA')
    parser.add_argument('--output', default='runs/aopd_ablation')
    parser.add_argument('--domain', choices=('math', 'math+code'), default='math',
                        help='Default math-only avoids executing untrusted generated code on Colab Drive')
    parser.add_argument('--arms', nargs='+', default=['dr_grpo', 'vanilla_opd', 'asymmetric_aopd', 'advantage_aopd'],
                        choices=('dr_grpo', 'vanilla_opd', 'asymmetric_aopd', 'advantage_aopd', 'rl_opd'))
    parser.add_argument('--teacher-mode', choices=('current', 'frozen'), default='current')
    parser.add_argument('--steps', type=int, default=100, help='Target optimizer updates (or groups if --budget-mode groups)')
    parser.add_argument('--budget-mode', choices=('updates', 'groups'), default='updates')
    parser.add_argument('--grad-accum-prompts', type=int, default=4)
    parser.add_argument('--rollout-batch-prompts', type=int, default=None,
                        help='Prompts rolled out in parallel per GPU pass (default: grad_accum_prompts; 4-8 ideal on A100 80GB)')
    parser.add_argument('--checkpoint-mode', choices=('auto', 'none', 'core'), default='auto',
                        help='auto disables core activation checkpointing on >=60 GiB GPUs (A100 80GB/G4/H100)')
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--kl-coef', type=float, default=0.0)
    parser.add_argument('--topk-support', type=int, default=32)
    parser.add_argument('--importance-cap', type=float, default=4.0)
    parser.add_argument('--teacher-depth', type=int, default=8)
    parser.add_argument('--student-depths', type=int, nargs='+', default=[8])
    parser.add_argument('--eval-depths', type=int, nargs='+', default=None,
                        help='Depths to evaluate (defaults to sorted unique student_depths + teacher_depth)')
    parser.add_argument('--eval-batch-size', type=int, default=32, help='32 fits easily on Colab G4 96GB')
    parser.add_argument('--eval-gsm8k', type=int, default=250)
    parser.add_argument('--eval-math500', type=int, default=500)
    parser.add_argument('--eval-humaneval', type=int, default=164)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--max-replay-tol', type=float, default=1.0,
                        help='Max single-token BF16 rollout-vs-training log-prob tolerance (default: 1.0)')
    parser.add_argument('--max-mean-replay-tol', type=float, default=0.05,
                        help='Mean rollout-vs-training log-prob tolerance catching systematic drift (default: 0.05)')
    parser.add_argument('--eval-fp32-and-bf16', action='store_true',
                        help='Also evaluate true FP32 master policy (unmodified) before reloading BF16 export')
    parser.add_argument('--qualify-only', action='store_true',
                        help='Run enhanced-model G4/CUDA qualification (replay parity, Flash backward, masked eval) and exit')
    parser.add_argument('--resume', action='store_true',
                        help='Resume an interrupted run: reuse saved baseline & any completed arms with valid predictions')
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow writing into an existing non-empty run directory')
    parser.add_argument('--skip-baseline-eval', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.output)
    has_prior_artifacts = out_root.exists() and (
        (out_root / 'ablation_results.json').is_file()
        or any(out_root.glob('*/*_metrics.jsonl'))
    )
    if has_prior_artifacts and not args.overwrite and not args.resume and not args.qualify_only:
        raise FileExistsError(
            f'{out_root} already contains run artifacts; use a fresh --output directory or pass --resume / --overwrite.'
        )
    out_root.mkdir(parents=True, exist_ok=True)
    eval_depths = tuple(sorted(set(args.eval_depths or (list(args.student_depths) + [args.teacher_depth]))))

    hf_cache_dir = Path(tempfile.gettempdir()) / 'aopd_hf_cache'
    ckpt_path, tok_path, ckpt_prov = _resolve_checkpoint_and_tokenizer(
        args.checkpoint, args.tokenizer, hf_cache_dir, revision=args.hf_revision,
    )
    qual = qualify_gpu_runtime(
        ckpt_path, tok_path, depth=max(eval_depths), checkpoint_mode=args.checkpoint_mode,
        max_replay_tol=args.max_replay_tol, max_mean_replay_tol=args.max_mean_replay_tol,
    )
    if args.qualify_only:
        atomic_json(out_root / 'qualification.json', qual)
        return

    dataset_path, data_manifest = build_aopd_dataset(
        out_root, domain=args.domain, seed=args.seed, strict_decontam=True,
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    run_meta = {
        'gpu': gpu_name,
        'qualification': qual,
        'torch_version': torch.__version__,
        'args': vars(args),
        'checkpoint': ckpt_prov,
        'dataset': data_manifest,
        'eval_depths': list(eval_depths),
    }
    atomic_json(out_root / 'run_config.json', run_meta)

    summary_path = out_root / 'ablation_results.json'
    summary: dict[str, dict] = json.loads(summary_path.read_text()) if (args.resume and summary_path.is_file()) else {}
    preds_dir = out_root / 'predictions'
    all_arm_hits: dict[str, dict[str, dict[str, list[int]]]] = {}

    def _load_saved_hits(tag: str) -> dict[str, dict[str, list[int]]] | None:
        expected = []
        if args.eval_gsm8k > 0:
            expected.append(('gsm8k', args.eval_gsm8k))
        if args.eval_math500 > 0:
            expected.append(('math500', args.eval_math500))
        if args.domain == 'math+code' and args.eval_humaneval > 0:
            expected.append(('humaneval', args.eval_humaneval))
        loaded: dict[str, dict[str, list[int]]] = {}
        for d in eval_depths:
            dkey = f'R={d}'
            loaded[dkey] = {}
            for bname, exp_n in expected:
                pfile = preds_dir / f'{tag}_{bname}_{dkey}.jsonl'
                if not pfile.is_file():
                    return None
                rows = [json.loads(ln) for ln in pfile.read_text().splitlines() if ln.strip()]
                if len(rows) != exp_n:
                    return None
                loaded[dkey][bname] = [int(r['correct']) for r in rows]
        return loaded

    if not args.skip_baseline_eval:
        saved_base_hits = _load_saved_hits('baseline') if (args.resume and 'baseline' in summary) else None
        if saved_base_hits is not None:
            print(f'\n=== [resume] Reusing saved Baseline eval ({summary["baseline"]["scores"]}) ===', flush=True)
            all_arm_hits['baseline'] = saved_base_hits
        else:
            print(f'\n=== Evaluating Baseline on {gpu_name} (depths={eval_depths}, batch={args.eval_batch_size}) ===', flush=True)
            base_model, base_tok, _ = load_policy_only(ckpt_path, tok_path, torch.device('cuda' if torch.cuda.is_available() else 'cpu'), context=2048)
            base_scores, base_hits = eval_model_batched(
                base_model, base_tok, device='cuda' if torch.cuda.is_available() else 'cpu',
                eval_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                depths=eval_depths, domain=args.domain,
                gsm8k_n=args.eval_gsm8k, math500_n=args.eval_math500, humaneval_n=args.eval_humaneval,
                max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size,
                predictions_dir=preds_dir, tag='baseline',
            )
            del base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            all_arm_hits['baseline'] = base_hits
            summary['baseline'] = {'wall_seconds': 0.0, 'scores': base_scores}
            atomic_json(summary_path, summary)

    for arm in args.arms:
        if args.resume and arm in summary and summary[arm].get('completed_budget') is True:
            saved_arm_hits = _load_saved_hits(arm)
            if saved_arm_hits is not None:
                print(f'\n=== [resume] Skipping completed arm: {arm} ({summary[arm]["scores"]}) ===', flush=True)
                all_arm_hits[arm] = saved_arm_hits
                continue
        arm_dir = out_root / arm
        if arm_dir.exists() and any(arm_dir.glob('*_metrics.jsonl')):
            for old in arm_dir.glob('*_metrics.jsonl'):
                old.unlink()
        print(f'\n=== Running Arm: {arm} (target={args.steps} {args.budget_mode}, accum={args.grad_accum_prompts}, G={args.group_size}) ===', flush=True)
        t0 = time.perf_counter()
        if arm == 'dr_grpo':
            final_ckpt, trained_policy, trained_tok = run_grpo(
                ckpt_path, dataset_path, arm_dir,
                tokenizer_path=tok_path, group_size=args.group_size, kl_coef=args.kl_coef,
                lr=args.lr, max_new_tokens=min(384, args.max_new_tokens),
                temperature=1.0, top_p=1.0, depths=tuple(args.student_depths),
                steps=args.steps, grad_accum_prompts=args.grad_accum_prompts,
                rollout_batch_prompts=args.rollout_batch_prompts,
                checkpoint_mode=args.checkpoint_mode,
                max_replay_tol=args.max_replay_tol,
                max_mean_replay_tol=args.max_mean_replay_tol,
                budget_mode=args.budget_mode, dr_grpo=True, kv_cache_type='bf16',
                seed=args.seed, save_every=max(25, args.steps // 2), return_model=True,
            )
            mfile = arm_dir / 'grpo_metrics.jsonl'
        else:
            final_ckpt, trained_policy, trained_tok = run_aopd(
                ckpt_path, dataset_path, arm_dir,
                tokenizer_path=tok_path, mode=arm, teacher_mode=args.teacher_mode,
                group_size=args.group_size, kl_coef=args.kl_coef,
                topk_support=args.topk_support, importance_cap=args.importance_cap,
                lr=args.lr, max_new_tokens=min(384, args.max_new_tokens),
                temperature=1.0, top_p=1.0, student_depths=tuple(args.student_depths),
                teacher_depth=args.teacher_depth, steps=args.steps,
                grad_accum_prompts=args.grad_accum_prompts,
                rollout_batch_prompts=args.rollout_batch_prompts,
                checkpoint_mode=args.checkpoint_mode,
                max_replay_tol=args.max_replay_tol,
                max_mean_replay_tol=args.max_mean_replay_tol,
                budget_mode=args.budget_mode,
                kv_cache_type='bf16', seed=args.seed, save_every=max(25, args.steps // 2),
                return_model=True,
            )
            mfile = arm_dir / f'{arm}_metrics.jsonl'
        wall_s = round(time.perf_counter() - t0, 1)

        fp32_scores = None
        if args.eval_fp32_and_bf16:
            print(f'=== Evaluating true FP32 master policy ({arm}) before reloading BF16 export ===', flush=True)
            fp32_scores, _ = eval_model_batched(
                trained_policy, trained_tok, device='cuda' if torch.cuda.is_available() else 'cpu',
                eval_dtype=torch.float32,
                depths=eval_depths, domain=args.domain,
                gsm8k_n=args.eval_gsm8k, math500_n=args.eval_math500, humaneval_n=args.eval_humaneval,
                max_new_tokens=args.max_new_tokens, batch_size=max(8, args.eval_batch_size // 2),
                predictions_dir=preds_dir, tag=f'{arm}_fp32',
            )
        del trained_policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f'=== Evaluating Exported BF16 Checkpoint: {arm} ({wall_s:.0f}s train) ===', flush=True)
        eval_model, eval_tok, _ = load_policy_only(final_ckpt, tok_path, torch.device('cuda' if torch.cuda.is_available() else 'cpu'), context=2048)
        scores, arm_hits = eval_model_batched(
            eval_model, eval_tok, device='cuda' if torch.cuda.is_available() else 'cpu',
            eval_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            depths=eval_depths, domain=args.domain,
            gsm8k_n=args.eval_gsm8k, math500_n=args.eval_math500, humaneval_n=args.eval_humaneval,
            max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size,
            predictions_dir=preds_dir, tag=arm,
        )
        del eval_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        diag = _read_arm_diagnostics(mfile)
        arm_summary_file = arm_dir / ('grpo_summary.json' if arm == 'dr_grpo' else f'{arm}_summary.json')
        arm_summary_meta = json.loads(arm_summary_file.read_text()) if arm_summary_file.is_file() else {}
        completed_budget = bool(arm_summary_meta.get('completed_budget', False))

        pairwise_mcnemar = {}
        if completed_budget:
            all_arm_hits[arm] = arm_hits
            for other_name, other_hits in all_arm_hits.items():
                if other_name == arm:
                    continue
                pairwise_mcnemar[other_name] = {}
                for dkey, bench_map in arm_hits.items():
                    if dkey in other_hits:
                        pairwise_mcnemar[other_name][dkey] = {
                            bname: _exact_mcnemar_p(other_hits[dkey][bname], hits)
                            for bname, hits in bench_map.items()
                            if bname in other_hits[dkey]
                        }
        else:
            print(f'[WARNING] Arm {arm} did not complete its target update budget; excluded from McNemar comparisons.', flush=True)

        summary[arm] = {
            'wall_seconds': wall_s,
            'checkpoint': str(final_ckpt),
            'completed_budget': completed_budget,
            'scores': scores,
            'fp32_master_scores': fp32_scores,
            'pairwise_mcnemar_p': pairwise_mcnemar,
            **diag,
        }
        atomic_json(summary_path, summary)

    primary_depth = f'R={eval_depths[-1]}'
    print(f'\n### 850M-Looped RL/Distillation Ablation Summary ({gpu_name}, primary={primary_depth})\n')
    print('| Arm | Updates (Groups) | Train Time | Tail Entropy | Max Replay Diff | GSM8K | MATH-500 |')
    print('| :--- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for arm_name, data in summary.items():
        sc = data['scores'].get(primary_depth, {})
        ent = f"{data['tail_entropy']:.3f}" if data.get('tail_entropy') is not None else '—'
        rep = f"{data['max_replay_diff']:.2e}" if data.get('max_replay_diff') is not None else '—'
        upd = f"{data.get('updates', 0)} ({data.get('attempted_groups', 0)})" if arm_name != 'baseline' else '0'
        print(
            f"| {arm_name} | {upd} | {data['wall_seconds']:.0f}s | {ent} | {rep} | "
            f"{sc.get('gsm8k', 0.0):.1f}% | {sc.get('math500', 0.0):.1f}% |"
        )


if __name__ == '__main__':
    main()
