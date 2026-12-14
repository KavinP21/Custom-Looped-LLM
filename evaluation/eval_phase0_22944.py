"""Benchmark Suite for step-000022944-phase-00.pt (4.91B tokens) vs Qwen 3.5 0.8B.

Evaluates coding, math, and reasoning + inference throughput across recurrence depths:
  1. Performance & Latency Scaling (R = 1, 2, 4, 6, 8, 16, 24, 32)
  2. Test-Time Compute Scaling on ARC-Challenge (R = 1, 2, 4, 6, 8, 16)
  3. Reasoning & Knowledge:
     - MMLU (5-shot across all 57 subjects, 285 stratified samples)
     - PIQA (validation, 200 samples)
     - ARC-Challenge (100 samples), ARC-Easy (100 samples), HellaSwag (100 samples), OpenBookQA (100 samples)
  4. Math:
     - GSM8K (50 samples; 8-shot base CoT completion for Phase-0 pretrain, ChatML for Qwen3.5-0.8B)
     - MATH-500 (50 samples; 4-shot base CoT completion with balanced \\boxed{} extraction)
  5. Coding:
     - HumanEval (40 samples including HumanEval/0..19; raw Python completion for Phase-0 pretrain, unit-test verified)
"""

import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
import sys
import glob
import math
import time
import json
import re
import random
import subprocess
import tempfile
import argparse
from pathlib import Path
from decimal import Decimal, InvalidOperation

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForImageTextToText
from datasets import load_dataset

# The shared inference engine lives in chat/; run these scripts from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'chat'))
from chat_engine import SuperchargedRecurrentModel
from eval_benchmarks import (
    numeric,
    execute_humaneval_code,
    extract_code_block,
    QwenEngine,
    run_performance_bench,
    run_arc_eval,
    run_hellaswag_eval,
)

torch.manual_seed(42)
random.seed(42)


# ==============================================================================
# Fast mmap Recurrent Engine for 10GB+ training checkpoints
# ==============================================================================

class FastRecurrentEngine:
    def __init__(self, checkpoint_path: str, tokenizer_path: str = 'assets/tokenizer', device: str = 'mps'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        ckpt = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=False)
        tied = torch.equal(
            ckpt['model']['embedding.weight'],
            ckpt['model'].get('lm_head.weight', ckpt['model']['embedding.weight'])
        )
        self.model = SuperchargedRecurrentModel(tie_embeddings=tied).to(device=self.device, dtype=torch.bfloat16)
        self.model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ckpt['model'].items()})
        self.model.eval()
        self.stop_tokens = {0, 1, 2}
        self.step = ckpt.get('step')
        self.base_tokens = ckpt.get('base_tokens', 0)
        self.additional_tokens = ckpt.get('additional_tokens', 0)
        self.tokens_seen = ckpt.get('tokens_seen') or (self.base_tokens + self.additional_tokens)
        self.phase_index = ckpt.get('phase_index')

    @torch.inference_mode()
    def compute_log_likelihood(self, context_ids: torch.Tensor, continuation_ids: torch.Tensor, num_steps: int = 8):
        full_ids = torch.cat([context_ids, continuation_ids], dim=-1)
        logits, _ = self.model.forward_step(full_ids, 0, num_steps=num_steps)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = full_ids[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        cont_len = continuation_ids.size(-1)
        cont_loss = loss[-cont_len:]
        return -cont_loss.sum().item(), -cont_loss.mean().item()

    @torch.inference_mode()
    def next_token_logprobs(self, input_ids: torch.Tensor, candidate_ids: list[int], num_steps: int = 8):
        logits, _ = self.model.forward_step(input_ids, 0, num_steps=num_steps, logits_to_keep=1)
        log_probs = F.log_softmax(logits[0, -1].float(), dim=-1)
        return [log_probs[cid].item() for cid in candidate_ids]

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 256, num_steps: int = 8, temperature: float = 0.0, stop_strings: list[str] | None = None):
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt', add_special_tokens=False).to(self.device)
        max_ctx = getattr(self.model, 'max_context', 2048)
        max_prompt = max(128, max_ctx - max_new_tokens - 8)
        if input_ids.size(1) > max_prompt:
            input_ids = input_ids[:, -max_prompt:]
        logits, cache = self.model.forward_step(input_ids, 0, num_steps=num_steps, logits_to_keep=1)
        curr_token = int(logits[0, -1].argmax().item()) if temperature <= 0 else int(
            torch.multinomial(F.softmax(logits[0, -1].float() / temperature, dim=-1), 1).item()
        )

        generated = []
        seq_len = input_ids.size(1)
        for _ in range(max_new_tokens):
            if curr_token in self.stop_tokens or seq_len >= max_ctx - 1:
                break
            generated.append(curr_token)
            if stop_strings and (len(generated) % 4 == 0 or curr_token in (13, 198, 220)):
                decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
                if any(s in decoded for s in stop_strings):
                    break
            out_logits, cache = self.model.forward_step(
                torch.tensor([[curr_token]], device=self.device),
                pos_offset=seq_len,
                caches=cache,
                num_steps=num_steps,
                logits_to_keep=1
            )
            seq_len += 1
            curr_token = int(out_logits[0, -1].argmax().item()) if temperature <= 0 else int(
                torch.multinomial(F.softmax(out_logits[0, -1].float() / temperature, dim=-1), 1).item()
            )

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if stop_strings:
            for s in stop_strings:
                if s in text:
                    text = text.split(s, 1)[0]
        return text


# Monkey-patch eval_benchmarks isinstance checks cleanly via wrapper compatibility
# Actually let's implement clean generic functions below so we don't depend on isinstance(RecurrentEngine)


def is_recurrent(engine):
    return isinstance(engine, FastRecurrentEngine)


# ==============================================================================
# Performance & Compute Scaling
# ==============================================================================

def bench_performance(engine, recurrence_levels=(1, 2, 4, 6, 8, 16, 24, 32), gen_len=30):
    print(f"\n[Bench] Performance & Latency Scaling (R={list(recurrence_levels)})...", flush=True)
    results = {}
    prompt = "The deep architecture of neural networks allows for multi-step reasoning through latent state iterations and test-time compute."
    input_ids = engine.tokenizer.encode(prompt, return_tensors='pt').to(engine.device)

    _ = engine.model.forward_step(input_ids, 0, num_steps=4)
    if engine.device == 'mps':
        torch.mps.synchronize()

    for r in recurrence_levels:
        key = f"R={r}"
        eff_layers = 2 + 4 * r + 2
        prefill_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = engine.model.forward_step(input_ids, 0, num_steps=r)
            if engine.device == 'mps':
                torch.mps.synchronize()
            prefill_times.append(time.perf_counter() - t0)
        prefill_ms = min(prefill_times) * 1000

        t0 = time.perf_counter()
        _ = engine.generate(prompt, max_new_tokens=gen_len, num_steps=r, temperature=0.0)
        if engine.device == 'mps':
            torch.mps.synchronize()
        decode_s = time.perf_counter() - t0
        tok_sec = gen_len / decode_s
        ms_per_tok = (decode_s / gen_len) * 1000
        kv_cache_mb = (2 * 2 * 11 * 64 * eff_layers * 2048) / (1024 * 1024)

        results[key] = {
            'recurrence': r,
            'effective_layers': eff_layers,
            'prefill_ms': round(prefill_ms, 2),
            'ms_per_token': round(ms_per_tok, 2),
            'tokens_per_sec': round(tok_sec, 2),
            'kv_cache_2k_mb': round(kv_cache_mb, 2),
        }
        print(f"  {key:6s} | Layers: {eff_layers:3d} | Prefill: {prefill_ms:5.1f}ms | Decode: {tok_sec:5.1f} tok/s ({ms_per_tok:5.1f}ms/tok) | KV(2K): {kv_cache_mb:5.1f}MB", flush=True)
    return results


# ==============================================================================
# Reasoning & Knowledge Benchmarks
# ==============================================================================

def bench_mc_arc(engine, dataset_name='ARC-Challenge', num_samples=100, num_steps=8):
    print(f"\n[Bench] {dataset_name} (N={num_samples}, R={num_steps})...", flush=True)
    ds = load_dataset('allenai/ai2_arc', dataset_name, split=f'test[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        labels = item['choices']['label']
        if item['answerKey'] not in labels:
            continue
        label_idx = labels.index(item['answerKey'])
        ctx = f"Question: {item['question']}\nAnswer:"
        ctx_ids = engine.tokenizer.encode(ctx, return_tensors='pt').to(engine.device)
        raw_lls, norm_lls = [], []
        for choice in item['choices']['text']:
            c_ids = engine.tokenizer.encode(" " + choice.strip(), return_tensors='pt', add_special_tokens=False).to(engine.device)
            kw = {'num_steps': num_steps} if is_recurrent(engine) else {}
            t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, c_ids, **kw)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        if int(torch.tensor(raw_lls).argmax().item()) == label_idx:
            c_raw += 1
        if int(torch.tensor(norm_lls).argmax().item()) == label_idx:
            c_norm += 1
        total += 1
    acc_raw, acc_norm = c_raw / max(1, total), c_norm / max(1, total)
    print(f"  Result ({dataset_name} R={num_steps}): Raw={acc_raw*100:.1f}% | Length-Norm={acc_norm*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': acc_raw, 'accuracy_norm': acc_norm, 'correct': c_norm, 'total': total}


def bench_hellaswag(engine, num_samples=100, num_steps=8):
    print(f"\n[Bench] HellaSwag (N={num_samples}, R={num_steps})...", flush=True)
    ds = load_dataset('Rowan/hellaswag', split=f'validation[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        label = int(item['label'])
        ctx_ids = engine.tokenizer.encode(item['ctx'], return_tensors='pt').to(engine.device)
        raw_lls, norm_lls = [], []
        for end in item['endings']:
            end_ids = engine.tokenizer.encode(" " + end.lstrip(), return_tensors='pt', add_special_tokens=False).to(engine.device)
            kw = {'num_steps': num_steps} if is_recurrent(engine) else {}
            t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, end_ids, **kw)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        if int(torch.tensor(raw_lls).argmax().item()) == label:
            c_raw += 1
        if int(torch.tensor(norm_lls).argmax().item()) == label:
            c_norm += 1
        total += 1
    acc_raw, acc_norm = c_raw / max(1, total), c_norm / max(1, total)
    print(f"  Result (HellaSwag R={num_steps}): Raw={acc_raw*100:.1f}% | Length-Norm={acc_norm*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': acc_raw, 'accuracy_norm': acc_norm, 'correct': c_norm, 'total': total}


def bench_openbookqa(engine, num_samples=100, num_steps=8):
    print(f"\n[Bench] OpenBookQA (N={num_samples}, R={num_steps})...", flush=True)
    ds = load_dataset('allenai/openbookqa', 'main', split=f'test[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        labels = item['choices']['label']
        if item['answerKey'] not in labels:
            continue
        label_idx = labels.index(item['answerKey'])
        ctx = item['question_stem']
        ctx_ids = engine.tokenizer.encode(ctx, return_tensors='pt').to(engine.device)
        raw_lls, norm_lls = [], []
        for choice in item['choices']['text']:
            c_ids = engine.tokenizer.encode(" " + choice.strip(), return_tensors='pt', add_special_tokens=False).to(engine.device)
            kw = {'num_steps': num_steps} if is_recurrent(engine) else {}
            t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, c_ids, **kw)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        if int(torch.tensor(raw_lls).argmax().item()) == label_idx:
            c_raw += 1
        if int(torch.tensor(norm_lls).argmax().item()) == label_idx:
            c_norm += 1
        total += 1
    acc_raw, acc_norm = c_raw / max(1, total), c_norm / max(1, total)
    print(f"  Result (OpenBookQA R={num_steps}): Raw={acc_raw*100:.1f}% | Length-Norm={acc_norm*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': acc_raw, 'accuracy_norm': acc_norm, 'correct': c_norm, 'total': total}


def bench_piqa(engine, num_samples=200, num_steps=8):
    print(f"\n[Bench] PIQA (N={num_samples}, R={num_steps})...", flush=True)
    piqa_path = glob.glob('/Users/kavinprabhakar/.cache/huggingface/hub/datasets--ybisk--piqa/snapshots/*/plain_text/validation/*.parquet')[0]
    ds = load_dataset('parquet', data_files={'validation': piqa_path}, split=f'validation[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        label = int(item['label'])
        ctx = f"Question: {item['goal']}\nAnswer:"
        ctx_ids = engine.tokenizer.encode(ctx, return_tensors='pt').to(engine.device)
        raw_lls, norm_lls = [], []
        for sol in (item['sol1'], item['sol2']):
            c_ids = engine.tokenizer.encode(" " + sol.strip(), return_tensors='pt', add_special_tokens=False).to(engine.device)
            kw = {'num_steps': num_steps} if is_recurrent(engine) else {}
            t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, c_ids, **kw)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        if int(torch.tensor(raw_lls).argmax().item()) == label:
            c_raw += 1
        if int(torch.tensor(norm_lls).argmax().item()) == label:
            c_norm += 1
        total += 1
    acc_raw, acc_norm = c_raw / max(1, total), c_norm / max(1, total)
    print(f"  Result (PIQA R={num_steps}): Raw={acc_raw*100:.1f}% | Length-Norm={acc_norm*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': acc_raw, 'accuracy_norm': acc_norm, 'correct': c_norm, 'total': total}


def bench_mmlu_5shot(engine, per_subject=5, num_steps=8):
    print(f"\n[Bench] MMLU 5-Shot ({per_subject}/subject across all 57 subjects, R={num_steps})...", flush=True)
    dev_file = glob.glob('/Users/kavinprabhakar/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all/dev-*.parquet')[0]
    test_file = glob.glob('/Users/kavinprabhakar/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all/test-*.parquet')[0]
    dev_ds = load_dataset('parquet', data_files={'dev': dev_file}, split='dev')
    test_ds = load_dataset('parquet', data_files={'test': test_file}, split='test')

    dev_by_subj = {}
    for row in dev_ds:
        dev_by_subj.setdefault(row['subject'], []).append(row)

    test_by_subj = {}
    for row in test_ds:
        test_by_subj.setdefault(row['subject'], []).append(row)

    letters = ['A', 'B', 'C', 'D']
    # Score single-token ' A', ' B', ' C', ' D' (note: both models put space before letter after 'Answer:')
    cand_ids = [engine.tokenizer.encode(f" {l}", add_special_tokens=False)[-1] for l in letters]

    def format_q(r, include_ans=True):
        s = r['question'].strip() + "\n"
        for idx, ch in enumerate(r['choices']):
            s += f"{letters[idx]}. {ch.strip()}\n"
        s += "Answer:"
        if include_ans:
            s += f" {letters[int(r['answer'])]}\n\n"
        return s

    correct = total = 0
    stem_correct = stem_total = 0
    stem_keywords = ('math', 'physics', 'chemistry', 'biology', 'computer', 'engineering', 'statistics', 'astronomy', 'algebra', 'calculus', 'geometry', 'medicine')

    for subj, rows in sorted(test_by_subj.items()):
        shots = dev_by_subj.get(subj, [])[:5]
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        fewshot = header + "".join(format_q(ex, True) for ex in shots)
        is_stem = any(k in subj for k in stem_keywords)

        for row in rows[:per_subject]:
            prompt = fewshot + format_q(row, False)
            ids = engine.tokenizer.encode(prompt, return_tensors='pt', add_special_tokens=False).to(engine.device)
            if ids.size(1) > 1900:
                # Drop shots from front if prompt too long
                fewshot_short = header + "".join(format_q(ex, True) for ex in shots[:3])
                ids = engine.tokenizer.encode(fewshot_short + format_q(row, False), return_tensors='pt', add_special_tokens=False).to(engine.device)
            if is_recurrent(engine):
                scores = engine.next_token_logprobs(ids, cand_ids, num_steps=num_steps)
            else:
                with torch.inference_mode():
                    logits = engine.model(input_ids=ids).logits[0, -1].float()
                    lp = F.log_softmax(logits, dim=-1)
                    scores = [lp[cid].item() for cid in cand_ids]
            pred = int(torch.tensor(scores).argmax().item())
            gt = int(row['answer'])
            if pred == gt:
                correct += 1
                if is_stem:
                    stem_correct += 1
            total += 1
            if is_stem:
                stem_total += 1

    acc = correct / max(1, total)
    stem_acc = stem_correct / max(1, stem_total)
    print(f"  Result (MMLU 5-shot R={num_steps}): Overall={acc*100:.1f}% ({correct}/{total}) | STEM={stem_acc*100:.1f}% ({stem_correct}/{stem_total})", flush=True)
    return {'accuracy': acc, 'correct': correct, 'total': total, 'stem_accuracy': stem_acc, 'stem_correct': stem_correct, 'stem_total': stem_total}


# ==============================================================================
# Math Benchmarks (GSM8K & MATH-500)
# ==============================================================================

def extract_boxed(text: str):
    if text is None:
        return None
    idx = text.rfind('\\boxed{')
    if idx != -1:
        depth = 0
        start = idx + len('\\boxed{')
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    return numeric(text)


def normalize_math_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = ans.strip()
    s = s.replace('$', '').replace('\\,', '').replace('\\left', '').replace('\\right', '').replace(' ', '')
    # Strip trailing period
    if s.endswith('.'):
        s = s[:-1]
    # Try simple numeric normalization if strictly decimal/int
    if re.fullmatch(r'-?\d+(?:,\d{3})*(?:\.\d+)?', s):
        try:
            return str(Decimal(s.replace(',', '')).normalize())
        except InvalidOperation:
            pass
    return s


def bench_gsm8k(engine, num_samples=50, num_steps=8, mode='base_8shot'):
    print(f"\n[Bench] GSM8K (N={num_samples}, R={num_steps}, mode={mode})...", flush=True)
    records = json.loads(Path('assets/evaluation/gsm8k.json').read_text())['records'][:num_samples]
    fewshot = ""
    if mode == 'base_8shot':
        dev = load_dataset('openai/gsm8k', 'main', split='train[:8]')
        fewshot = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in dev)

    correct = total = 0
    for i, item in enumerate(records):
        gt = numeric(item['answer'])
        if mode == 'base_8shot':
            prompt = fewshot + f"Question: {item['question']}\nAnswer:"
            resp = engine.generate(
                prompt,
                max_new_tokens=220,
                num_steps=num_steps,
                temperature=0.0,
                stop_strings=['\nQuestion:', '\nQ:']
            )
        else:
            prompt = f"<|im_start|>user\n{item['question']}\nExplain your reasoning briefly, then write the final numeric answer after ####.<|im_end|>\n<|im_start|>assistant\n"
            resp = engine.generate(prompt, max_new_tokens=384)
        pred = numeric(resp)
        if pred is not None and pred == gt:
            correct += 1
        total += 1
        if (i + 1) % 10 == 0:
            print(f"  GSM8K {i+1}/{len(records)} | Acc: {correct/total*100:.1f}%", flush=True)
    acc = correct / max(1, total)
    print(f"  Result (GSM8K {mode} R={num_steps}): {correct}/{total} ({acc*100:.1f}%)", flush=True)
    return {'accuracy': acc, 'correct': correct, 'total': total, 'mode': mode}


def bench_math500(engine, num_samples=50, num_steps=8, mode='base_4shot'):
    print(f"\n[Bench] MATH-500 (N={num_samples}, R={num_steps}, mode={mode})...", flush=True)
    ds = load_dataset('HuggingFaceH4/MATH-500', split='test')
    # Deterministic subset across subjects/levels
    indices = list(range(len(ds)))
    random.Random(42).shuffle(indices)
    eval_rows = [ds[idx] for idx in indices[:num_samples]]

    fewshot = ""
    if mode == 'base_4shot':
        # Use 4 clean examples outside eval_rows
        shots = [ds[idx] for idx in indices[-4:]]
        fewshot = "".join(f"Problem: {x['problem']}\nSolution: {x['solution']}\n\n" for x in shots)

    correct = total = 0
    for i, item in enumerate(eval_rows):
        gt = normalize_math_answer(item['answer'])
        if mode == 'base_4shot':
            prompt = fewshot + f"Problem: {item['problem']}\nSolution:"
            resp = engine.generate(
                prompt,
                max_new_tokens=260,
                num_steps=num_steps,
                temperature=0.0,
                stop_strings=['\nProblem:']
            )
        else:
            prompt = f"<|im_start|>user\nSolve the following math problem concisely and put your final answer inside \\boxed{{}}.\n\n{item['problem']}<|im_end|>\n<|im_start|>assistant\n"
            resp = engine.generate(prompt, max_new_tokens=512)
        pred = normalize_math_answer(extract_boxed(resp))
        if pred is not None and gt is not None and pred == gt:
            correct += 1
        total += 1
        if (i + 1) % 10 == 0:
            print(f"  MATH-500 {i+1}/{len(eval_rows)} | Acc: {correct/total*100:.1f}%", flush=True)
    acc = correct / max(1, total)
    print(f"  Result (MATH-500 {mode} R={num_steps}): {correct}/{total} ({acc*100:.1f}%)", flush=True)
    return {'accuracy': acc, 'correct': correct, 'total': total, 'mode': mode}


# ==============================================================================
# Coding Benchmark (HumanEval)
# ==============================================================================

def bench_humaneval(engine, num_samples=40, num_steps=8, mode='raw_completion'):
    print(f"\n[Bench] HumanEval Coding (N={num_samples}, R={num_steps}, mode={mode})...", flush=True)
    records = json.loads(Path('assets/evaluation/humaneval.json').read_text())['records'][:num_samples]
    correct = total = 0
    first20_correct = 0
    details = []
    stops = ['\ndef ', '\nclass ', '\nif __name__', '\n# Test', '\nassert ', '\nprint(', '\nMETADATA']

    for i, item in enumerate(records):
        task_id = item['task_id']
        p_prompt = item['prompt']
        p_test = item['test']
        p_entry = item['entry_point']

        if mode == 'raw_completion':
            # Heal trailing newline so SmolLM2 BPE can emit its native '\n    ' indentation token.
            raw_prompt = p_prompt.rstrip('\n')
            resp = engine.generate(raw_prompt, max_new_tokens=256, num_steps=num_steps, temperature=0.0, stop_strings=stops)
            full_code = raw_prompt + resp
        else:
            prompt = (
                f"<|im_start|>user\nComplete the following Python function. Return only the complete function and any necessary imports in one Python code block.\n\n"
                f"```python\n{p_prompt.rstrip()}\n```<|im_end|>\n<|im_start|>assistant\n"
            )
            resp = engine.generate(prompt, max_new_tokens=512)
            extracted = extract_code_block(resp, p_entry)
            full_code = extracted if p_entry in extracted else (p_prompt + "\n" + extracted)

        passed, reason = execute_humaneval_code(full_code, p_test, p_entry, timeout=5)
        if passed:
            correct += 1
            if i < 20:
                first20_correct += 1
        total += 1
        details.append({'task_id': task_id, 'passed': passed, 'reason': reason[:120]})
        if (i + 1) % 10 == 0:
            print(f"  HumanEval {i+1}/{len(records)} | Pass@1: {correct/total*100:.1f}%", flush=True)

    acc = correct / max(1, total)
    print(f"  Result (HumanEval {mode} R={num_steps}): {correct}/{total} ({acc*100:.1f}%) | First 20: {first20_correct}/20 ({first20_correct/20*100:.1f}%)", flush=True)
    return {
        'pass_at_1': acc,
        'correct': correct,
        'total': total,
        'first20_pass_at_1': first20_correct / 20.0,
        'first20_correct': first20_correct,
        'mode': mode,
        'details': details,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/step-000022944-phase-00.pt')
    p.add_argument('--qwen_path', default='benchmarks/chat_pilot/models/qwen')
    p.add_argument('--target', choices=['recurrent', 'qwen', 'both'], default='both')
    p.add_argument('--output', default='results/phase0_22944_benchmark_results.json')
    p.add_argument('--device', default='mps')
    args = p.parse_args()

    out_path = Path(args.output)
    results = json.loads(out_path.read_text()) if out_path.exists() else {'metadata': {'device': args.device, 'timestamp': time.time()}}

    def save():
        out_path.write_text(json.dumps(results, indent=2))

    if args.target in ('recurrent', 'both'):
        print(f"=== BENCHMARKING RECURRENT CHECKPOINT: {args.checkpoint} ===", flush=True)
        eng = FastRecurrentEngine(args.checkpoint, device=args.device)
        rec = results.setdefault('recurrent_phase0_22944', {
            'checkpoint': args.checkpoint,
            'step': eng.step,
            'phase_index': eng.phase_index,
            'base_tokens': eng.base_tokens,
            'additional_tokens': eng.additional_tokens,
            'tokens_seen': eng.tokens_seen,
            'unique_params': 849336576,
            'total_tensor_params': 987748608,
        })
        save()

        if 'performance_scaling' not in rec:
            rec['performance_scaling'] = bench_performance(eng, recurrence_levels=(1, 2, 4, 6, 8, 16, 24, 32)); save()
        if 'compute_scaling_arc_challenge' not in rec:
            rec['compute_scaling_arc_challenge'] = {
                f"R={r}": bench_mc_arc(eng, 'ARC-Challenge', num_samples=100, num_steps=r)
                for r in (1, 2, 4, 6, 8, 16)
            }; save()

        rec['arc_challenge_r8'] = rec['compute_scaling_arc_challenge']['R=8']
        rec['arc_challenge_r16'] = rec['compute_scaling_arc_challenge']['R=16']
        if 'arc_easy_r8' not in rec:
            rec['arc_easy_r8'] = bench_mc_arc(eng, 'ARC-Easy', num_samples=100, num_steps=8); save()
        if 'arc_easy_r16' not in rec:
            rec['arc_easy_r16'] = bench_mc_arc(eng, 'ARC-Easy', num_samples=100, num_steps=16); save()
        if 'hellaswag_r8' not in rec:
            rec['hellaswag_r8'] = bench_hellaswag(eng, num_samples=100, num_steps=8); save()
        if 'hellaswag_r16' not in rec:
            rec['hellaswag_r16'] = bench_hellaswag(eng, num_samples=100, num_steps=16); save()
        if 'openbookqa_r8' not in rec:
            rec['openbookqa_r8'] = bench_openbookqa(eng, num_samples=100, num_steps=8); save()
        if 'openbookqa_r16' not in rec:
            rec['openbookqa_r16'] = bench_openbookqa(eng, num_samples=100, num_steps=16); save()
        if 'piqa_r8' not in rec:
            rec['piqa_r8'] = bench_piqa(eng, num_samples=200, num_steps=8); save()
        if 'mmlu_5shot_r8' not in rec:
            rec['mmlu_5shot_r8'] = bench_mmlu_5shot(eng, per_subject=5, num_steps=8); save()
        if 'gsm8k_8shot_r8' not in rec:
            rec['gsm8k_8shot_r8'] = bench_gsm8k(eng, num_samples=50, num_steps=8, mode='base_8shot'); save()
        if 'math500_4shot_r8' not in rec:
            rec['math500_4shot_r8'] = bench_math500(eng, num_samples=50, num_steps=8, mode='base_4shot'); save()
        if 'humaneval_raw_r8' not in rec:
            rec['humaneval_raw_r8'] = bench_humaneval(eng, num_samples=40, num_steps=8, mode='raw_completion'); save()

        del eng
        if args.device == 'mps':
            torch.mps.empty_cache()

    if args.target in ('qwen', 'both'):
        print(f"\n=== BENCHMARKING QWEN 3.5 0.8B ON ALIGNED SUITES: {args.qwen_path} ===", flush=True)
        qwen = QwenEngine(args.qwen_path, device=args.device)
        qres = results.setdefault('qwen35_08b_local', {'model': 'Qwen/Qwen3.5-0.8B'})
        if 'openbookqa' not in qres:
            qres['openbookqa'] = bench_openbookqa(qwen, num_samples=100); save()
        if 'piqa' not in qres:
            qres['piqa'] = bench_piqa(qwen, num_samples=200); save()
        if 'mmlu_5shot' not in qres:
            qres['mmlu_5shot'] = bench_mmlu_5shot(qwen, per_subject=5); save()
        if 'gsm8k_50' not in qres:
            qres['gsm8k_50'] = bench_gsm8k(qwen, num_samples=50, mode='chatml'); save()
        if 'math500_50' not in qres:
            qres['math500_50'] = bench_math500(qwen, num_samples=50, mode='chatml'); save()
        if 'humaneval_40' not in qres:
            qres['humaneval_40'] = bench_humaneval(qwen, num_samples=40, mode='chatml'); save()

        del qwen
        if args.device == 'mps':
            torch.mps.empty_cache()

    print(f"\n[DONE] Saved full benchmark results to {out_path}", flush=True)


if __name__ == '__main__':
    main()
