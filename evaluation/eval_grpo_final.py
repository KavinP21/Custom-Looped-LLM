"""Benchmark Suite for checkpoints/grpo_final.pt (21.85B tokens, GRPO + Loop Adapters + Halting Gate).

Uses training20b.inference.Generator natively so loop_adapters, kv_share_interval=2,
halting_gate, and chatml-v1 formatting are exercised faithfully without modifying existing baselines.
"""

import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
import sys
import glob
import time
import json
import random
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'evaluation'))

from training20b.inference import Generator
from training20b.evaluate import score_ifeval
from eval_benchmarks import numeric, execute_humaneval_code, extract_code_block
from eval_phase0_22944 import extract_boxed, normalize_math_answer

torch.manual_seed(42)
random.seed(42)


class GRPOEngine:
    def __init__(self, checkpoint_path: str, tokenizer_path: str = 'assets/tokenizer', device: str = 'mps', context: int = 2048):
        self.device = device
        self.gen = Generator(checkpoint_path, tokenizer_path=tokenizer_path, device=device, context=context)
        self.model = self.gen.model
        self.tokenizer = self.gen.tokenizer

    @torch.inference_mode()
    def compute_log_likelihood(self, context_ids: torch.Tensor, continuation_ids: torch.Tensor, num_steps: int = 8):
        full_ids = torch.cat([context_ids, continuation_ids], dim=-1)
        rng = torch.Generator(device=self.device).manual_seed(42)
        dummy = torch.empty(1, full_ids.size(1), self.model.config.d_model, device=self.device, dtype=self.model.embedding.weight.dtype)
        init_state = self.model.resolve_initial_state(dummy, generator=rng)
        h = self.model.hidden(full_ids, depth=num_steps, initial_state=init_state)
        logits = self.model.lm_head(h)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = full_ids[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        cont_len = continuation_ids.size(-1)
        cont_loss = loss[-cont_len:]
        return -cont_loss.sum().item(), -cont_loss.mean().item()

    @torch.inference_mode()
    def next_token_logprobs(self, input_ids: torch.Tensor, candidate_ids: list[int], num_steps: int = 8):
        rng = torch.Generator(device=self.device).manual_seed(42)
        dummy = torch.empty(1, input_ids.size(1), self.model.config.d_model, device=self.device, dtype=self.model.embedding.weight.dtype)
        init_state = self.model.resolve_initial_state(dummy, generator=rng)
        h = self.model.hidden(input_ids, depth=num_steps, initial_state=init_state)
        logits = self.model.lm_head(h[:, -1:, :])[0, -1].float()
        lp = F.log_softmax(logits, dim=-1)
        return [lp[cid].item() for cid in candidate_ids]

    def generate_chat(self, user_prompt: str, max_new_tokens: int = 384, depth: int = 8, temperature: float = 0.0) -> str:
        res = self.gen.generate(
            [{'role': 'user', 'content': user_prompt}],
            depth=depth,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=42,
        )
        return res['text'].strip()


def bench_performance(eng: GRPOEngine, depths=(4, 6, 8, 16), gen_len=30):
    print(f"\n[Bench] Performance Scaling (R={list(depths)}, kv_share_interval={eng.model.kv_share_interval})...", flush=True)
    prompt = "The deep architecture of neural networks allows for multi-step reasoning through latent state iterations."
    _ = eng.gen.generate(raw_prompt=prompt, depth=4, max_new_tokens=4, temperature=0.0)
    if eng.device == 'mps':
        torch.mps.synchronize()

    results = {}
    for r in depths:
        t0 = time.perf_counter()
        res = eng.gen.generate(raw_prompt=prompt, depth=r, max_new_tokens=gen_len, temperature=0.0)
        if eng.device == 'mps':
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        actual_tok = max(1, res['generated_tokens'])
        tok_s = actual_tok / dt
        ms_tok = (dt / actual_tok) * 1000
        eff_layers = 2 + 4 * r + 2
        results[f"R={r}"] = {
            'recurrence': r,
            'effective_layers': eff_layers,
            'ms_per_token': round(ms_tok, 2),
            'tokens_per_sec': round(tok_s, 2),
            'kv_cache_bytes_sample': res['kv_cache_bytes'],
        }
        print(f"  R={r:<2d} | Layers: {eff_layers:3d} | Decode: {tok_s:5.1f} tok/s ({ms_tok:5.1f} ms/tok)", flush=True)
    return results


def bench_arc(eng: GRPOEngine, dataset_name='ARC-Challenge', num_samples=100, num_steps=8):
    print(f"\n[Bench] {dataset_name} (N={num_samples}, R={num_steps})...", flush=True)
    ds = load_dataset('allenai/ai2_arc', dataset_name, split=f'test[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        labels = item['choices']['label']
        if item['answerKey'] not in labels:
            continue
        label_idx = labels.index(item['answerKey'])
        ctx_ids = eng.tokenizer.encode(f"Question: {item['question']}\nAnswer:", return_tensors='pt').to(eng.device)
        raw_lls, norm_lls = [], []
        for choice in item['choices']['text']:
            c_ids = eng.tokenizer.encode(" " + choice.strip(), return_tensors='pt', add_special_tokens=False).to(eng.device)
            t_ll, n_ll = eng.compute_log_likelihood(ctx_ids, c_ids, num_steps=num_steps)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        c_raw += int(int(torch.tensor(raw_lls).argmax().item()) == label_idx)
        c_norm += int(int(torch.tensor(norm_lls).argmax().item()) == label_idx)
        total += 1
    print(f"  Result ({dataset_name} R={num_steps}): Raw={c_raw/total*100:.1f}% | Length-Norm={c_norm/total*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct': c_norm, 'total': total}


def bench_hellaswag(eng: GRPOEngine, num_samples=100, num_steps=8):
    print(f"\n[Bench] HellaSwag (N={num_samples}, R={num_steps})...", flush=True)
    ds = load_dataset('Rowan/hellaswag', split=f'validation[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        label = int(item['label'])
        ctx_ids = eng.tokenizer.encode(item['ctx'], return_tensors='pt').to(eng.device)
        raw_lls, norm_lls = [], []
        for end in item['endings']:
            end_ids = eng.tokenizer.encode(" " + end.lstrip(), return_tensors='pt', add_special_tokens=False).to(eng.device)
            t_ll, n_ll = eng.compute_log_likelihood(ctx_ids, end_ids, num_steps=num_steps)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        c_raw += int(int(torch.tensor(raw_lls).argmax().item()) == label)
        c_norm += int(int(torch.tensor(norm_lls).argmax().item()) == label)
        total += 1
    print(f"  Result (HellaSwag R={num_steps}): Raw={c_raw/total*100:.1f}% | Length-Norm={c_norm/total*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct': c_norm, 'total': total}


def bench_openbookqa(eng: GRPOEngine, num_samples=100, num_steps=8):
    print(f"\n[Bench] OpenBookQA (N={num_samples}, R={num_steps})...", flush=True)
    ds = load_dataset('allenai/openbookqa', 'main', split=f'test[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        labels = item['choices']['label']
        if item['answerKey'] not in labels:
            continue
        label_idx = labels.index(item['answerKey'])
        ctx_ids = eng.tokenizer.encode(item['question_stem'], return_tensors='pt').to(eng.device)
        raw_lls, norm_lls = [], []
        for choice in item['choices']['text']:
            c_ids = eng.tokenizer.encode(" " + choice.strip(), return_tensors='pt', add_special_tokens=False).to(eng.device)
            t_ll, n_ll = eng.compute_log_likelihood(ctx_ids, c_ids, num_steps=num_steps)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        c_raw += int(int(torch.tensor(raw_lls).argmax().item()) == label_idx)
        c_norm += int(int(torch.tensor(norm_lls).argmax().item()) == label_idx)
        total += 1
    print(f"  Result (OpenBookQA R={num_steps}): Raw={c_raw/total*100:.1f}% | Length-Norm={c_norm/total*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct': c_norm, 'total': total}


def bench_piqa(eng: GRPOEngine, num_samples=200, num_steps=8):
    print(f"\n[Bench] PIQA (N={num_samples}, R={num_steps})...", flush=True)
    piqa_path = glob.glob('/Users/kavinprabhakar/.cache/huggingface/hub/datasets--ybisk--piqa/snapshots/*/plain_text/validation/*.parquet')[0]
    ds = load_dataset('parquet', data_files={'validation': piqa_path}, split=f'validation[:{num_samples}]')
    c_raw = c_norm = total = 0
    for item in ds:
        label = int(item['label'])
        ctx_ids = eng.tokenizer.encode(f"Question: {item['goal']}\nAnswer:", return_tensors='pt').to(eng.device)
        raw_lls, norm_lls = [], []
        for sol in (item['sol1'], item['sol2']):
            c_ids = eng.tokenizer.encode(" " + sol.strip(), return_tensors='pt', add_special_tokens=False).to(eng.device)
            t_ll, n_ll = eng.compute_log_likelihood(ctx_ids, c_ids, num_steps=num_steps)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
        c_raw += int(int(torch.tensor(raw_lls).argmax().item()) == label)
        c_norm += int(int(torch.tensor(norm_lls).argmax().item()) == label)
        total += 1
    print(f"  Result (PIQA R={num_steps}): Raw={c_raw/total*100:.1f}% | Length-Norm={c_norm/total*100:.1f}% ({c_norm}/{total})", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct': c_norm, 'total': total}


def bench_mmlu_5shot(eng: GRPOEngine, per_subject=5, num_steps=8):
    print(f"\n[Bench] MMLU 5-Shot ({per_subject}/subject across 57 subjects, R={num_steps})...", flush=True)
    dev_file = glob.glob('/Users/kavinprabhakar/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all/dev-*.parquet')[0]
    test_file = glob.glob('/Users/kavinprabhakar/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all/test-*.parquet')[0]
    dev_ds = load_dataset('parquet', data_files={'dev': dev_file}, split='dev')
    test_ds = load_dataset('parquet', data_files={'test': test_file}, split='test')
    dev_by_subj, test_by_subj = {}, {}
    for row in dev_ds:
        dev_by_subj.setdefault(row['subject'], []).append(row)
    for row in test_ds:
        test_by_subj.setdefault(row['subject'], []).append(row)

    letters = ['A', 'B', 'C', 'D']
    cand_ids = [eng.tokenizer.encode(f" {l}", add_special_tokens=False)[-1] for l in letters]

    def format_q(r, include_ans=True):
        s = r['question'].strip() + "\n"
        for idx, ch in enumerate(r['choices']):
            s += f"{letters[idx]}. {ch.strip()}\n"
        s += "Answer:"
        if include_ans:
            s += f" {letters[int(r['answer'])]}\n\n"
        return s

    correct = total = stem_correct = stem_total = 0
    stem_kw = ('math', 'physics', 'chemistry', 'biology', 'computer', 'engineering', 'statistics', 'astronomy', 'algebra', 'calculus', 'geometry', 'medicine')
    for subj, rows in sorted(test_by_subj.items()):
        shots = dev_by_subj.get(subj, [])[:5]
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        fewshot = header + "".join(format_q(ex, True) for ex in shots)
        is_stem = any(k in subj for k in stem_kw)
        for row in rows[:per_subject]:
            ids = eng.tokenizer.encode(fewshot + format_q(row, False), return_tensors='pt', add_special_tokens=False).to(eng.device)
            if ids.size(1) > 1900:
                fewshot_short = header + "".join(format_q(ex, True) for ex in shots[:3])
                ids = eng.tokenizer.encode(fewshot_short + format_q(row, False), return_tensors='pt', add_special_tokens=False).to(eng.device)
            scores = eng.next_token_logprobs(ids, cand_ids, num_steps=num_steps)
            if int(torch.tensor(scores).argmax().item()) == int(row['answer']):
                correct += 1
                if is_stem:
                    stem_correct += 1
            total += 1
            if is_stem:
                stem_total += 1
    print(f"  Result (MMLU 5-shot R={num_steps}): Overall={correct/total*100:.1f}% ({correct}/{total}) | STEM={stem_correct/stem_total*100:.1f}% ({stem_correct}/{stem_total})", flush=True)
    return {'accuracy': correct / total, 'correct': correct, 'total': total, 'stem_accuracy': stem_correct / stem_total, 'stem_correct': stem_correct, 'stem_total': stem_total}


def bench_gsm8k(eng: GRPOEngine, num_samples=50, depth=8):
    print(f"\n[Bench] GSM8K ChatML (N={num_samples}, R={depth})...", flush=True)
    records = json.loads(Path('assets/evaluation/gsm8k.json').read_text())['records'][:num_samples]
    correct = total = 0
    for i, item in enumerate(records):
        gt = numeric(item['answer'])
        prompt = f"{item['question']}\nExplain your reasoning briefly, then write the final numeric answer after ####."
        resp = eng.generate_chat(prompt, max_new_tokens=384, depth=depth, temperature=0.0)
        pred = numeric(resp)
        if pred is not None and pred == gt:
            correct += 1
        total += 1
        if (i + 1) % 10 == 0:
            print(f"  GSM8K {i+1}/{len(records)} | Acc: {correct/total*100:.1f}%", flush=True)
    print(f"  Result (GSM8K ChatML R={depth}): {correct}/{total} ({correct/total*100:.1f}%)", flush=True)
    return {'accuracy': correct / total, 'correct': correct, 'total': total, 'mode': 'chatml'}


def bench_math500(eng: GRPOEngine, num_samples=50, depth=8):
    print(f"\n[Bench] MATH-500 ChatML (N={num_samples}, R={depth})...", flush=True)
    ds = load_dataset('HuggingFaceH4/MATH-500', split='test')
    indices = list(range(len(ds)))
    random.Random(42).shuffle(indices)
    eval_rows = [ds[idx] for idx in indices[:num_samples]]
    correct = total = 0
    for i, item in enumerate(eval_rows):
        gt = normalize_math_answer(item['answer'])
        prompt = f"Solve the following math problem concisely and put your final answer inside \\boxed{{}}.\n\n{item['problem']}"
        resp = eng.generate_chat(prompt, max_new_tokens=512, depth=depth, temperature=0.0)
        pred = normalize_math_answer(extract_boxed(resp))
        if pred is not None and gt is not None and pred == gt:
            correct += 1
        total += 1
        if (i + 1) % 10 == 0:
            print(f"  MATH-500 {i+1}/{len(eval_rows)} | Acc: {correct/total*100:.1f}%", flush=True)
    print(f"  Result (MATH-500 ChatML R={depth}): {correct}/{total} ({correct/total*100:.1f}%)", flush=True)
    return {'accuracy': correct / total, 'correct': correct, 'total': total, 'mode': 'chatml'}


def bench_humaneval(eng: GRPOEngine, num_samples=40, depth=8):
    print(f"\n[Bench] HumanEval Coding ChatML (N={num_samples}, R={depth})...", flush=True)
    records = json.loads(Path('assets/evaluation/humaneval.json').read_text())['records'][:num_samples]
    correct = total = first20_correct = 0
    details = []
    for i, item in enumerate(records):
        p_prompt, p_test, p_entry = item['prompt'], item['test'], item['entry_point']
        prompt = (
            f"Complete the following Python function. Return only the complete function and any necessary imports in one Python code block.\n\n"
            f"```python\n{p_prompt.rstrip()}\n```"
        )
        resp = eng.generate_chat(prompt, max_new_tokens=512, depth=depth, temperature=0.0)
        extracted = extract_code_block(resp, p_entry)
        full_code = extracted if p_entry in extracted else (p_prompt + "\n" + extracted)
        passed, reason = execute_humaneval_code(full_code, p_test, p_entry, timeout=5)
        if passed:
            correct += 1
            if i < 20:
                first20_correct += 1
        total += 1
        details.append({'task_id': item['task_id'], 'passed': passed, 'reason': reason[:120]})
        if (i + 1) % 10 == 0:
            print(f"  HumanEval {i+1}/{len(records)} | Pass@1: {correct/total*100:.1f}%", flush=True)
    print(f"  Result (HumanEval ChatML R={depth}): {correct}/{total} ({correct/total*100:.1f}%) | First 20: {first20_correct}/20 ({first20_correct/20*100:.1f}%)", flush=True)
    return {
        'pass_at_1': correct / total,
        'correct': correct,
        'total': total,
        'first20_pass_at_1': first20_correct / 20.0,
        'first20_correct': first20_correct,
        'mode': 'chatml',
        'details': details,
    }


def bench_ifeval(eng: GRPOEngine, num_samples=50, depth=8):
    print(f"\n[Bench] IFEval Instruction Following (N={num_samples}, R={depth})...", flush=True)
    records = json.loads(Path('assets/evaluation/ifeval.json').read_text())['records'][:num_samples]
    strict_ok = loose_ok = inst_strict_ok = inst_loose_ok = inst_total = 0
    for i, row in enumerate(records):
        resp = eng.generate_chat(row['prompt'], max_new_tokens=512, depth=depth, temperature=0.0)
        sc = score_ifeval(row, resp)
        strict_ok += int(sc['strict_prompt'])
        loose_ok += int(sc['loose_prompt'])
        inst_strict_ok += sum(sc['strict_instructions'])
        inst_loose_ok += sum(sc['loose_instructions'])
        inst_total += len(row['instruction_id_list'])
        if (i + 1) % 10 == 0:
            print(f"  IFEval {i+1}/{len(records)} | Strict Prompt: {strict_ok/(i+1)*100:.1f}% | Loose Prompt: {loose_ok/(i+1)*100:.1f}%", flush=True)
    n = len(records)
    print(f"  Result (IFEval R={depth}): Strict Prompt={strict_ok/n*100:.1f}% | Loose Prompt={loose_ok/n*100:.1f}%", flush=True)
    return {
        'strict_prompt_accuracy': strict_ok / n,
        'loose_prompt_accuracy': loose_ok / n,
        'strict_instruction_accuracy': inst_strict_ok / max(1, inst_total),
        'loose_instruction_accuracy': inst_loose_ok / max(1, inst_total),
        'total': n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/grpo_final.pt')
    p.add_argument('--output', default='results/grpo_final_benchmark_results.json')
    p.add_argument('--device', default='mps')
    args = p.parse_args()

    out_path = Path(args.output)
    results = json.loads(out_path.read_text()) if out_path.exists() else {'metadata': {'device': args.device, 'timestamp': time.time()}}

    def save():
        out_path.write_text(json.dumps(results, indent=2))

    eng = GRPOEngine(args.checkpoint, device=args.device)
    rec = results.setdefault('grpo_final', {
        'checkpoint': args.checkpoint,
        'tokens_seen': 21850544000,
        'phase': 'grpo',
        'supported_context': 8192,
        'enhancements': eng.model.enhancements_config(),
    })
    save()

    if 'performance_scaling' not in rec:
        rec['performance_scaling'] = bench_performance(eng); save()
    if 'compute_scaling_arc_challenge' not in rec:
        rec['compute_scaling_arc_challenge'] = {
            f"R={r}": bench_arc(eng, 'ARC-Challenge', num_samples=100, num_steps=r)
            for r in (1, 2, 4, 6, 8, 16)
        }; save()
    rec['arc_challenge_r8'] = rec['compute_scaling_arc_challenge']['R=8']
    if 'arc_easy_r8' not in rec:
        rec['arc_easy_r8'] = bench_arc(eng, 'ARC-Easy', num_samples=100, num_steps=8); save()
    if 'hellaswag_r8' not in rec:
        rec['hellaswag_r8'] = bench_hellaswag(eng, num_samples=100, num_steps=8); save()
    if 'openbookqa_r8' not in rec:
        rec['openbookqa_r8'] = bench_openbookqa(eng, num_samples=100, num_steps=8); save()
    if 'piqa_r8' not in rec:
        rec['piqa_r8'] = bench_piqa(eng, num_samples=200, num_steps=8); save()
    if 'mmlu_5shot_r8' not in rec:
        rec['mmlu_5shot_r8'] = bench_mmlu_5shot(eng, per_subject=5, num_steps=8); save()
    if 'gsm8k_r8' not in rec:
        rec['gsm8k_r8'] = bench_gsm8k(eng, num_samples=50, depth=8); save()
    if 'math500_r8' not in rec:
        rec['math500_r8'] = bench_math500(eng, num_samples=50, depth=8); save()
    if 'humaneval_r8' not in rec:
        rec['humaneval_r8'] = bench_humaneval(eng, num_samples=40, depth=8); save()
    if 'ifeval_r8' not in rec:
        rec['ifeval_r8'] = bench_ifeval(eng, num_samples=50, depth=8); save()

    print(f"\n[DONE] Saved full GRPO benchmark results to {out_path}", flush=True)


if __name__ == '__main__':
    main()
