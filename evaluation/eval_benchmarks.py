"""Unified, rigorous benchmark evaluation suite for Recurrent-Depth 850M vs Qwen 3.5 0.8B.

Covers:
1. Performance & Latency/Throughput Scaling across Recurrence Depths (R=1, 2, 4, 8, 16, 24, 32)
2. Reasoning: ARC-Challenge, ARC-Easy, HellaSwag (length-normalized log-likelihood)
3. Math: GSM8K (exact numerical match), MATH-500 subset
4. Coding: HumanEval (functional execution unit-test verification)
5. Test-time compute scaling curves
"""

import os
os.environ['HF_HUB_OFFLINE'] = '1'
import sys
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

# Reproducibility
torch.manual_seed(42)
random.seed(42)


# ==============================================================================
# Helper / Evaluation Metrics
# ==============================================================================

def numeric(text):
    """GSM8K / Math numeric answer extractor."""
    if text is None:
        return None
    # If final marker '####' present, check tail
    tail = text.rsplit('####', 1)[-1] if '####' in text else text
    numbers = re.findall(r'-?\d[\d,]*(?:\.\d+)?', tail)
    if not numbers:
        return None
    try:
        return str(Decimal(numbers[-1].replace(',', '')).normalize())
    except InvalidOperation:
        return None


def execute_humaneval_code(code_str, test_str, entry_point, timeout=5):
    """Executes code + test safely in an isolated Python subprocess."""
    full_script = f"{code_str}\n\n{test_str}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(full_script)
        temp_path = f.name

    try:
        res = subprocess.run(
            [sys.executable, '-I', temp_path],
            capture_output=True,
            text=True,
            timeout=timeout
        )
        passed = (res.returncode == 0)
        reason = "passed" if passed else f"returncode_{res.returncode}: {res.stderr[:100]}"
    except subprocess.TimeoutExpired:
        passed = False
        reason = "timeout"
    except Exception as e:
        passed = False
        reason = str(e)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    return passed, reason


def extract_code_block(response, entry_point):
    """Extracts python function from generation response."""
    # Look for markdown code fence
    fenced = re.search(r'```(?:python|py)?[^\S\n]*\n(.*?)(?:```|\Z)', response, re.S | re.I)
    source = (fenced[1] if fenced else response).strip()
    return source


# ==============================================================================
# Recurrent Model Inference Engine Wrapper
# ==============================================================================

class RecurrentEngine:
    def __init__(self, checkpoint_path, tokenizer_path='assets/tokenizer', device='mps'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        tied = torch.equal(ckpt['model']['embedding.weight'], ckpt['model'].get('lm_head.weight', ckpt['model']['embedding.weight']))
        self.model = SuperchargedRecurrentModel(tie_embeddings=tied).to(device=self.device, dtype=torch.bfloat16)
        self.model.load_state_dict(ckpt['model'])
        self.model.eval()
        self.stop_tokens = {0, 2} # <|endoftext|>, <|im_end|>
        self.step = ckpt.get('step', None)
        self.tokens_seen = ckpt.get('tokens_seen', None)

    @torch.inference_mode()
    def compute_log_likelihood(self, context_ids: torch.Tensor, continuation_ids: torch.Tensor, num_steps: int = 16):
        """Computes total and length-normalized log-likelihood for continuation tokens."""
        full_ids = torch.cat([context_ids, continuation_ids], dim=-1)
        B, S = full_ids.shape
        logits, _ = self.model.forward_step(full_ids, 0, num_steps=num_steps)
        
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = full_ids[..., 1:].contiguous()
        
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        cont_len = continuation_ids.size(-1)
        cont_loss = loss[-cont_len:]
        total_ll = -cont_loss.sum().item()
        norm_ll = -cont_loss.mean().item()
        return total_ll, norm_ll

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 256, num_steps: int = 16, temperature: float = 0.0):
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        B, S = input_ids.shape
        
        # Prefill
        logits, cache = self.model.forward_step(input_ids, 0, num_steps=num_steps, logits_to_keep=1)
        curr_token = int(logits[0, -1].argmax().item()) if temperature <= 0 else int(torch.multinomial(F.softmax(logits[0, -1] / temperature, dim=-1), 1).item())
        
        generated = []
        seq_len = S
        for _ in range(max_new_tokens):
            if curr_token in self.stop_tokens:
                break
            generated.append(curr_token)
            
            tok_tensor = torch.tensor([[curr_token]], device=self.device)
            out_logits, cache = self.model.forward_step(tok_tensor, pos_offset=seq_len, caches=cache, num_steps=num_steps, logits_to_keep=1)
            seq_len += 1
            curr_token = int(out_logits[0, -1].argmax().item()) if temperature <= 0 else int(torch.multinomial(F.softmax(out_logits[0, -1] / temperature, dim=-1), 1).item())
            
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


# ==============================================================================
# Qwen 3.5 0.8B Engine Wrapper
# ==============================================================================

class QwenEngine:
    def __init__(self, model_path='benchmarks/chat_pilot/models/qwen', device='mps'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        ).eval().to(self.device)
        self.stop_tokens = {self.tokenizer.eos_token_id, getattr(self.model.generation_config, 'eos_token_id', self.tokenizer.eos_token_id)}

    @torch.inference_mode()
    def compute_log_likelihood(self, context_ids: torch.Tensor, continuation_ids: torch.Tensor, **kwargs):
        full_ids = torch.cat([context_ids, continuation_ids], dim=-1)
        out = self.model(input_ids=full_ids)
        logits = out.logits
        
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = full_ids[..., 1:].contiguous()
        
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        cont_len = continuation_ids.size(-1)
        cont_loss = loss[-cont_len:]
        total_ll = -cont_loss.sum().item()
        norm_ll = -cont_loss.mean().item()
        return total_ll, norm_ll

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 256, **kwargs):
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        out = self.model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
        gen_tokens = out[0][input_ids.size(1):]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


# ==============================================================================
# Benchmarking Routines
# ==============================================================================

def run_performance_bench(engine, recurrence_levels=[1, 2, 4, 8, 16, 24, 32], prompt_len=64, gen_len=30):
    print(f"\n[Bench] Running Performance & Latency Scaling (R={recurrence_levels})...", flush=True)
    results = {}
    is_recurrent = isinstance(engine, RecurrentEngine)
    
    prompt = "The deep architecture of neural networks allows for multi-step reasoning through latent state iterations and test-time compute."
    input_ids = engine.tokenizer.encode(prompt, return_tensors='pt').to(engine.device)
    
    # Warmup
    if is_recurrent:
        _ = engine.model.forward_step(input_ids, 0, num_steps=4)
    else:
        _ = engine.model(input_ids=input_ids)
    if engine.device == 'mps':
        torch.mps.synchronize()
        
    levels = recurrence_levels if is_recurrent else [None]
    
    for r in levels:
        key = f"R={r}" if r is not None else "Qwen-3.5-0.8B"
        eff_layers = (2 + 4 * r + 2) if r is not None else 24
        
        # Measure prefill
        prefill_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            if is_recurrent:
                _ = engine.model.forward_step(input_ids, 0, num_steps=r)
            else:
                _ = engine.model(input_ids=input_ids)
            if engine.device == 'mps':
                torch.mps.synchronize()
            prefill_times.append(time.perf_counter() - t0)
        prefill_ms = min(prefill_times) * 1000
        
        # Measure decode throughput
        t0 = time.perf_counter()
        if is_recurrent:
            _ = engine.generate(prompt, max_new_tokens=gen_len, num_steps=r, temperature=0.0)
        else:
            _ = engine.generate(prompt, max_new_tokens=gen_len)
        if engine.device == 'mps':
            torch.mps.synchronize()
        total_decode_time = time.perf_counter() - t0
        tok_sec = gen_len / total_decode_time
        ms_per_tok = (total_decode_time / gen_len) * 1000
        
        # KV cache memory estimate in MB for 2048 context
        # 2 bytes (bf16) * 2 (K and V) * n_kv_heads * head_dim * layers * max_context / 1e6
        if is_recurrent:
            total_attn_layers = 2 + r * 4 + 2
            kv_cache_mb = (2 * 2 * 11 * 64 * total_attn_layers * 2048) / (1024 * 1024)
        else:
            kv_cache_mb = (2 * 2 * 16 * 128 * 24 * 2048) / (1024 * 1024)
            
        results[key] = {
            'recurrence': r,
            'effective_layers': eff_layers,
            'prefill_ms': round(prefill_ms, 2),
            'ms_per_token': round(ms_per_tok, 2),
            'tokens_per_sec': round(tok_sec, 2),
            'kv_cache_2k_mb': round(kv_cache_mb, 2)
        }
        print(f"  {key:15} | Eff Layers: {eff_layers:3d} | Prefill: {prefill_ms:5.1f}ms | Decode: {ms_per_tok:5.1f}ms/tok ({tok_sec:5.1f} tok/s) | KV Cache: {kv_cache_mb:5.1f}MB")
        
    return results


def run_arc_eval(engine, dataset_name='ARC-Challenge', num_samples=100, num_steps=16):
    print(f"\n[Bench] Running {dataset_name} Evaluation (N={num_samples}, R={num_steps})...")
    ds = load_dataset('allenai/ai2_arc', dataset_name, split=f'test[:{num_samples}]')
    correct_raw = 0
    correct_norm = 0
    total = 0
    
    for i, item in enumerate(ds):
        q = item['question']
        choices = item['choices']['text']
        labels = item['choices']['label']
        ans_key = item['answerKey']
        
        if ans_key in labels:
            label_idx = labels.index(ans_key)
        else:
            continue
            
        ctx = f"Question: {q}\nAnswer:"
        ctx_ids = engine.tokenizer.encode(ctx, return_tensors='pt').to(engine.device)
        
        raw_lls = []
        norm_lls = []
        for choice in choices:
            c_ids = engine.tokenizer.encode(" " + choice.strip(), return_tensors='pt', add_special_tokens=False).to(engine.device)
            if isinstance(engine, RecurrentEngine):
                t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, c_ids, num_steps=num_steps)
            else:
                t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, c_ids)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
            
        pred_raw = int(torch.tensor(raw_lls).argmax().item())
        pred_norm = int(torch.tensor(norm_lls).argmax().item())
        
        if pred_raw == label_idx:
            correct_raw += 1
        if pred_norm == label_idx:
            correct_norm += 1
        total += 1
        
    acc_raw = correct_raw / total if total > 0 else 0
    acc_norm = correct_norm / total if total > 0 else 0
    print(f"  Result ({dataset_name}): Raw Acc: {acc_raw*100:.1f}% | Length-Norm Acc: {acc_norm*100:.1f}% ({total} samples)")
    return {
        'accuracy': acc_raw,
        'accuracy_norm': acc_norm,
        'correct': correct_norm,
        'total': total
    }


def run_hellaswag_eval(engine, num_samples=100, num_steps=16):
    print(f"\n[Bench] Running HellaSwag Evaluation (N={num_samples}, R={num_steps})...")
    ds = load_dataset('Rowan/hellaswag', split=f'validation[:{num_samples}]')
    correct_raw = 0
    correct_norm = 0
    total = 0
    
    for i, item in enumerate(ds):
        ctx = item['ctx']
        endings = item['endings']
        label = int(item['label'])
        
        ctx_ids = engine.tokenizer.encode(ctx, return_tensors='pt').to(engine.device)
        raw_lls = []
        norm_lls = []
        for end in endings:
            end_ids = engine.tokenizer.encode(" " + end.lstrip(), return_tensors='pt', add_special_tokens=False).to(engine.device)
            if isinstance(engine, RecurrentEngine):
                t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, end_ids, num_steps=num_steps)
            else:
                t_ll, n_ll = engine.compute_log_likelihood(ctx_ids, end_ids)
            raw_lls.append(t_ll)
            norm_lls.append(n_ll)
            
        pred_raw = int(torch.tensor(raw_lls).argmax().item())
        pred_norm = int(torch.tensor(norm_lls).argmax().item())
        
        if pred_raw == label:
            correct_raw += 1
        if pred_norm == label:
            correct_norm += 1
        total += 1
        
    acc_raw = correct_raw / total if total > 0 else 0
    acc_norm = correct_norm / total if total > 0 else 0
    print(f"  Result (HellaSwag): Raw Acc: {acc_raw*100:.1f}% | Length-Norm Acc: {acc_norm*100:.1f}% ({total} samples)")
    return {
        'accuracy': acc_raw,
        'accuracy_norm': acc_norm,
        'correct': correct_norm,
        'total': total
    }


def run_gsm8k_eval(engine, num_samples=50, num_steps=16):
    print(f"\n[Bench] Running GSM8K Evaluation (N={num_samples}, R={num_steps})...")
    gsm_file = Path('assets/evaluation/gsm8k.json')
    if gsm_file.exists():
        records = json.loads(gsm_file.read_text())['records'][:num_samples]
    else:
        ds = load_dataset('openai/gsm8k', 'main', split=f'test[:{num_samples}]')
        records = [{'question': x['question'], 'answer': x['answer']} for x in ds]
        
    correct = 0
    total = 0
    
    for i, item in enumerate(records):
        q = item['question']
        gt_answer = numeric(item['answer'])
        prompt = f"<|im_start|>user\n{q}\nExplain your reasoning briefly, then write the final numeric answer after ####.<|im_end|>\n<|im_start|>assistant\n"
        
        if isinstance(engine, RecurrentEngine):
            resp = engine.generate(prompt, max_new_tokens=384, num_steps=num_steps, temperature=0.0)
        else:
            resp = engine.generate(prompt, max_new_tokens=384)
            
        pred_answer = numeric(resp)
        is_correct = (pred_answer is not None and pred_answer == gt_answer)
        if is_correct:
            correct += 1
        total += 1
        if (i + 1) % 10 == 0:
            print(f"  Processed {i+1}/{len(records)} | Acc: {correct/total*100:.1f}%")
            
    acc = correct / total if total > 0 else 0
    print(f"  Result (GSM8K): {correct}/{total} ({acc*100:.1f}%)")
    return {
        'accuracy': acc,
        'correct': correct,
        'total': total
    }


def run_humaneval_eval(engine, num_samples=20, num_steps=16):
    print(f"\n[Bench] Running HumanEval Coding Evaluation (N={num_samples}, R={num_steps})...")
    he_file = Path('assets/evaluation/humaneval.json')
    if he_file.exists():
        records = json.loads(he_file.read_text())['records'][:num_samples]
    else:
        ds = load_dataset('openai/openai_humaneval', split=f'test[:{num_samples}]')
        records = list(ds)
        
    correct = 0
    total = 0
    details = []
    
    for i, item in enumerate(records):
        task_id = item.get('task_id', f'HumanEval/{i}')
        p_prompt = item['prompt']
        p_test = item['test']
        p_entry = item['entry_point']
        
        prompt = (f"<|im_start|>user\nComplete the following Python function. Return only the complete function and any necessary imports in one Python code block.\n\n```python\n{p_prompt.rstrip()}\n```<|im_end|>\n<|im_start|>assistant\n")
        
        if isinstance(engine, RecurrentEngine):
            resp = engine.generate(prompt, max_new_tokens=512, num_steps=num_steps, temperature=0.0)
        else:
            resp = engine.generate(prompt, max_new_tokens=512)
            
        extracted_code = extract_code_block(resp, p_entry)
        
        # If extraction is empty or doesn't have entry point, prepend the prompt
        if p_entry not in extracted_code:
            full_code = p_prompt + "\n" + extracted_code
        else:
            full_code = extracted_code
            
        passed, reason = execute_humaneval_code(full_code, p_test, p_entry, timeout=5)
        if passed:
            correct += 1
        total += 1
        details.append({'task_id': task_id, 'passed': passed, 'reason': reason})
        
    acc = correct / total if total > 0 else 0
    print(f"  Result (HumanEval): Pass@1 = {correct}/{total} ({acc*100:.1f}%)")
    return {
        'pass_at_1': acc,
        'correct': correct,
        'total': total,
        'details': details
    }


def run_compute_scaling_curve(engine, recurrence_levels=[1, 2, 4, 8, 16], dataset='ARC-Challenge', num_samples=50):
    print(f"\n[Bench] Testing Recurrence Compute Scaling Curve on {dataset} (Depths={recurrence_levels})...")
    curve = {}
    for r in recurrence_levels:
        res = run_arc_eval(engine, dataset_name=dataset, num_samples=num_samples, num_steps=r)
        curve[f"R={r}"] = {
            'accuracy_norm': res['accuracy_norm'],
            'accuracy_raw': res['accuracy'],
            'effective_layers': 2 + 4 * r + 2
        }
    print("  Compute Scaling Curve:", {k: f"{v['accuracy_norm']*100:.1f}% ({v['effective_layers']} layers)" for k, v in curve.items()})
    return curve


# ==============================================================================
# Main Runner
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Recurrent Depth 850M & Qwen 3.5 0.8B Benchmark Suite")
    parser.add_argument('--checkpoint', type=str, default='checkpoints/step-000007285-inference.pt')
    parser.add_argument('--qwen_path', type=str, default='benchmarks/chat_pilot/models/qwen')
    parser.add_argument('--model_type', type=str, choices=['recurrent', 'qwen', 'both'], default='recurrent')
    parser.add_argument('--output', type=str, default='results/benchmark_results_current.json')
    parser.add_argument('--device', type=str, default='mps')
    parser.add_argument('--samples_eval', type=int, default=100)
    parser.add_argument('--samples_math', type=int, default=50)
    parser.add_argument('--samples_code', type=int, default=20)
    parser.add_argument('--num_steps', type=int, default=16)
    args = parser.parse_args()

    results = {'metadata': {'device': args.device, 'timestamp': time.time()}}

    # 1. Recurrent Model Evaluation
    if args.model_type in ('recurrent', 'both'):
        print(f"\n=======================================================")
        print(f"EVALUATING RECURRENT MODEL: {args.checkpoint}")
        print(f"=======================================================")
        engine = RecurrentEngine(args.checkpoint, device=args.device)
        
        # Performance profiling across depths
        perf = run_performance_bench(engine, recurrence_levels=[1, 2, 4, 8, 16, 24, 32])
        
        # Compute scaling on ARC-Challenge
        scaling_arc = run_compute_scaling_curve(engine, recurrence_levels=[1, 2, 4, 8, 16], dataset='ARC-Challenge', num_samples=args.samples_eval)
        
        # Core Benchmarks at R=16
        arc_chal = run_arc_eval(engine, dataset_name='ARC-Challenge', num_samples=args.samples_eval, num_steps=args.num_steps)
        arc_easy = run_arc_eval(engine, dataset_name='ARC-Easy', num_samples=args.samples_eval, num_steps=args.num_steps)
        hellaswag = run_hellaswag_eval(engine, num_samples=args.samples_eval, num_steps=args.num_steps)
        gsm8k = run_gsm8k_eval(engine, num_samples=args.samples_math, num_steps=args.num_steps)
        humaneval = run_humaneval_eval(engine, num_samples=args.samples_code, num_steps=args.num_steps)
        
        results['recurrent_model'] = {
            'checkpoint': args.checkpoint,
            'step': engine.step,
            'tokens_seen': engine.tokens_seen,
            'unique_params': 849336576,
            'total_tensor_params': 987748608,
            'performance_scaling': perf,
            'compute_scaling_arc_challenge': scaling_arc,
            'arc_challenge': arc_chal,
            'arc_easy': arc_easy,
            'hellaswag': hellaswag,
            'gsm8k': gsm8k,
            'humaneval': humaneval
        }
        del engine
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        if args.device == 'mps':
            torch.mps.empty_cache()

    # 2. Qwen Baseline Evaluation
    if args.model_type in ('qwen', 'both'):
        print(f"\n=======================================================")
        print(f"EVALUATING QWEN 3.5 0.8B BASELINE: {args.qwen_path}")
        print(f"=======================================================")
        qwen_engine = QwenEngine(args.qwen_path, device=args.device)
        
        qwen_perf = run_performance_bench(qwen_engine)
        qwen_arc_chal = run_arc_eval(qwen_engine, dataset_name='ARC-Challenge', num_samples=args.samples_eval)
        qwen_arc_easy = run_arc_eval(qwen_engine, dataset_name='ARC-Easy', num_samples=args.samples_eval)
        qwen_hellaswag = run_hellaswag_eval(qwen_engine, num_samples=args.samples_eval)
        qwen_gsm8k = run_gsm8k_eval(qwen_engine, num_samples=args.samples_math)
        qwen_humaneval = run_humaneval_eval(qwen_engine, num_samples=args.samples_code)
        
        results['qwen_baseline'] = {
            'model': 'Qwen/Qwen3.5-0.8B',
            'performance': qwen_perf,
            'arc_challenge': qwen_arc_chal,
            'arc_easy': qwen_arc_easy,
            'hellaswag': qwen_hellaswag,
            'gsm8k': qwen_gsm8k,
            'humaneval': qwen_humaneval
        }
        del qwen_engine
        if args.device == 'mps':
            torch.mps.empty_cache()

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[SUCCESS] All benchmarks completed! Saved to {args.output}")

if __name__ == '__main__':
    main()
