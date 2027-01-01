"""Checkpoint-native SFT+, Distillation, RPO-DPO, and Batched Verifiable GRPO/RLVR post-training."""
from __future__ import annotations

import argparse
import contextlib
import copy
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from .checkpoint import compact_state, load_checkpoint_bundle
from .evaluate import numeric
from .formatting import encode_chat, tokenizer_identity, validate_tokenizer
from .inference import make_kv_cache
from .model import TrainingModel, attention_context, make_optimizer, run_sandwich_block
from .reference.config import ModelConfig
from .utils import atomic_json


def _autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()


def load_policy_only(checkpoint_path, tokenizer_path, device, *, context=2048):
    saved = load_checkpoint_bundle(checkpoint_path)
    cfg = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
    if not cfg.tie_embeddings or not torch.equal(saved['model']['embedding.weight'], saved['model']['lm_head.weight']):
        raise ValueError('Expected matching tied input/output weights')
    policy = TrainingModel(cfg, initialize=False)
    policy.apply_enhancements_from_dict(saved.get('enhancements'))
    policy.load_state_dict(saved['model'], strict=True)
    policy.to(device=device)
    policy.set_rope(context, max(1.0, context / 2048))
    policy.config.tbptt_steps = max(policy.config.tbptt_steps, 8)
    policy.configure_runtime('core', False)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    validate_tokenizer(tokenizer)
    tok_hash = tokenizer_identity(tokenizer)
    contract_path = Path(tokenizer_path) / 'contract.json'
    expected = saved.get('tokenizer_sha256') or (
        json.loads(contract_path.read_text())['tokenizer_sha256'] if contract_path.is_file() else tok_hash
    )
    if expected != tok_hash:
        raise ValueError('Checkpoint/tokenizer mismatch')

    meta = {
        'tokens_seen': int(saved.get('tokens_seen', saved.get('base_tokens', 0) + saved.get('additional_tokens', 0))),
        'supported_context': max(int(saved.get('supported_context', 2048)), context),
        'rope_presets': saved.get('rope_presets', {'2048': 1}),
        'tokenizer_sha256': tok_hash,
    }
    return policy, tokenizer, meta


def load_policy_and_ref(checkpoint_path, tokenizer_path, device, *, context=2048):
    policy, tokenizer, meta = load_policy_only(checkpoint_path, tokenizer_path, device, context=context)
    ref = copy.deepcopy(policy).to(device=device, dtype=torch.bfloat16 if device.type in ('cuda', 'mps') else torch.float32)
    ref.set_rope(context, max(1.0, context / 2048))
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return policy, ref, tokenizer, meta


def export_checkpoint(model, meta, output_path, *, phase_name):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix('.tmp')
    payload = {
        'model': compact_state(model.state_dict()),
        'model_config': model.config.to_dict(),
        'tokens_seen': meta['tokens_seen'],
        'rope_factor': max(1.0, meta['supported_context'] / 2048),
        'supported_context': meta['supported_context'],
        'rope_presets': meta['rope_presets'],
        'context_quality_validated': False,
        'tokenizer_sha256': meta['tokenizer_sha256'],
        'chat_format': 'chatml-v1',
        'phase': phase_name,
    }
    enh = model.enhancements_config()
    if enh is not None:
        payload['enhancements'] = enh
    torch.save(payload, temp)
    os.replace(temp, output_path)


def _deterministic_state(model, length, d_model, device, dtype, seed):
    if model.learned_init_state is not None and model.learned_init_state.mode == 'learned':
        dummy = torch.empty((1, length, d_model), device=device, dtype=dtype)
        return model.resolve_initial_state(dummy)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    buf = torch.empty((1, length, d_model), device='cpu', dtype=torch.float32)
    noise = model.initialize_state(buf, generator=gen).to(device=device, dtype=dtype)
    if model.learned_init_state is not None:
        return model.learned_init_state.build(noise, noise_fn=lambda _: noise)
    return noise


def sequence_token_logprobs(model, input_ids, labels, *, depth, initial_state, chunk_tokens=256):
    """Compute per-supervised-token log-probabilities for a [1, T] sequence."""
    hidden = model.hidden(input_ids, depth=depth, initial_state=initial_state)[0, :-1]
    targets = labels[0, 1:]
    mask = targets != -100
    h_sup = hidden[mask]
    y_sup = targets[mask]
    if y_sup.numel() == 0:
        return hidden.new_zeros((0,), dtype=torch.float32)

    def _chunk_logprobs(features, weight, tgts):
        logits = F.linear(features, weight).float()
        return -F.cross_entropy(logits, tgts, reduction='none')

    parts = []
    for start in range(0, y_sup.numel(), chunk_tokens):
        args = (h_sup[start:start + chunk_tokens], model.lm_head.weight, y_sup[start:start + chunk_tokens])
        if model.training and torch.is_grad_enabled():
            parts.append(checkpoint(_chunk_logprobs, *args, use_reentrant=False))
        else:
            parts.append(_chunk_logprobs(*args))
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Verifiers (Math with \boxed{} & fractions, Python execution, Writing constraints)
# ---------------------------------------------------------------------------

def _extract_boxed(text: str):
    idx = text.rfind('\\boxed{')
    if idx < 0:
        return None
    start = idx + len('\\boxed{')
    depth = 1
    for i in range(start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return None


def _parse_math_number(raw: str):
    if raw is None:
        return None
    s = str(raw).strip().replace(',', '').replace('$', '')
    frac_m = re.fullmatch(r'\\d?frac\{([^}]+)\}\{([^}]+)\}', s)
    if frac_m:
        try:
            return float(Fraction(frac_m.group(1).strip()) / Fraction(frac_m.group(2).strip()))
        except (ValueError, ZeroDivisionError):
            pass
    if re.fullmatch(r'-?\d+\s*/\s*-?\d+', s):
        try:
            return float(Fraction(s.replace(' ', '')))
        except (ValueError, ZeroDivisionError):
            pass
    try:
        return float(s)
    except ValueError:
        pass
    val = numeric(s)
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _verify_math(response_text: str, gold_answer) -> float:
    boxed = _extract_boxed(response_text)
    pred = _parse_math_number(boxed) if boxed is not None else _parse_math_number(response_text)
    gold = _parse_math_number(str(gold_answer))
    if pred is None or gold is None or not (math.isfinite(pred) and math.isfinite(gold)):
        return 0.0
    return 1.0 if abs(pred - gold) <= 1e-6 * max(1.0, abs(gold)) else 0.0


def _extract_python(text):
    fenced = re.search(r'```(?:python|py)?[^\S\n]*\n(.*?)(?:```|\Z)', text, re.S | re.I)
    return (fenced.group(1) if fenced else text).strip()


def _verify_code(response_text, row, timeout=5):
    code = _extract_python(response_text)
    test = row['test']
    entry = row.get('entry_point')
    script = f"{code}\n\n{test}\n" + (f"\ncheck({entry})\n" if entry else '')
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as tmp:
        tmp.write(script)
        path = tmp.name
    try:
        res = subprocess.run([sys.executable, '-I', path], capture_output=True, text=True, timeout=timeout)
        return 1.0 if res.returncode == 0 else 0.0
    except (subprocess.TimeoutExpired, OSError):
        return 0.0
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _verify_constraints(response_text: str, constraints: dict) -> float:
    checks = []
    text = response_text.strip()
    words = re.findall(r'\b\w+\b', text)
    if 'min_words' in constraints:
        checks.append(len(words) >= int(constraints['min_words']))
    if 'max_words' in constraints:
        checks.append(len(words) <= int(constraints['max_words']))
    if 'must_include' in constraints:
        lower = text.lower()
        for kw in constraints['must_include']:
            checks.append(str(kw).lower() in lower)
    if 'forbid' in constraints:
        lower = text.lower()
        for kw in constraints['forbid']:
            checks.append(str(kw).lower() not in lower)
    if constraints.get('json_only'):
        candidate = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.S | re.I).strip()
        try:
            json.loads(candidate)
            checks.append(True)
        except Exception:
            checks.append(False)
    if 'exact_bullets' in constraints:
        bullets = [ln for ln in text.splitlines() if re.match(r'^\s*[-*]\s+\S', ln)]
        checks.append(len(bullets) == int(constraints['exact_bullets']))
    if 'exact_paragraphs' in constraints:
        paras = [p for p in re.split(r'\n\s*\n', text) if p.strip()]
        checks.append(len(paras) == int(constraints['exact_paragraphs']))
    if not checks:
        return 0.0
    return sum(1.0 for c in checks if c) / len(checks)


def score_rollout(text, row):
    kind = row.get('kind')
    if kind is None:
        if 'test' in row:
            kind = 'code'
        elif 'constraints' in row:
            kind = 'constraint'
        else:
            kind = 'math'
    if kind == 'math':
        return _verify_math(text, row['answer'])
    if kind == 'code':
        return _verify_code(text, row)
    if kind == 'constraint':
        return _verify_constraints(text, row['constraints'])
    raise ValueError(f'Unknown GRPO task kind: {kind}')


# ---------------------------------------------------------------------------
# Enhanced SFT / Sequence-KD / Rejection Sampling (sft_plus)
# ---------------------------------------------------------------------------

def _load_jsonl(path):
    """Read newline-delimited JSON without splitting on Unicode line separators (U+2028/U+2029)."""
    with Path(path).open('r', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _encode_sft_record(record, tokenizer, max_length, *, verify_traces=False):
    if 'messages' in record:
        messages = record['messages']
        assistant_text = '\n'.join(m['content'] for m in messages if m.get('role') == 'assistant')
    else:
        resp = record.get('teacher_response') or record.get('response')
        if resp is None or 'prompt' not in record:
            return None
        messages = [{'role': 'user', 'content': record['prompt']}, {'role': 'assistant', 'content': resp}]
        assistant_text = resp
    if verify_traces and any(k in record for k in ('answer', 'test', 'constraints')):
        if score_rollout(assistant_text, record) < 1.0:
            return None
    ids, labels = encode_chat(messages, tokenizer)
    if len(ids) > max_length or len(ids) < 2:
        return None
    if not any(lbl != -100 for lbl in labels[1:]):
        return None
    return torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def run_sft_plus(
    checkpoint_path,
    dataset_path,
    output_dir,
    *,
    tokenizer_path='assets/tokenizer',
    device='cuda',
    context=2048,
    lr=1e-5,
    epochs=1,
    batch_size=8,
    depths=(4, 6, 8),
    depth_weights=(0.2, 0.3, 0.5),
    loop_lora_rank=16,
    loop_lora_alpha=32.0,
    lora_only=False,
    train_halting=True,
    halt_loss_coef=0.1,
    learned_init_state=None,
    kv_share_interval=1,
    neftune_alpha=5.0,
    verify_traces=False,
    seed=42,
    save_every=200,
    max_steps=None,
):
    """Enhanced SFT / Sequence-KD with per-loop LoRA, multi-depth loss, HaltingGate, KV sharing, and NEFTune."""
    dev = torch.device(device)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    model, tokenizer, meta = load_policy_only(checkpoint_path, tokenizer_path, dev, context=context)
    model.config.tbptt_steps = max(depths)
    model.supervised_only = True

    if loop_lora_rank > 0 and model.loop_adapters is None:
        model.enable_loop_adapters(max_loops=max(depths), rank=loop_lora_rank, alpha=loop_lora_alpha)
    if train_halting and model.halting_gate is None:
        model.enable_halting_gate()
    if learned_init_state and model.learned_init_state is None:
        model.enable_learned_init_state(mode=learned_init_state)
    if kv_share_interval > 1:
        model.set_kv_share_interval(kv_share_interval)

    if lora_only:
        for p in model.parameters():
            p.requires_grad_(False)
        for mod in (model.loop_adapters, model.halting_gate, model.learned_init_state):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError('lora_only=True requires at least one enhancement module enabled')

    raw_records = _load_jsonl(dataset_path)
    samples = [s for rec in raw_records
               if (s := _encode_sft_record(rec, tokenizer, context, verify_traces=verify_traces)) is not None]
    if not samples:
        raise ValueError('No SFT+ records survived filtering / context length check')

    trainable_decay, trainable_no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (trainable_decay if p.ndim >= 2 else trainable_no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': trainable_decay, 'weight_decay': 0.01}, {'params': trainable_no_decay, 'weight_decay': 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=dev.type == 'cuda',
    )

    rng = random.Random(seed)
    metrics_path = out / 'sft_plus_metrics.jsonl'
    step = 0
    total_steps_target = max(1, (len(samples) * epochs + batch_size - 1) // batch_size)
    if max_steps is not None:
        total_steps_target = min(total_steps_target, max_steps)
    warmup_steps = max(1, int(0.05 * total_steps_target))

    for epoch in range(epochs):
        indices = list(range(len(samples)))
        rng.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
            if max_steps is not None and step >= max_steps:
                break
            batch_idx = indices[offset:offset + batch_size]
            if step < warmup_steps:
                cur_lr = lr * (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / max(1, total_steps_target - warmup_steps)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
            for group in optimizer.param_groups:
                group['lr'] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            model.train()
            total_sup = sum(int((samples[i][1][:, 1:] != -100).sum().item()) for i in batch_idx)
            total_sup = max(1, total_sup)
            loss_acc = 0.0
            for j, idx in enumerate(batch_idx):
                ids, lbl = samples[idx]
                ids_in, lbl_tgt = ids[:, :-1].to(dev), lbl[:, 1:].to(dev)
                st_seed = seed * 1009 + step * 131 + j
                init_state = _deterministic_state(
                    model, ids_in.shape[1], model.config.d_model, dev, model.embedding.weight.dtype, st_seed
                )
                with attention_context(dev), _autocast(dev):
                    loss = model.multi_depth_loss_sum(
                        ids_in, lbl_tgt, depths=depths, depth_weights=depth_weights,
                        initial_state=init_state, neftune_alpha=neftune_alpha,
                        halt_loss_coef=halt_loss_coef if train_halting else 0.0,
                    ) / total_sup
                loss.backward()
                loss_acc += float(loss.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, foreach=True
            ).item())
            if not math.isfinite(loss_acc) or not math.isfinite(grad_norm):
                raise RuntimeError('Nonfinite SFT+ loss or gradient')
            optimizer.step()
            step += 1
            rec = {
                'step': step, 'epoch': epoch, 'loss': loss_acc, 'grad_norm': grad_norm,
                'lr': cur_lr, 'supervised_tokens': total_sup,
            }
            with metrics_path.open('a') as stream:
                stream.write(json.dumps(rec) + '\n')
            if save_every and step % save_every == 0:
                export_checkpoint(model, meta, out / f'sft_plus_step_{step:06d}.pt', phase_name='sft_plus')

    final_path = out / 'sft_plus_final.pt'
    export_checkpoint(model, meta, final_path, phase_name='sft_plus')
    atomic_json(out / 'sft_plus_summary.json', {
        'steps': step, 'samples': len(samples), 'final_checkpoint': str(final_path),
        'enhancements': model.enhancements_config(),
    })
    return final_path


# ---------------------------------------------------------------------------
# DPO (with optional RPO / NLL anchor)
# ---------------------------------------------------------------------------

def _encode_dpo_record(record, tokenizer, max_length):
    if 'chosen_messages' in record and 'rejected_messages' in record:
        c_ids, c_lbl = encode_chat(record['chosen_messages'], tokenizer)
        r_ids, r_lbl = encode_chat(record['rejected_messages'], tokenizer)
    else:
        if 'messages' in record:
            base_msgs = list(record['messages'])
        elif 'prompt' in record:
            base_msgs = [{'role': 'user', 'content': record['prompt']}]
        else:
            return None
        c_ids, c_lbl = encode_chat(base_msgs + [{'role': 'assistant', 'content': record['chosen']}], tokenizer)
        r_ids, r_lbl = encode_chat(base_msgs + [{'role': 'assistant', 'content': record['rejected']}], tokenizer)
    if len(c_ids) > max_length or len(r_ids) > max_length or len(c_ids) < 2 or len(r_ids) < 2:
        return None
    return (
        torch.tensor([c_ids], dtype=torch.long),
        torch.tensor([c_lbl], dtype=torch.long),
        torch.tensor([r_ids], dtype=torch.long),
        torch.tensor([r_lbl], dtype=torch.long),
    )


def run_dpo(
    checkpoint_path,
    dataset_path,
    output_dir,
    *,
    tokenizer_path='assets/tokenizer',
    device='cuda',
    context=2048,
    beta=0.1,
    sft_coef=0.0,
    lr=5e-7,
    epochs=1,
    batch_size=8,
    depths=(4, 6, 8),
    seed=42,
    save_every=100,
    max_steps=None,
):
    dev = torch.device(device)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    policy, ref, tokenizer, meta = load_policy_and_ref(checkpoint_path, tokenizer_path, dev, context=context)
    policy.config.tbptt_steps = max(depths)

    raw_records = _load_jsonl(dataset_path)
    pairs = [p for rec in raw_records if (p := _encode_dpo_record(rec, tokenizer, context)) is not None]
    if not pairs:
        raise ValueError('No DPO pairs fit inside the configured context window')

    optimizer = make_optimizer(policy, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    metrics_path = out / 'dpo_metrics.jsonl'
    step = 0
    total_steps_target = max(1, (len(pairs) * epochs + batch_size - 1) // batch_size)
    if max_steps is not None:
        total_steps_target = min(total_steps_target, max_steps)

    for epoch in range(epochs):
        indices = list(range(len(pairs)))
        rng.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
            if max_steps is not None and step >= max_steps:
                break
            batch_idx = indices[offset:offset + batch_size]
            depth = rng.choice(depths)
            progress = step / max(1, total_steps_target)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
            for group in optimizer.param_groups:
                group['lr'] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            policy.train()
            loss_acc = 0.0
            acc_hits = 0
            margins = []
            for j, idx in enumerate(batch_idx):
                c_ids, c_lbl, r_ids, r_lbl = [t.to(dev) for t in pairs[idx]]
                state_seed = seed * 1009 + step * 131 + j
                c_state = _deterministic_state(policy, c_ids.shape[1], policy.config.d_model, dev, policy.embedding.weight.dtype, state_seed)
                r_state = _deterministic_state(policy, r_ids.shape[1], policy.config.d_model, dev, policy.embedding.weight.dtype, state_seed + 1)

                with torch.no_grad(), attention_context(dev), _autocast(dev):
                    ref_w = sequence_token_logprobs(ref, c_ids, c_lbl, depth=depth, initial_state=c_state.to(ref.embedding.weight.dtype)).sum()
                    ref_l = sequence_token_logprobs(ref, r_ids, r_lbl, depth=depth, initial_state=r_state.to(ref.embedding.weight.dtype)).sum()
                with attention_context(dev), _autocast(dev):
                    pi_w_toks = sequence_token_logprobs(policy, c_ids, c_lbl, depth=depth, initial_state=c_state)
                    pi_l_toks = sequence_token_logprobs(policy, r_ids, r_lbl, depth=depth, initial_state=r_state)
                    logits_diff = (pi_w_toks.sum() - ref_w) - (pi_l_toks.sum() - ref_l)
                    dpo_loss = -F.logsigmoid(beta * logits_diff)
                    if sft_coef > 0.0 and pi_w_toks.numel() > 0:
                        dpo_loss = dpo_loss + float(sft_coef) * (-pi_w_toks.mean())
                    loss = dpo_loss / len(batch_idx)
                loss.backward()
                loss_acc += float(loss.detach().item())
                margin = float((beta * logits_diff).detach().item())
                margins.append(margin)
                if margin > 0:
                    acc_hits += 1

            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, foreach=True).item())
            if not math.isfinite(loss_acc) or not math.isfinite(grad_norm):
                raise RuntimeError('Nonfinite DPO loss or gradient')
            optimizer.step()
            step += 1
            rec = {
                'step': step, 'epoch': epoch, 'depth': depth, 'loss': loss_acc,
                'accuracy': acc_hits / len(batch_idx), 'mean_margin': sum(margins) / len(margins),
                'grad_norm': grad_norm, 'lr': cur_lr,
            }
            with metrics_path.open('a') as stream:
                stream.write(json.dumps(rec) + '\n')
            if save_every and step % save_every == 0:
                export_checkpoint(policy, meta, out / f'dpo_step_{step:06d}.pt', phase_name='dpo')

    final_path = out / 'dpo_final.pt'
    export_checkpoint(policy, meta, final_path, phase_name='dpo')
    atomic_json(out / 'dpo_summary.json', {'steps': step, 'pairs': len(pairs), 'final_checkpoint': str(final_path)})
    return final_path


# ---------------------------------------------------------------------------
# Fast Batched Verifiable GRPO / Dr. GRPO RLVR
# ---------------------------------------------------------------------------

@torch.no_grad()
def _cached_step(model, inp, cache, states, depth):
    start = cache.position
    cos, sin = model._rope(inp.shape[1], start, inp.device)
    h = model.embedding(inp) * model.embedding_multiplier
    for i, block in enumerate(model.prelude):
        h = block(h, cos, sin, cache=cache, cache_key=('prelude', 0, i))
    s = states[:, start:start + inp.shape[1]]
    interval = model.kv_share_interval
    group_kvs = None
    for r in range(depth):
        cat = torch.cat((s, h), -1)
        s = model.adapter(cat)
        loop_idx = model.loop_adapters.clamp_loop(r) if model.loop_adapters is not None else None
        if loop_idx is not None:
            s = s + model.loop_adapters.adapter_loras[loop_idx](cat)
        share_owner = (r % interval) == 0
        new_kvs = [] if (interval > 1 and share_owner) else None
        for i, block in enumerate(model.core):
            lora = model.loop_adapters.block_loras[loop_idx][i] if loop_idx is not None else None
            if interval == 1:
                s = run_sandwich_block(block, s, cos, sin, lora=lora, cache=cache, cache_key=('core', r, i))
            elif share_owner:
                s, kv_i = run_sandwich_block(block, s, cos, sin, lora=lora,
                                             cache=cache, cache_key=('core', r, i), return_kv=True)
                new_kvs.append(kv_i)
            else:
                s = run_sandwich_block(block, s, cos, sin, lora=lora, cache=cache, shared_kv=group_kvs[i])
        if new_kvs is not None:
            group_kvs = new_kvs
    x = model.final_norm(s)
    for i, block in enumerate(model.coda):
        x = block(x, cos, sin, cache=cache, cache_key=('coda', 0, i))
    x = model.final_norm(x)
    cache.position += inp.shape[1]
    return model.lm_head(x[:, -1]).float()


@torch.no_grad()
def _sample_rollout_batch(model, tokenizer, prompt_ids, group_size, depth, max_new_tokens,
                          temperature, top_p, seeds, device, *, kv_cache_type='bf16'):
    """Generate all `group_size` rollouts for one prompt in a single batched pass."""
    total_cap = len(prompt_ids) + max_new_tokens
    cache = make_kv_cache(total_cap, kv_cache_type=kv_cache_type)
    dtype = model.embedding.weight.dtype
    states = torch.cat(
        [_deterministic_state(model, total_cap, model.config.d_model, device, dtype, s) for s in seeds],
        dim=0,
    )
    rngs = [torch.Generator(device='cpu').manual_seed(s) for s in seeds]

    prompt_batch = torch.tensor([prompt_ids], device=device, dtype=torch.long).expand(group_size, -1).contiguous()
    logits = _cached_step(model, prompt_batch, cache, states, depth)

    finished = [False] * group_size
    gens = [[] for _ in range(group_size)]
    for _ in range(max_new_tokens):
        next_tokens = []
        for g in range(group_size):
            if finished[g]:
                next_tokens.append(0)
                continue
            if temperature <= 0:
                tok = int(logits[g].argmax(-1).item())
            else:
                scores, indices = (logits[g] / temperature).sort(descending=True)
                probs = scores.softmax(-1)
                remove = probs.cumsum(-1) - probs > top_p
                probs = probs.masked_fill(remove, 0)
                probs = probs / probs.sum()
                tok = int(indices[torch.multinomial(probs.cpu(), 1, generator=rngs[g])].item())
            gens[g].append(tok)
            if tok in (0, 2) or len(gens[g]) >= max_new_tokens:
                finished[g] = True
            next_tokens.append(0 if finished[g] else tok)
        if all(finished):
            break
        inp = torch.tensor(next_tokens, device=device, dtype=torch.long).unsqueeze(1)
        logits = _cached_step(model, inp, cache, states, depth)

    results = []
    for g in range(group_size):
        text = tokenizer.decode([t for t in gens[g] if t not in (0, 1, 2)], skip_special_tokens=True)
        results.append((gens[g], seeds[g], text))
    return results


def run_grpo(
    checkpoint_path,
    dataset_path,
    output_dir,
    *,
    tokenizer_path='assets/tokenizer',
    device='cuda',
    context=2048,
    group_size=4,
    kl_coef=0.04,
    lr=5e-7,
    max_new_tokens=384,
    temperature=0.7,
    top_p=0.95,
    depths=(6, 8),
    steps=100,
    dr_grpo=False,
    kv_cache_type='bf16',
    seed=42,
    save_every=50,
):
    dev = torch.device(device)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    policy, ref, tokenizer, meta = load_policy_and_ref(checkpoint_path, tokenizer_path, dev, context=context)
    policy.config.tbptt_steps = max(depths)

    prompts = _load_jsonl(dataset_path)
    if not prompts:
        raise ValueError('Empty GRPO prompt dataset')

    optimizer = make_optimizer(policy, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    metrics_path = out / 'grpo_metrics.jsonl'

    for step in range(1, steps + 1):
        row = prompts[(step - 1) % len(prompts)]
        if (step - 1) % len(prompts) == 0:
            rng.shuffle(prompts)
            row = prompts[0]
        messages = row.get('messages') or [{'role': 'user', 'content': row['prompt']}]
        prompt_ids, _ = encode_chat(messages, tokenizer, generation=True)
        if len(prompt_ids) + max_new_tokens > context:
            continue
        depth = rng.choice(depths)

        policy.eval()
        r_seeds = [seed * 1009 + step * 37 + g for g in range(group_size)]
        with attention_context(dev), _autocast(dev):
            batch_out = _sample_rollout_batch(
                policy, tokenizer, prompt_ids, group_size, depth, max_new_tokens,
                temperature, top_p, r_seeds, dev, kv_cache_type=kv_cache_type,
            )
        rollouts = [(gen_ids, r_seed) for gen_ids, r_seed, _ in batch_out]
        rewards = [score_rollout(text, row) for _, _, text in batch_out]

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        if std_r <= 1e-6:
            rec = {'step': step, 'depth': depth, 'mean_reward': mean_r, 'skipped': True}
            with metrics_path.open('a') as stream:
                stream.write(json.dumps(rec) + '\n')
            continue

        advs = [(r - mean_r) if dr_grpo else (r - mean_r) / (std_r + 1e-6) for r in rewards]
        optimizer.zero_grad(set_to_none=True)
        policy.train()
        total_loss_val = 0.0
        total_kl_val = 0.0
        for (gen_ids, r_seed), adv in zip(rollouts, advs):
            if not gen_ids:
                continue
            full = prompt_ids + gen_ids
            labels = [-100] * len(prompt_ids) + gen_ids
            ids_t = torch.tensor([full], device=dev, dtype=torch.long)
            lbl_t = torch.tensor([labels], device=dev, dtype=torch.long)
            init_state = _deterministic_state(policy, len(full), policy.config.d_model, dev, policy.embedding.weight.dtype, r_seed)
            with torch.no_grad(), attention_context(dev), _autocast(dev):
                ref_tok = sequence_token_logprobs(ref, ids_t, lbl_t, depth=depth, initial_state=init_state.to(ref.embedding.weight.dtype))
            with attention_context(dev), _autocast(dev):
                pi_tok = sequence_token_logprobs(policy, ids_t, lbl_t, depth=depth, initial_state=init_state)
                k3 = torch.exp((ref_tok - pi_tok).clamp(-10.0, 10.0)) - (ref_tok - pi_tok) - 1.0
                per_tok = -adv * pi_tok + kl_coef * k3
                if dr_grpo:
                    obj = per_tok.sum() / (max(1, max_new_tokens) * len(rollouts))
                else:
                    obj = per_tok.mean() / len(rollouts)
            obj.backward()
            total_loss_val += float(obj.detach().item())
            total_kl_val += float(k3.mean().detach().item()) / len(rollouts)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, foreach=True).item())
        if not math.isfinite(total_loss_val) or not math.isfinite(grad_norm):
            raise RuntimeError('Nonfinite GRPO loss or gradient')
        optimizer.step()
        rec = {'step': step, 'depth': depth, 'mean_reward': mean_r, 'loss': total_loss_val,
               'kl': total_kl_val, 'grad_norm': grad_norm, 'skipped': False}
        with metrics_path.open('a') as stream:
            stream.write(json.dumps(rec) + '\n')
        if save_every and step % save_every == 0:
            export_checkpoint(policy, meta, out / f'grpo_step_{step:06d}.pt', phase_name='grpo')

    final_path = out / 'grpo_final.pt'
    export_checkpoint(policy, meta, final_path, phase_name='grpo')
    atomic_json(out / 'grpo_summary.json', {'steps': steps, 'final_checkpoint': str(final_path)})
    return final_path


# ---------------------------------------------------------------------------
# AOPD: Asymmetric + Advantage-Weighted On-Policy Self-Distillation
# (arXiv:2605.06387 + arXiv:2610.31563)
# ---------------------------------------------------------------------------

def _build_privileged_teacher_messages(row: dict) -> list[dict]:
    """Build privileged-context teacher prompt sharing the student's exact tokenizer."""
    base_messages = row.get('messages') or [{'role': 'user', 'content': row['prompt']}]
    teacher_trace = (
        row.get('teacher_response')
        or row.get('solution')
        or row.get('reference_code')
        or row.get('code')
        or ''
    ).strip()
    answer = row.get('answer')
    hint_parts = []
    if teacher_trace:
        hint_parts.append(f"Reference solution:\n{teacher_trace[:1800]}")
    if answer is not None:
        hint_parts.append(f"Verified final answer: \\boxed{{{answer}}}")
    if not hint_parts:
        return list(base_messages)
    hint_block = "\n".join(hint_parts)
    sys_msg = {
        'role': 'system',
        'content': (
            "You are a careful reference teacher. Use the verified reference below to produce "
            "a clear, accurate step-by-step response without mentioning that you saw a reference.\n\n"
            f"{hint_block}"
        ),
    }
    return [sys_msg] + [m for m in base_messages if m.get('role') != 'system']


def _supervised_hidden(model, input_ids, labels, *, depth, initial_state):
    hidden = model.hidden(input_ids, depth=depth, initial_state=initial_state)[0, :-1]
    targets = labels[0, 1:]
    mask = targets != -100
    return hidden[mask], targets[mask]


def aopd_chunked_token_loss(
    h_student,
    h_teacher,
    h_ref,
    targets,
    student_lm_head,
    teacher_lm_head,
    *,
    rl_adv: float,
    reward: float,
    mode: str = 'aopd',
    dist_coef: float = 0.5,
    fkl_coef: float = 0.5,
    kl_coef: float = 0.02,
    topk_support: int = 64,
    chunk_tokens: int = 128,
    use_checkpoint: bool = True,
):
    """Chunked token-level OPD / Asymmetric AOPD / Advantage-Weighted AOPD loss.

    Modes:
      - 'vanilla_opd': symmetric reverse-KL policy gradient on all tokens.
      - 'asymmetric_aopd' (arXiv:2605.06387): PG exploitation on A_t > 0, localized top-K
        forward KL imitation on A_t <= 0 (fixes small-student exploration black holes).
      - 'aopd' (arXiv:2605.06387 + arXiv:2610.31563): asymmetric token update + counterfactual
        advantage teacher gating weighted by terminal verifiable reward.
    """
    n_toks = targets.numel()
    if n_toks == 0:
        zero = h_student.new_zeros((), dtype=torch.float32)
        return zero, {'entropy': 0.0, 'pos_frac': 0.0, 'teacher_kl': 0.0, 'ref_kl': 0.0}

    def _chunk_eval(hs, ht, hr, y, w_s, w_t):
        logits_s = F.linear(hs, w_s).float()
        logp_s = F.log_softmax(logits_s, dim=-1)
        probs_s = logp_s.exp()
        entropy = -(probs_s * logp_s).sum(dim=-1)
        pi_tok = logp_s.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            logits_t = F.linear(ht, w_t).float()
            logp_t = F.log_softmax(logits_t, dim=-1)
            t_tok = logp_t.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            k = min(int(topk_support), logits_t.shape[-1])
            top_logp_t, top_idx = logp_t.topk(k, dim=-1)
            top_p_t = F.softmax(top_logp_t, dim=-1)
            top_log_p_t = F.log_softmax(top_logp_t, dim=-1)

            if hr is not None and kl_coef > 0.0:
                logits_r = F.linear(hr, w_t).float()
                ref_tok = -F.cross_entropy(logits_r, y, reduction='none')
            else:
                ref_tok = None

            dist_adv = (t_tok - pi_tok.detach()).clamp(-5.0, 5.0)
            total_adv = float(rl_adv) + float(dist_coef) * dist_adv

            if mode == 'aopd':
                # Counterfactual teacher weight (arXiv:2610.31563): focus imitation on failed
                # trajectories and high-leverage states where teacher mass exceeds student mass.
                imp_w = torch.exp((t_tok - pi_tok.detach()).clamp(-2.0, 1.0)).clamp(0.25, 2.0)
                outcome_gate = 1.0 - 0.5 * max(0.0, min(1.0, float(reward)))
                teacher_w = outcome_gate * imp_w
            else:
                teacher_w = torch.ones_like(dist_adv)

        # Localized forward KL on renormalized top-K teacher support.
        student_top_logp = logp_s.gather(-1, top_idx)
        fkl_tok = (top_p_t * (top_log_p_t - student_top_logp)).sum(dim=-1).clamp(min=0.0)

        if ref_tok is not None:
            diff = (ref_tok - pi_tok).clamp(-10.0, 10.0)
            k3 = torch.exp(diff) - diff - 1.0
        else:
            k3 = torch.zeros_like(pi_tok)

        if mode == 'vanilla_opd':
            per_tok = -total_adv * pi_tok + float(kl_coef) * k3
            pos_mask = (total_adv > 0.0).float()
        elif mode in ('asymmetric_aopd', 'aopd'):
            pos_mask = (total_adv > 0.0).float()
            exploit = -total_adv.clamp(min=0.0) * pi_tok
            imitate = float(fkl_coef) * teacher_w * fkl_tok
            per_tok = pos_mask * exploit + (1.0 - pos_mask) * imitate + float(kl_coef) * k3
        else:
            raise ValueError(f'Unknown AOPD mode: {mode}')

        return (
            per_tok.sum(),
            entropy.detach().sum(),
            pos_mask.detach().sum(),
            fkl_tok.detach().sum(),
            k3.detach().sum(),
        )

    loss_sum = h_student.new_zeros((), dtype=torch.float32)
    ent_sum = 0.0
    pos_sum = 0.0
    tkl_sum = 0.0
    rkl_sum = 0.0
    for start in range(0, n_toks, chunk_tokens):
        end = start + chunk_tokens
        hs_c = h_student[start:end]
        ht_c = h_teacher[start:end]
        hr_c = h_ref[start:end] if h_ref is not None else None
        y_c = targets[start:end]
        if use_checkpoint and torch.is_grad_enabled() and hs_c.requires_grad:
            # checkpoint does not accept None nicely across older PyTorch versions; wrap hr_c
            def _fn(a, b, c, d, e, _hr=hr_c):
                return _chunk_eval(a, b, _hr, c, d, e)[0]
            chunk_loss = checkpoint(_fn, hs_c, ht_c, y_c, student_lm_head, teacher_lm_head, use_reentrant=False)
            with torch.no_grad():
                _, e_s, p_s, t_s, r_s = _chunk_eval(hs_c.detach(), ht_c, hr_c, y_c, student_lm_head.detach(), teacher_lm_head)
        else:
            chunk_loss, e_s, p_s, t_s, r_s = _chunk_eval(hs_c, ht_c, hr_c, y_c, student_lm_head, teacher_lm_head)
        loss_sum = loss_sum + chunk_loss
        ent_sum += float(e_s.item())
        pos_sum += float(p_s.item())
        tkl_sum += float(t_s.item())
        rkl_sum += float(r_s.item())

    stats = {
        'entropy': ent_sum / n_toks,
        'pos_frac': pos_sum / n_toks,
        'teacher_kl': tkl_sum / n_toks,
        'ref_kl': rkl_sum / n_toks,
    }
    return loss_sum, stats


def run_aopd(
    checkpoint_path,
    dataset_path,
    output_dir,
    *,
    tokenizer_path='assets/tokenizer',
    device='cuda',
    context=2048,
    mode='aopd',
    group_size=4,
    dist_coef=0.5,
    fkl_coef=0.5,
    kl_coef=0.02,
    topk_support=64,
    lr=5e-7,
    max_new_tokens=384,
    temperature=0.7,
    top_p=0.95,
    student_depths=(4, 8),
    teacher_depth=8,
    steps=150,
    kv_cache_type='int8',
    seed=42,
    save_every=50,
):
    """Run On-Policy Self-Distillation (vanilla_opd, asymmetric_aopd, or full aopd)."""
    if mode not in ('vanilla_opd', 'asymmetric_aopd', 'aopd'):
        raise ValueError(f'Unsupported AOPD mode: {mode}')

    dev = torch.device(device)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    policy, teacher, tokenizer, meta = load_policy_and_ref(
        checkpoint_path, tokenizer_path, dev, context=context,
    )
    policy.config.tbptt_steps = max(max(student_depths), teacher_depth)

    prompts = _load_jsonl(dataset_path)
    if not prompts:
        raise ValueError('Empty AOPD prompt dataset')

    optimizer = make_optimizer(policy, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    metrics_path = out / f'{mode}_metrics.jsonl'
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        row = prompts[(step - 1) % len(prompts)]
        if (step - 1) % len(prompts) == 0:
            rng.shuffle(prompts)
            row = prompts[0]
        messages = row.get('messages') or [{'role': 'user', 'content': row['prompt']}]
        prompt_ids, _ = encode_chat(messages, tokenizer, generation=True)
        teacher_messages = _build_privileged_teacher_messages(row)
        teacher_prompt_ids, _ = encode_chat(teacher_messages, tokenizer, generation=True)
        if max(len(prompt_ids), len(teacher_prompt_ids)) + max_new_tokens > context:
            # Truncate teacher hint if needed while preserving the student prompt.
            if len(prompt_ids) + max_new_tokens > context:
                continue
            teacher_prompt_ids = list(prompt_ids)

        s_depth = rng.choice(student_depths)
        t_depth = max(int(teacher_depth), int(s_depth))

        policy.eval()
        r_seeds = [seed * 1009 + step * 37 + g for g in range(group_size)]
        with attention_context(dev), _autocast(dev):
            batch_out = _sample_rollout_batch(
                policy, tokenizer, prompt_ids, group_size, s_depth, max_new_tokens,
                temperature, top_p, r_seeds, dev, kv_cache_type=kv_cache_type,
            )
        rollouts = [(gen_ids, r_seed) for gen_ids, r_seed, _ in batch_out]
        rewards = [score_rollout(text, row) for _, _, text in batch_out]
        mean_r = sum(rewards) / max(1, len(rewards))

        optimizer.zero_grad(set_to_none=True)
        policy.train()
        total_loss_val = 0.0
        ent_acc = 0.0
        pos_acc = 0.0
        tkl_acc = 0.0
        rkl_acc = 0.0
        valid_rollouts = 0

        for (gen_ids, r_seed), rew in zip(rollouts, rewards):
            if not gen_ids:
                continue
            valid_rollouts += 1
            rl_adv = rew - mean_r

            s_full = prompt_ids + gen_ids
            s_lbl = [-100] * len(prompt_ids) + gen_ids
            s_ids_t = torch.tensor([s_full], device=dev, dtype=torch.long)
            s_lbl_t = torch.tensor([s_lbl], device=dev, dtype=torch.long)
            s_state = _deterministic_state(
                policy, len(s_full), policy.config.d_model, dev, policy.embedding.weight.dtype, r_seed,
            )

            t_full = teacher_prompt_ids + gen_ids
            t_lbl = [-100] * len(teacher_prompt_ids) + gen_ids
            t_ids_t = torch.tensor([t_full], device=dev, dtype=torch.long)
            t_lbl_t = torch.tensor([t_lbl], device=dev, dtype=torch.long)
            t_state = _deterministic_state(
                teacher, len(t_full), teacher.config.d_model, dev, teacher.embedding.weight.dtype, r_seed,
            )

            with torch.no_grad(), attention_context(dev), _autocast(dev):
                h_teacher, y_t = _supervised_hidden(teacher, t_ids_t, t_lbl_t, depth=t_depth, initial_state=t_state)
                if kl_coef > 0.0:
                    h_ref, _ = _supervised_hidden(
                        teacher, s_ids_t, s_lbl_t, depth=s_depth,
                        initial_state=s_state.to(teacher.embedding.weight.dtype),
                    )
                else:
                    h_ref = None

            with attention_context(dev), _autocast(dev):
                h_student, y_s = _supervised_hidden(policy, s_ids_t, s_lbl_t, depth=s_depth, initial_state=s_state)
                assert y_s.shape == y_t.shape and torch.equal(y_s, y_t), 'Student/teacher target token alignment mismatch'
                loss_sum, stats = aopd_chunked_token_loss(
                    h_student, h_teacher, h_ref, y_s,
                    policy.lm_head.weight, teacher.lm_head.weight,
                    rl_adv=rl_adv, reward=rew, mode=mode,
                    dist_coef=dist_coef, fkl_coef=fkl_coef, kl_coef=kl_coef,
                    topk_support=topk_support,
                    use_checkpoint=(dev.type == 'cuda'),
                )
                # Dr. GRPO length-unbiased normalization by fixed max_new_tokens * group_size.
                obj = loss_sum / (max(1, max_new_tokens) * len(rollouts))

            obj.backward()
            total_loss_val += float(obj.detach().item())
            ent_acc += stats['entropy']
            pos_acc += stats['pos_frac']
            tkl_acc += stats['teacher_kl']
            rkl_acc += stats['ref_kl']

        if valid_rollouts == 0:
            continue

        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, foreach=True).item())
        if not math.isfinite(total_loss_val) or not math.isfinite(grad_norm):
            raise RuntimeError(f'Nonfinite {mode} loss or gradient')
        optimizer.step()

        rec = {
            'step': step,
            'mode': mode,
            'student_depth': s_depth,
            'teacher_depth': t_depth,
            'mean_reward': mean_r,
            'loss': total_loss_val,
            'entropy': ent_acc / valid_rollouts,
            'pos_frac': pos_acc / valid_rollouts,
            'teacher_kl': tkl_acc / valid_rollouts,
            'ref_kl': rkl_acc / valid_rollouts,
            'grad_norm': grad_norm,
            'wall_seconds': round(time.perf_counter() - t_start, 2),
        }
        with metrics_path.open('a') as stream:
            stream.write(json.dumps(rec) + '\n')
        if save_every and step % save_every == 0:
            export_checkpoint(policy, meta, out / f'{mode}_step_{step:06d}.pt', phase_name=mode)

    final_path = out / f'{mode}_final.pt'
    export_checkpoint(policy, meta, final_path, phase_name=mode)
    atomic_json(out / f'{mode}_summary.json', {
        'mode': mode,
        'steps': steps,
        'wall_seconds': round(time.perf_counter() - t_start, 2),
        'final_checkpoint': str(final_path),
    })
    return final_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('sft-plus', 'dpo', 'grpo', 'aopd'):
        p = sub.add_parser(name)
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--dataset', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--tokenizer', default='assets/tokenizer')
        p.add_argument('--device', default='cuda')
        p.add_argument('--context', type=int, default=2048)
        p.add_argument('--lr', type=float, default=1e-5 if name == 'sft-plus' else 5e-7)
        p.add_argument('--depths', type=int, nargs='+', default=[4, 8] if name == 'aopd' else ([4, 6, 8] if name != 'grpo' else [6, 8]))
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--save-every', type=int, default=200 if name == 'sft-plus' else 100 if name == 'dpo' else 50)
        if name == 'sft-plus':
            p.add_argument('--epochs', type=int, default=1)
            p.add_argument('--batch-size', type=int, default=8)
            p.add_argument('--depth-weights', type=float, nargs='+', default=[0.2, 0.3, 0.5])
            p.add_argument('--loop-lora-rank', type=int, default=16)
            p.add_argument('--loop-lora-alpha', type=float, default=32.0)
            p.add_argument('--lora-only', action='store_true')
            p.add_argument('--no-halting', action='store_true')
            p.add_argument('--halt-loss-coef', type=float, default=0.1)
            p.add_argument('--learned-init-state', choices=('learned', 'hybrid'), default=None)
            p.add_argument('--kv-share-interval', type=int, default=1)
            p.add_argument('--neftune-alpha', type=float, default=5.0)
            p.add_argument('--verify-traces', action='store_true')
            p.add_argument('--max-steps', type=int)
        elif name == 'dpo':
            p.add_argument('--beta', type=float, default=0.1)
            p.add_argument('--sft-coef', type=float, default=0.1)
            p.add_argument('--epochs', type=int, default=1)
            p.add_argument('--batch-size', type=int, default=8)
            p.add_argument('--max-steps', type=int)
        elif name == 'grpo':
            p.add_argument('--group-size', type=int, default=8)
            p.add_argument('--kl-coef', type=float, default=0.04)
            p.add_argument('--max-new-tokens', type=int, default=384)
            p.add_argument('--temperature', type=float, default=0.7)
            p.add_argument('--top-p', type=float, default=0.95)
            p.add_argument('--steps', type=int, default=200)
            p.add_argument('--dr-grpo', action='store_true')
            p.add_argument('--kv-cache-type', choices=('bf16', 'int8'), default='bf16')
        else:
            p.add_argument('--aopd-mode', choices=('vanilla_opd', 'asymmetric_aopd', 'aopd'), default='aopd')
            p.add_argument('--group-size', type=int, default=4)
            p.add_argument('--dist-coef', type=float, default=0.5)
            p.add_argument('--fkl-coef', type=float, default=0.5)
            p.add_argument('--kl-coef', type=float, default=0.02)
            p.add_argument('--topk-support', type=int, default=64)
            p.add_argument('--teacher-depth', type=int, default=8)
            p.add_argument('--max-new-tokens', type=int, default=384)
            p.add_argument('--temperature', type=float, default=0.7)
            p.add_argument('--top-p', type=float, default=0.95)
            p.add_argument('--steps', type=int, default=150)
            p.add_argument('--kv-cache-type', choices=('bf16', 'int8'), default='int8')
    args = parser.parse_args()
    if args.mode == 'sft-plus':
        run_sft_plus(
            args.checkpoint, args.dataset, args.output, tokenizer_path=args.tokenizer,
            device=args.device, context=args.context, lr=args.lr, epochs=args.epochs,
            batch_size=args.batch_size, depths=tuple(args.depths), depth_weights=tuple(args.depth_weights),
            loop_lora_rank=args.loop_lora_rank, loop_lora_alpha=args.loop_lora_alpha,
            lora_only=args.lora_only, train_halting=not args.no_halting,
            halt_loss_coef=args.halt_loss_coef, learned_init_state=args.learned_init_state,
            kv_share_interval=args.kv_share_interval, neftune_alpha=args.neftune_alpha,
            verify_traces=args.verify_traces, seed=args.seed, save_every=args.save_every,
            max_steps=args.max_steps,
        )
    elif args.mode == 'dpo':
        run_dpo(args.checkpoint, args.dataset, args.output, tokenizer_path=args.tokenizer,
                device=args.device, context=args.context, beta=args.beta, sft_coef=args.sft_coef,
                lr=args.lr, epochs=args.epochs, batch_size=args.batch_size, depths=tuple(args.depths),
                seed=args.seed, save_every=args.save_every, max_steps=args.max_steps)
    elif args.mode == 'grpo':
        run_grpo(args.checkpoint, args.dataset, args.output, tokenizer_path=args.tokenizer,
                 device=args.device, context=args.context, group_size=args.group_size,
                 kl_coef=args.kl_coef, lr=args.lr, max_new_tokens=args.max_new_tokens,
                 temperature=args.temperature, top_p=args.top_p, depths=tuple(args.depths),
                 steps=args.steps, dr_grpo=args.dr_grpo, kv_cache_type=args.kv_cache_type,
                 seed=args.seed, save_every=args.save_every)
    else:
        run_aopd(args.checkpoint, args.dataset, args.output, tokenizer_path=args.tokenizer,
                 device=args.device, context=args.context, mode=args.aopd_mode,
                 group_size=args.group_size, dist_coef=args.dist_coef, fkl_coef=args.fkl_coef,
                 kl_coef=args.kl_coef, topk_support=args.topk_support, lr=args.lr,
                 max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
                 student_depths=tuple(args.depths), teacher_depth=args.teacher_depth,
                 steps=args.steps, kv_cache_type=args.kv_cache_type,
                 seed=args.seed, save_every=args.save_every)


if __name__ == '__main__':
    main()
