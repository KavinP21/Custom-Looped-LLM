"""Checkpoint-native SFT+, Distillation, RPO-DPO, and Batched Verifiable GRPO/RLVR post-training."""
from __future__ import annotations

import argparse
import contextlib
import copy
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import secrets
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from .cache import BatchedStaticKVCache
from .checkpoint import compact_state, load_checkpoint_bundle
from .formatting import encode_chat, tokenizer_identity, validate_tokenizer
from .inference import make_kv_cache
from .model import TrainingModel, attention_context, make_optimizer, run_sandwich_block
from .reference.config import ModelConfig
from .utils import atomic_json


def _autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()


def _load_tokenizer_safe(tokenizer_path):
    """Load local fast tokenizer without triggering custom auto_map remote-code prompts."""
    tok_dir = Path(tokenizer_path)
    tok_json = tok_dir / 'tokenizer.json'
    if tok_json.is_file():
        return PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            bos_token='<|endoftext|>',
            eos_token='<|im_end|>',
            pad_token='<|endoftext|>',
        )
    return AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)


def _validate_enhancements_schema(enh):
    if enh is None:
        return
    if not isinstance(enh, dict):
        raise ValueError(f'Expected enhancements to be a dict or None, got {type(enh).__name__}')
    if enh.get('loop_adapters') is not None and not isinstance(enh['loop_adapters'], dict):
        raise ValueError('enhancements.loop_adapters must be a dict or None')
    if enh.get('learned_init_state') is not None and not isinstance(enh['learned_init_state'], dict):
        raise ValueError('enhancements.learned_init_state must be a dict or None')


def load_policy_only(
    checkpoint_path,
    tokenizer_path,
    device,
    *,
    context=2048,
    allow_context_extrapolation=False,
    allow_unverified_tokenizer=False,
):
    saved = load_checkpoint_bundle(checkpoint_path)
    cfg = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
    if not cfg.tie_embeddings or not torch.equal(saved['model']['embedding.weight'], saved['model']['lm_head.weight']):
        raise ValueError('Expected matching tied input/output weights')
    _validate_enhancements_schema(saved.get('enhancements'))

    saved_supported = int(saved.get('supported_context', cfg.block_size))
    if context > saved_supported and not allow_context_extrapolation:
        raise ValueError(f'Requested context {context} exceeds checkpoint supported_context {saved_supported}')

    policy = TrainingModel(cfg, initialize=False)
    policy.apply_enhancements_from_dict(saved.get('enhancements'))
    policy.load_state_dict(saved['model'], strict=True)
    policy.to(device=device)

    rope_presets = saved.get('rope_presets') or {'2048': 1}
    preset_factor = rope_presets.get(str(context))
    rope_factor = float(preset_factor) if preset_factor is not None else max(1.0, context / float(cfg.block_size))
    policy.set_rope(context, rope_factor)
    policy.config.tbptt_steps = max(policy.config.tbptt_steps, 8)
    policy.configure_runtime('core', False)

    tokenizer = _load_tokenizer_safe(tokenizer_path)
    validate_tokenizer(tokenizer)
    if len(tokenizer) != int(policy.config.vocab_size):
        raise ValueError(f'Tokenizer vocab {len(tokenizer)} != model vocab {policy.config.vocab_size}')
    tok_hash = tokenizer_identity(tokenizer)
    contract_path = Path(tokenizer_path) / 'contract.json'
    expected = saved.get('tokenizer_sha256')
    if expected is None and contract_path.is_file():
        expected = json.loads(contract_path.read_text()).get('tokenizer_sha256')
    if expected is None:
        if not allow_unverified_tokenizer:
            raise ValueError('No independent tokenizer_sha256 found in checkpoint or contract.json')
    elif expected != tok_hash:
        raise ValueError('Checkpoint/tokenizer mismatch')

    meta = {
        'tokens_seen': int(saved.get('tokens_seen', saved.get('base_tokens', 0) + saved.get('additional_tokens', 0))),
        'supported_context': saved_supported if not allow_context_extrapolation else max(saved_supported, context),
        'rope_presets': rope_presets,
        'tokenizer_sha256': tok_hash,
    }
    return policy, tokenizer, meta


def load_policy_and_ref(checkpoint_path, tokenizer_path, device, *, context=2048, **kwargs):
    policy, tokenizer, meta = load_policy_only(checkpoint_path, tokenizer_path, device, context=context, **kwargs)
    ref = copy.deepcopy(policy).to(device=device, dtype=torch.bfloat16 if device.type in ('cuda', 'mps') else torch.float32)
    rope_presets = meta.get('rope_presets') or {'2048': 1}
    preset_factor = rope_presets.get(str(context))
    rope_factor = float(preset_factor) if preset_factor is not None else max(1.0, context / float(policy.config.block_size))
    ref.set_rope(context, rope_factor)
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


def _deterministic_state(
    model,
    length,
    d_model,
    device,
    dtype,
    seed,
    *,
    aligned_tail_len: int | None = None,
    tail_seed: int | None = None,
):
    """Build deterministic initial latent state s_0.

    When `aligned_tail_len` is specified, the prompt prefix and the aligned completion tail
    use separate deterministic noise streams so a privileged teacher and unprivileged student
    with different prompt lengths share identical s_0 noise across every completion prediction.
    """
    if model.learned_init_state is not None and model.learned_init_state.mode == 'learned':
        dummy = torch.empty((1, length, d_model), device=device, dtype=dtype)
        return model.resolve_initial_state(dummy)

    if aligned_tail_len is not None and 0 < aligned_tail_len <= length:
        prefix_len = length - aligned_tail_len
        parts = []
        if prefix_len > 0:
            g_pre = torch.Generator(device='cpu').manual_seed(int(seed))
            b_pre = torch.empty((1, prefix_len, d_model), device='cpu', dtype=torch.float32)
            parts.append(model.initialize_state(b_pre, generator=g_pre))
        g_tail = torch.Generator(device='cpu').manual_seed(int(tail_seed if tail_seed is not None else seed + 1_000_003))
        b_tail = torch.empty((1, aligned_tail_len, d_model), device='cpu', dtype=torch.float32)
        parts.append(model.initialize_state(b_tail, generator=g_tail))
        noise = torch.cat(parts, dim=1).to(device=device, dtype=dtype)
    else:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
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


def _parse_exact_rational(raw: str) -> Fraction | None:
    """Strict exact rational parser: validates thousands commas, rejects internal spaces & huge ints."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or len(s) > 48:
        return None
    # Strip surrounding math delimiters ($) only; do NOT strip internal spaces or arbitrary commas.
    if s.startswith('$') and s.endswith('$') and len(s) >= 2:
        s = s[1:-1].strip()
    if s.endswith('.'):
        s = s[:-1].strip()
    if not s:
        return None

    # Handle LaTeX fractions: \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}, or single-digit \frac12
    frac_braced = re.fullmatch(r'(-?)\s*\\(?:d|t)?frac\{\s*([^{}]+?)\s*\}\{\s*([^{}]+?)\s*\}', s)
    if frac_braced:
        sign = -1 if frac_braced.group(1) == '-' else 1
        num = _parse_exact_rational(frac_braced.group(2))
        den = _parse_exact_rational(frac_braced.group(3))
        if num is None or den is None or den == 0:
            return None
        return sign * (num / den)

    frac_short = re.fullmatch(r'(-?)\s*\\(?:d|t)?frac\s*([0-9])\s*([0-9])', s)
    if frac_short:
        sign = -1 if frac_short.group(1) == '-' else 1
        den_i = int(frac_short.group(3))
        if den_i == 0:
            return None
        return Fraction(sign * int(frac_short.group(2)), den_i)

    # Plain rational a/b (allow spaces around '/' only, never inside digits)
    slash = re.fullmatch(r'(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)', s)
    if slash:
        num = _parse_exact_rational(slash.group(1))
        den = _parse_exact_rational(slash.group(2))
        if num is None or den is None or den == 0:
            return None
        return num / den

    # Strict thousands-separated number (e.g. 1,450,000 or -12,345.6) — never merges "3, 5, 7" or "-2,1"
    if ',' in s:
        if not re.fullmatch(r'-?\d{1,3}(?:,\d{3})+(?:\.\d+)?', s):
            return None
        s = s.replace(',', '')

    # Strict integer or decimal (reject internal whitespace like "1 2")
    if re.fullmatch(r'-?(?:\d+(?:\.\d+)?|\.\d+)', s):
        if len(s.replace('-', '').replace('.', '')) > 30:
            return None
        try:
            return Fraction(Decimal(s))
        except (InvalidOperation, ValueError, OverflowError):
            return None
    return None


def _parse_math_number(raw: str):
    """Strict numeric parser returning a finite float (or None for symbolic/multi-answer strings)."""
    rat = _parse_exact_rational(raw)
    if rat is None:
        return None
    try:
        val = float(rat)
        return val if math.isfinite(val) else None
    except OverflowError:
        return None


def _normalize_math_expr(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = str(ans).strip()
    if not s:
        return None
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('$', '').replace('\\,', '').replace('\\!', '').replace('\\left', '').replace('\\right', '')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\frac\s*([0-9])\s*([0-9])', r'\\frac{\1}{\2}', s)
    s = s.replace('^{\\circ}', '').replace('^\\circ', '')
    # Strip spaces around operators/delimiters, but NEVER merge separate numbers like "1 2" -> "12".
    s = re.sub(r'\s*([+\-*/^=,()\[\]{}])\s*', r'\1', s)
    s = re.sub(r'\s+', ' ', s).strip()
    if s.endswith('.'):
        s = s[:-1]
    rat = _parse_exact_rational(s)
    if rat is not None:
        return f'{rat.numerator}/{rat.denominator}' if rat.denominator != 1 else str(rat.numerator)
    return s


def _safe_eval_constant_math(expr_str: str) -> float | None:
    """Pure-Python recursive-descent numeric evaluator for constant LaTeX expressions (no eval/SymPy).

    Handles numbers, +, -, *, /, ^ (|exp|<=12), parentheses, pi, and sqrt(). Returns None
    if any free variable (like x), tuple/comma, or unsupported construct is present.
    """
    s = (expr_str or '').strip()
    if not s or len(s) > 120 or ',' in s:
        return None
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('$', '').replace('\\,', '').replace('\\!', '').replace('\\left', '').replace('\\right', '')
    s = re.sub(r'\\frac\s*([0-9])\s*([0-9])', r'\\frac{\1}{\2}', s)
    for _ in range(4):
        nxt = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', s)
        nxt = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'((\1)/(\2))', nxt)
        if nxt == s:
            break
        s = nxt
    s = s.replace('\\pi', 'pi').replace('\\cdot', '*').replace('\\times', '*')
    s = s.replace('{', '(').replace('}', ')')
    if '\\' in s:
        return None

    # Tokenize strictly into numbers, 'pi', 'sqrt', and arithmetic operators.
    tok_re = re.compile(r'\s*(?:(\d+(?:\.\d+)?|\.\d+)|(sqrt|pi)|([+\-*/^()])|(\S))')
    tokens: list[tuple[str, str]] = []
    for m in tok_re.finditer(s):
        if m.group(4):
            return None  # Free variable or unknown symbol
        if m.group(1):
            tokens.append(('NUM', m.group(1)))
        elif m.group(2):
            tokens.append(('ID', m.group(2)))
        else:
            tokens.append(('OP', m.group(3)))
    if not tokens or len(tokens) > 80:
        return None

    # Insert implicit multiplication (e.g. 2pi, 70sqrt(2), (2)(3), 2(3)),
    # but strictly reject adjacent numeric tokens ("1 2", "3 4", "1.2.3").
    expanded: list[tuple[str, str]] = []
    for tok in tokens:
        if expanded:
            prev = expanded[-1]
            if prev[0] == 'NUM' and tok[0] == 'NUM':
                return None
            prev_val = prev[0] == 'NUM' or prev == ('ID', 'pi') or prev == ('OP', ')')
            cur_val = tok[0] in ('NUM', 'ID') or tok == ('OP', '(')
            if prev_val and cur_val:
                expanded.append(('OP', '*'))
        expanded.append(tok)

    pos = 0
    depth = 0

    def _peek():
        return expanded[pos] if pos < len(expanded) else None

    def _parse_expr():
        nonlocal pos, depth
        depth += 1
        if depth > 16:
            raise ValueError('depth')
        val = _parse_term()
        while _peek() in (('OP', '+'), ('OP', '-')):
            op = _peek()[1]
            pos += 1
            rhs = _parse_term()
            val = val + rhs if op == '+' else val - rhs
        depth -= 1
        return val

    def _parse_term():
        nonlocal pos
        val = _parse_unary()
        while _peek() in (('OP', '*'), ('OP', '/')):
            op = _peek()[1]
            pos += 1
            rhs = _parse_unary()
            if op == '/':
                if abs(rhs) < 1e-15:
                    raise ZeroDivisionError()
                val = val / rhs
            else:
                val = val * rhs
        return val

    def _parse_unary():
        nonlocal pos
        if _peek() == ('OP', '+'):
            pos += 1
            return _parse_unary()
        if _peek() == ('OP', '-'):
            pos += 1
            # Standard mathematical precedence: -2^2 == -(2^2) == -4, while (-2)^2 == 4.
            return -_parse_unary()
        return _parse_power()

    def _parse_power():
        nonlocal pos
        base = _parse_primary()
        if _peek() == ('OP', '^'):
            pos += 1
            exp = _parse_unary()
            if abs(exp) > 12.0 or (base < 0 and abs(exp - round(exp)) > 1e-9):
                raise ValueError('power')
            base = math.pow(base, exp)
        return base

    def _parse_primary():
        nonlocal pos
        t = _peek()
        if t is None:
            raise ValueError('eof')
        if t[0] == 'NUM':
            pos += 1
            return float(t[1])
        if t == ('ID', 'pi'):
            pos += 1
            return math.pi
        if t == ('ID', 'sqrt'):
            pos += 1
            if _peek() != ('OP', '('):
                raise ValueError('sqrt')
            pos += 1
            inner = _parse_expr()
            if _peek() != ('OP', ')') or inner < 0:
                raise ValueError('sqrt')
            pos += 1
            return math.sqrt(inner)
        if t == ('OP', '('):
            pos += 1
            val = _parse_expr()
            if _peek() != ('OP', ')'):
                raise ValueError('paren')
            pos += 1
            return val
        raise ValueError('unexpected')

    try:
        res = _parse_expr()
        if pos != len(expanded) or not math.isfinite(res):
            return None
        return res
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _extract_final_math_candidate(response_text: str) -> str | None:
    boxed = _extract_boxed(response_text)
    if boxed is not None:
        return boxed
    # GSM8K-style "#### <answer>" fallback: always take the LAST delimited answer.
    matches = re.findall(r'####\s*([^\n]+)', response_text)
    if matches:
        return matches[-1].strip()
    stripped = response_text.strip()
    if stripped and '\n' not in stripped and len(stripped) <= 48:
        return stripped
    return None


def _verify_math(response_text: str, gold_answer) -> float:
    """Strict, eval-free mathematical verifier (exact rational, normalized LaTeX, or safe constant AST)."""
    cand_raw = _extract_final_math_candidate(response_text)
    gold_raw = str(gold_answer).strip() if gold_answer is not None else ''
    if not cand_raw or not gold_raw:
        return 0.0

    # Reject explicit division-by-zero strings immediately.
    if re.fullmatch(r'-?\d+\s*/\s*0+', cand_raw.replace(' ', '')) or re.fullmatch(r'-?\d+\s*/\s*0+', gold_raw.replace(' ', '')):
        return 0.0

    # 1. Exact rational comparison (zero tolerance: 1450001 != 1450000, 0 != 0.0000009, 2/4 == 0.5).
    cand_rat = _parse_exact_rational(cand_raw)
    gold_rat = _parse_exact_rational(gold_raw)
    if cand_rat is not None and gold_rat is not None:
        return 1.0 if cand_rat == gold_rat else 0.0

    # 2. Exact normalized LaTeX string match (handles symbolic tuples/sets/variables like \pi, x^7, 3,5,7).
    cand_norm = _normalize_math_expr(cand_raw)
    gold_norm = _normalize_math_expr(gold_raw)
    if cand_norm is not None and gold_norm is not None and cand_norm == gold_norm:
        return 1.0

    # 3. Safe pure-Python constant expression evaluation (handles \frac{\sqrt{2}}{2} == 1/\sqrt{2}, etc.)
    c_val = _safe_eval_constant_math(cand_raw)
    g_val = _safe_eval_constant_math(gold_raw)
    if c_val is not None and g_val is not None:
        return 1.0 if abs(c_val - g_val) <= 1e-9 * max(1.0, abs(g_val)) else 0.0

    return 0.0


def _extract_python(text: str, *, preserve_indent: bool = False) -> str:
    fenced = re.search(r'```(?:python|py)?[^\S\n]*\n(.*?)(?:```|\Z)', text, re.S | re.I)
    body = fenced.group(1) if fenced else text
    return body.strip('\n') if preserve_indent else body.strip()


def build_humaneval_program(prompt_code: str, response_text: str, entry_point: str) -> str:
    """Reconstruct an executable HumanEval program preserving starter imports, helpers, and indentation."""
    extracted = _extract_python(response_text, preserve_indent=True)
    marker = f'def {entry_point}'
    if marker in extracted:
        prefix = prompt_code.split(marker)[0].strip()
        if prefix and prefix not in extracted:
            if 'def ' in prefix or 'class ' in prefix:
                return prefix + '\n\n' + extracted.lstrip('\n')
            missing_imports = [
                line for line in prefix.splitlines()
                if (line.startswith('import ') or line.startswith('from ')) and line not in extracted
            ]
            if missing_imports:
                return '\n'.join(missing_imports) + '\n\n' + extracted.lstrip('\n')
        return extracted.lstrip('\n')
    # Body-only completion: preserve leading indentation or indent if missing.
    lines = extracted.splitlines()
    if lines and not lines[0].startswith((' ', '\t')):
        extracted = '\n'.join(('    ' + ln if ln.strip() else ln) for ln in lines)
    return prompt_code.rstrip('\n') + '\n' + extracted + '\n'


def _verify_code(response_text, row, timeout=5):
    """Execute Python unit tests with CPU/memory rlimits and an explicit pass sentinel.

    Note: Python subprocess rlimits are NOT a full OS/container sandbox. For untrusted RL
    rollouts on machines with mounted personal drives, prefer math-only runs unless running
    inside an isolated container.
    """
    entry = row.get('entry_point')
    prompt_code = row.get('prompt_code')
    if prompt_code and entry:
        code = build_humaneval_program(prompt_code, response_text, entry)
    else:
        code = _extract_python(response_text)
    setup = (row.get('test_setup_code') or '').strip()
    test = row['test']
    sentinel = f'__INSTINCT_PASS_{secrets.token_hex(8)}__'
    parts = [p for p in (setup, code, test) if p]
    if entry:
        parts.append(f'check({entry})')
    parts.append(f'print({sentinel!r})')
    script = '\n\n'.join(parts) + '\n'

    def _limit_resources():
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(timeout)), max(1, int(timeout)) + 1))
        except (ValueError, OSError):
            pass
        try:
            # 1 GiB virtual address space cap on Linux (ignored if unsupported on macOS).
            resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        except (ValueError, OSError):
            pass

    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as tmp:
        tmp.write(script)
        path = tmp.name
    try:
        res = subprocess.run(
            [sys.executable, '-I', path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            preexec_fn=_limit_resources,
        )
        out_text = res.stdout[:65536].decode('utf-8', errors='replace')
        return 1.0 if (res.returncode == 0 and sentinel in out_text) else 0.0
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
                ref_c_state = _deterministic_state(ref, c_ids.shape[1], ref.config.d_model, dev, ref.embedding.weight.dtype, state_seed)
                ref_r_state = _deterministic_state(ref, r_ids.shape[1], ref.config.d_model, dev, ref.embedding.weight.dtype, state_seed + 1)

                with torch.no_grad(), attention_context(dev), _autocast(dev):
                    ref_w = sequence_token_logprobs(ref, c_ids, c_lbl, depth=depth, initial_state=ref_c_state).sum()
                    ref_l = sequence_token_logprobs(ref, r_ids, r_lbl, depth=depth, initial_state=ref_r_state).sum()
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


def _resolve_checkpoint_mode(checkpoint_mode: str, device: torch.device, context: int) -> str:
    """Auto-disable core activation checkpointing on >=60 GiB GPUs (e.g. A100 80GB, H100, G4) at <=2K ctx."""
    if checkpoint_mode != 'auto':
        return checkpoint_mode
    if device.type == 'cuda' and context <= 2048:
        total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if total_gib >= 60.0:
            return 'none'
    return 'core'


def _apply_rope_batched(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE matching training20b.reference.model.apply_rotary_pos_emb for [B, H, S, D]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos[..., 0::2].to(x.dtype)
    s = sin[..., 0::2].to(x.dtype)
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * c - x_odd * s
    out[..., 1::2] = x_odd * c + x_even * s
    return out


@torch.no_grad()
def _batched_masked_attention(
    attn,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    cache: BatchedStaticKVCache,
    cache_key: tuple | None,
    lora=None,
    shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_kv: bool = False,
):
    b, length, width = x.shape
    q_size = attn.n_heads * attn.head_dim
    kv_size = attn.n_kv_heads * attn.head_dim
    if shared_kv is not None:
        q = F.linear(x, attn.qkv.weight[:q_size])
        if lora is not None:
            q = q + lora.qkv_lora(x)[..., :q_size]
        q = q.view(b, length, attn.n_heads, attn.head_dim).transpose(1, 2)
        if attn.q_bias is not None:
            q = q + attn.q_bias[None, :, None, :].to(q.dtype)
        q = _apply_rope_batched(q, cos, sin)
        k, v = shared_kv
        kv_out = shared_kv
    else:
        qkv = attn.qkv(x)
        if lora is not None:
            qkv = qkv + lora.qkv_lora(x)
        q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
        q = q.view(b, length, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = k.view(b, length, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = v.view(b, length, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        if attn.q_bias is not None:
            q = q + attn.q_bias[None, :, None, :].to(q.dtype)
        if attn.k_bias is not None:
            k = k + attn.k_bias[None, :, None, :].to(k.dtype)
        q = _apply_rope_batched(q, cos, sin)
        k = _apply_rope_batched(k, cos, sin)
        k, v = cache.append(cache_key, k, v)
        kv_out = (k, v)
    y = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask,
        is_causal=is_causal if attn_mask is None else False,
        enable_gqa=(attn.n_heads != attn.n_kv_heads),
    )
    y_flat = y.transpose(1, 2).contiguous().view(b, length, width)
    out = attn.out_proj(y_flat)
    if lora is not None:
        out = out + lora.out_lora(y_flat)
    return (out, kv_out) if return_kv else out


@torch.no_grad()
def _batched_masked_sandwich(
    block,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    cache: BatchedStaticKVCache,
    cache_key: tuple | None,
    lora=None,
    shared_kv=None,
    return_kv: bool = False,
):
    attn_in = block.norm1(x)
    res = _batched_masked_attention(
        block.attention, attn_in, cos, sin,
        attn_mask=attn_mask, is_causal=is_causal,
        cache=cache, cache_key=cache_key,
        lora=lora, shared_kv=shared_kv, return_kv=return_kv,
    )
    if return_kv:
        attn_out, kv_out = res
    else:
        attn_out, kv_out = res, None
    x = block.norm2(x + attn_out)
    mlp_in = block.norm3(x)
    if lora is None:
        mlp_out = block.mlp(mlp_in)
    else:
        gu = block.mlp.gate_up(mlp_in) + lora.gate_up_lora(mlp_in)
        gate, val = gu.chunk(2, dim=-1)
        act = F.silu(gate) * val
        mlp_out = block.mlp.down_proj(act) + lora.down_lora(act)
    out = block.norm4(x + mlp_out)
    return (out, kv_out) if return_kv else out


@torch.no_grad()
def _batched_masked_cached_step(
    model,
    ids: torch.Tensor,
    pos_ids: torch.Tensor,
    step_states: torch.Tensor,
    cache: BatchedStaticKVCache,
    depth: int,
    *,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    rope_cos = model.rope_cos.to(ids.device)
    rope_sin = model.rope_sin.to(ids.device)
    cos = rope_cos[pos_ids].unsqueeze(1)
    sin = rope_sin[pos_ids].unsqueeze(1)
    h = model.embedding(ids) * model.embedding_multiplier
    for i, block in enumerate(model.prelude):
        h = _batched_masked_sandwich(
            block, h, cos, sin, attn_mask=attn_mask, is_causal=is_causal,
            cache=cache, cache_key=('prelude', 0, i),
        )
    s = step_states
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
                s = _batched_masked_sandwich(
                    block, s, cos, sin, attn_mask=attn_mask, is_causal=is_causal,
                    cache=cache, cache_key=('core', r, i), lora=lora,
                )
            elif share_owner:
                s, kv_i = _batched_masked_sandwich(
                    block, s, cos, sin, attn_mask=attn_mask, is_causal=is_causal,
                    cache=cache, cache_key=('core', r, i), lora=lora, return_kv=True,
                )
                new_kvs.append(kv_i)
            else:
                s = _batched_masked_sandwich(
                    block, s, cos, sin, attn_mask=attn_mask, is_causal=is_causal,
                    cache=cache, cache_key=None, lora=lora, shared_kv=group_kvs[i],
                )
        if new_kvs is not None:
            group_kvs = new_kvs
    x = model.final_norm(s)
    for i, block in enumerate(model.coda):
        x = _batched_masked_sandwich(
            block, x, cos, sin, attn_mask=attn_mask, is_causal=is_causal,
            cache=cache, cache_key=('coda', 0, i),
        )
    x = model.final_norm(x)
    cache.position += ids.shape[1]
    return model.lm_head(x[:, -1]).float()


@torch.no_grad()
def _sample_multi_prompt_batch(
    model,
    tokenizer,
    prompt_ids_list: list[list[int]],
    group_size: int,
    depth: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seeds_per_prompt: list[list[int]],
    device: torch.device,
    *,
    aligned_tail_seeds_per_prompt: list[list[int]] | None = None,
    sync_every: int = 8,
):
    """Generate `len(prompt_ids_list) * group_size` rollouts in ONE left-padded masked GPU pass.

    Mathematically identical to independent B=1 rollouts: each rollout gets its exact per-prompt
    positions, left-padding mask, and deterministic s_0 stream, with active-batch compaction and
    amortized host syncs (every `sync_every` tokens). Must run under normal SDPA dispatch (not
    Flash-only) when prompts have heterogeneous lengths so masked attention works on all GPUs.
    """
    n_prompts = len(prompt_ids_list)
    if n_prompts == 0:
        return []
    bsz = n_prompts * group_size
    lens = [len(p) for p in prompt_ids_list for _ in range(group_size)]
    p_max = max(lens)
    pads = [p_max - l for l in lens]
    d_model = model.config.d_model
    kv_dtype = torch.bfloat16 if device.type == 'cuda' else model.embedding.weight.dtype
    state_dtype = model.embedding.weight.dtype

    input_ids = torch.zeros((bsz, p_max), dtype=torch.long, device=device)
    prefill_pos = torch.zeros((bsz, p_max), dtype=torch.long, device=device)
    prefill_states = torch.zeros((bsz, p_max, d_model), dtype=state_dtype, device=device)
    decode_states = torch.zeros((bsz, max_new_tokens, d_model), dtype=state_dtype, device=device)
    valid_keys = torch.ones((bsz, p_max + max_new_tokens), dtype=torch.bool, device=device)

    flat_seeds = []
    aligned_tail_len = (max_new_tokens + 1) if aligned_tail_seeds_per_prompt is not None else None
    for p_idx, prompt_ids in enumerate(prompt_ids_list):
        L = len(prompt_ids)
        pad = p_max - L
        p_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        p_pos = torch.arange(L, dtype=torch.long, device=device)
        for g in range(group_size):
            b = p_idx * group_size + g
            r_seed = seeds_per_prompt[p_idx][g]
            t_seed = aligned_tail_seeds_per_prompt[p_idx][g] if aligned_tail_seeds_per_prompt is not None else None
            flat_seeds.append(r_seed)
            input_ids[b, pad:] = p_tensor
            prefill_pos[b, pad:] = p_pos
            if pad > 0:
                valid_keys[b, :pad] = False
            full_s = _deterministic_state(
                model, L + max_new_tokens, d_model, device, state_dtype, r_seed,
                aligned_tail_len=aligned_tail_len, tail_seed=t_seed,
            )[0]
            prefill_states[b, pad:] = full_s[:L]
            decode_states[b] = full_s[L:L + max_new_tokens]

    cache = BatchedStaticKVCache(
        batch_size=bsz,
        n_kv_heads=model.config.n_kv_heads,
        capacity=p_max + max_new_tokens,
        head_dim=model.config.head_dim,
        device=device,
        dtype=kv_dtype,
    )

    has_padding = any(p > 0 for p in pads)
    if has_padding:
        causal_grid = torch.ones((p_max, p_max), dtype=torch.bool, device=device).tril()
        diag = torch.eye(p_max, dtype=torch.bool, device=device)
        prefill_mask = (valid_keys[:, None, None, :p_max] & causal_grid[None, None, :, :]) | diag[None, None, :, :]
        logits = _batched_masked_cached_step(
            model, input_ids, prefill_pos, prefill_states, cache, depth,
            attn_mask=prefill_mask, is_causal=False,
        )
    else:
        logits = _batched_masked_cached_step(
            model, input_ids, prefill_pos, prefill_states, cache, depth,
            attn_mask=None, is_causal=(p_max > 1),
        )

    sample_gen = torch.Generator(device=device if device.type == 'cuda' else 'cpu')
    sample_gen.manual_seed((int(flat_seeds[0]) * 2654435761 + n_prompts * 97) % (2**31 - 1))

    tok_buf = torch.zeros((bsz, max_new_tokens), dtype=torch.long, device=device)
    lp_buf = torch.zeros((bsz, max_new_tokens), dtype=torch.float32, device=device)
    lengths = torch.zeros(bsz, dtype=torch.long, device=device)

    active_orig = torch.arange(bsz, dtype=torch.long, device=device)
    active_finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    next_pos = torch.tensor(lens, dtype=torch.long, device=device)

    for step_idx in range(max_new_tokens):
        if temperature <= 0.0:
            log_probs = F.log_softmax(logits, dim=-1)
            next_tok = log_probs.argmax(dim=-1)
            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
        else:
            scaled = logits / float(temperature)
            if top_p >= 1.0:
                log_probs = F.log_softmax(scaled, dim=-1)
                probs = log_probs.exp()
                if device.type == 'cuda':
                    next_tok = torch.multinomial(probs, 1, generator=sample_gen).squeeze(-1)
                else:
                    next_tok = torch.multinomial(probs.cpu(), 1, generator=sample_gen).squeeze(-1).to(device)
                tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            else:
                sorted_logits, sorted_idx = scaled.sort(dim=-1, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                remove = sorted_probs.cumsum(dim=-1) - sorted_probs > float(top_p)
                remove[..., 0] = False
                masked_logits = sorted_logits.masked_fill(remove, float('-inf'))
                masked_logp = F.log_softmax(masked_logits, dim=-1)
                masked_probs = masked_logp.exp()
                if device.type == 'cuda':
                    picked = torch.multinomial(masked_probs, 1, generator=sample_gen)
                else:
                    picked = torch.multinomial(masked_probs.cpu(), 1, generator=sample_gen).to(device)
                next_tok = sorted_idx.gather(-1, picked).squeeze(-1)
                tok_lp = masked_logp.gather(-1, picked).squeeze(-1)

        alive = ~active_finished
        tok_buf[active_orig, step_idx] = torch.where(alive, next_tok, torch.zeros_like(next_tok))
        lp_buf[active_orig, step_idx] = torch.where(alive, tok_lp, torch.zeros_like(tok_lp))
        lengths[active_orig] = lengths[active_orig] + alive.long()

        hit_eos = (next_tok == 0) | (next_tok == 2)
        active_finished = active_finished | hit_eos
        if step_idx + 1 == max_new_tokens:
            break

        # Amortize host sync & compact finished rows every `sync_every` steps.
        if (step_idx + 1) % max(1, int(sync_every)) == 0:
            n_alive = int((~active_finished).sum().item())
            if n_alive == 0:
                break
            if n_alive <= int(0.75 * active_orig.numel()):
                keep_local = torch.nonzero(~active_finished, as_tuple=False).reshape(-1)
                cache.compact(keep_local)
                valid_keys = valid_keys.index_select(0, keep_local).contiguous()
                next_pos = next_pos.index_select(0, keep_local).contiguous()
                decode_states = decode_states.index_select(0, keep_local).contiguous()
                next_tok = next_tok.index_select(0, keep_local).contiguous()
                active_orig = active_orig.index_select(0, keep_local).contiguous()
                active_finished = torch.zeros(n_alive, dtype=torch.bool, device=device)
                has_padding = bool((~valid_keys[:, :p_max]).any().item())

        feed_ids = torch.where(active_finished, torch.zeros_like(next_tok), next_tok).unsqueeze(1)
        step_pos = torch.where(active_finished, torch.zeros_like(next_pos), next_pos).unsqueeze(1)
        step_st = decode_states[:, step_idx:step_idx + 1, :]
        k_len = cache.position + 1
        decode_mask = valid_keys[:, None, None, :k_len] if has_padding else None
        logits = _batched_masked_cached_step(
            model, feed_ids, step_pos, step_st, cache, depth,
            attn_mask=decode_mask, is_causal=False,
        )
        next_pos = next_pos + 1

    tok_cpu = tok_buf.cpu().tolist()
    lp_cpu = lp_buf.cpu().tolist()
    len_cpu = lengths.cpu().tolist()
    grouped: list[list[tuple[list[int], int, str, list[float]]]] = []
    for p_idx in range(n_prompts):
        p_out = []
        for g in range(group_size):
            b = p_idx * group_size + g
            n = int(len_cpu[b])
            gen_ids = tok_cpu[b][:n]
            text = tokenizer.decode([t for t in gen_ids if t not in (0, 1, 2)], skip_special_tokens=True)
            p_out.append((gen_ids, flat_seeds[b], text, lp_cpu[b][:n]))
        grouped.append(p_out)
    return grouped


@torch.no_grad()
def _sample_rollout_batch(
    model,
    tokenizer,
    prompt_ids,
    group_size,
    depth,
    max_new_tokens,
    temperature,
    top_p,
    seeds,
    device,
    *,
    kv_cache_type='bf16',
    aligned_tail_seeds=None,
    return_logprobs=False,
):
    """Generate all `group_size` rollouts for one prompt with batched on-GPU sampling.

    Uses distinct RNG streams for latent state s_0 vs token sampling and optionally records
    exact behavior log-probabilities for every sampled token so training replay parity can
    be verified.
    """
    total_cap = len(prompt_ids) + max_new_tokens
    cache = make_kv_cache(total_cap, kv_cache_type=kv_cache_type)
    dtype = model.embedding.weight.dtype
    aligned_tail_len = max_new_tokens + 1 if aligned_tail_seeds is not None else None
    states = torch.cat(
        [
            _deterministic_state(
                model,
                total_cap,
                model.config.d_model,
                device,
                dtype,
                s,
                aligned_tail_len=aligned_tail_len,
                tail_seed=(aligned_tail_seeds[g] if aligned_tail_seeds is not None else None),
            )
            for g, s in enumerate(seeds)
        ],
        dim=0,
    )
    sample_gen = torch.Generator(device=device if device.type == 'cuda' else 'cpu')
    sample_gen.manual_seed(int(seeds[0]) * 2654435761 % (2**31 - 1))

    prompt_batch = torch.tensor([prompt_ids], device=device, dtype=torch.long).expand(group_size, -1).contiguous()
    logits = _cached_step(model, prompt_batch, cache, states, depth)

    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    tok_buf = torch.zeros((group_size, max_new_tokens), dtype=torch.long, device=device)
    lp_buf = torch.zeros((group_size, max_new_tokens), dtype=torch.float32, device=device)
    lengths = torch.zeros(group_size, dtype=torch.long, device=device)

    for step_idx in range(max_new_tokens):
        if temperature <= 0.0:
            log_probs = F.log_softmax(logits, dim=-1)
            next_tok = log_probs.argmax(dim=-1)
            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
        else:
            scaled = logits / float(temperature)
            if top_p >= 1.0:
                log_probs = F.log_softmax(scaled, dim=-1)
                probs = log_probs.exp()
                if device.type == 'cuda':
                    next_tok = torch.multinomial(probs, 1, generator=sample_gen).squeeze(-1)
                else:
                    next_tok = torch.multinomial(probs.cpu(), 1, generator=sample_gen).squeeze(-1).to(device)
                tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            else:
                sorted_logits, sorted_idx = scaled.sort(dim=-1, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                remove = sorted_probs.cumsum(dim=-1) - sorted_probs > float(top_p)
                remove[..., 0] = False
                masked_logits = sorted_logits.masked_fill(remove, float('-inf'))
                masked_logp = F.log_softmax(masked_logits, dim=-1)
                masked_probs = masked_logp.exp()
                if device.type == 'cuda':
                    picked = torch.multinomial(masked_probs, 1, generator=sample_gen)
                else:
                    picked = torch.multinomial(masked_probs.cpu(), 1, generator=sample_gen).to(device)
                next_tok = sorted_idx.gather(-1, picked).squeeze(-1)
                tok_lp = masked_logp.gather(-1, picked).squeeze(-1)

        active = ~finished
        tok_buf[:, step_idx] = torch.where(active, next_tok, torch.zeros_like(next_tok))
        lp_buf[:, step_idx] = torch.where(active, tok_lp, torch.zeros_like(tok_lp))
        lengths = lengths + active.long()
        hit_eos = (next_tok == 0) | (next_tok == 2)
        finished = finished | hit_eos
        if bool(finished.all().item()) or step_idx + 1 == max_new_tokens:
            break
        feed = torch.where(finished, torch.zeros_like(next_tok), next_tok).unsqueeze(1)
        logits = _cached_step(model, feed, cache, states, depth)

    tok_cpu = tok_buf.cpu().tolist()
    lp_cpu = lp_buf.cpu().tolist()
    len_cpu = lengths.cpu().tolist()
    results = []
    for g in range(group_size):
        n = int(len_cpu[g])
        gen_ids = tok_cpu[g][:n]
        text = tokenizer.decode([t for t in gen_ids if t not in (0, 1, 2)], skip_special_tokens=True)
        if return_logprobs:
            results.append((gen_ids, seeds[g], text, lp_cpu[g][:n]))
        else:
            results.append((gen_ids, seeds[g], text))
    return results


def _assert_zero_dropout(model):
    if float(getattr(model.config, 'dropout', 0.0) or 0.0) > 0.0:
        raise ValueError(f'On-policy RL/distillation requires model.config.dropout=0, found {model.config.dropout}')
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Dropout) and float(mod.p) > 0.0:
            raise ValueError(f'On-policy RL/distillation requires dropout=0 on {name}, found {mod.p}')
        drop_attr = getattr(mod, 'dropout', None)
        if isinstance(drop_attr, (int, float)) and float(drop_attr) > 0.0:
            raise ValueError(f'On-policy RL/distillation requires numeric dropout=0 on {name}, found {drop_attr}')


def _sequence_logprobs_and_entropy(
    model, input_ids, labels, *, depth, initial_state, chunk_tokens=128, use_checkpoint=True,
):
    """Compute per-supervised-token log-probs and policy entropy in chunks."""
    hidden = model.hidden(input_ids, depth=depth, initial_state=initial_state)[0, :-1]
    targets = labels[0, 1:]
    mask = targets != -100
    h_sup = hidden[mask]
    y_sup = targets[mask]
    if y_sup.numel() == 0:
        return hidden.new_zeros((0,), dtype=torch.float32), hidden.new_zeros((), dtype=torch.float32)

    def _chunk(features, weight, tgts):
        logits = F.linear(features, weight).float()
        logp = F.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, tgts.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            ent = -(logp.exp() * logp).sum(dim=-1).sum()
        return tok_lp, ent

    parts = []
    ent_total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, y_sup.numel(), chunk_tokens):
        h_c = h_sup[start:start + chunk_tokens]
        y_c = y_sup[start:start + chunk_tokens]
        if use_checkpoint and model.training and torch.is_grad_enabled():
            lp_c, ent_c = checkpoint(_chunk, h_c, model.lm_head.weight, y_c, use_reentrant=False)
        else:
            lp_c, ent_c = _chunk(h_c, model.lm_head.weight, y_c)
        parts.append(lp_c)
        ent_total = ent_total + ent_c.detach()
    return torch.cat(parts, dim=0), ent_total / y_sup.numel()


def run_grpo(
    checkpoint_path,
    dataset_path,
    output_dir,
    *,
    tokenizer_path='assets/tokenizer',
    device='cuda',
    context=2048,
    group_size=4,
    kl_coef=0.0,
    lr=1e-6,
    max_new_tokens=384,
    temperature=1.0,
    top_p=1.0,
    depths=(8,),
    steps=100,
    grad_accum_prompts=4,
    rollout_batch_prompts=None,
    checkpoint_mode='auto',
    budget_mode='updates',
    warmup_steps=10,
    dr_grpo=True,
    strict_on_policy=True,
    max_replay_tol=0.60,
    max_mean_replay_tol=0.05,
    kv_cache_type='bf16',
    seed=42,
    save_every=50,
    return_model=False,
):
    if strict_on_policy and (abs(float(temperature) - 1.0) > 1e-6 or float(top_p) < 1.0 or kv_cache_type != 'bf16'):
        raise ValueError(
            f'strict_on_policy GRPO requires temperature=1.0, top_p=1.0, kv_cache_type="bf16" '
            f'(got temperature={temperature}, top_p={top_p}, kv_cache_type={kv_cache_type})'
        )
    dev = torch.device(device)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    if kl_coef > 0.0:
        policy, ref, tokenizer, meta = load_policy_and_ref(checkpoint_path, tokenizer_path, dev, context=context)
    else:
        policy, tokenizer, meta = load_policy_only(checkpoint_path, tokenizer_path, dev, context=context)
        ref = None
    _assert_zero_dropout(policy)
    policy.config.tbptt_steps = max(depths)
    eff_ckpt_mode = _resolve_checkpoint_mode(checkpoint_mode, dev, context)
    policy.configure_runtime(eff_ckpt_mode, False)
    r_batch_p = max(1, int(rollout_batch_prompts if rollout_batch_prompts is not None else grad_accum_prompts))

    prompts = _load_jsonl(dataset_path)
    if not prompts:
        raise ValueError('Empty GRPO prompt dataset')

    optimizer = make_optimizer(policy, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    metrics_path = out / 'grpo_metrics.jsonl'
    t_start = time.perf_counter()

    attempted_groups = 0
    usable_groups = 0
    skipped_groups = 0
    optimizer_updates = 0
    generated_tokens = 0
    accum_count = 0
    accum_loss = 0.0
    accum_kl = 0.0
    accum_ent = 0.0
    accum_rew = 0.0
    accum_replay_max = 0.0
    accum_replay_mean = 0.0

    max_attempts = steps * max(1, grad_accum_prompts) * 6 if budget_mode == 'updates' else steps
    max_prompt_checks = max(len(prompts) * 2, max_attempts * 4)
    prompt_checks = 0
    cursor = 0
    optimizer.zero_grad(set_to_none=True)
    last_depth = depths[0]

    def _flush_grpo_update():
        nonlocal optimizer_updates, accum_count, accum_loss, accum_kl, accum_ent, accum_rew, accum_replay_max, accum_replay_mean
        if accum_count <= 0:
            return
        # Rescale partial accumulation batch so gradient scale matches full grad_accum_prompts.
        if accum_count != grad_accum_prompts:
            scale_fix = float(grad_accum_prompts) / float(accum_count)
            for p in policy.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale_fix)
            accum_loss *= scale_fix
        scale_lr = lr * min(1.0, (optimizer_updates + 1) / max(1, warmup_steps))
        for pg in optimizer.param_groups:
            pg['lr'] = scale_lr
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, foreach=True).item())
        if not math.isfinite(accum_loss) or not math.isfinite(grad_norm):
            raise RuntimeError('Nonfinite GRPO loss or gradient')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_updates += 1
        rec = {
            'step': optimizer_updates,
            'update': optimizer_updates,
            'attempted_group': attempted_groups,
            'usable_groups': usable_groups,
            'skipped_groups': skipped_groups,
            'accum_prompts': accum_count,
            'depth': last_depth,
            'mean_reward': accum_rew / accum_count,
            'loss': accum_loss,
            'entropy': accum_ent / accum_count,
            'kl': accum_kl / accum_count,
            'mean_replay_diff': accum_replay_mean / accum_count,
            'max_replay_diff': accum_replay_max,
            'grad_norm': grad_norm,
            'lr': scale_lr,
            'generated_tokens': generated_tokens,
            'skipped': False,
            'wall_seconds': round(time.perf_counter() - t_start, 2),
        }
        with metrics_path.open('a') as stream:
            stream.write(json.dumps(rec) + '\n')
        if save_every and optimizer_updates % save_every == 0:
            export_checkpoint(policy, meta, out / f'grpo_step_{optimizer_updates:06d}.pt', phase_name='grpo')
        accum_count = 0
        accum_loss = accum_kl = accum_ent = accum_rew = accum_replay_max = accum_replay_mean = 0.0

    while True:
        if budget_mode == 'updates' and optimizer_updates >= steps:
            break
        if budget_mode == 'groups' and attempted_groups >= steps:
            break
        if attempted_groups >= max_attempts or prompt_checks >= max_prompt_checks:
            break

        # Never roll out more prompts than remain in the current optimizer accumulation window,
        # so an optimizer.step() can NEVER happen mid-batch and make remaining rollouts stale/off-policy.
        remaining_accum = max(1, grad_accum_prompts - accum_count)
        max_want = min(r_batch_p, remaining_accum)
        if budget_mode == 'groups':
            max_want = min(max_want, steps - attempted_groups)
        max_want = min(max_want, max_attempts - attempted_groups)
        if max_want <= 0:
            break

        batch_rows = []
        batch_pids = []
        batch_seeds = []
        while len(batch_rows) < max_want and prompt_checks < max_prompt_checks:
            if cursor % len(prompts) == 0:
                rng.shuffle(prompts)
            row = prompts[cursor % len(prompts)]
            cursor += 1
            prompt_checks += 1
            messages = row.get('messages') or [{'role': 'user', 'content': row['prompt']}]
            prompt_ids, _ = encode_chat(messages, tokenizer, generation=True)
            if len(prompt_ids) + max_new_tokens > context:
                continue
            g_idx = attempted_groups + len(batch_rows) + 1
            batch_rows.append(row)
            batch_pids.append(prompt_ids)
            batch_seeds.append([seed * 1009 + g_idx * 37 + g for g in range(group_size)])

        if not batch_rows:
            break

        depth = rng.choice(depths)
        last_depth = depth
        policy.eval()
        if kv_cache_type != 'bf16':
            with attention_context(dev), _autocast(dev):
                grouped_out = [
                    _sample_rollout_batch(
                        policy, tokenizer, pids, group_size, depth, max_new_tokens,
                        temperature, top_p, seeds, dev, kv_cache_type=kv_cache_type, return_logprobs=True,
                    )
                    for pids, seeds in zip(batch_pids, batch_seeds)
                ]
        elif len(batch_rows) == 1:
            with attention_context(dev), _autocast(dev):
                grouped_out = [
                    _sample_rollout_batch(
                        policy, tokenizer, batch_pids[0], group_size, depth, max_new_tokens,
                        temperature, top_p, batch_seeds[0], dev, kv_cache_type='bf16', return_logprobs=True,
                    )
                ]
        else:
            # Multi-prompt left-padded masked decode uses normal SDPA dispatch (Flash rejects bool masks).
            with _autocast(dev):
                grouped_out = _sample_multi_prompt_batch(
                    policy, tokenizer, batch_pids, group_size, depth, max_new_tokens,
                    temperature, top_p, batch_seeds, dev,
                )

        for row, prompt_ids, batch_out in zip(batch_rows, batch_pids, grouped_out):
            if budget_mode == 'updates' and optimizer_updates >= steps:
                break
            if budget_mode == 'groups' and attempted_groups >= steps:
                break
            attempted_groups += 1
            rollouts = [(gen_ids, r_seed, old_lps) for gen_ids, r_seed, _, old_lps in batch_out]
            rewards = [score_rollout(text, row) for _, _, text, _ in batch_out]
            generated_tokens += sum(len(g[0]) for g in rollouts)

            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            std_r = math.sqrt(var_r)
            if std_r <= 1e-6:
                skipped_groups += 1
                rec = {
                    'attempted_group': attempted_groups,
                    'update': optimizer_updates,
                    'depth': depth,
                    'mean_reward': mean_r,
                    'skipped': True,
                    'wall_seconds': round(time.perf_counter() - t_start, 2),
                }
                with metrics_path.open('a') as stream:
                    stream.write(json.dumps(rec) + '\n')
                continue

            usable_groups += 1
            sum_r = sum(rewards)
            if dr_grpo and group_size >= 2:
                advs = [r - (sum_r - r) / (group_size - 1) for r in rewards]
            elif dr_grpo:
                advs = [r - mean_r for r in rewards]
            else:
                advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

            policy.train()
            group_loss = 0.0
            group_kl = 0.0
            group_ent = 0.0
            group_replay_max = 0.0
            group_replay_mean = 0.0
            valid_r = 0
            for (gen_ids, r_seed, old_lps), adv in zip(rollouts, advs):
                if not gen_ids:
                    continue
                valid_r += 1
                full = prompt_ids + gen_ids
                labels = [-100] * len(prompt_ids) + gen_ids
                ids_t = torch.tensor([full], device=dev, dtype=torch.long)
                lbl_t = torch.tensor([labels], device=dev, dtype=torch.long)
                init_state = _deterministic_state(policy, len(full), policy.config.d_model, dev, policy.embedding.weight.dtype, r_seed)
                if ref is not None and kl_coef > 0.0:
                    ref_state = _deterministic_state(ref, len(full), ref.config.d_model, dev, ref.embedding.weight.dtype, r_seed)
                    with torch.no_grad(), attention_context(dev), _autocast(dev):
                        ref_tok = sequence_token_logprobs(ref, ids_t, lbl_t, depth=depth, initial_state=ref_state)
                else:
                    ref_tok = None
                with attention_context(dev):
                    with _autocast(dev):
                        pi_tok, ent = _sequence_logprobs_and_entropy(
                            policy, ids_t, lbl_t, depth=depth, initial_state=init_state,
                            use_checkpoint=(dev.type == 'cuda' and eff_ckpt_mode != 'none'),
                        )
                        if ref_tok is not None:
                            diff = (ref_tok - pi_tok).clamp(-10.0, 10.0)
                            k3 = torch.expm1(diff) - diff
                        else:
                            k3 = torch.zeros_like(pi_tok)
                        per_tok = -adv * pi_tok + float(kl_coef) * k3
                        denom = (max(1, max_new_tokens) * len(rollouts) * grad_accum_prompts) if dr_grpo else (
                            max(1, pi_tok.numel()) * len(rollouts) * grad_accum_prompts
                        )
                        obj = per_tok.sum() / denom
                    obj.backward()
                with torch.no_grad():
                    old_t = torch.tensor(old_lps, device=dev, dtype=torch.float32) if old_lps is not None else None
                    if strict_on_policy and (
                        old_t is None or old_t.numel() != pi_tok.numel() or not torch.isfinite(old_t).all()
                    ):
                        raise RuntimeError('Missing, mismatched, or nonfinite rollout behavior log-probabilities in GRPO')
                    if old_t is not None and old_t.numel() == pi_tok.numel() and old_t.numel() > 0:
                        abs_diff = (pi_tok.detach() - old_t).abs()
                        diff_mean = float(abs_diff.mean().item())
                        diff_max = float(abs_diff.max().item())
                        group_replay_mean += diff_mean
                        group_replay_max = max(group_replay_max, diff_max)
                        if strict_on_policy and max_mean_replay_tol is not None and diff_mean > float(max_mean_replay_tol):
                            raise RuntimeError(
                                f'GRPO on-policy replay mean log-prob mismatch {diff_mean:.4f} exceeded tolerance {max_mean_replay_tol} (max={diff_max:.4f})'
                            )
                        if strict_on_policy and max_replay_tol is not None and diff_max > float(max_replay_tol):
                            raise RuntimeError(
                                f'GRPO on-policy replay max log-prob mismatch {diff_max:.4f} exceeded tolerance {max_replay_tol} (mean={diff_mean:.4f})'
                            )
                group_loss += float(obj.detach().item())
                group_kl += float(k3.mean().detach().item()) / len(rollouts)
                group_ent += float(ent.item())

            accum_count += 1
            accum_loss += group_loss
            accum_kl += group_kl
            accum_ent += (group_ent / max(1, valid_r))
            accum_rew += mean_r
            accum_replay_max = max(accum_replay_max, group_replay_max)
            accum_replay_mean += (group_replay_mean / max(1, valid_r))

            if accum_count >= grad_accum_prompts:
                _flush_grpo_update()

    # Flush any pending partial accumulation gradients cleanly when the loop terminates.
    _flush_grpo_update()

    completed_budget = (optimizer_updates >= steps) if budget_mode == 'updates' else (attempted_groups >= steps)
    final_path = out / 'grpo_final.pt'
    export_checkpoint(policy, meta, final_path, phase_name='grpo')
    atomic_json(out / 'grpo_summary.json', {
        'mode': 'dr_grpo' if dr_grpo else 'grpo',
        'budget_mode': budget_mode,
        'target_steps': steps,
        'completed_budget': completed_budget,
        'optimizer_updates': optimizer_updates,
        'attempted_groups': attempted_groups,
        'usable_groups': usable_groups,
        'skipped_groups': skipped_groups,
        'generated_tokens': generated_tokens,
        'wall_seconds': round(time.perf_counter() - t_start, 2),
        'final_checkpoint': str(final_path),
    })
    return (final_path, policy, tokenizer) if return_model else final_path


# ---------------------------------------------------------------------------
# OPD / Asymmetric AOPD (arXiv:2605.06387) / Advantage-Based AOPD (arXiv:2610.31563)
# ---------------------------------------------------------------------------

def _build_privileged_teacher_messages(row: dict, tokenizer=None, *, max_teacher_tokens: int | None = None) -> list[dict]:
    """Build privileged-context teacher prompt sharing the student's exact tokenizer.

    Preserves any existing system instructions and trims only the middle of overly long
    reference traces to a token budget rather than dropping privilege silently.
    """
    base_messages = list(row.get('messages') or [{'role': 'user', 'content': row['prompt']}])
    existing_sys = [m['content'].strip() for m in base_messages if m.get('role') == 'system' and m.get('content')]
    non_sys = [m for m in base_messages if m.get('role') != 'system']

    teacher_trace = (
        row.get('teacher_response')
        or row.get('solution')
        or row.get('reference_code')
        or row.get('code')
        or ''
    ).strip()
    answer = row.get('answer')
    kind = row.get('kind', 'math')

    if not teacher_trace and answer is None:
        return base_messages

    if tokenizer is not None and max_teacher_tokens is not None and teacher_trace:
        # Reserve space for student messages + framing + final answer line.
        base_ids, _ = encode_chat(base_messages, tokenizer, generation=True)
        budget = max_teacher_tokens - len(base_ids) - 96
        if budget <= 32:
            teacher_trace = ''
        else:
            t_ids = tokenizer.encode(teacher_trace, add_special_tokens=False)
            if len(t_ids) > budget:
                keep_head = budget // 2
                keep_tail = budget - keep_head
                teacher_trace = (
                    tokenizer.decode(t_ids[:keep_head], skip_special_tokens=True)
                    + '\n...\n'
                    + tokenizer.decode(t_ids[-keep_tail:], skip_special_tokens=True)
                )

    hint_parts = []
    if teacher_trace:
        hint_parts.append(f'Reference solution:\n{teacher_trace}')
    if answer is not None:
        hint_parts.append(f'Verified final answer: \\boxed{{{answer}}}')

    task_guidance = (
        'Use the reference code below to write clean, correct Python matching the requested interface '
        'without mentioning that you saw a reference.'
        if kind == 'code'
        else 'Use the reference solution below to produce a clear, accurate step-by-step derivation '
        'without mentioning that you saw a reference.'
    )
    sys_parts = existing_sys + [task_guidance, '\n'.join(hint_parts)]
    return [{'role': 'system', 'content': '\n\n'.join(p for p in sys_parts if p)}] + non_sys


def _supervised_hidden(model, input_ids, labels, *, depth, initial_state):
    if input_ids.shape[0] != 1:
        raise ValueError('_supervised_hidden currently requires batch size 1')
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
    ref_lm_head=None,
    behavior_logprobs=None,
    rl_adv: float = 0.0,
    mode: str = 'asymmetric_aopd',
    dist_coef: float = 0.5,
    fkl_coef: float = 1.0,
    kl_coef: float = 0.0,
    topk_support: int = 32,
    importance_cap: float = 4.0,
    chunk_tokens: int = 128,
    use_checkpoint: bool = True,
):
    """Memory-efficient, paper-faithful token-level OPD / AOPD loss.

    Supported modes:
      - 'vanilla_opd' (arXiv:2605.06387 eq. 1-2 / arXiv:2601.18734 eq. 9):
          Pure sampled-token reverse-KL OPD: -sg[log T(a_t) - log S(a_t)] * log S_theta(a_t).
          Completely independent of terminal reward (rl_adv ignored).
      - 'asymmetric_aopd' (arXiv:2605.06387 eq. 6-10):
          Routes strictly on opd_adv = sg[log T(a_t) - log S(a_t)].
          For opd_adv > 0: PG exploitation (-opd_adv * log S_theta(a_t)).
          For opd_adv <= 0: published localized forward KL over top-K teacher support:
            (1/K) * sum_{v in topK(T)} T(v) * (log T(v) - log S_theta(v))
          (raw teacher probabilities T(v) without biased renormalization).
      - 'advantage_aopd' (arXiv:2610.31563 eq. 3.5-3.8):
          Exact counterfactual advantage-weighted estimator with leave-one-out centered reward
          R_tilde (= rl_adv) and matched importance cap c (= importance_cap = 4.0):
            L_t = -R_tilde * [ min(T(a_t)/S_old(a_t), c) * log S_theta(a_t)
                              - sum_v min(T(v), c * S_old(v)) * log S_theta(v) ]
          Computes log-space capped ratios without probability-floor distortion.
      - 'rl_opd':
          Explicit hybrid baseline combining RL outcome advantage + sampled reverse-KL OPD.

    Precomputes teacher & reference heads ONCE under no_grad outside the checkpointed student
    head so checkpointing never recomputes teacher or reference vocabulary projections.
    """
    if not (math.isfinite(float(importance_cap)) and float(importance_cap) > 0.0):
        raise ValueError(f'importance_cap must be finite and positive, got {importance_cap}')
    n_toks = targets.numel()
    if n_toks == 0:
        zero = h_student.new_zeros((), dtype=torch.float32)
        return zero, {'entropy': 0.0, 'pos_frac': 0.0, 'teacher_kl': 0.0, 'ref_kl': 0.0}, zero.new_zeros((0,))

    if ref_lm_head is None:
        ref_lm_head = teacher_lm_head
    log_cap = math.log(float(importance_cap))

    loss_sum = h_student.new_zeros((), dtype=torch.float32)
    ent_sum = h_student.new_zeros((), dtype=torch.float32)
    pos_sum = h_student.new_zeros((), dtype=torch.float32)
    tkl_sum = h_student.new_zeros((), dtype=torch.float32)
    rkl_sum = h_student.new_zeros((), dtype=torch.float32)
    pi_tok_parts = []

    for start in range(0, n_toks, chunk_tokens):
        end = start + chunk_tokens
        hs_c = h_student[start:end]
        ht_c = h_teacher[start:end]
        hr_c = h_ref[start:end] if h_ref is not None else None
        y_c = targets[start:end]
        beh_c = behavior_logprobs[start:end] if behavior_logprobs is not None else None

        # Precompute teacher & reference quantities ONCE under no_grad (never recomputed in backward).
        with torch.no_grad():
            logits_t = F.linear(ht_c, teacher_lm_head).float()
            logp_t = F.log_softmax(logits_t, dim=-1)
            t_tok = logp_t.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

            if mode == 'asymmetric_aopd':
                k = min(int(topk_support), logits_t.shape[-1])
                top_logp_t, top_idx = logp_t.topk(k, dim=-1)
                top_p_t = top_logp_t.exp()
                full_p_t = None
            elif mode == 'advantage_aopd':
                full_p_t = logp_t.exp()
                top_logp_t = top_idx = top_p_t = None
            else:
                full_p_t = top_logp_t = top_idx = top_p_t = None

            if hr_c is not None and kl_coef > 0.0:
                logits_r = F.linear(hr_c, ref_lm_head).float()
                ref_tok = -F.cross_entropy(logits_r, y_c, reduction='none')
            else:
                ref_tok = None

        def _student_chunk(
            hs, w_s, y, _t_tok=t_tok, _top_idx=top_idx, _top_p_t=top_p_t,
            _top_logp_t=top_logp_t, _full_p_t=full_p_t, _ref_tok=ref_tok, _beh_lp=beh_c,
        ):
            logits_s = F.linear(hs, w_s).float()
            logp_s = F.log_softmax(logits_s, dim=-1)
            pi_tok = logp_s.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                probs_s_det = logp_s.detach().exp()
                ent_c = -(probs_s_det * logp_s.detach()).sum(dim=-1).sum()

            if _ref_tok is not None:
                diff = (_ref_tok - pi_tok).clamp(-10.0, 10.0)
                k3 = torch.expm1(diff) - diff
            else:
                k3 = torch.zeros_like(pi_tok)

            if mode == 'vanilla_opd':
                opd_adv = (_t_tok - pi_tok.detach())
                per_tok = -opd_adv * pi_tok + float(kl_coef) * k3
                pos_c = (opd_adv > 0.0).float().sum()
                tkl_c = (-opd_adv).detach().sum()
            elif mode == 'rl_opd':
                opd_adv = (_t_tok - pi_tok.detach())
                comb_adv = float(rl_adv) + float(dist_coef) * opd_adv
                per_tok = -comb_adv * pi_tok + float(kl_coef) * k3
                pos_c = (comb_adv > 0.0).float().sum()
                tkl_c = (-opd_adv).detach().sum()
            elif mode == 'asymmetric_aopd':
                # arXiv:2605.06387 eq. 6-10: route purely on teacher-vs-student token preference.
                opd_adv = (_t_tok - pi_tok.detach())
                pos_mask = (opd_adv > 0.0).float()
                exploit = -opd_adv.clamp(min=0.0) * pi_tok
                student_top_logp = logp_s.gather(-1, _top_idx)
                k_div = float(_top_idx.shape[-1])
                fkl_tok = (_top_p_t * (_top_logp_t - student_top_logp)).sum(dim=-1) / k_div
                imitate = float(fkl_coef) * fkl_tok
                per_tok = pos_mask * exploit + (1.0 - pos_mask) * imitate + float(kl_coef) * k3
                pos_c = pos_mask.detach().sum()
                tkl_c = ((1.0 - pos_mask) * fkl_tok).detach().sum()
            elif mode == 'advantage_aopd':
                # arXiv:2610.31563 eq. 3.5-3.8: exact log-space capped counterfactual estimator
                # with matching truncation c in both sampled-action and teacher-expectation terms.
                with torch.no_grad():
                    old_tok_lp = _beh_lp if _beh_lp is not None else pi_tok.detach()
                    w_sample = (_t_tok - old_tok_lp).clamp(max=log_cap).exp()
                    t_clipped = torch.minimum(_full_p_t, float(importance_cap) * probs_s_det)
                sample_term = w_sample * pi_tok
                teacher_term = (t_clipped * logp_s).sum(dim=-1)
                per_tok = -float(rl_adv) * (sample_term - teacher_term) + float(kl_coef) * k3
                pos_c = torch.full((), float(y.numel()) if rl_adv > 0.0 else 0.0, device=hs.device)
                tkl_c = (-(_t_tok - pi_tok.detach())).detach().sum()
            else:
                raise ValueError(f'Unknown AOPD mode: {mode}')

            return per_tok.sum(), ent_c, pos_c, tkl_c, k3.detach().sum(), pi_tok.detach()

        if use_checkpoint and torch.is_grad_enabled() and hs_c.requires_grad:
            c_loss, c_ent, c_pos, c_tkl, c_rkl, c_pi = checkpoint(
                _student_chunk, hs_c, student_lm_head, y_c, use_reentrant=False,
            )
        else:
            c_loss, c_ent, c_pos, c_tkl, c_rkl, c_pi = _student_chunk(hs_c, student_lm_head, y_c)

        loss_sum = loss_sum + c_loss
        ent_sum = ent_sum + c_ent
        pos_sum = pos_sum + c_pos
        tkl_sum = tkl_sum + c_tkl
        rkl_sum = rkl_sum + c_rkl
        pi_tok_parts.append(c_pi)

    stats = {
        'entropy': float((ent_sum / n_toks).item()),
        'pos_frac': float((pos_sum / n_toks).item()),
        'teacher_kl': float((tkl_sum / n_toks).item()),
        'ref_kl': float((rkl_sum / n_toks).item()),
    }
    return loss_sum, stats, torch.cat(pi_tok_parts, dim=0)


def run_aopd(
    checkpoint_path,
    dataset_path,
    output_dir,
    *,
    tokenizer_path='assets/tokenizer',
    device='cuda',
    context=2048,
    mode='advantage_aopd',
    teacher_mode='current',
    group_size=4,
    dist_coef=0.5,
    fkl_coef=1.0,
    kl_coef=0.0,
    topk_support=32,
    importance_cap=4.0,
    length_norm=None,
    strict_on_policy=True,
    max_replay_tol=0.60,
    max_mean_replay_tol=0.05,
    lr=1e-6,
    max_new_tokens=384,
    temperature=1.0,
    top_p=1.0,
    student_depths=(8,),
    teacher_depth=8,
    steps=100,
    grad_accum_prompts=4,
    rollout_batch_prompts=None,
    checkpoint_mode='auto',
    budget_mode='updates',
    warmup_steps=10,
    kv_cache_type='bf16',
    seed=42,
    save_every=50,
    return_model=False,
):
    """Run On-Policy Distillation / Asymmetric AOPD / Advantage-Based AOPD."""
    valid_modes = ('vanilla_opd', 'asymmetric_aopd', 'advantage_aopd', 'rl_opd')
    if mode not in valid_modes:
        raise ValueError(f'Unsupported AOPD mode: {mode}; choose from {valid_modes}')
    if teacher_mode not in ('current', 'frozen'):
        raise ValueError(f'Unsupported teacher_mode: {teacher_mode}')
    if mode == 'advantage_aopd' and group_size < 2:
        raise ValueError('advantage_aopd requires group_size >= 2 for leave-one-out centering')
    if teacher_depth < max(student_depths):
        raise ValueError(f'teacher_depth ({teacher_depth}) must be >= max(student_depths) ({max(student_depths)})')
    if strict_on_policy and (abs(float(temperature) - 1.0) > 1e-6 or float(top_p) < 1.0 or kv_cache_type != 'bf16'):
        raise ValueError(
            f'strict_on_policy requires temperature=1.0, top_p=1.0, kv_cache_type="bf16" '
            f'(got temperature={temperature}, top_p={top_p}, kv_cache_type={kv_cache_type})'
        )
    if length_norm is None:
        length_norm = 'fixed' if mode == 'advantage_aopd' else 'mean'

    dev = torch.device(device)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    need_frozen_copy = (teacher_mode == 'frozen' or kl_coef > 0.0)
    if need_frozen_copy:
        policy, frozen_ref, tokenizer, meta = load_policy_and_ref(
            checkpoint_path, tokenizer_path, dev, context=context,
        )
    else:
        policy, tokenizer, meta = load_policy_only(checkpoint_path, tokenizer_path, dev, context=context)
        frozen_ref = None
    _assert_zero_dropout(policy)
    policy.config.tbptt_steps = max(max(student_depths), teacher_depth)
    eff_ckpt_mode = _resolve_checkpoint_mode(checkpoint_mode, dev, context)
    policy.configure_runtime(eff_ckpt_mode, False)
    r_batch_p = max(1, int(rollout_batch_prompts if rollout_batch_prompts is not None else grad_accum_prompts))

    prompts = _load_jsonl(dataset_path)
    if not prompts:
        raise ValueError('Empty AOPD prompt dataset')

    optimizer = make_optimizer(policy, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    metrics_path = out / f'{mode}_metrics.jsonl'
    t_start = time.perf_counter()

    attempted_groups = 0
    usable_groups = 0
    skipped_groups = 0
    optimizer_updates = 0
    generated_tokens = 0
    accum_count = 0
    accum_loss = accum_ent = accum_pos = accum_tkl = accum_rkl = accum_rew = accum_replay_max = accum_replay_mean = 0.0
    last_s_depth = student_depths[0]

    max_attempts = steps * max(1, grad_accum_prompts) * 6 if budget_mode == 'updates' else steps
    max_prompt_checks = max(len(prompts) * 2, max_attempts * 4)
    prompt_checks = 0
    cursor = 0
    optimizer.zero_grad(set_to_none=True)

    def _flush_aopd_update():
        nonlocal optimizer_updates, accum_count, accum_loss, accum_ent, accum_pos, accum_tkl, accum_rkl, accum_rew, accum_replay_max, accum_replay_mean
        if accum_count <= 0:
            return
        if accum_count != grad_accum_prompts:
            scale_fix = float(grad_accum_prompts) / float(accum_count)
            for p in policy.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale_fix)
            accum_loss *= scale_fix
        scale_lr = lr * min(1.0, (optimizer_updates + 1) / max(1, warmup_steps))
        for pg in optimizer.param_groups:
            pg['lr'] = scale_lr
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, foreach=True).item())
        if not math.isfinite(accum_loss) or not math.isfinite(grad_norm):
            raise RuntimeError(f'Nonfinite {mode} loss or gradient')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_updates += 1

        rec = {
            'step': optimizer_updates,
            'update': optimizer_updates,
            'attempted_group': attempted_groups,
            'usable_groups': usable_groups,
            'skipped_groups': skipped_groups,
            'accum_prompts': accum_count,
            'mode': mode,
            'teacher_mode': teacher_mode,
            'student_depth': last_s_depth,
            'teacher_depth': int(teacher_depth),
            'mean_reward': accum_rew / accum_count,
            'loss': accum_loss,
            'entropy': accum_ent / accum_count,
            'pos_frac': accum_pos / accum_count,
            'teacher_kl': accum_tkl / accum_count,
            'ref_kl': accum_rkl / accum_count,
            'mean_replay_diff': accum_replay_mean / accum_count,
            'max_replay_diff': accum_replay_max,
            'grad_norm': grad_norm,
            'lr': scale_lr,
            'generated_tokens': generated_tokens,
            'skipped': False,
            'wall_seconds': round(time.perf_counter() - t_start, 2),
        }
        with metrics_path.open('a') as stream:
            stream.write(json.dumps(rec) + '\n')
        if save_every and optimizer_updates % save_every == 0:
            export_checkpoint(policy, meta, out / f'{mode}_step_{optimizer_updates:06d}.pt', phase_name=mode)
        accum_count = 0
        accum_loss = accum_ent = accum_pos = accum_tkl = accum_rkl = accum_rew = accum_replay_max = accum_replay_mean = 0.0

    needs_rewards = mode in ('advantage_aopd', 'rl_opd')
    while True:
        if budget_mode == 'updates' and optimizer_updates >= steps:
            break
        if budget_mode == 'groups' and attempted_groups >= steps:
            break
        if attempted_groups >= max_attempts or prompt_checks >= max_prompt_checks:
            break

        # Never roll out more prompts than remain in the current optimizer accumulation window,
        # so an optimizer.step() can NEVER happen mid-batch and make remaining rollouts stale/off-policy.
        remaining_accum = max(1, grad_accum_prompts - accum_count)
        max_want = min(r_batch_p, remaining_accum)
        if budget_mode == 'groups':
            max_want = min(max_want, steps - attempted_groups)
        max_want = min(max_want, max_attempts - attempted_groups)
        if max_want <= 0:
            break

        batch_rows = []
        batch_pids = []
        batch_tpids = []
        batch_rseeds = []
        batch_tseeds = []
        max_teacher_prompt = context - max_new_tokens
        while len(batch_rows) < max_want and prompt_checks < max_prompt_checks:
            if cursor % len(prompts) == 0:
                rng.shuffle(prompts)
            row = prompts[cursor % len(prompts)]
            cursor += 1
            prompt_checks += 1
            messages = row.get('messages') or [{'role': 'user', 'content': row['prompt']}]
            prompt_ids, _ = encode_chat(messages, tokenizer, generation=True)
            if len(prompt_ids) + max_new_tokens > context:
                continue
            teacher_messages = _build_privileged_teacher_messages(row, tokenizer, max_teacher_tokens=max_teacher_prompt)
            teacher_prompt_ids, _ = encode_chat(teacher_messages, tokenizer, generation=True)
            if len(teacher_prompt_ids) + max_new_tokens > context:
                continue
            g_idx = attempted_groups + len(batch_rows) + 1
            batch_rows.append(row)
            batch_pids.append(prompt_ids)
            batch_tpids.append(teacher_prompt_ids)
            batch_rseeds.append([seed * 1009 + g_idx * 37 + g for g in range(group_size)])
            batch_tseeds.append([seed * 4099 + g_idx * 53 + g for g in range(group_size)])

        if not batch_rows:
            break

        s_depth = rng.choice(student_depths)
        last_s_depth = s_depth
        t_depth = int(teacher_depth)

        policy.eval()
        if kv_cache_type != 'bf16':
            with attention_context(dev), _autocast(dev):
                grouped_out = [
                    _sample_rollout_batch(
                        policy, tokenizer, pids, group_size, s_depth, max_new_tokens,
                        temperature, top_p, rseeds, dev, kv_cache_type=kv_cache_type,
                        aligned_tail_seeds=tseeds, return_logprobs=True,
                    )
                    for pids, rseeds, tseeds in zip(batch_pids, batch_rseeds, batch_tseeds)
                ]
        elif len(batch_rows) == 1:
            with attention_context(dev), _autocast(dev):
                grouped_out = [
                    _sample_rollout_batch(
                        policy, tokenizer, batch_pids[0], group_size, s_depth, max_new_tokens,
                        temperature, top_p, batch_rseeds[0], dev, kv_cache_type='bf16',
                        aligned_tail_seeds=batch_tseeds[0], return_logprobs=True,
                    )
                ]
        else:
            with _autocast(dev):
                grouped_out = _sample_multi_prompt_batch(
                    policy, tokenizer, batch_pids, group_size, s_depth, max_new_tokens,
                    temperature, top_p, batch_rseeds, dev,
                    aligned_tail_seeds_per_prompt=batch_tseeds,
                )

        for row, prompt_ids, teacher_prompt_ids, tail_seeds, batch_out in zip(
            batch_rows, batch_pids, batch_tpids, batch_tseeds, grouped_out,
        ):
            if budget_mode == 'updates' and optimizer_updates >= steps:
                break
            if budget_mode == 'groups' and attempted_groups >= steps:
                break
            attempted_groups += 1
            rollouts = [(gen_ids, r_seed, t_seed, old_lps) for (gen_ids, r_seed, _, old_lps), t_seed in zip(batch_out, tail_seeds)]
            generated_tokens += sum(len(g[0]) for g in rollouts)
            if needs_rewards:
                rewards = [score_rollout(text, row) for _, _, text, _ in batch_out]
                mean_r = sum(rewards) / max(1, len(rewards))
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards)))
            else:
                rewards = [0.0] * len(batch_out)
                mean_r = 0.0
                std_r = 0.0

            if mode == 'advantage_aopd' and std_r <= 1e-6:
                skipped_groups += 1
                rec = {
                    'attempted_group': attempted_groups,
                    'update': optimizer_updates,
                    'mode': mode,
                    'student_depth': s_depth,
                    'teacher_depth': t_depth,
                    'mean_reward': mean_r,
                    'skipped': True,
                    'wall_seconds': round(time.perf_counter() - t_start, 2),
                }
                with metrics_path.open('a') as stream:
                    stream.write(json.dumps(rec) + '\n')
                continue

            usable_groups += 1
            sum_r = sum(rewards)
            teacher_model = policy if teacher_mode == 'current' else frozen_ref

            precomputed = []
            teacher_model.eval()
            for (gen_ids, r_seed, t_seed, old_lps), rew in zip(rollouts, rewards):
                if not gen_ids:
                    continue
                rl_adv = (rew - (sum_r - rew) / (group_size - 1)) if group_size >= 2 else (rew - mean_r)
                s_full = prompt_ids + gen_ids
                s_lbl = [-100] * len(prompt_ids) + gen_ids
                t_full = teacher_prompt_ids + gen_ids
                t_lbl = [-100] * len(teacher_prompt_ids) + gen_ids
                s_ids_t = torch.tensor([s_full], device=dev, dtype=torch.long)
                s_lbl_t = torch.tensor([s_lbl], device=dev, dtype=torch.long)
                t_ids_t = torch.tensor([t_full], device=dev, dtype=torch.long)
                t_lbl_t = torch.tensor([t_lbl], device=dev, dtype=torch.long)
                tail_len = len(gen_ids) + 1
                t_state = _deterministic_state(
                    teacher_model, len(t_full), teacher_model.config.d_model, dev,
                    teacher_model.embedding.weight.dtype, r_seed + 7919,
                    aligned_tail_len=tail_len, tail_seed=t_seed,
                )
                with torch.no_grad(), attention_context(dev), _autocast(dev):
                    h_teacher, y_t = _supervised_hidden(teacher_model, t_ids_t, t_lbl_t, depth=t_depth, initial_state=t_state)
                    if frozen_ref is not None and kl_coef > 0.0:
                        ref_state = _deterministic_state(
                            frozen_ref, len(s_full), frozen_ref.config.d_model, dev,
                            frozen_ref.embedding.weight.dtype, r_seed,
                            aligned_tail_len=tail_len, tail_seed=t_seed,
                        )
                        h_ref, _ = _supervised_hidden(frozen_ref, s_ids_t, s_lbl_t, depth=s_depth, initial_state=ref_state)
                    else:
                        h_ref = None
                precomputed.append((s_ids_t, s_lbl_t, r_seed, t_seed, tail_len, old_lps, rl_adv, h_teacher.detach(), y_t, h_ref))

            policy.train()
            group_loss = group_ent = group_pos = group_tkl = group_rkl = group_replay_max = group_replay_mean = 0.0
            n_valid = len(precomputed)
            for s_ids_t, s_lbl_t, r_seed, t_seed, tail_len, old_lps, rl_adv, h_teacher, y_t, h_ref in precomputed:
                s_state = _deterministic_state(
                    policy, s_ids_t.shape[1], policy.config.d_model, dev,
                    policy.embedding.weight.dtype, r_seed,
                    aligned_tail_len=tail_len, tail_seed=t_seed,
                )
                beh_t = torch.tensor(old_lps, device=dev, dtype=torch.float32) if old_lps is not None else None
                if strict_on_policy and (
                    beh_t is None or beh_t.numel() != (s_lbl_t[0, 1:] != -100).sum().item() or not torch.isfinite(beh_t).all()
                ):
                    raise RuntimeError(f'Missing, mismatched, or nonfinite rollout behavior log-probabilities in {mode}')
                with attention_context(dev):
                    with _autocast(dev):
                        h_student, y_s = _supervised_hidden(policy, s_ids_t, s_lbl_t, depth=s_depth, initial_state=s_state)
                        assert y_s.shape == y_t.shape and torch.equal(y_s, y_t), 'Student/teacher target token alignment mismatch'
                        loss_sum, stats, pi_tok_det = aopd_chunked_token_loss(
                            h_student, h_teacher, h_ref, y_s,
                            policy.lm_head.weight, teacher_model.lm_head.weight.detach(),
                            ref_lm_head=(frozen_ref.lm_head.weight if frozen_ref is not None else None),
                            behavior_logprobs=(beh_t if (beh_t is not None and beh_t.numel() == y_s.numel()) else None),
                            rl_adv=rl_adv, mode=mode,
                            dist_coef=dist_coef, fkl_coef=fkl_coef, kl_coef=kl_coef,
                            topk_support=topk_support, importance_cap=importance_cap,
                            use_checkpoint=(dev.type == 'cuda' and eff_ckpt_mode != 'none'),
                        )
                        if length_norm == 'fixed':
                            denom = max(1, max_new_tokens) * max(1, n_valid) * grad_accum_prompts
                        else:
                            denom = max(1, y_s.numel()) * max(1, n_valid) * grad_accum_prompts
                        obj = loss_sum / denom
                    obj.backward()

                if beh_t is not None and beh_t.numel() == pi_tok_det.numel() and beh_t.numel() > 0:
                    abs_diff = (pi_tok_det - beh_t).abs()
                    diff_mean = float(abs_diff.mean().item())
                    diff_max = float(abs_diff.max().item())
                    group_replay_mean += diff_mean
                    group_replay_max = max(group_replay_max, diff_max)
                    if strict_on_policy and max_mean_replay_tol is not None and diff_mean > float(max_mean_replay_tol):
                        raise RuntimeError(
                            f'On-policy replay mean log-prob mismatch {diff_mean:.4f} exceeded tolerance {max_mean_replay_tol} (max={diff_max:.4f})'
                        )
                    if strict_on_policy and max_replay_tol is not None and diff_max > float(max_replay_tol):
                        raise RuntimeError(
                            f'On-policy replay max log-prob mismatch {diff_max:.4f} exceeded tolerance {max_replay_tol} (mean={diff_mean:.4f})'
                        )
                group_loss += float(obj.detach().item())
                group_ent += stats['entropy']
                group_pos += stats['pos_frac']
                group_tkl += stats['teacher_kl']
                group_rkl += stats['ref_kl']

            if n_valid == 0:
                continue

            accum_count += 1
            accum_loss += group_loss
            accum_ent += group_ent / n_valid
            accum_pos += group_pos / n_valid
            accum_tkl += group_tkl / n_valid
            accum_rkl += group_rkl / n_valid
            accum_rew += mean_r
            accum_replay_max = max(accum_replay_max, group_replay_max)
            accum_replay_mean += group_replay_mean / n_valid

            if accum_count >= grad_accum_prompts:
                _flush_aopd_update()

    _flush_aopd_update()

    completed_budget = (optimizer_updates >= steps) if budget_mode == 'updates' else (attempted_groups >= steps)
    final_path = out / f'{mode}_final.pt'
    export_checkpoint(policy, meta, final_path, phase_name=mode)
    atomic_json(out / f'{mode}_summary.json', {
        'mode': mode,
        'teacher_mode': teacher_mode,
        'budget_mode': budget_mode,
        'target_steps': steps,
        'completed_budget': completed_budget,
        'length_norm': length_norm,
        'optimizer_updates': optimizer_updates,
        'attempted_groups': attempted_groups,
        'usable_groups': usable_groups,
        'skipped_groups': skipped_groups,
        'generated_tokens': generated_tokens,
        'wall_seconds': round(time.perf_counter() - t_start, 2),
        'final_checkpoint': str(final_path),
    })
    return (final_path, policy, tokenizer) if return_model else final_path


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
            p.add_argument('--group-size', type=int, default=4)
            p.add_argument('--kl-coef', type=float, default=0.0)
            p.add_argument('--max-new-tokens', type=int, default=384)
            p.add_argument('--temperature', type=float, default=1.0)
            p.add_argument('--top-p', type=float, default=1.0)
            p.add_argument('--steps', type=int, default=100)
            p.add_argument('--dr-grpo', action='store_true')
            p.add_argument('--kv-cache-type', choices=('bf16', 'int8'), default='bf16')
        else:
            p.add_argument('--aopd-mode', choices=('vanilla_opd', 'asymmetric_aopd', 'advantage_aopd', 'rl_opd'), default='advantage_aopd')
            p.add_argument('--teacher-mode', choices=('current', 'frozen'), default='current')
            p.add_argument('--group-size', type=int, default=4)
            p.add_argument('--dist-coef', type=float, default=0.5)
            p.add_argument('--fkl-coef', type=float, default=1.0)
            p.add_argument('--kl-coef', type=float, default=0.0)
            p.add_argument('--topk-support', type=int, default=32)
            p.add_argument('--importance-cap', type=float, default=4.0)
            p.add_argument('--teacher-depth', type=int, default=8)
            p.add_argument('--max-new-tokens', type=int, default=384)
            p.add_argument('--temperature', type=float, default=1.0)
            p.add_argument('--top-p', type=float, default=1.0)
            p.add_argument('--steps', type=int, default=100)
            p.add_argument('--grad-accum-prompts', type=int, default=4)
            p.add_argument('--budget-mode', choices=('updates', 'groups'), default='updates')
            p.add_argument('--kv-cache-type', choices=('bf16', 'int8'), default='bf16')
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
                 teacher_mode=args.teacher_mode, group_size=args.group_size,
                 dist_coef=args.dist_coef, fkl_coef=args.fkl_coef, kl_coef=args.kl_coef,
                 topk_support=args.topk_support, importance_cap=args.importance_cap, lr=args.lr,
                 max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
                 student_depths=tuple(args.depths), teacher_depth=args.teacher_depth,
                 steps=args.steps, grad_accum_prompts=args.grad_accum_prompts,
                 budget_mode=args.budget_mode, kv_cache_type=args.kv_cache_type,
                 seed=args.seed, save_every=args.save_every)


if __name__ == '__main__':
    main()
