#!/usr/bin/env python3
"""Build strictly non-benchmaxxed post-training datasets (SFT+, RPO-DPO, Dr. GRPO) for ICE/Colab.

All examples are drawn exclusively from public training splits and filtered with
word-level 13-gram decontamination against held-out test benchmarks (GSM8K test,
HumanEval test, MBPP test, IFEval, and MATH-500 when reachable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from training20b.posttrain import _extract_boxed, _parse_math_number, _verify_code


# ---------------------------------------------------------------------------
# 13-gram Decontamination
# ---------------------------------------------------------------------------

def _normalize_words(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', (text or '').lower())


class Decontaminator:
    """Exact word-level N-gram + full-prompt + embedded short-prompt decontamination index."""

    def __init__(self, n: int = 13):
        self.n = int(n)
        self.ngrams: set[bytes] = set()
        self.full_hashes: set[bytes] = set()
        # Store normalized word strings for short held-out prompts (< n words) so embedded
        # occurrences like "Problem: <short math prompt>" are also caught.
        self.short_prompts: set[str] = set()
        self.indexed_suites: dict[str, int] = {}

    def _hashes(self, text: str):
        words = _normalize_words(text)
        n = self.n
        if len(words) < n:
            return
        for i in range(len(words) - n + 1):
            gram = ' '.join(words[i:i + n]).encode('utf-8')
            yield hashlib.blake2b(gram, digest_size=8).digest()

    @staticmethod
    def _full_hash(text: str) -> bytes | None:
        words = _normalize_words(text)
        if not words:
            return None
        return hashlib.blake2b(' '.join(words).encode('utf-8'), digest_size=12).digest()

    def add_text(self, text: str) -> None:
        words = _normalize_words(text)
        if not words:
            return
        joined = ' '.join(words)
        self.full_hashes.add(hashlib.blake2b(joined.encode('utf-8'), digest_size=12).digest())
        if len(words) < self.n:
            if len(words) >= 2:
                self.short_prompts.add(joined)
        else:
            for i in range(len(words) - self.n + 1):
                gram = ' '.join(words[i:i + self.n]).encode('utf-8')
                self.ngrams.add(hashlib.blake2b(gram, digest_size=8).digest())

    def add_suite(self, name: str, texts) -> int:
        count = 0
        for t in texts:
            if t:
                self.add_text(t)
                count += 1
        self.indexed_suites[name] = count
        return count

    def is_contaminated(self, *texts: str) -> bool:
        if not self.ngrams and not self.full_hashes and not self.short_prompts:
            return False
        for text in texts:
            words = _normalize_words(text)
            if not words:
                continue
            joined = ' '.join(words)
            if hashlib.blake2b(joined.encode('utf-8'), digest_size=12).digest() in self.full_hashes:
                return True
            if self.short_prompts:
                padded = f' {joined} '
                for sp in self.short_prompts:
                    if f' {sp} ' in padded:
                        return True
            if len(words) >= self.n:
                for i in range(len(words) - self.n + 1):
                    gram = ' '.join(words[i:i + self.n]).encode('utf-8')
                    if hashlib.blake2b(gram, digest_size=8).digest() in self.ngrams:
                        return True
        return False


def build_decontaminator(load_dataset_fn, *, skip_hf: bool = False, strict: bool = False) -> Decontaminator:
    decontam = Decontaminator(n=13)
    if skip_hf:
        return decontam

    specs = [
        ('gsm8k_test', ('openai/gsm8k', 'main'), 'test', lambda r: r.get('question', ''), 1319),
        ('humaneval_test', ('openai/openai_humaneval',), 'test', lambda r: r.get('prompt', ''), 164),
        ('mbpp_test', ('google-research-datasets/mbpp', 'sanitized'), 'test', lambda r: r.get('prompt', ''), 257),
        ('mbpp_full_test', ('google-research-datasets/mbpp', 'full'), 'test', lambda r: r.get('text', '') or r.get('prompt', ''), 500),
        ('ifeval', ('google/IFEval',), 'train', lambda r: r.get('prompt', ''), 541),
        ('math500', ('HuggingFaceH4/MATH-500',), 'test', lambda r: r.get('problem', ''), 500),
    ]
    for name, ds_args, split, getter, min_expected in specs:
        try:
            ds = load_dataset_fn(*ds_args, split=split)
            n = decontam.add_suite(name, (getter(row) for row in ds))
            if strict and n < min_expected:
                raise RuntimeError(
                    f'Held-out decontamination suite {name} returned {n} rows (< expected {min_expected})'
                )
            print(f"[decontam] Indexed {n} held-out prompts from {name}", flush=True)
        except Exception as exc:
            if strict:
                raise RuntimeError(f'Fail-closed decontamination failed loading {name}: {exc}') from exc
            print(f"[decontam] Warning: could not index {name} ({exc}); continuing.", flush=True)
    return decontam


# ---------------------------------------------------------------------------
# Deterministic Programmatic Writing-Constraint Generator (Zero IFEval Overlap)
# ---------------------------------------------------------------------------

_TOPICS = [
    'photosynthesis', 'plate tectonics', 'the water cycle', 'binary search',
    'public libraries', 'solar eclipses', 'coral reefs', 'hash tables',
    'fermentation', 'urban gardening', 'magnetic compasses', 'glaciers',
    'honeybees', 'suspension bridges', 'tidal energy', 'memory caching',
    'volcanic islands', 'sound waves', 'composting', 'electric motors',
    'migratory birds', 'satellites', 'cryptographic hashing', 'wind turbines',
    'desalination', 'aurora borealis', 'enzyme catalysis', 'fiber optics',
    'bicycle gears', 'rainforest canopies', 'tidal pools', 'geothermal heat',
    'origami engineering', 'lunar phases', 'radio astronomy', 'seed dispersal',
    'heat pumps', 'river deltas', 'neural plasticity', 'water filtration',
]

_KEYWORDS = [
    ('energy', 'balance'), ('system', 'process'), ('light', 'surface'),
    ('structure', 'motion'), ('nature', 'design'), ('pattern', 'change'),
    ('signal', 'network'), ('cycle', 'growth'), ('heat', 'pressure'),
    ('layer', 'flow'),
]

_FORBID_WORDS = ['amazing', 'literally', 'basically', 'obviously', 'actually']


def synthesize_constraint_prompts(count: int, seed: int = 1234) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(count):
        topic = _TOPICS[i % len(_TOPICS)]
        variant = i % 5
        if variant == 0:
            bullets = rng.choice([3, 4, 5])
            kw = rng.choice(_KEYWORDS)[0]
            prompt = (
                f"Explain {topic} using exactly {bullets} bullet points (each starting with '- '). "
                f"Include the word '{kw}' at least once and keep the entire answer under 120 words."
            )
            constraints = {'exact_bullets': bullets, 'must_include': [kw], 'max_words': 120, 'min_words': 25}
        elif variant == 1:
            forbid = rng.choice(_FORBID_WORDS)
            min_w, max_w = 50, 95
            prompt = (
                f"Write a concise two-paragraph overview of {topic} separated by a blank line. "
                f"Use between {min_w} and {max_w} words total, and do not use the word '{forbid}'."
            )
            constraints = {'exact_paragraphs': 2, 'min_words': min_w, 'max_words': max_w, 'forbid': [forbid]}
        elif variant == 2:
            kw1, kw2 = rng.choice(_KEYWORDS)
            prompt = (
                f"Return ONLY a valid JSON object (no markdown fences, no extra text) summarizing {topic} "
                f"with keys \"topic\", \"summary\", and \"key_facts\" (a list of 3 short strings). "
                f"Mention both '{kw1}' and '{kw2}' inside the JSON values."
            )
            constraints = {'json_only': True, 'must_include': [kw1, kw2], 'min_words': 18, 'max_words': 110}
        elif variant == 3:
            forbid = rng.choice(_FORBID_WORDS)
            bullets = 3
            prompt = (
                f"List exactly {bullets} practical facts about {topic} using '-' bullet points. "
                f"Write at least 35 words total and avoid the word '{forbid}'."
            )
            constraints = {'exact_bullets': bullets, 'min_words': 35, 'max_words': 130, 'forbid': [forbid]}
        else:
            kw1, kw2 = rng.choice(_KEYWORDS)
            prompt = (
                f"Describe how {topic} works in a single paragraph of 40 to 85 words. "
                f"Your explanation must include the words '{kw1}' and '{kw2}'."
            )
            constraints = {'exact_paragraphs': 1, 'min_words': 40, 'max_words': 85, 'must_include': [kw1, kw2]}
        rows.append({'kind': 'constraint', 'prompt': prompt, 'constraints': constraints})
    return rows


# ---------------------------------------------------------------------------
# Dataset Builders
# ---------------------------------------------------------------------------

def _iter_safe(load_dataset_fn, *args, **kwargs):
    try:
        return load_dataset_fn(*args, **kwargs)
    except Exception as exc:
        print(f"[prepare] Skipping {args} ({kwargs.get('split')}): {exc}", flush=True)
        return []


def _write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + '\n')
    tmp.replace(path)
    return len(rows)


def build_all_datasets(
    output_dir: Path,
    *,
    sft_math: int = 4000,
    sft_code: int = 2000,
    sft_chat: int = 6000,
    dpo_pairs: int = 6000,
    grpo_math: int = 500,
    grpo_code: int = 350,
    grpo_constraint: int = 350,
    seed: int = 42,
    skip_decontam: bool = False,
    load_dataset_fn=None,
) -> dict:
    if load_dataset_fn is None:
        from datasets import load_dataset
        load_dataset_fn = load_dataset

    rng = random.Random(seed)
    decontam = build_decontaminator(load_dataset_fn, skip_hf=skip_decontam)
    stats = {'decontam_suites': decontam.indexed_suites, 'contaminated_dropped': 0}

    # --- 1. Stage 1 SFT+ & Stage 3 Math (disjoint slices of NuminaMath-CoT train) ---
    sft_rows: list[dict] = []
    grpo_rows: list[dict] = []

    math_sft_added = 0
    math_grpo_added = 0
    numina = _iter_safe(load_dataset_fn, 'AI-MO/NuminaMath-CoT', split='train', streaming=True)
    for row in numina:
        if math_sft_added >= sft_math and math_grpo_added >= grpo_math:
            break
        problem = (row.get('problem') or '').strip()
        solution = (row.get('solution') or '').strip()
        if not problem or not solution or len(problem) > 1500 or len(solution) > 3500:
            continue
        boxed = _extract_boxed(solution)
        if boxed is None or _parse_math_number(boxed) is None:
            continue
        if decontam.is_contaminated(problem, solution):
            stats['contaminated_dropped'] += 1
            continue
        if math_sft_added < sft_math:
            sft_rows.append({
                'kind': 'math',
                'prompt': problem + '\nPut your final numeric answer inside \\boxed{}.',
                'teacher_response': solution,
                'answer': boxed,
            })
            math_sft_added += 1
        elif math_grpo_added < grpo_math:
            grpo_rows.append({
                'kind': 'math',
                'prompt': problem + '\nShow your reasoning step by step and put your final answer in \\boxed{}.',
                'answer': boxed,
            })
            math_grpo_added += 1

    # --- 2. Coding (MBPP train/validation ONLY + Python instructions train) ---
    code_sft_added = 0
    code_grpo_added = 0
    for split_name in ('train', 'validation'):
        mbpp = _iter_safe(load_dataset_fn, 'google-research-datasets/mbpp', 'full', split=split_name)
        for row in mbpp:
            prompt_txt = (row.get('text') or row.get('prompt') or '').strip()
            code_txt = (row.get('code') or '').strip()
            tests = row.get('test_list') or []
            if not prompt_txt or not code_txt or not tests:
                continue
            test_code = '\n'.join(tests)
            if decontam.is_contaminated(prompt_txt, code_txt):
                stats['contaminated_dropped'] += 1
                continue
            full_prompt = (
                f"{prompt_txt}\n\nYour solution must satisfy these assertions:\n"
                f"```python\n{test_code}\n```\nProvide only the Python function in a ```python``` block."
            )
            if split_name == 'train' and code_sft_added < min(sft_code // 2, 350):
                resp = f"```python\n{code_txt}\n```"
                if _verify_code(resp, {'test': test_code}) == 1.0:
                    sft_rows.append({
                        'kind': 'code',
                        'prompt': full_prompt,
                        'teacher_response': resp,
                        'test': test_code,
                    })
                    code_sft_added += 1
                    continue
            if code_grpo_added < grpo_code:
                grpo_rows.append({
                    'kind': 'code',
                    'prompt': full_prompt,
                    'test': test_code,
                })
                code_grpo_added += 1

    if code_sft_added < sft_code:
        py_inst = _iter_safe(load_dataset_fn, 'iamtarun/python_code_instructions_18k_alpaca', split='train', streaming=True)
        for row in py_inst:
            if code_sft_added >= sft_code:
                break
            inst = (row.get('instruction') or '').strip()
            inp = (row.get('input') or '').strip()
            out = (row.get('output') or '').strip()
            if not inst or not out or len(out) > 2500:
                continue
            user_prompt = f"{inst}\n\nInput:\n{inp}" if inp else inst
            if decontam.is_contaminated(user_prompt, out):
                stats['contaminated_dropped'] += 1
                continue
            sft_rows.append({
                'messages': [
                    {'role': 'user', 'content': user_prompt},
                    {'role': 'assistant', 'content': out},
                ]
            })
            code_sft_added += 1

    # --- 3. General Chat & Writing (UltraChat 200k train_sft) ---
    chat_sft_added = 0
    uchat = _iter_safe(load_dataset_fn, 'HuggingFaceH4/ultrachat_200k', split='train_sft', streaming=True)
    for row in uchat:
        if chat_sft_added >= sft_chat:
            break
        msgs = row.get('messages') or []
        if len(msgs) < 2:
            continue
        # Keep up to 4 turns (2 user-assistant pairs) within ~3500 chars
        trimmed = [
            {'role': m['role'], 'content': (m.get('content') or '').strip()}
            for m in msgs[:4]
            if m.get('role') in ('user', 'assistant') and (m.get('content') or '').strip()
        ]
        if len(trimmed) < 2 or trimmed[0]['role'] != 'user' or trimmed[-1]['role'] != 'assistant':
            continue
        joined = '\n'.join(m['content'] for m in trimmed)
        if len(joined) > 3500:
            continue
        if decontam.is_contaminated(joined):
            stats['contaminated_dropped'] += 1
            continue
        sft_rows.append({'messages': trimmed})
        chat_sft_added += 1

    # --- 4. Stage 2 RPO-DPO Pairs (UltraFeedback Binarized train) ---
    dpo_rows: list[dict] = []
    uf_sources = [
        ('argilla/ultrafeedback-binarized-preferences-cleaned', 'train'),
        ('HuggingFaceH4/ultrafeedback_binarized', 'train_prefs'),
    ]
    for ds_name, split_name in uf_sources:
        if len(dpo_rows) >= dpo_pairs:
            break
        ds = _iter_safe(load_dataset_fn, ds_name, split=split_name, streaming=True)
        for row in ds:
            if len(dpo_rows) >= dpo_pairs:
                break
            chosen = row.get('chosen')
            rejected = row.get('rejected')
            if not (isinstance(chosen, list) and isinstance(rejected, list) and len(chosen) >= 2 and len(rejected) >= 2):
                continue
            prompt_text = (chosen[0].get('content') or '').strip()
            chosen_text = (chosen[-1].get('content') or '').strip()
            rejected_text = (rejected[-1].get('content') or '').strip()
            if not prompt_text or not chosen_text or not rejected_text or chosen_text == rejected_text:
                continue
            if len(prompt_text) + max(len(chosen_text), len(rejected_text)) > 3500:
                continue
            c_score = row.get('chosen-rating') or row.get('score_chosen')
            r_score = row.get('rejected-rating') or row.get('score_rejected')
            if c_score is not None and r_score is not None and float(c_score) <= float(r_score):
                continue
            if decontam.is_contaminated(prompt_text, chosen_text):
                stats['contaminated_dropped'] += 1
                continue
            dpo_rows.append({
                'prompt': prompt_text,
                'chosen': chosen_text,
                'rejected': rejected_text,
            })

    # --- 5. Stage 3 Writing Constraints ---
    grpo_rows.extend(synthesize_constraint_prompts(grpo_constraint, seed=seed))

    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    rng.shuffle(grpo_rows)

    output_dir = Path(output_dir)
    stats['counts'] = {
        'distilled_sft': _write_jsonl(output_dir / 'distilled_sft.jsonl', sft_rows),
        'sft_breakdown': {'math': math_sft_added, 'code': code_sft_added, 'chat': chat_sft_added},
        'dpo_pairs': _write_jsonl(output_dir / 'dpo_pairs.jsonl', dpo_rows),
        'verifiable_prompts': _write_jsonl(output_dir / 'verifiable_prompts.jsonl', grpo_rows),
        'grpo_breakdown': {'math': math_grpo_added, 'code': code_grpo_added, 'constraint': grpo_constraint},
    }
    (output_dir / 'dataset_manifest.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', default='data/posttrain', help='Directory to write the 3 JSONL files')
    p.add_argument('--sft-math', type=int, default=4000)
    p.add_argument('--sft-code', type=int, default=2000)
    p.add_argument('--sft-chat', type=int, default=6000)
    p.add_argument('--dpo-pairs', type=int, default=6000)
    p.add_argument('--grpo-math', type=int, default=500)
    p.add_argument('--grpo-code', type=int, default=350)
    p.add_argument('--grpo-constraint', type=int, default=350)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--skip-decontam', action='store_true')
    a = p.parse_args()
    build_all_datasets(
        Path(a.output_dir),
        sft_math=a.sft_math,
        sft_code=a.sft_code,
        sft_chat=a.sft_chat,
        dpo_pairs=a.dpo_pairs,
        grpo_math=a.grpo_math,
        grpo_code=a.grpo_code,
        grpo_constraint=a.grpo_constraint,
        seed=a.seed,
        skip_decontam=a.skip_decontam,
    )


if __name__ == '__main__':
    main()
