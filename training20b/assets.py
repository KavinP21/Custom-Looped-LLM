"""Download only small pinned tokenizer/evaluation assets; CPU/network stage."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
from .formatting import tokenizer_identity, validate_tokenizer
from .prepare import digest
from .utils import atomic_json, identity


def prepare_assets(root='assets'):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    recipe = json.loads((Path(__file__).parent / 'configs/data_recipe.json').read_text())
    spec = recipe['tokenizer']
    tokenizer = AutoTokenizer.from_pretrained(spec['id'], revision=spec['revision'], use_fast=True)
    validate_tokenizer(tokenizer)
    tokenizer.save_pretrained(root / 'tokenizer')
    atomic_json(root / 'tokenizer/contract.json', {'id': spec['id'], 'revision': spec['revision'],
                 'tokenizer_sha256': tokenizer_identity(tokenizer), 'vocab_size': len(tokenizer),
                 'chat_format': 'chatml-v1', 'special_tokens': {'eos':0, 'im_start':1, 'im_end':2}})
    tasks = [dict(name='ifeval', dataset='google/IFEval', subset=None, split='train', prompt_field='prompt'),
             dict(name='gsm8k', dataset='openai/gsm8k', subset='main', split='test', prompt_field='question'),
             dict(name='humaneval', dataset='openai/openai_humaneval', subset=None, split='test', prompt_field='prompt')]
    pin_path = Path(__file__).parent / 'configs/evaluation_sources.json'
    if pin_path.exists():
        tasks = json.loads(pin_path.read_text())
    else:
        api = HfApi()
        for spec in tasks:
            spec['revision'] = api.dataset_info(spec['dataset']).sha
        # A packaged release includes this file; first authoring resolves it once.
        atomic_json(pin_path, tasks)
    exclusions = set()
    for spec in tasks:
        rows = list(load_dataset(spec['dataset'], spec['subset'], revision=spec['revision'], split=spec['split']))
        atomic_json(root / f'evaluation/{spec["name"]}.json', {'source': spec, 'records': rows})
        for row in rows:
            words = re.findall(r'\w+', row[spec['prompt_field']].lower())
            for start in range(len(words) - 12):
                exclusions.add(digest(' '.join(words[start:start+13])))
    atomic_json(root / 'evaluation/exclusions.json', {'ngram_length':13, 'ngrams': sorted(exclusions),
                 'sources':tasks, 'limitations':'13-word exact prompt overlaps; not semantic or complete historical decontamination'})
    print(json.dumps({'tokenizer_sha256':tokenizer_identity(tokenizer), 'heldout_exclusion_ngrams':len(exclusions)}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='assets')
    prepare_assets(p.parse_args().output)
