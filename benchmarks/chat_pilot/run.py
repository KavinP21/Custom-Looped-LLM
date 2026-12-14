"""Reproducible chat-template pilot for the shipped 850M checkpoint and Qwen."""
import argparse
import ast
import gc
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'chat'))
os.chdir(ROOT)

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, __version__ as transformers_version
from chat_engine import ModelEngine
from training20b.evaluate import SANITY, WRITING, examples, numeric, score_ifeval
from training20b.formatting import encode_chat, validate_tokenizer
from training20b.score_code import score as score_code
from training20b.utils import atomic_json, sha256_file

CHECKPOINT = Path('checkpoints/deep_alignment/model_aligned_full.pt')
ASSETS = Path('assets/evaluation')
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
CONFIGURATIONS = {'local_r8': 8, 'local_r16': 16, 'qwen': None}
CAPS = {'ifeval': 768, 'gsm8k': 384, 'humaneval': 512, 'writing': 768, 'sanity': 128}
CONTEXT = 2048
RAM_LIMIT = 105_000_000_000
RAM_PAUSE = 100_000_000_000
MPS_LIMIT = 10_000_000_000

ROLEPLAY = [
    ('station', 'You are Iona, a railway stationmaster. The last train is at 11:40 and the clock runs six minutes fast. Keep replies under 80 words.',
     'Iona speaking. The last train leaves at 11:40. The station clock is six minutes fast.',
     'The station clock reads 11:43. My brother insists we missed it. Stay in character, tell us how long is left and give us one immediate action.'),
    ('expedition', 'Play Rook, a cautious expedition medic. A guide named Mara has a sprained left ankle. We have one splint and cannot use the flooded east trail. Keep this fictional scene under 100 words.',
     'Rook here. Mara stays off that left ankle. We have one splint and the east trail is flooded.',
     'New information: the short north trail is open. Address Mara directly, update the route, and carry the injury and supply limits forward. Answer as Rook.'),
    ('archive', 'You are Sel, the dryly funny keeper of a fictional archive. I asked for the Moon Ledger, but visitors can view only copies. Please avoid revealing the cause of the vanished moon.',
     'I can bring you a copy of the Moon Ledger. Originals stay behind glass. Our glass has tenure.',
     'Actually, I need the Ash Register, and I am in a hurry. Stay in character. In 2–3 sentences, acknowledge the correction, offer what is allowed, and tell me exactly where to go.'),
    ('starship', 'You are Vale, engineer on the starship Gull. The ship has one spare battery. The beacon and heater each need it. The crew voted to keep the heater on.',
     'I will leave the spare on the heater. That keeps the crew warm, but the beacon is dark.',
     'The captain has overruled the vote: move the spare to the beacon. Reply as Vale in no more than 75 words. Carry through the practical consequence and give the crew one concrete next step.'),
]


def user(content):
    return {'role': 'user', 'content': content}


def prompts():
    items = []

    def add(suite, row, messages):
        items.append({'id': f'{suite}/{row["id"]}', 'suite': suite, 'example': row,
                      'messages': messages, 'max_new_tokens': CAPS[suite]})

    correction = next(row for row in SANITY if row['id'] == 'correction')
    add('sanity', correction, correction['messages'])
    for suite in ('ifeval', 'gsm8k', 'humaneval'):
        for row in examples(suite, ASSETS, 20):
            if suite == 'gsm8k':
                prompt = row['question'] + '\nExplain your reasoning briefly, then write the final numeric answer after ####.'
            elif suite == 'humaneval':
                prompt = ('Complete the following Python function. Return only the complete function and any necessary imports '
                          'in one Python code block.\n\n```python\n' + row['prompt'].rstrip() + '\n```')
            else:
                prompt = row['prompt']
            add(suite, row, [user(prompt)])
    for index, prompt in enumerate(WRITING):
        add('writing', {'id': str(index)}, [user(prompt)])
    for identifier, first, reply, followup in ROLEPLAY:
        add('writing', {'id': identifier}, [user(first), {'role': 'assistant', 'content': reply}, user(followup)])
    return items


class MemoryGuard:
    """Stop before the whole-system occupied-page count reaches the RAM ceiling."""
    def __init__(self, log_path):
        self.log_path = log_path
        self.stop = threading.Event()
        self.breach = threading.Event()
        self.peak = 0
        self.failure = None

    @staticmethod
    def read():
        raw = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
        page_size = int(re.search(r'page size of (\d+)', raw)[1])
        pages = {name: int(value) for name, value in re.findall(r'^([^:\n]+):\s+(\d+)\.$', raw, re.M)}
        used = sum(pages[f'Pages {key}'] for key in ('active', 'inactive', 'speculative', 'wired down', 'occupied by compressor'))
        return used * page_size

    def sample(self):
        used = self.read()
        self.peak = max(used, self.peak)
        if used >= RAM_PAUSE:
            self.breach.set()
        return used

    def watch(self):
        try:
            while not self.stop.wait(.4):
                self.sample()
        except Exception as error:
            self.failure = str(error)
            self.breach.set()

    def check(self):
        if self.breach.is_set():
            raise RuntimeError(self.failure or f'System RAM reached the {RAM_PAUSE / 1e9:g} GB stop threshold')

    def __enter__(self):
        self.start = self.sample()
        self.check()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        append(self.log_path, {'start_bytes': self.start, 'peak_bytes': self.peak, 'stop_threshold_bytes': RAM_PAUSE,
                               'ceiling_bytes': RAM_LIMIT, 'threshold_reached': self.breach.is_set(), 'error': self.failure})
        if self.breach.is_set():
            self.check()


class Local:
    def __init__(self, depth):
        engine = ModelEngine(str(CHECKPOINT), device='mps')
        self.model = engine.model
        self.tokenizer = AutoTokenizer.from_pretrained('assets/tokenizer', local_files_only=True)
        validate_tokenizer(self.tokenizer)
        self.depth = depth
        self.stop_ids = {0, 2}

    def render(self, messages):
        ids, _ = encode_chat(messages, self.tokenizer, generation=True)
        return ids, self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def step(self, tokens, offset, cache):
        return self.model.forward_step(tokens, offset, cache, num_steps=self.depth, state_seed=42)


class Qwen:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True).eval().to('mps')
        self.stop_ids = {self.model.generation_config.eos_token_id, self.tokenizer.eos_token_id}

    def render(self, messages):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer.encode(prompt, add_special_tokens=False), prompt

    def step(self, tokens, offset, cache):
        result = self.model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return result.logits, result.past_key_values


@torch.inference_mode()
def generate(model, item, guard):
    ids, prompt = model.render(item['messages'])
    cap = min(item['max_new_tokens'], CONTEXT - len(ids))
    if cap < 1:
        raise ValueError(f'{item["id"]} has no room for an answer')
    guard.check()
    torch.mps.synchronize()
    tick = time.perf_counter()
    logits, cache = model.step(torch.tensor([ids], device='mps'), 0, None)
    token = int(logits[0, -1].argmax().item())
    prefill = time.perf_counter() - tick
    generated = []
    stop = 'task_limit' if cap == item['max_new_tokens'] else 'context_limit'
    eos_id = None
    for index in range(cap):
        guard.check()
        if token in model.stop_ids:
            stop, eos_id = 'eos', token
            break
        generated.append(token)
        if index + 1 == cap:
            break
        next_position = len(ids) + index
        logits, cache = model.step(torch.tensor([[token]], device='mps'), next_position, cache)
        token = int(logits[0, -1].argmax().item())
    torch.mps.synchronize()
    seconds = time.perf_counter() - tick
    decode = max(0., seconds - prefill)
    text = model.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return {'rendered_prompt': prompt, 'prompt_token_ids': ids, 'output_token_ids': generated, 'response': text,
            'prompt_tokens': len(ids), 'output_tokens': len(generated), 'stop': stop, 'eos_token_id': eos_id,
            'applied_max_new_tokens': cap, 'seconds': seconds, 'ttft_seconds': prefill, 'decode_seconds': decode}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append(path, record):
    with path.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()


def get_contract(qwen, prompt_file):
    revision = json.loads((qwen / 'release.json').read_text())['sha'] if (qwen / 'release.json').exists() else qwen.name
    if revision != REVISION:
        raise ValueError(f'Qwen snapshot must be the pinned revision {REVISION}')
    files = ['model.safetensors-00001-of-00001.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']
    return {'checkpoint_path': str(CHECKPOINT), 'local_checkpoint_sha256': sha256_file(CHECKPOINT), 'local_tokenizer': json.loads(Path('assets/tokenizer/contract.json').read_text()),
            'local_tokenizer_config_sha256': sha256_file(Path('assets/tokenizer/tokenizer_config.json')),
            'qwen_model': 'Qwen/Qwen3.5-0.8B', 'qwen_revision': REVISION, 'qwen_sha256': {name: sha256_file(qwen / name) for name in files},
            'qwen_thinking': False, 'qwen_attention': 'Transformers default; PyTorch Gated DeltaNet reference kernels on MPS',
            'configurations': CONFIGURATIONS, 'context': CONTEXT, 'caps': CAPS, 'decoding': 'batch-one greedy; no penalties or token filtering',
            'stop_ids': {'local': [0, 2], 'qwen': [248044, 248046]}, 'local_state_seed': 42, 'sample_seed': 713, 'prompt_sha256': sha256_file(prompt_file),
            'assets_sha256': {suite: sha256_file(ASSETS / (suite + '.json')) for suite in ('ifeval', 'gsm8k', 'humaneval')},
            'source_sha256': {name: sha256_file(ROOT / name) for name in ['chat/chat_engine.py', 'training20b/evaluate.py', 'training20b/score_code.py', 'benchmarks/chat_pilot/run.py']},
            'hardware': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(), 'device': 'mps', 'precision': 'bfloat16 weights and activations; native fp32 accumulations',
            'python': platform.python_version(), 'macos': platform.mac_ver()[0], 'torch': torch.__version__, 'transformers': transformers_version,
            'ram_ceiling_bytes': RAM_LIMIT, 'ram_stop_bytes': RAM_PAUSE, 'mps_limit_bytes': MPS_LIMIT}


def run(output, qwen, selected, items):
    if not torch.backends.mps.is_available():
        raise RuntimeError('This matched run requires Apple GPU access')
    contract = get_contract(qwen, output / 'prompts.json')
    contract_path = output / 'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Benchmark identity changed; use a fresh output directory')
    atomic_json(contract_path, contract)
    torch.mps.set_per_process_memory_fraction(MPS_LIMIT / torch.mps.recommended_max_memory())
    warmup = {'id': 'warmup', 'messages': [user('Write a short travel note about an island.')], 'max_new_tokens': 16}
    with MemoryGuard(output / 'ram.jsonl') as guard:
        for name in selected:
            path = output / (name + '.jsonl')
            done = {row['id'] for row in read_jsonl(path)}
            if len(done) == len(items):
                continue
            guard.check()
            print(f'{name} loading, {len(done)}/{len(items)} already complete', flush=True)
            depth = CONFIGURATIONS[name]
            model = Local(depth) if depth is not None else Qwen(qwen)
            if sorted(model.stop_ids) != contract['stop_ids']['local' if depth is not None else 'qwen']:
                raise ValueError(f'Unexpected EOS IDs: {model.stop_ids}')
            generate(model, warmup, guard)
            for item in items:
                if item['id'] in done:
                    continue
                result = generate(model, item, guard)
                append(path, {'id': item['id'], 'suite': item['suite'], **result})
                done.add(item['id'])
                print(f'{name} {len(done):2d}/{len(items)}  {item["id"]:26} {result["output_tokens"]:3d} tokens  {result["seconds"]:5.2f}s  {result["stop"]}', flush=True)
            del model
            gc.collect()
            torch.mps.empty_cache()


def completion_from_chat(response, problem):
    fenced = re.search(r'```(?:python|py)?[^\S\n]*\n(.*?)(?:```|\Z)', response, re.S | re.I)
    source = textwrap.dedent((fenced[1] if fenced else response).strip('\n')).rstrip()
    if not source:
        return None, 'empty code'
    try:
        parsed = ast.parse(source)
    except SyntaxError:
        parsed = None
    if parsed is not None and any(isinstance(node, ast.FunctionDef) and node.name == problem['entry_point'] for node in parsed.body):
        return '\n\n' + source + '\n', 'full function'
    body = textwrap.indent(source, '    ')
    try:
        tree = ast.parse(problem['prompt'] + '\n' + body + '\n')
    except SyntaxError:
        return None, 'invalid code'
    entry = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == problem['entry_point'])
    if len(entry.body) <= 1:
        return None, 'no function body'
    return '\n' + body + '\n', 'function body'


def score_all(output, image, items):
    scores = {}
    for name in CONFIGURATIONS:
        rows = {row['id']: row for row in read_jsonl(output / (name + '.jsonl'))}
        if set(rows) != {item['id'] for item in items}:
            raise ValueError(f'{name} generation is incomplete')
        records, code_rows = [], []
        for item in items:
            suite, example = item['suite'], item['example']
            row = rows[item['id']]
            response = row['response']
            record = {'id': row['id'], 'suite': suite, 'stop': row['stop'], 'seconds': row['seconds']}
            if suite == 'ifeval':
                record.update(score_ifeval(example, response))
                record['correct'] = record['strict_prompt']
            elif suite == 'gsm8k':
                actual, expected = numeric(response), numeric(example['answer'])
                record.update(correct=actual is not None and actual == expected, extracted=actual, expected=expected,
                              has_final_marker='####' in response)
            elif suite == 'sanity':
                record.update(correct=response.strip() == example['expected'], expected=example['expected'])
            elif suite == 'humaneval':
                completion, mode = completion_from_chat(response, example)
                record.update(task_id=example['task_id'], extraction=mode)
                code = {'example': example, 'task_id': example['task_id']}
                if completion is not None:
                    code['completion'] = completion
                code_rows.append(code)
            records.append(record)
        code_input = output / (name + '_code.jsonl')
        code_input.write_text(''.join(json.dumps(row) + '\n' for row in code_rows))
        code_output = output / (name + '_code_scores.json')
        tested = {row['task_id']: row for row in score_code(code_input, code_output, image)}
        isolated = json.loads(code_output.read_text())
        isolated['protocol'] = 'greedy chat completion with shared extraction; repo isolated runner, 10s wall timeout'
        isolated['image_ref'] = image
        atomic_json(code_output, isolated)
        for record in records:
            if record['suite'] == 'humaneval':
                result = tested[record['task_id']]
                record.update(correct=result['passed'], runner_reason=result['reason'] if 'completion' in next(
                    row for row in code_rows if row['task_id'] == record['task_id']) else record['extraction'])
        atomic_json(output / (name + '_scores.json'), records)
        substantive = [row for row in rows.values() if row['suite'] != 'sanity']
        decode_tokens = sum(max(0, row['output_tokens'] - 1) for row in substantive)
        scores[name] = {
            suite: {'correct': sum(record['correct'] for record in records if record['suite'] == suite),
                    'total': sum(record['suite'] == suite for record in records)}
            for suite in ('ifeval', 'gsm8k', 'humaneval', 'sanity')}
        scores[name].update(ifeval_loose=sum(record.get('loose_prompt', False) for record in records),
                            median_seconds=statistics.median(row['seconds'] for row in substantive),
                            decode_tokens_per_second=decode_tokens / sum(row['decode_seconds'] for row in substantive),
                            cap_hits=sum(row['stop'] != 'eos' for row in substantive),
                            generated_tokens=sum(row['output_tokens'] for row in substantive),
                            total_seconds=sum(row['seconds'] for row in substantive), code_image_id=isolated['image_id'])
        atomic_json(output / 'summary.json', scores)
        print(name, scores[name], flush=True)


def blind(output, items):
    rows = {name: {row['id']: row for row in read_jsonl(output / (name + '.jsonl'))} for name in CONFIGURATIONS}
    rng = random.Random(123789)
    packet, key = [], {}
    for item in items:
        if item['suite'] != 'writing':
            continue
        identifier = item['id']
        names = list(CONFIGURATIONS)
        rng.shuffle(names)
        labels = dict(zip('ABC', names))
        key[identifier] = labels
        packet.append({'id': identifier, 'messages': item['messages'],
                       'answers': {label: rows[name][identifier]['response'] for label, name in labels.items()}})
    atomic_json(output / 'blind_packet.json', packet)
    atomic_json(output / 'blind_key.json', key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prompts', 'generate', 'score', 'blind'))
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    parser.add_argument('--qwen', type=Path, default=HERE / 'models/qwen')
    parser.add_argument('--image', default='python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b')
    parser.add_argument('--models', nargs='+', choices=CONFIGURATIONS, default=list(CONFIGURATIONS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'prompts.json'
    if not path.exists():
        atomic_json(path, prompts())
    items = json.loads(path.read_text())
    if args.action == 'generate':
        run(args.output, args.qwen, args.models, items)
    elif args.action == 'score':
        score_all(args.output, args.image, items)
    elif args.action == 'blind':
        blind(args.output, items)
    else:
        print(path, len(items))


if __name__ == '__main__':
    main()
