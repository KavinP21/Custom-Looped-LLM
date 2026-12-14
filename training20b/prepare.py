"""Resumable, exact-deduplicated, version-pinned CPU corpus preparation."""
from __future__ import annotations
import argparse
from array import array
import concurrent.futures
import contextlib
import copy
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import time
import numpy as np
from .formatting import encode_chat, tokenizer_identity, validate_tokenizer
from .utils import atomic_json, exclusive_lock, identity, sha256_file


def normalized(text):
    return ' '.join(text.lower().split())


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def blocked_ngrams(text, exclusions, n=13):
    words = re.findall(r'\w+', text.lower())
    return any(digest(' '.join(words[i:i+n])) in exclusions for i in range(len(words) - n + 1))


def get_stack_text(client, row):
    for attempt in range(4):
        try:
            response = client.get_object(Bucket='softwareheritage', Key=f'content/{row["blob_id"]}')
            with contextlib.closing(response['Body']) as body, gzip.GzipFile(fileobj=body) as archive:
                return archive.read().decode(row.get('src_encoding') or 'utf-8', errors='replace')
        except Exception as exc:
            code = getattr(exc, 'response', {}).get('Error', {}).get('Code', '')
            if code in ('NoSuchKey', '404', 'NotFound'):
                return None
            if attempt == 3:
                raise RuntimeError(f'Software Heritage fetch failed for {row.get("blob_id")}') from exc
            time.sleep(0.5 * 2**attempt)


class Journal:
    def __init__(self, root, contract):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / 'prepare.sqlite')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS seen (hash TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS shards (id INTEGER PRIMARY KEY, source TEXT, split TEXT, spec TEXT);
        ''')
        old = self.get('contract')
        if old is not None and old != contract:
            raise ValueError('Preparation contract changed; use a new output directory')
        self.put('contract', contract)
        self.db.commit()
        self.buffers = {}

    def get(self, key, default=None):
        row = self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value)))

    def accept(self, text_hash):
        result = self.db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (text_hash,))
        return result.rowcount == 1

    def add(self, source, split, ids, labels, provenance):
        if sys.byteorder != 'little':
            raise RuntimeError('Packed writer requires little-endian host')
        key = (source, split)
        if key not in self.buffers:
            self.buffers[key] = {'ids': array('H'), 'labels': array('i') if labels is not None else None,
                                 'docs': [], 'meta': []}
        b = self.buffers[key]
        offset = len(b['ids'])
        b['ids'].extend(ids)
        if labels is not None:
            b['labels'].extend(labels)
        b['docs'].append((offset, len(ids)))
        b['meta'].append(provenance)

    def flush(self):
        index = self.db.execute('SELECT COALESCE(MAX(id),-1)+1 FROM shards').fetchone()[0]
        for (source, split), b in self.buffers.items():
            if not b['ids']:
                continue
            stem = f'{source}-{split}-{index:06d}'
            files = {'path': (stem + '.bin', b['ids'].tobytes()),
                     'documents': (stem + '.docs.bin', np.asarray(b['docs'], dtype='<u8').tobytes()),
                     'provenance': (stem + '.jsonl', ''.join(json.dumps(m, ensure_ascii=False) + '\n' for m in b['meta']).encode())}
            if b['labels'] is not None:
                files['labels'] = (stem + '.labels.bin', b['labels'].tobytes())
            spec = {'tokens': len(b['ids']), 'document_count': len(b['docs'])}
            for role, (name, raw) in files.items():
                temp = self.root / (name + '.tmp')
                with temp.open('wb') as out:
                    out.write(raw); out.flush(); os.fsync(out.fileno())
                os.replace(temp, self.root / name)
                spec[role] = name; spec[role + '_sha256'] = hashlib.sha256(raw).hexdigest()
            self.db.execute('INSERT INTO shards VALUES (?,?,?,?)', (index, source, split, json.dumps(spec)))
            index += 1
        # Data files and cursor/seen rows become visible together. Orphaned files
        # from a crash are overwritten at the same shard IDs on replay.
        self.db.commit()
        self.buffers.clear()
        atomic_json(self.root / 'progress.json', {k: json.loads(v) for k,v in
            self.db.execute("SELECT key,value FROM meta WHERE key LIKE 'progress:%'")})

    def publish(self, source, tokenizer_hash, mode, reason):
        for split in ('train', 'validation'):
            specs = [json.loads(row[0]) for row in self.db.execute(
                'SELECT spec FROM shards WHERE source=? AND split=? ORDER BY id', (source, split))]
            if not specs:
                raise ValueError(f'No {split} records for {source}; increase preparation budget')
            atomic_json(self.root / f'{source}.{split}.json', {
                'format_version': 1, 'complete': True, 'source': source, 'split': split,
                'dtype': 'uint16', 'mode': mode, 'tokenizer_sha256': tokenizer_hash,
                'vocab_size': 49152, 'eos_id': 0, 'chat_format': 'chatml-v1' if mode == 'sft' else None,
                'tokens': sum(s['tokens'] for s in specs), 'shards': specs,
                'completion_reason': reason, 'preparation_contract': self.get('contract')})
        self.put('done:' + source, True); self.db.commit()


def build(recipe_path, output, tokenizer_path, exclusions_path, *, seconds=27000, source_names=None):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from pyarrow.dataset import ParquetFragmentScanOptions
    recipe_path = Path(recipe_path)
    recipe = json.loads(recipe_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    validate_tokenizer(tokenizer)
    tok_hash = tokenizer_identity(tokenizer)
    exclusions_path = Path(exclusions_path)
    if not exclusions_path.exists():
        raise ValueError('Prepare the held-out benchmark exclusion file first')
    exclusions = set(json.loads(exclusions_path.read_text())['ngrams'])
    contract = {'recipe_sha256': sha256_file(recipe_path), 'tokenizer_sha256': tok_hash,
                'exclusions_sha256': sha256_file(exclusions_path)}
    started = time.monotonic()
    stopping = False
    def stop_signal(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGUSR1, stop_signal)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / '.prepare.lock'):
        journal = Journal(output, contract)
        iterator = None
        try:
            for source in recipe['sources']:
                name = source['name']
                if (source_names and name not in source_names) or journal.get('done:' + name):
                    continue
                if not source.get('revision'):
                    raise ValueError(f'Unpinned source {name}')
                if source.get('parquet_files'):
                    files = [f'https://huggingface.co/datasets/{source["dataset"]}/resolve/{source["revision"]}/{p}'
                             for p in source['parquet_files']]
                    stream = load_dataset('parquet', data_files={'train': files}, split='train', streaming=True,
                                          fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False))
                else:
                    stream = load_dataset(source['dataset'], source.get('subset'), split=source.get('split', 'train'),
                                          revision=source['revision'], streaming=True,
                                          fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False))
                state = journal.get('cursor:' + name)
                if state is not None:
                    stream.load_state_dict(state)
                progress = journal.get('progress:' + name, {'rows': 0, 'train': 0, 'validation': 0,
                    'duplicates': 0, 'excluded': 0, 'rejected': 0, 'missing_blobs': 0})
                iterator = iter(stream)
                client = None
                if source.get('stack_s3'):
                    import boto3
                    from botocore import UNSIGNED
                    from botocore.config import Config
                    client = boto3.client('s3', config=Config(signature_version=UNSIGNED,
                        connect_timeout=20, read_timeout=60, max_pool_connections=32))
                complete = False
                reason = 'quota'
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    while not complete:
                        rows = []
                        for _ in range(64):
                            try:
                                rows.append(next(iterator))
                            except StopIteration:
                                reason = 'source_exhausted'; break
                        if not rows:
                            break
                        next_state = copy.deepcopy(stream.state_dict())
                        texts = list(pool.map(lambda r: get_stack_text(client, r), rows)) if client else [
                            json.dumps(r.get('messages'), ensure_ascii=False, sort_keys=True) if source['mode'] == 'sft'
                            else r.get(source.get('text_field', 'text')) for r in rows]
                        # Batch encode natural text; do not truncate documents to fit a training window.
                        encoded = tokenizer([t if isinstance(t, str) else '' for t in texts],
                                            add_special_tokens=False, truncation=False)['input_ids'] if source['mode'] != 'sft' else None
                        for i, (row, text) in enumerate(zip(rows, texts)):
                            progress['rows'] += 1
                            if text is None:
                                progress['missing_blobs'] += 1; continue
                            if not isinstance(text, str) or not text.strip():
                                progress['rejected'] += 1; continue
                            try:
                                if source['mode'] == 'sft':
                                    messages = row['messages']
                                    prompt = '\n'.join(m['content'] for m in messages if m['role'] == 'user')
                                    terms = source.get('prompt_contains_any')
                                    if terms and not any(term in prompt.lower() for term in terms):
                                        progress['rejected'] += 1; continue
                                    ids, labels = encode_chat(messages, tokenizer)
                                    if len(ids) > 32769:
                                        progress['rejected'] += 1; continue
                                    group = normalized(next(m['content'] for m in messages if m['role'] == 'user'))
                                else:
                                    ids, labels = encoded[i] + [0], None
                                    group = normalized(text)
                                if len(ids) < 32:
                                    progress['rejected'] += 1; continue
                            except (ValueError, KeyError, TypeError, StopIteration):
                                progress['rejected'] += 1; continue
                            if blocked_ngrams(text, exclusions):
                                progress['excluded'] += 1; continue
                            text_hash = digest(normalized(text))
                            if not journal.accept(text_hash):
                                progress['duplicates'] += 1; continue
                            # Same normalized document/prompt always receives the same split.
                            group_hash = digest(group)
                            split = 'validation' if int(group_hash[:16], 16) / 2**64 < 0.01 else 'train'
                            quota = source['train_tokens'] if split == 'train' else source.get('validation_tokens', 500_000)
                            if progress[split] >= quota:
                                continue
                            # Pretraining may segment very long documents, keeping group/split
                            # together and preserving contiguous 32K windows. SFT never truncates.
                            limit = 65537 if labels is None else len(ids)
                            for offset in range(0, len(ids), limit):
                                piece = ids[offset:offset + limit]
                                if len(piece) < 2:
                                    continue
                                journal.add(name, split, piece, None if labels is None else labels,
                                    {'document_sha256': text_hash, 'group_sha256': group_hash,
                                     'offset': offset, 'source': name, 'revision': source['revision'],
                                     'origin': str(row.get('url') or row.get('repo_name') or row.get('id') or ''),
                                     'licenses': row.get('detected_licenses', source.get('license'))})
                                progress[split] += len(piece)
                        journal.put('progress:' + name, progress)
                        journal.put('cursor:' + name, next_state)
                        complete = progress['train'] >= source['train_tokens'] and progress['validation'] >= source.get('validation_tokens', 500_000)
                        buffered = sum(len(b['ids']) for b in journal.buffers.values())
                        if buffered >= 16_000_000 or complete or stopping or time.monotonic() - started >= seconds:
                            journal.flush()
                            print(json.dumps({'source': name, **progress}), flush=True)
                        if stopping or time.monotonic() - started >= seconds:
                            return False
                journal.flush()
                if hasattr(iterator, 'close'):
                    iterator.close()
                iterator = None
                if progress['train'] < source.get('minimum_train_tokens', 100_000):
                    raise ValueError(f'{name} yielded too few usable training tokens: {progress}')
                journal.publish(name, tok_hash, source['mode'], reason)
            atomic_json(output / 'complete.json', {'recipe_sha256': contract['recipe_sha256'],
                'sources': [s['name'] for s in recipe['sources'] if journal.get('done:' + s['name'])]})
            return all(journal.get('done:' + s['name']) for s in recipe['sources'])
        finally:
            if hasattr(iterator, 'close'):
                iterator.close()
            journal.db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', required=True); p.add_argument('--output', required=True)
    p.add_argument('--tokenizer', default='assets/tokenizer'); p.add_argument('--exclusions', default='assets/evaluation/exclusions.json')
    p.add_argument('--seconds', type=int, default=27000); p.add_argument('--sources', nargs='*')
    a = p.parse_args()
    done = build(a.recipe, a.output, a.tokenizer, a.exclusions, seconds=a.seconds, source_names=a.sources)
    print(json.dumps({'complete': done}), flush=True)
    finish_committed_worker()


def finish_committed_worker():
    # Call ONLY after build returns normally: its finally has closed SQLite,
    # and every published shard/cursor has been fsynced. Some Arrow/HF reader
    # threads otherwise hang during interpreter shutdown after an early stop.
    # Exceptions never reach this path and retain their nonzero exit status.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
