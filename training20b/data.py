"""Memory-mapped data, coverage-aware deterministic sampling, exact cursor resume."""
from __future__ import annotations
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
import torch
from .utils import sha256_file


class Corpus:
    def __init__(self, manifest, tokenizer_hash=None):
        self.path = Path(manifest).resolve()
        self.fingerprint = sha256_file(self.path)
        self.spec = json.loads(self.path.read_text())
        if self.spec.get('complete') is not True or self.spec['dtype'] != 'uint16':
            raise ValueError(f'Incomplete or unsupported corpus: {manifest}')
        if tokenizer_hash and self.spec.get('tokenizer_sha256') != tokenizer_hash:
            raise ValueError('Corpus tokenizer mismatch')
        if self.spec['vocab_size'] != 49152:
            raise ValueError('Corpus vocabulary mismatch')
        self.shards = self.spec['shards']
        self.ends = np.cumsum([s['tokens'] for s in self.shards])
        self.maps = OrderedDict()
        for shard in self.shards:
            for key, width in (('path', 2), ('labels', 4)):
                if key in shard and (self.path.parent / shard[key]).stat().st_size != shard['tokens'] * width:
                    raise ValueError('Shard size mismatch')

    def mapping(self, index, key='path'):
        cache_key = (index, key)
        if cache_key not in self.maps:
            if len(self.maps) >= 32:
                _, old = self.maps.popitem(last=False)
                old._mmap.close()
            dtype = '<u2' if key == 'path' else '<i4' if key == 'labels' else '<u8'
            self.maps[cache_key] = np.memmap(self.path.parent / self.shards[index][key], mode='r', dtype=dtype)
        self.maps.move_to_end(cache_key)
        return self.maps[cache_key]

    def read(self, start, count, key='path'):
        pieces = []
        while count:
            shard = int(np.searchsorted(self.ends, start, side='right'))
            offset = start - (int(self.ends[shard - 1]) if shard else 0)
            n = min(count, self.shards[shard]['tokens'] - offset)
            pieces.append(np.array(self.mapping(shard, key)[offset:offset+n], dtype=np.int64, copy=True))
            start += n; count -= n
        return np.concatenate(pieces)

    def documents(self):
        shift = 0
        for i, shard in enumerate(self.shards):
            docs = np.asarray(self.mapping(i, 'documents')).reshape(-1, 2)
            for offset, length in docs:
                yield shift + int(offset), int(length)
            shift += shard['tokens']

    def close(self):
        for mmap in self.maps.values():
            mmap._mmap.close()
        self.maps.clear()


class DataExhausted(RuntimeError):
    pass


class Sampler:
    def __init__(self, corpus, length, mode, seed, max_epochs=2):
        self.corpus, self.length, self.mode, self.seed = corpus, length, mode, seed
        self.max_epochs = max_epochs
        self.epoch = self.cursor = 0
        self.pending = None
        if mode == 'pretrain':
            self.records = None
            self.count = (int(corpus.ends[-1]) - 1) // length
        else:
            self.records = np.asarray([(start, n) for start, n in corpus.documents()
                if (n >= length + 1 if mode == 'long' else 2 <= n <= length + 1)], dtype=np.int64).reshape(-1, 2)
            self.count = len(self.records)
        if not self.count:
            raise ValueError(f'No usable {mode} examples of length {length} in {corpus.path}')
        self._order()

    def _order(self):
        self.order = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch])).permutation(self.count)

    def _next_record(self):
        if self.cursor == self.count:
            if self.epoch + 1 >= self.max_epochs:
                raise DataExhausted(f'Data reuse limit reached for {self.corpus.path}; inspect data coverage')
            self.epoch += 1; self.cursor = 0
            self._order()
        index = int(self.order[self.cursor]); self.cursor += 1
        if self.mode == 'pretrain':
            return index * self.length, self.length + 1
        start, n = map(int, self.records[index])
        if self.mode == 'long':
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            start += int(rng.integers(0, n - self.length))
            n = self.length + 1
        return start, n

    def next(self):
        if self.mode != 'sft':
            start, n = self._next_record()
            row = self.corpus.read(start, n)
            return row[:-1], row[1:], n - 1
        # Pack complete conversations. No assistant answer is clipped to fill a
        # block; masked padding accounts for the remaining unfilled positions.
        ids, labels = [], []
        while len(ids) < self.length + 1:
            try:
                start, n = self.pending if self.pending is not None else self._next_record()
            except DataExhausted:
                if ids:
                    break
                raise
            self.pending = None
            if ids and len(ids) + n > self.length + 1:
                self.pending = (start, n); break
            row = self.corpus.read(start, n)
            target = self.corpus.read(start, n, 'labels')
            ids.extend(row); labels.extend(target)
            if len(ids) == self.length + 1:
                break
        positions = len(ids) - 1
        inputs, shifted = ids[:-1], labels[1:]
        inputs.extend([0] * (self.length - len(inputs)))
        shifted.extend([-100] * (self.length - len(shifted)))
        return np.asarray(inputs, dtype=np.int64), np.asarray(shifted, dtype=np.int64), positions

    def state_dict(self):
        return {'manifest': self.corpus.fingerprint, 'length': self.length, 'mode': self.mode,
                'seed': self.seed, 'epoch': self.epoch, 'cursor': self.cursor, 'pending': self.pending}

    def load_state_dict(self, state):
        for key in ('manifest', 'length', 'mode', 'seed'):
            if self.state_dict()[key] != state[key]:
                raise ValueError(f'Sampler identity mismatch: {key}')
        self.epoch, self.cursor, self.pending = state['epoch'], state['cursor'], state['pending']
        if not (0 <= self.cursor <= self.count and 0 <= self.epoch < self.max_epochs):
            raise ValueError('Invalid sampler state')
        self._order()


class Mixture:
    def __init__(self, data_root, phase, tokenizer_hash, seed, *, split='train'):
        self.phase, self.root, self.split = phase, Path(data_root), split
        self.tokenizer_hash, self.seed = tokenizer_hash, seed
        self.rng = np.random.default_rng(seed)
        self.samplers, self.corpora = {}, {}
        self.source_tokens = {}
        self.pending_rows = {}
        self.names = list(phase['sources'])
        weights = np.array(list(phase['sources'].values()), dtype=float)
        self.weights = weights / weights.sum()

    def sampler(self, name, length, mode):
        key = f'{name}:{length}:{mode}'
        if key not in self.samplers:
            if name not in self.corpora:
                self.corpora[name] = Corpus(self.root / f'{name}.{self.split}.json', self.tokenizer_hash)
            self.samplers[key] = Sampler(self.corpora[name], length, mode,
                self.seed + self.names.index(name) * 1009 + length,
                max_epochs=self.phase.get('max_source_epochs', 2) if self.split == 'train' else 1000)
        return self.samplers[key]

    def choose_length(self):
        if self.phase.get('short_replay_fraction', 0) and self.rng.random() < self.phase['short_replay_fraction']:
            return 2048, 1.0
        return self.phase['sequence_length'], self.phase.get('rope_factor', 1.0)

    def batch(self, batch_size, length, budget):
        rows, targets, positions = [], [], 0
        for _ in range(batch_size):
            if positions >= budget:
                break
            pending = self.pending_rows.pop(str(length), None)
            if pending is None:
                # Balance actual tokens, including when SFT records have very
                # different lengths. Randomize only ties, with saved RNG state.
                total = sum(self.source_tokens.values())
                credit = self.weights * (total + length) - np.array([self.source_tokens.get(n, 0) for n in self.names])
                name = self.names[int(np.argmax(credit + self.rng.random(len(credit)) * 1e-6))]
                mode = self.phase['mode']
                if mode == 'long' and length <= 2048:
                    mode = 'pretrain'
                x, y, count = self.sampler(name, length, mode).next()
                offset = 0
            else:
                name, x, y, count, offset = pending
            used = min(count - offset, budget - positions)
            original_y = y
            y = y.copy(); y[:offset] = -100; y[offset + used:] = -100
            if offset + used < count:
                # Retain the entire causal input on the next update; do not
                # discard or truncate the remainder of an assistant answer.
                self.pending_rows[str(length)] = (name, x, original_y, count, offset + used)
            rows.append(x); targets.append(y); positions += used
            self.source_tokens[name] = self.source_tokens.get(name, 0) + used
        return {'input_ids': torch.tensor(np.stack(rows)), 'labels': torch.tensor(np.stack(targets)),
                'positions': positions, 'supervised': sum(int(np.count_nonzero(y != -100)) for y in targets)}

    def state_dict(self):
        return {'rng': self.rng.bit_generator.state,
                'samplers': {k: v.state_dict() for k, v in self.samplers.items()},
                'source_tokens': self.source_tokens, 'pending_rows': self.pending_rows}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state['rng']
        for key, value in state['samplers'].items():
            name, length, mode = key.split(':')
            self.sampler(name, int(length), mode).load_state_dict(value)
        self.source_tokens = state['source_tokens']
        self.pending_rows = state.get('pending_rows', {})

    def close(self):
        for corpus in self.corpora.values():
            corpus.close()
