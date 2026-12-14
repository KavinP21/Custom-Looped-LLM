"""Atomic, checksummed training snapshots with optimizer, cursor, and RNG state."""
from __future__ import annotations
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from .utils import atomic_json, sha256_file


def rng_state(*, local_cuda=False):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': ([torch.cuda.get_rng_state()] if local_cuda else torch.cuda.get_rng_state_all())
            if torch.cuda.is_available() else None}


def compact_state(model_state):
    converted={};result={}
    for key,value in model_state.items():
        storage=(value.device,value.data_ptr(),tuple(value.shape),tuple(value.stride()))
        if storage not in converted:
            converted[storage]=value.detach().to(device='cpu',dtype=torch.bfloat16)
        result[key]=converted[storage]
    return result


def restore_rng(state, *, local_cuda=False):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():
        if local_cuda:
            torch.cuda.set_rng_state(state['cuda'][0])
        else:
            torch.cuda.set_rng_state_all(state['cuda'])


def save_snapshot(output, payload, *, keep=2):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    filename = f'step-{payload["step"]:09d}-phase-{payload["phase_index"]:02d}.pt'
    target = output / filename
    # One atomic file binds model, optimizer and data cursor, avoiding mismatched sidecars.
    temp = output / (filename + '.tmp')
    with temp.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, target)
    receipt = {'filename': filename, 'sha256': sha256_file(target),
               'step': payload['step'], 'additional_tokens': payload['additional_tokens'],
               'phase_index': payload['phase_index'], 'config_id': payload['config_id'],
               'code_id': payload['code_id']}
    atomic_json(output / (filename + '.json'), receipt)
    atomic_json(output / 'latest.json', receipt)
    candidates = sorted(output.glob('step-*.pt'))
    for obsolete in candidates[:-keep]:
        if obsolete != target:
            obsolete.unlink(); obsolete.with_suffix(obsolete.suffix + '.json').unlink(missing_ok=True)
    return receipt


def matches_migration(receipt, config_id, code_id, migration):
    """Verify explicit checkpoint-bound migration for code and/or config upgrades."""
    receipt_code = receipt.get('code_id')
    if receipt.get('config_id') == config_id and receipt_code == code_id:
        return True
    if not isinstance(migration, dict):
        return False
    legacy = {'config_id': config_id, 'from_code': receipt_code,
              'to_code': code_id, 'checkpoint_sha256': receipt.get('sha256')}
    if receipt.get('config_id') == config_id and migration == legacy:
        return True
    upgrade = {'from_config': receipt.get('config_id'), 'to_config': config_id,
               'from_code': receipt_code, 'to_code': code_id,
               'checkpoint_sha256': receipt.get('sha256')}
    return migration == upgrade


def load_latest(output, config_id, code_id, *, migration=None):
    path = Path(output) / 'latest.json'
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    if not matches_migration(receipt, config_id, code_id, migration):
        if receipt['config_id'] != config_id:
            raise ValueError('Resume configuration changed without a checkpoint-specific migration')
        raise ValueError('Resume code changed without a checkpoint-specific migration')
    checkpoint = path.parent / receipt['filename']
    if sha256_file(checkpoint) != receipt['sha256']:
        raise ValueError('Checkpoint checksum mismatch; inspect previous snapshots')
    return torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
