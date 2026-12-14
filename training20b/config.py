from __future__ import annotations
import json
from pathlib import Path
from .utils import identity


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    root = path.parent
    for field in ('initial_checkpoint', 'data_root', 'output_dir', 'tokenizer_path'):
        config[field] = str((root / config[field]).resolve())
    phases = config['phases']
    if len({p['name'] for p in phases}) != len(phases):
        raise ValueError('Phase names must be unique')
    if sum(p['tokens'] for p in phases) != config['additional_tokens']:
        raise ValueError('Phase tokens must sum to the exact additional-token budget')
    for phase in phases:
        if phase['tokens'] <= 0 or phase['sequence_length'] < 2:
            raise ValueError('Invalid phase token/sequence length')
        if phase['sequence_length'] > 2048 * phase.get('rope_factor', 1):
            raise ValueError('Phase length exceeds RoPE preset')
        if phase['tokens_per_update'] % phase['sequence_length']:
            raise ValueError('Update token budget must be divisible by sequence length')
        if phase['mode'] not in ('pretrain', 'long', 'sft'):
            raise ValueError('Unknown data mode')
        if phase['mode'] == 'long' and not 0 < phase.get('short_replay_fraction', 0) < 1:
            raise ValueError('Long-context phases must include short replay')
        if phase['backprop_depth'] < 1:
            raise ValueError('Backprop depth must be positive')
        if len(phase['depths']) != len(phase['depth_weights']):
            raise ValueError('Depth distribution length mismatch')
        if any(w <= 0 for w in phase['depth_weights']):
            raise ValueError('Depth weights must be positive')
        if not phase['sources'] or any(w <= 0 for w in phase['sources'].values()):
            raise ValueError('Empty/invalid data mixture')
        if 'long_validation_sources' in phase:
            held_out = phase['long_validation_sources']
            if phase['mode'] != 'long' or not held_out or not set(held_out) <= phase['sources'].keys():
                raise ValueError('Long validation requires a nonempty subset of the long phase sources')
    config['_config_path'] = str(path)
    return config


def config_identity(config):
    return identity({k: v for k, v in config.items() if not k.startswith('_')})


def learning_rate(phase, tokens):
    import math
    progress = min(1., max(0., tokens / phase['tokens']))
    warmup = phase.get('warmup_tokens', 20_000_000)
    if tokens < warmup:
        return phase['start_lr'] + (phase['peak_lr'] - phase['start_lr']) * tokens / max(1, warmup)
    # Warmup/stable/decay preserves a productive plateau during the long phase.
    decay_start = phase.get('decay_start_fraction', 0.7)
    if progress <= decay_start:
        return phase['peak_lr']
    fraction = (progress - decay_start) / (1 - decay_start)
    return phase['min_lr'] + (phase['peak_lr'] - phase['min_lr']) * (1 + math.cos(math.pi * fraction)) / 2
