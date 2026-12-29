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


def _decode_safetensors_meta(raw_meta: dict[str, str] | None) -> dict:
    meta = {}
    for key, val in (raw_meta or {}).items():
        if key == 'format':
            continue
        try:
            meta[key] = json.loads(val)
        except (json.JSONDecodeError, TypeError):
            meta[key] = val
    return meta


def _config_json_to_bundle_meta(cfg: dict) -> dict:
    """Translate a HuggingFace RecurrentDepthConfig config.json into TrainingModel metadata."""
    model_cfg = {
        'architecture': 'recurrent',
        'vocab_size': int(cfg.get('vocab_size', 49152)),
        'block_size': int(cfg.get('original_max_position_embeddings', cfg.get('block_size', 2048))),
        'd_model': int(cfg.get('hidden_size', cfg.get('d_model', 2816))),
        'n_heads': int(cfg.get('num_attention_heads', cfg.get('n_heads', 44))),
        'n_kv_heads': int(cfg.get('num_key_value_heads', cfg.get('n_kv_heads', 11))),
        'd_ff': int(cfg.get('intermediate_size', cfg.get('d_ff', 7936))),
        'prelude_layers': int(cfg.get('prelude_layers', 2)),
        'core_layers': int(cfg.get('core_layers', 4)),
        'coda_layers': int(cfg.get('coda_layers', 2)),
        'mean_recurrence': int(cfg.get('default_recurrence', cfg.get('mean_recurrence', 8))),
        'tbptt_steps': int(cfg.get('tbptt_steps', 8)),
        'injection_type': str(cfg.get('injection_type', 'concat')),
        'rope_base': float(cfg.get('rope_theta', cfg.get('rope_base', 50000.0))),
        'norm_eps': float(cfg.get('rms_norm_eps', cfg.get('norm_eps', 1e-6))),
        'qk_bias': bool(cfg.get('qk_bias', True)),
        'tie_embeddings': bool(cfg.get('tie_word_embeddings', cfg.get('tie_embeddings', True))),
        'embedding_scale': bool(cfg.get('embedding_scale', True)),
        'state_init': str(cfg.get('state_init', 'normal')),
    }
    enhancements = None
    if (cfg.get('loop_adapters') or cfg.get('halting_gate')
            or cfg.get('learned_init_state') or int(cfg.get('kv_share_interval', 1)) > 1):
        enhancements = {
            'loop_adapters': cfg.get('loop_adapters'),
            'halting_gate': bool(cfg.get('halting_gate', False)),
            'learned_init_state': cfg.get('learned_init_state'),
            'kv_share_interval': int(cfg.get('kv_share_interval', 1)),
        }
    out = {
        'model_config': model_cfg,
        'enhancements': enhancements,
        'supported_context': int(cfg.get('max_position_embeddings', cfg.get('supported_context', 2048))),
        'rope_factor': float(cfg.get('rope_factor', 1.0)),
        'rope_presets': cfg.get('rope_presets') or {'2048': 1, '8192': 4.0},
        'chat_format': cfg.get('chat_format', 'chatml-v1'),
    }
    for extra in ('tokens_seen', 'additional_tokens', 'tokenizer_sha256', 'phase'):
        if cfg.get(extra) is not None:
            out[extra] = cfg[extra]
    return out


def load_checkpoint_bundle(path: str | Path) -> dict:
    """Load either a legacy .pt checkpoint, a .safetensors file, or a HF model directory."""
    p = Path(path)
    if p.is_dir():
        st_path = p / 'model.safetensors'
        if not st_path.is_file():
            raise FileNotFoundError(f'No model.safetensors found in directory: {p}')
        cfg_path = p / 'config.json'
    elif p.suffix == '.safetensors':
        st_path = p
        cfg_path = p.parent / 'config.json'
    else:
        return torch.load(p, map_location='cpu', mmap=True, weights_only=False)

    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(st_path), framework='pt', device='cpu') as f:
        st_meta = _decode_safetensors_meta(f.metadata())

    bundle = {}
    if cfg_path.is_file():
        bundle.update(_config_json_to_bundle_meta(json.loads(cfg_path.read_text())))
    for k, v in st_meta.items():
        if v is not None:
            bundle[k] = v

    state = load_file(str(st_path), device='cpu')
    model_cfg = bundle.get('model_config') or {}
    if model_cfg.get('tie_embeddings', True) and 'lm_head.weight' not in state and 'embedding.weight' in state:
        state['lm_head.weight'] = state['embedding.weight']
    bundle['model'] = state
    return bundle


def save_safetensors_weights(state_dict: dict[str, torch.Tensor], output_path: str | Path,
                             *, metadata: dict | None = None, tie_embeddings: bool = True) -> Path:
    """Write contiguous BF16 tensors to safetensors, dropping tied lm_head duplicate cleanly."""
    from safetensors.torch import save_file

    tensors = {}
    for key, value in state_dict.items():
        if tie_embeddings and key == 'lm_head.weight' and 'embedding.weight' in state_dict:
            if not torch.equal(value.detach().cpu(), state_dict['embedding.weight'].detach().cpu()):
                raise ValueError('tie_embeddings=True requested, but lm_head.weight differs from embedding.weight')
            continue
        t = value.detach().to(device='cpu', dtype=torch.bfloat16).contiguous()
        tensors[key] = t

    encoded_meta = {'format': 'pt'}
    for k, v in (metadata or {}).items():
        if v is None:
            continue
        encoded_meta[str(k)] = v if isinstance(v, str) else json.dumps(v, sort_keys=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=encoded_meta)
    return out
