"""Single-H100, token-budgeted continuation and SFT with interruption-safe resume."""
from __future__ import annotations
import argparse
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from .checkpoint import compact_state, load_latest, restore_rng, rng_state, save_snapshot
from .audit import require_audit
from .config import config_identity, learning_rate, load_config
from .data import Mixture
from .model import TrainingModel, attention_context, make_optimizer
from .parallel import TrainingGroup, accumulate
from .reference.config import ModelConfig
from .utils import atomic_json, code_identity, exclusive_lock, identity, sha256_file


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_initial(config, device):
    checkpoint_path = Path(config['initial_checkpoint'])
    expected = config.get('initial_checkpoint_sha256')
    if expected and sha256_file(checkpoint_path) != expected:
        raise ValueError('Initial checkpoint checksum mismatch')
    saved = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=False)
    model_config = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
    if not model_config.tie_embeddings or not torch.equal(saved['model']['embedding.weight'], saved['model']['lm_head.weight']):
        raise ValueError('Expected matching tied input/output weights')
    model = TrainingModel(model_config, initialize=False)
    model.load_state_dict(saved['model'], strict=True)
    model.to(device)
    return model, int(saved.get('tokens_seen', saved.get('base_tokens', 0) + saved.get('additional_tokens', 0)))


def optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


@torch.no_grad()
def validate(model, phase, config, tokenizer_hash, device, *, batches=2):
    saved_rng = rng_state(local_cuda=True)
    training = model.training
    old_length, old_factor = model.config.block_size, model.rope_factor
    model.eval()
    metrics = {}
    long_validation_sources = phase.get('long_validation_sources', phase['sources'])
    try:
        for name in phase['sources']:
            for length in dict.fromkeys([min(2048, phase['sequence_length']), phase['sequence_length']]):
                mode = phase['mode']
                if mode == 'long':
                    if length == 2048:
                        mode = 'pretrain'
                    elif name not in long_validation_sources:
                        continue
                subphase = {**phase, 'sources': {name: 1}, 'mode': mode, 'max_source_epochs': 1000}
                mix = Mixture(config['data_root'], subphase, tokenizer_hash, 9001, split='validation')
                try:
                    rows = [mix.batch(1, length, length) for _ in range(batches)]
                    for depth in (4, 8, 16):
                        torch.random.default_generator.manual_seed(12345)
                        if device.type == 'cuda':
                            torch.cuda.manual_seed(12345)
                        model.set_rope(length, 1.0 if length <= 2048 else phase.get('rope_factor', 1.0))
                        total_loss, count = 0., 0
                        for row in rows:
                            if row['supervised'] == 0:
                                continue
                            with attention_context(device), autocast(device):
                                loss = model.loss_sum(row['input_ids'].to(device), row['labels'].to(device),
                                                      depth=depth, chunk_tokens=config.get('loss_chunk_tokens', 256))
                            total_loss += loss.item(); count += row['supervised']
                        if not count or not math.isfinite(total_loss):
                            raise RuntimeError('Validation has no finite supervised loss')
                        metrics[f'{name}/length{length}/R{depth}'] = total_loss / count
                finally:
                    mix.close()
    finally:
        model.set_rope(old_length, old_factor)
        model.train(training)
        restore_rng(saved_rng, local_cuda=True)
    return metrics


def validate_shared(group, model, phase, config, tokenizer_hash):
    metrics = [validate(model, phase, config, tokenizer_hash, group.device,
                        batches=config.get('validation_batches', 2)) if group.primary else None]
    if group.size > 1:
        torch.distributed.broadcast_object_list(metrics, src=0, device=group.device)
    return metrics[0]


def train(config, *, cpu_smoke=False, max_steps=None, segment_seconds=27000, group=None):
    device = group.device if group is not None else torch.device('cpu' if cpu_smoke else 'cuda')
    group = group or TrainingGroup(device)
    config = dict(config)
    if os.environ.get('RD20B_TUNING_PATH'):
        config['_tuning_path'] = os.environ['RD20B_TUNING_PATH']
    migration_file = os.environ.get('RD20B_MIGRATION_PATH')
    migration = json.loads(Path(migration_file).read_text()) if migration_file else None
    if not cpu_smoke and not torch.cuda.is_available():
        raise RuntimeError('Production training requires CUDA; use --cpu-smoke only for tiny test fixtures')
    if cpu_smoke and config['additional_tokens'] > 1_000_000:
        raise ValueError('CPU smoke refuses a production-size campaign')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    output = Path(config['output_dir']); output.mkdir(parents=True, exist_ok=True)
    config_id, code_id = config_identity(config), code_identity()
    tuning = None
    if device.type == 'cuda':
        tuning_path = Path(config.get('_tuning_path', output / 'qualification/tuning.json'))
        tuning = json.loads(tuning_path.read_text())
        if (tuning['code_id'] != code_id or tuning['config_id'] != config_id
                or tuning['torch_version'] != torch.__version__ or not tuning.get('qualified')):
            raise ValueError('Missing/stale GPU qualification; rerun the profile job')
        if tuning.get('world_size', 1) != group.size:
            raise ValueError('Qualification was measured with a different GPU count')
        gpu_name = torch.cuda.get_device_name(device)
        if not torch.cuda.is_bf16_supported() or tuning.get('gpu') != gpu_name:
            raise ValueError('Qualification requires a BF16-capable CUDA GPU matching tuning.json')
    tokenizer_contract = json.loads((Path(config['tokenizer_path']) / 'contract.json').read_text())
    tok_hash = tokenizer_contract['tokenizer_sha256']
    started = time.monotonic(); last_save = started
    timing_path = output / 'timing.jsonl'
    def timing(event, **fields):
        if group.primary:
            row = {'event': event, 'timestamp_unix': time.time(),
                   'job_id': os.environ.get('SLURM_JOB_ID'), **fields}
            with timing_path.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
    stop_requested = False
    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGUSR1, request_stop)
    with (exclusive_lock(output / '.train.lock') if group.primary else contextlib.nullcontext()):
        group.barrier()
        data_id = 'tiny-cpu-fixture' if cpu_smoke else require_audit(config)
        if (output / 'quality_gate_failed.json').exists():
            raise RuntimeError('A recorded quality gate failed; investigate and create an explicit recovery campaign')
        if (output / 'complete.json').exists():
            complete = json.loads((output / 'complete.json').read_text())
            if complete['config_id'] != config_id or complete['code_id'] != code_id:
                raise ValueError('Completed output belongs to a different campaign')
            print('Campaign already complete; no additional training.', flush=True); return 0
        seed_all(config.get('seed', 1337))
        latest = load_latest(output, config_id, code_id, migration=migration)
        if latest is None:
            model, base_tokens = load_initial(config, device)
        else:
            # A verified snapshot already has the full model. Avoid a second
            # 3.4 GB read and construction from the original checkpoint.
            model = TrainingModel(ModelConfig.from_dict(latest['model_config']), initialize=False)
            model.load_state_dict(latest['model'], strict=True)
            model.to(device)
            base_tokens = latest['base_tokens']
        optimizer = make_optimizer(model, config['phases'][0]['start_lr'])
        phase_index = step = additional_tokens = phase_tokens = supervised_tokens = 0
        source_state = None
        if latest is not None:
            if latest.get('data_id') != data_id or latest['tokenizer_sha256'] != tok_hash:
                raise ValueError('Resume data/tokenizer identity changed')
            optimizer.load_state_dict(latest['optimizer']); optimizer_to_device(optimizer, device)
            phase_index, step = latest['phase_index'], latest['step']
            additional_tokens, phase_tokens = latest['additional_tokens'], latest['phase_tokens']
            supervised_tokens, source_state = latest['supervised_tokens'], latest['data_state']
            group.restore_rng(latest['rng'], step, config.get('seed', 1337)); del latest
        elif group.size > 1:
            torch.cuda.manual_seed(config.get('seed', 1337) + 100003 * group.rank)
        metrics_file = output / 'metrics.jsonl'
        segment_initial_tokens = additional_tokens
        timing('segment_start', additional_tokens=additional_tokens, step=step,
               startup_seconds=time.monotonic() - started, code_id=code_id)
        if group.primary:
            atomic_json(output / 'campaign.json', {'config': config, 'config_id': config_id, 'code_id': code_id,
            'base_tokens': base_tokens, 'target_total_tokens': base_tokens + config['additional_tokens'],
            'optimizer_initialization': 'restored' if step else 'fresh AdamW', 'world_size': group.size,
            'torch': torch.__version__, 'device': str(device),
            'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU smoke'})
        def persist(mix):
            nonlocal last_save
            save_started = time.monotonic()
            random_state = group.collect_rng(rng_state(local_cuda=True))
            if not group.primary:
                last_save = time.monotonic()
                return
            receipt = save_snapshot(output, {'format_version': 1, 'model': model.state_dict(),
                'model_config': model.config.to_dict(), 'optimizer': optimizer.state_dict(),
                'step': step, 'phase_index': phase_index, 'phase_tokens': phase_tokens,
                'additional_tokens': additional_tokens, 'supervised_tokens': supervised_tokens,
                'base_tokens': base_tokens, 'rng': random_state, 'data_state': mix.state_dict() if mix else None,
                'config_id': config_id, 'code_id': code_id, 'tokenizer_sha256': tok_hash, 'data_id': data_id,
                'config': config}, keep=config.get('keep_snapshots', 2))
            last_save = time.monotonic()
            timing('checkpoint', seconds=last_save - save_started, step=step,
                   additional_tokens=additional_tokens, filename=receipt['filename'])
            print(json.dumps({'checkpoint': receipt}), flush=True)
        def measured_validation(phase):
            validation_started = time.monotonic()
            result = validate_shared(group, model, phase, config, tok_hash)
            timing('validation', phase=phase['name'], seconds=time.monotonic() - validation_started,
                   step=step, additional_tokens=additional_tokens)
            return result
        def segment_end():
            elapsed = time.monotonic() - started
            timing('segment_end', additional_tokens=additional_tokens, step=step,
                   seconds=elapsed, positions=additional_tokens - segment_initial_tokens,
                   tokens_per_second=(additional_tokens - segment_initial_tokens) / max(elapsed, 1e-9))
        steps_this_segment = 0
        while phase_index < len(config['phases']):
            phase = config['phases'][phase_index]
            if group.size > 1 and phase['name'] != 'foundation':
                # The two-GPU qualification covers foundation. Release the
                # second GPU before the scheduler starts the later phases.
                segment_end(); return 0
            model.config.tbptt_steps = phase['backprop_depth']
            model.supervised_only = phase['mode'] == 'sft'
            mix = Mixture(config['data_root'], phase, tok_hash, config.get('seed', 1337) + phase_index * 100003)
            if source_state is not None:
                mix.load_state_dict(source_state); source_state = None
            baseline_path = output / f'{phase["name"]}.baseline.json'
            if not baseline_path.exists():
                baseline = measured_validation(phase)
                if group.primary:
                    atomic_json(baseline_path, baseline)
            group.barrier()
            baseline = json.loads(baseline_path.read_text())
            last_eval_tokens = phase_tokens
            try:
                while phase_tokens < phase['tokens']:
                    stop = stop_requested or time.monotonic() - started >= segment_seconds
                    if group.size > 1:
                        stop = bool(group.sum(torch.tensor(int(stop), device=device)).item())
                    if stop:
                        persist(mix); segment_end(); return 0
                    data_tick = time.monotonic()
                    length, factor = mix.choose_length()
                    recommendations = (tuning.get('foundation_recommendations', tuning['recommendations'])
                                       if tuning and phase['mode'] == 'pretrain' and phase['sequence_length'] == 2048 else
                                       tuning['recommendations'] if tuning else None)
                    choice = (recommendations[str(length)] if tuning else
                              {'micro_batch_size': 1, 'checkpoint_mode': 'core', 'compile_core': False})
                    model.loss_backend = choice.get('loss_backend', 'checkpoint')
                    runtime_key = (length, factor, choice['checkpoint_mode'], choice['compile_core'])
                    if getattr(model, '_runtime_key', None) != runtime_key:
                        model.set_rope(length, factor)
                        # Do not recreate compiled callables on short/long switches.
                        old_flags = getattr(model, '_runtime_flags', None)
                        flags = (choice['checkpoint_mode'], choice['compile_core'])
                        if old_flags != flags:
                            model.configure_runtime(*flags); model._runtime_flags = flags
                        model._runtime_key = runtime_key
                    budget = min(phase['tokens_per_update'], phase['tokens'] - phase_tokens)
                    batches, positions, targets = [], 0, 0
                    while positions < budget:
                        row = mix.batch(choice['micro_batch_size'], length, budget - positions)
                        batches.append(row); positions += row['positions']; targets += row['supervised']
                    if targets == 0:
                        raise RuntimeError('Optimizer update has no assistant/training targets')
                    depth = int(mix.rng.choice(phase['depths'], p=np.asarray(phase['depth_weights']) / sum(phase['depth_weights'])))
                    lr = learning_rate(phase, phase_tokens)
                    for parameters in optimizer.param_groups:
                        parameters['lr'] = lr
                        if parameters['weight_decay']:
                            parameters['weight_decay'] = 0.01 if phase['mode'] == 'sft' else 0.1
                    optimizer.zero_grad(set_to_none=True)
                    model.train()
                    tick = time.monotonic()
                    preparation_seconds = tick - data_tick
                    total_loss = accumulate(model, batches, targets, depth,
                                            choice.get('loss_chunk_tokens', config.get('loss_chunk_tokens', 256)),
                                            group, autocast, attention_context)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                    loss_value, grad_value = torch.stack([total_loss, grad_norm.float()]).tolist()
                    if not math.isfinite(loss_value) or not math.isfinite(grad_value):
                        raise RuntimeError('Nonfinite loss/gradient; latest good snapshot remains intact')
                    optimizer.step()
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - tick
                    step += 1; steps_this_segment += 1
                    additional_tokens += positions; phase_tokens += positions; supervised_tokens += targets
                    record = {'step': step, 'phase': phase['name'], 'additional_tokens': additional_tokens,
                        'total_tokens': base_tokens + additional_tokens, 'phase_tokens': phase_tokens,
                        'supervised_tokens': supervised_tokens, 'loss': loss_value / targets,
                        'grad_norm': grad_value, 'lr': lr, 'depth': depth, 'sequence_length': length,
                        'positions': positions, 'seconds': elapsed, 'world_size': group.size, 'tokens_per_second': positions / elapsed,
                        'timestamp_unix': time.time(), 'job_id': os.environ.get('SLURM_JOB_ID'),
                        'preparation_seconds': preparation_seconds,
                        'update_with_preparation_seconds': preparation_seconds + elapsed,
                        'segment_wall_seconds': time.monotonic() - started,
                        'segment_wall_tokens_per_second': (additional_tokens - segment_initial_tokens) / max(time.monotonic() - started, 1e-9),
                        'runtime': {'micro_batch_size': choice['micro_batch_size'],
                                    'checkpoint_mode': choice['checkpoint_mode'], 'compile_core': choice['compile_core'],
                                    'loss_backend': model.loss_backend,
                                    'loss_chunk_tokens': choice.get('loss_chunk_tokens', config.get('loss_chunk_tokens', 256))},
                        'source_tokens': mix.source_tokens,
                        'peak_cuda_gib': torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else None}
                    if group.primary:
                        with metrics_file.open('a') as stream:
                            stream.write(json.dumps(record, allow_nan=False) + '\n')
                        print(json.dumps(record, allow_nan=False), flush=True)
                    if (phase_tokens - last_eval_tokens >= config.get('eval_every_tokens', 50_000_000)
                            or phase_tokens == phase['tokens']):
                        scores = measured_validation(phase)
                        if group.primary:
                            atomic_json(output / f'{phase["name"]}.validation.json', {'step': step, 'metrics': scores})
                        degraded = {k: v - baseline[k] for k, v in scores.items()
                                    if '/length2048/' in k and k in baseline
                                    and v > baseline[k] + config.get('max_short_nll_regression', 0.2)}
                        if degraded:
                            persist(mix)
                            if group.primary:
                                atomic_json(output / 'quality_gate_failed.json', {'step': step, 'regressions': degraded})
                            raise RuntimeError('Short-context validation regressed; review before further training')
                        last_eval_tokens = phase_tokens
                    save = (time.monotonic() - last_save >= config.get('save_every_seconds', 900)
                            or max_steps is not None and steps_this_segment >= max_steps)
                    if group.size > 1:
                        save = bool(group.sum(torch.tensor(int(save), device=device)).item())
                    if save:
                        persist(mix)
                    if max_steps is not None and steps_this_segment >= max_steps:
                        segment_end(); return 0
                # Revisit earlier domains and every trained context preset after
                # subsequent phases, especially after short-context SFT.
                for previous in config['phases'][:phase_index]:
                    if previous['mode'] == 'sft':
                        continue
                    retention_path = output / f'{previous["name"]}.retention_baseline.json'
                    if retention_path.exists():
                        scores = measured_validation(previous)
                        reference = json.loads(retention_path.read_text())
                        if group.primary:
                            atomic_json(output / f'{phase["name"]}.retention_{previous["name"]}.json', scores)
                        degraded = {k: v - reference[k] for k, v in scores.items()
                                    if k in reference and v > reference[k] + config.get('max_short_nll_regression', 0.2)}
                        if degraded:
                            persist(mix)
                            if group.primary:
                                atomic_json(output/'quality_gate_failed.json', {'step':step,'regressions':degraded})
                            raise RuntimeError('Earlier-domain/context retention gate failed')
                if phase['mode'] != 'sft':
                    scores = measured_validation(phase)
                    if group.primary:
                        atomic_json(output/f'{phase["name"]}.retention_baseline.json', scores)
                # Export compact model-only milestone. Training resume always uses
                # the full snapshot, never this BF16 deployment artifact.
                if group.primary:
                    exports = output / 'exports'; exports.mkdir(exist_ok=True)
                    export_path = exports / f'{phase["name"]}.pt'
                    temp = export_path.with_suffix('.tmp')
                    torch.save({'model': compact_state(model.state_dict()),
                        'model_config': model.config.to_dict(), 'tokens_seen': base_tokens + additional_tokens,
                        'additional_tokens': additional_tokens, 'rope_factor': phase.get('rope_factor', 1),
                        'supported_context': max(config.get('initial_supported_context', 2048),
                                                 max(p['sequence_length'] for p in config['phases'][:phase_index+1])),
                        'rope_presets': {str(p['sequence_length']): p.get('rope_factor',1)
                                         for p in config['phases'][:phase_index+1]},
                        'context_quality_validated': False,
                        'tokenizer_sha256': tok_hash, 'chat_format': 'chatml-v1', 'phase': phase['name']}, temp)
                    os.replace(temp, export_path)
                phase_index += 1; phase_tokens = 0
                persist(None)
            finally:
                mix.close()
        if group.primary:
            atomic_json(output / 'complete.json', {'additional_tokens': additional_tokens,
            'total_tokens': base_tokens + additional_tokens, 'step': step, 'config_id': config_id, 'code_id': code_id})
        segment_end()
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--cpu-smoke', action='store_true')
    p.add_argument('--max-steps', type=int); p.add_argument('--segment-seconds', type=int, default=27000)
    a = p.parse_args()
    return train(load_config(a.config), cpu_smoke=a.cpu_smoke, max_steps=a.max_steps, segment_seconds=a.segment_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
