"""Measure full optimizer updates on ICE using real foundation batches."""

import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from .config import config_identity, learning_rate, load_config
from .data import Mixture
from .distributed import initialize_group
from .model import TrainingModel, attention_context, make_optimizer
from .parallel import accumulate
from .reference.config import ModelConfig
from .train import autocast, optimizer_to_device, seed_all
from .utils import atomic_json, code_identity, sha256_file


def load_pinned(pin):
    receipt = json.loads((pin.parent / 'benchmark-receipt.json').read_text())
    if sha256_file(pin) != receipt['sha256']:
        raise ValueError('Benchmark checkpoint checksum failed')
    return torch.load(pin, mmap=True, map_location='cpu', weights_only=False)


def checked_snapshot(config, pin):
    snapshot = load_pinned(pin)
    if snapshot['config_id'] != config_identity(config) or not snapshot['data_state']:
        raise ValueError('Expected a checkpoint with a matching foundation data cursor')
    if config['phases'][snapshot['phase_index']]['name'] != 'foundation':
        raise ValueError('Speed comparison currently targets foundation')
    return snapshot


def measure(config, pin, choice, result_path):
    group = initialize_group()
    device = group.device
    try:
        torch.set_float32_matmul_precision('high')
        seed_all(99 + group.rank)
        saved = checked_snapshot(config, pin)
        model = TrainingModel(ModelConfig.from_dict(saved['model_config']), initialize=False)
        model.load_state_dict(saved['model'])
        model.to(device).train()
        phase = config['phases'][0]
        length = phase['sequence_length']
        model.config.tbptt_steps = phase['backprop_depth']
        model.set_rope(length, phase['rope_factor'])
        model.configure_runtime(choice['checkpoint_mode'], choice['compile_core'])
        model.loss_backend = choice['loss_backend']
        optimizer = make_optimizer(model, phase['start_lr'])
        optimizer.load_state_dict(saved['optimizer'])
        optimizer_to_device(optimizer, device)
        for parameters in optimizer.param_groups:
            parameters['lr'] = learning_rate(phase, saved['phase_tokens'])
        mix = Mixture(config['data_root'], phase, saved['tokenizer_sha256'], config['seed'])
        mix.load_state_dict(saved['data_state'])
        step_seed = saved['step']
        del saved
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)
        measurements = []
        # Warm-up and timing cover the deployed depth range, including R24.
        # RNG and row order are fixed across candidates for the same update.
        depths = (16, 24, 8, 16, 24, 16, 8, 16)
        for index, depth in enumerate(depths):
            group.barrier()
            start = time.monotonic()
            batches, positions, targets = [], 0, 0
            while positions < phase['tokens_per_update']:
                row = mix.batch(choice['micro_batch_size'], length, phase['tokens_per_update'] - positions)
                batches.append(row)
                positions += row['positions']
                targets += row['supervised']
            optimizer.zero_grad(set_to_none=True)
            # Prepare identical per-row initial states for the numerical
            # update comparison, independent of which device owns each row.
            if index < 3:
                loss = comparison_accumulate(model, batches, targets, depth, choice, group, step_seed + index)
            else:
                loss = accumulate(model, batches, targets, depth, choice['loss_chunk_tokens'],
                                  group, autocast, attention_context)
            if index < 3:
                check = gradient_signature(model)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            loss_value, norm_value = torch.stack([loss, norm.float()]).tolist()
            if not np.isfinite([loss_value, norm_value]).all():
                raise RuntimeError('Nonfinite loss or gradient')
            optimizer.step()
            torch.cuda.synchronize(device)
            elapsed = time.monotonic() - start
            record = {'depth': depth, 'seconds': elapsed, 'positions': positions,
                      'loss': loss_value / targets, 'grad_norm': norm_value}
            if index < 3:
                record['signature'] = check
            measurements.append(record)
        mix.close()
        ratio = torch.tensor(torch.cuda.max_memory_reserved(device) /
                             torch.cuda.get_device_properties(device).total_memory, device=device)
        if group.size == 2:
            dist.all_reduce(ratio, op=dist.ReduceOp.MAX)
        if group.primary:
            atomic_json(result_path, {'choice': choice, 'world_size': group.size,
                        'measurements': measurements, 'peak_memory_fraction': ratio.item()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@contextlib.contextmanager
def precision_context(choice, device):
    """bf16 autocast with Flash SDPA (production), or an fp32 reference.

    The fp32 reference keeps activations and outputs in fp32 (matmuls may use
    TF32). Flash SDPA has no fp32 kernel, so it uses memory-efficient or math SDPA.
    """
    if choice.get('precision', 'bf16') != 'fp32':
        with attention_context(device), autocast(device):
            yield
        return
    if torch.device(device).type != 'cuda':
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        yield


def comparison_accumulate(model, batches, targets, depth, choice, group, step_seed):
    """Use position-derived seeds so parity tests hold grouping and RNG fixed."""
    total = torch.zeros((), device=group.device)
    for index in range(group.rank, len(batches), group.size):
        row = batches[index]
        x = row['input_ids'].to(group.device)
        y = row['labels'].to(group.device)
        # Sample each row identically even when microbatch size changes.
        row_offset = sum(len(batch['input_ids']) for batch in batches[:index])
        states = []
        for row_number in range(len(x)):
            generator = torch.Generator(device=group.device).manual_seed(
                step_seed * 1009 + row_offset + row_number)
            buffer = torch.empty(x.shape[1], model.config.d_model, device=group.device)
            states.append(model.initialize_state(buffer, generator=generator))
        with precision_context(choice, group.device):
            loss = model.loss_sum(x, y, depth=depth, chunk_tokens=choice['loss_chunk_tokens'],
                                  initial_state=torch.stack(states))
        (loss / targets).backward()
        total += loss.detach()
    group.combine_gradients(model)
    return group.sum(total)


def gradient_signature(model):
    # Compare sampled entries and norms from every parameter, including the tied head.
    norms, samples = [], []
    for parameter in model.parameters():
        gradient = parameter.grad.detach().flatten()
        norms.append(torch.linalg.vector_norm(gradient))
        samples.append(gradient[::max(1, gradient.numel() // 128)][:128])
    return {'norms': torch.stack(norms).tolist(), 'samples': torch.cat(samples).tolist()}


def agreement(baseline, candidate):
    rows_b, rows_c = baseline['measurements'], candidate['measurements']
    sig_count = sum(1 for row in rows_b if 'signature' in row)
    n_check = sig_count if 0 < sig_count < len(rows_b) else min(len(rows_b), 3)
    errors = []
    for reference, result in zip(rows_b[:n_check], rows_c[:n_check]):
        loss_error = abs(reference['loss'] - result['loss'])
        reference_norm = np.asarray(reference['signature']['norms'])
        actual_norm = np.asarray(result['signature']['norms'])
        norm_error = float(np.max(abs(reference_norm - actual_norm) / np.maximum(reference_norm, 1e-3)))
        reference_grad = np.asarray(reference['signature']['samples'])
        actual_grad = np.asarray(result['signature']['samples'])
        grad_error = float(np.linalg.norm(actual_grad - reference_grad) /
                           max(1e-6, np.linalg.norm(reference_grad)))
        total_norm_error = abs(reference['grad_norm'] - result['grad_norm']) / max(reference['grad_norm'], 1e-6)
        errors.append({'depth': result['depth'], 'loss_abs': loss_error, 'global_norm_relative': total_norm_error,
                       'parameter_norm_relative': norm_error, 'sampled_grad_relative': grad_error})
    passed = all(row['loss_abs'] <= .01 and row['global_norm_relative'] <= .035
                 and row['parameter_norm_relative'] <= .06
                 and row['sampled_grad_relative'] <= .035 for row in errors)
    return passed, errors


def rate(result, phase):
    # Match the deployed depth distribution and ignore correctness warm-ups.
    training = result['measurements'][len(phase['depths']):]
    mean_seconds = sum(weight * statistics.median(row['seconds'] for row in training if row['depth'] == depth)
                       for depth, weight in zip(phase['depths'], phase['depth_weights'])) / sum(phase['depth_weights'])
    return training[0]['positions'] / mean_seconds


def run_candidate(command, stream):
    with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                          start_new_session=True) as process:
        try:
            status = process.wait(timeout=780)
        except subprocess.TimeoutExpired:
            # Kill the entire process group so an expired torchrun cannot
            # leave GPU workers alive for the next candidate.
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, command)


def benchmark(config, pin, output, gpus):
    snapshot = checked_snapshot(config, pin)
    phase = config['phases'][snapshot['phase_index']]
    del snapshot
    old = json.loads((Path(config['output_dir']) / 'qualification/tuning.json').read_text())
    receipt = json.loads((pin.parent / 'benchmark-receipt.json').read_text())
    if (old['config_id'] != config_identity(config) or old['torch_version'] != torch.__version__
            or old['code_id'] != receipt['code_id']):
        raise ValueError('Original qualification belongs to another campaign or PyTorch version')
    if torch.cuda.get_device_name(0) != old['gpu']:
        raise ValueError('Benchmark must use the same H100 variant as the original qualification')
    base = {**old['recommendations'][str(phase['sequence_length'])],
            'loss_backend': 'checkpoint', 'loss_chunk_tokens': config.get('loss_chunk_tokens', 256)}
    candidates = [(1, base)]
    for backend, chunk in [('checkpoint', 1024), ('linear', 1024), ('linear', 2048)]:
        candidates.append((1, {**base, 'loss_backend': backend, 'loss_chunk_tokens': chunk}))
    candidates.append((1, {**base, 'loss_backend': 'linear', 'loss_chunk_tokens': 1024,
                           'micro_batch_size': min(16, 2 * base['micro_batch_size'])}))
    if base['checkpoint_mode'] != 'none':
        candidates.append((1, {**base, 'checkpoint_mode': 'none', 'loss_backend': 'linear',
                               'loss_chunk_tokens': 1024, 'micro_batch_size': max(1, base['micro_batch_size'] // 2)}))
    if gpus == 2:
        candidates.append((2, None))
        candidates.append((2, base))
    details = []
    by_size = {}
    for index, (size, choice) in enumerate(candidates):
        if choice is None:
            choice = by_size[1][1]
        elif size == 2 and choice == by_size[1][1]:
            continue
        result = output / f'candidate-{index}.json'
        command = [sys.executable, '-m', 'training20b.speedcheck', '--config', config['_config_path'],
                   '--pin', str(pin), '--output', str(result), '--choice', json.dumps(choice)]
        if size == 2:
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                       '--module', 'training20b.speedcheck', *command[3:]]
        with (output / f'candidate-{index}.log').open('w') as stream:
            try:
                run_candidate(command, stream)
                measured = json.loads(result.read_text())
            except (subprocess.SubprocessError, OSError) as exc:
                if index == 0:
                    raise RuntimeError('Baseline benchmark failed. See candidate-0.log') from exc
                details.append({'world_size': size, 'choice': choice, 'error': str(exc)})
                continue
        if index == 0:
            baseline = measured
            baseline_rate = rate(baseline, phase)
        passed, errors = agreement(baseline, measured)
        score = rate(measured, phase)
        headroom = measured['peak_memory_fraction'] <= .90
        details.append({'world_size': size, 'choice': choice, 'positions_per_second': score,
                        'passes_agreement': passed, 'parity': errors,
                        'peak_memory_fraction': measured['peak_memory_fraction']})
        print(json.dumps(details[-1]), flush=True)
        if passed and headroom and score > by_size.get(size, (0, None))[0]:
            by_size[size] = (score, choice)
    if 1 not in by_size:
        raise RuntimeError('Baseline lacks GPU memory headroom on this node')
    for size, (score, choice) in by_size.items():
        threshold = 1.05 if size == 1 else 1.30
        if score < baseline_rate * threshold:
            continue
        if size == 2 and score < by_size[1][0] * 1.20:
            continue
        tuning = {**old, 'code_id': code_identity(), 'world_size': size,
                  'recommendations': {**old['recommendations'], '2048': choice}}
        atomic_json(output / f'tuning-{size}.json', tuning)
    # Preserve access to a verified 1-GPU fallback for the later context phases.
    if not (output / 'tuning-1.json').exists():
        atomic_json(output / 'tuning-1.json', {**old, 'code_id': code_identity(), 'world_size': 1})
    selected = 2 if (output / 'tuning-2.json').exists() else 1
    improvement = by_size[selected][0] / baseline_rate
    report = {'code_id': code_identity(), 'config_id': config_identity(config),
              'single_gpu_speedup': by_size[1][0] / baseline_rate if by_size[1][0] >= 1.05 * baseline_rate else 1.0,
              'baseline_tokens_per_second': baseline_rate, 'selected_gpus': selected,
              'selected_speedup': improvement if selected == 2 or improvement >= 1.05 else 1.0,
              'candidates': details}
    phase_hours = phase['tokens'] / (baseline_rate * report['selected_speedup']) / 3600
    report['foundation_compute_hours_at_selected_rate'] = phase_hours
    atomic_json(output / 'report.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'candidates'}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pin', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=(1, 2), default=1)
    parser.add_argument('--choice')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.choice:
        measure(config, args.pin, json.loads(args.choice), args.output)
    else:
        benchmark(config, args.pin, args.output, args.gpus)


if __name__ == '__main__':
    main()
