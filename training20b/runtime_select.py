"""Bounded, disposable runtime selection inside a normal training allocation.

Never commits probe updates. The production trainer subsequently loads the same
full snapshot, including its untouched optimizer, data cursor and RNG state.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

from .checkpoint import matches_migration
from .config import config_identity, load_config
from .data import Mixture
from .distributed import initialize_group
from .model import TrainingModel, make_optimizer
from .reference.config import ModelConfig
from .speedcheck import agreement, comparison_accumulate, gradient_signature, rate
from .train import optimizer_to_device, seed_all
from .utils import atomic_json, code_identity, exclusive_lock, sha256_file


def read(path):
    return json.loads(Path(path).read_text())


class SelectionIntegrityError(RuntimeError):
    """Never turn a corrupt/mismatched training artifact into a tuning fallback."""


def verify_resume_inputs(config, work):
    """A tuning error must never let a missing snapshot become a fresh run."""
    try:
        receipt = read(Path(config['output_dir']) / 'latest.json')
        tuning = read(work / 'tuning-1.json')
        expected_code, expected_config = code_identity(), config_identity(config)
        name = receipt['filename']
        if (Path(name).name != name or not (Path(config['output_dir']) / name).is_file()
                or tuning['code_id'] != expected_code or tuning['config_id'] != expected_config
                or not tuning['qualified'] or tuning.get('world_size', 1) != 1):
            raise ValueError('Resume inputs are missing or inconsistent')
        migration = read(work / 'migration.json') if (work / 'migration.json').exists() else None
        if not matches_migration(receipt, expected_config, expected_code, migration):
            raise ValueError('Missing or stale checkpoint-specific migration')
        # The production loader rechecks the full file checksum before loading.
        for key in ('step', 'phase_index', 'sha256'):
            receipt[key]
        tuning['recommendations']['2048']
    except Exception as exc:
        raise SelectionIntegrityError(f'Cannot safely resume production training: {exc}') from exc


def accepted(reference, candidate):
    passed, errors = agreement(reference, candidate)
    memory = candidate['peak_memory_fraction']
    return passed and math.isfinite(memory) and memory <= .85, errors


# fp32-reference rule, fixed before any fp32 measurement was seen. A candidate
# that misses the bf16-vs-baseline limits still qualifies if, at every depth and
# for every metric, its distance from an fp32 reference is at most
# FP32_SCALE x the baseline's own distance + FP32_FLOOR, and its loss and global
# gradient norm still meet the bf16 limits against the baseline. The question
# is "no less accurate than the runtime already used", not "bitwise equal".
FP32_SCALE = 1.25
FP32_FLOOR = {'loss_abs': 1e-4, 'global_norm_relative': .005,
              'parameter_norm_relative': .005, 'sampled_grad_relative': .005}
FP32_REFERENCE = 'fp32-reference'


def reference_agreement(reference, baseline, candidate):
    """Compare candidate and baseline distances from the fp32 reference."""
    _, allowed = agreement(reference, baseline)
    _, errors = agreement(reference, candidate)
    if len(errors) != len(allowed) or any(a['depth'] != b['depth'] for a, b in zip(errors, allowed)):
        return False, errors, allowed
    passed = all(math.isfinite(row[key]) and row[key] <= FP32_SCALE * limit[key] + FP32_FLOOR[key]
                 for row, limit in zip(errors, allowed) for key in FP32_FLOOR)
    return passed, errors, allowed


def gross_agreement(errors):
    return all(row['loss_abs'] <= .01 and row['global_norm_relative'] <= .035 for row in errors)


RUNTIME_KEYS = ('micro_batch_size', 'checkpoint_mode', 'compile_core', 'loss_backend', 'loss_chunk_tokens')


def runtime_key(choice):
    return tuple(choice.get(key) for key in RUNTIME_KEYS)


# Reference probes pay the cold 10 GB snapshot read and nine sweeps at the
# slowest runtime, so they get more time than later warm-cache candidates.
REFERENCE_PROBES = ('baseline', 'incumbent', 'fp32-reference')
COMPILE_TIMEOUT, REFERENCE_TIMEOUT, CANDIDATE_TIMEOUT = 400, 240, 150


def candidate_timeout(name, choice):
    if choice['compile_core']:
        return COMPILE_TIMEOUT
    return REFERENCE_TIMEOUT if name in REFERENCE_PROBES else CANDIDATE_TIMEOUT


def repeat_rates(result, phase):
    rows = result['measurements']
    n = len(phase['depths'])
    if len(rows) < 3 * n:
        raise ValueError('Expected two warmed timing sweeps in addition to gradient checks')
    return [rate({'measurements': rows[:n] + rows[start:start + n]}, phase) for start in (n, 2 * n)]


def improvement(reference, candidate, phase):
    """A small gain must repeat; do not assume a fixed H100 noise level."""
    return all(math.isfinite(a) and math.isfinite(b) and a > b * 1.02
               for a, b in zip(repeat_rates(candidate, phase), repeat_rates(reference, phase)))


def options(base):
    """Most promising first: v3 measured compiled no-recompute batch 2 fastest."""
    yield 'compile-no-recompute-2', lambda best: {**base, 'checkpoint_mode': 'none',
        'micro_batch_size': 2, 'compile_core': True, 'loss_chunk_tokens': 1024}
    yield 'compile-no-recompute-4', lambda best: {**base, 'checkpoint_mode': 'none',
        'micro_batch_size': 4, 'compile_core': True, 'loss_chunk_tokens': 1024}
    yield 'compile-first', lambda best: {**base, 'compile_core': True}
    yield 'compile-no-recompute-8', lambda best: {**base, 'checkpoint_mode': 'none',
        'micro_batch_size': 8, 'compile_core': True, 'loss_chunk_tokens': 1024}
    yield 'no-recompute-2', lambda best: {**base, 'checkpoint_mode': 'none', 'micro_batch_size': 2}
    yield 'loss-1024', lambda best: {**best, 'loss_chunk_tokens': 1024}
    yield 'loss-and-batch-16', lambda best: {**best, 'loss_chunk_tokens': 1024, 'micro_batch_size': 16}
    yield 'batch-16', lambda best: {**best, 'micro_batch_size': 16}
    yield 'no-recompute-4', lambda best: {**base, 'checkpoint_mode': 'none', 'micro_batch_size': 4, 'loss_chunk_tokens': 1024}
    yield 'block-16', lambda best: {**best, 'checkpoint_mode': 'block', 'micro_batch_size': 16}
    if hasattr(torch.nn.functional, 'linear_cross_entropy') and hasattr(torch.nn, 'LinearCrossEntropyOptions'):
        yield 'linear-loss', lambda best: {**best, 'loss_backend': 'linear', 'loss_chunk_tokens': 1024}
    yield 'batch-32', lambda best: {**best, 'micro_batch_size': 32}
    yield 'loss-2048', lambda best: {**best, 'loss_chunk_tokens': 2048}


def probe(config, work, choice, result):
    group = initialize_group()
    if group.size != 1:
        raise ValueError('Runtime selection is qualified only for one GPU')
    tuning = read(work / 'tuning-1.json')
    expected_code, expected_config = code_identity(), config_identity(config)
    if (tuning['torch_version'] != torch.__version__ or tuning['gpu'] != torch.cuda.get_device_name()
            or tuning['code_id'] != expected_code or tuning['config_id'] != expected_config):
        raise ValueError('GPU, PyTorch, code or configuration differs from inherited qualification')
    seed_all(99)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    saved = torch.load(work / 'probe.pt', mmap=True, map_location='cpu', weights_only=False)
    if saved['config_id'] != expected_config or saved.get('code_id') != expected_code:
        migration = read(work / 'migration.json') if (work / 'migration.json').exists() else None
        from_cfg = migration.get('from_config', migration.get('config_id')) if isinstance(migration, dict) else None
        to_cfg = migration.get('to_config', migration.get('config_id')) if isinstance(migration, dict) else None
        if not (isinstance(migration, dict)
                and from_cfg == saved['config_id']
                and to_cfg == expected_config
                and migration.get('from_code') == saved.get('code_id')
                and migration.get('to_code') == expected_code):
            raise ValueError('Probe snapshot configuration mismatch')
    phase = config['phases'][saved['phase_index']]
    if phase['name'] != 'foundation' or phase['sequence_length'] != 2048:
        raise ValueError('Short runtime selection covers 2K foundation only')
    model = TrainingModel(ModelConfig.from_dict(saved['model_config']), initialize=False)
    model.load_state_dict(saved['model'], strict=True)
    model.to(group.device).train()
    model.config.tbptt_steps = phase['backprop_depth']
    model.configure_runtime(choice['checkpoint_mode'], choice['compile_core'])
    model.set_rope(2048, phase['rope_factor'])
    model.loss_backend = choice['loss_backend']
    optimizer = make_optimizer(model, phase['start_lr'])
    optimizer.load_state_dict(saved['optimizer'])
    optimizer_to_device(optimizer, group.device)
    mix = Mixture(config['data_root'], phase, saved['tokenizer_sha256'], config['seed'])
    mix.load_state_dict(saved['data_state'])
    step_seed = saved['step']
    del saved
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    # Half of a production update, sufficient to exercise batches through 32.
    # Each variant receives identical rows and row-derived initial states.
    # First sweep checks gradients/warms kernels; two more confirm timing gains.
    try:
        # The fp32 reference is correctness-only and skips the timing sweeps.
        repeats = 1 if choice.get('precision') == 'fp32' else 3
        probe_depths = tuple(phase['depths'])
        for index, depth in enumerate(probe_depths * repeats):
            batches, positions, targets = [], 0, 0
            while positions < 65536:
                row = mix.batch(choice['micro_batch_size'], 2048, 65536 - positions)
                batches.append(row)
                positions += row['positions']; targets += row['supervised']
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.monotonic()
            loss = comparison_accumulate(model, batches, targets, depth, choice, group, step_seed + index)
            torch.cuda.synchronize()
            # Signatures are correctness-only and excluded from measured sweeps.
            signature = gradient_signature(model) if index < len(probe_depths) else None
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            loss_value, norm_value = torch.stack([loss, norm.float()]).tolist()
            if not math.isfinite(loss_value) or not math.isfinite(norm_value):
                raise RuntimeError('Nonfinite probe loss/gradient')
            optimizer.step()
            torch.cuda.synchronize()
            row = {'depth': depth, 'positions': positions, 'seconds': time.monotonic() - start,
                   'loss': loss_value / targets, 'grad_norm': norm_value}
            if signature is not None:
                row['signature'] = signature
            measurements.append(row)
    finally:
        mix.close()
    atomic_json(result, {'choice': choice, 'measurements': measurements,
                        'peak_memory_fraction': torch.cuda.max_memory_reserved() /
                        torch.cuda.get_device_properties(0).total_memory})


def select(config, work, seconds=600):
    started = time.monotonic()
    report_path = work / 'runtime-report.json'
    previous = read(report_path) if report_path.exists() else {}
    if previous:
        if previous['code_id'] != code_identity() or previous['config_id'] != config_identity(config):
            raise SelectionIntegrityError('Runtime selection record belongs to different code/configuration')
        if previous.get('status') in ('finished', 'skipped_after_foundation', 'budget_exhausted'):
            return False
    attempt_path = work / 'runtime-attempts.json'
    attempts = read(attempt_path) if attempt_path.exists() else {'attempts': 0}
    if attempts['attempts'] >= 2:
        atomic_json(report_path, {**previous, 'code_id': code_identity(),
            'config_id': config_identity(config), 'status': 'budget_exhausted',
            'attempt': attempts['attempts']})
        return False
    # Reserve an attempt before probing, so crashes cannot cause endless tuning.
    attempt = attempts['attempts'] + 1
    atomic_json(attempt_path, {'attempts': attempt})
    output = Path(config['output_dir'])
    tuning_path = work / 'tuning-1.json'
    tuning = read(tuning_path)
    if tuning['code_id'] != code_identity() or tuning['config_id'] != config_identity(config):
        raise SelectionIntegrityError('Tuning belongs to different code/configuration')
    depth_label = '/'.join(f'R{d}' for d in config['phases'][0]['depths'])
    report = {'code_id': code_identity(), 'config_id': config_identity(config),
              'scope': f'Disposable half-update probes at {depth_label}; not end-to-end training speed.',
              'candidates': [], 'selected_speedup': 1.0, 'attempt': attempt,
              'previous_attempt': previous.get('attempt'), 'acceptance': 'over 2% in each of two warmed sweeps'}
    active = None
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        with exclusive_lock(output / '.train.lock'):
            receipt = read(output / 'latest.json')
            if receipt['phase_index'] != 0:
                report['status'] = 'skipped_after_foundation'
                atomic_json(report_path, report)
                return False
            migration = read(work / 'migration.json') if (work / 'migration.json').exists() else None
            config_ok = (receipt['config_id'] == config_identity(config)
                         or matches_migration(receipt, config_identity(config), code_identity(), migration))
            if Path(receipt['filename']).name != receipt['filename'] or not config_ok:
                raise SelectionIntegrityError('Runtime-selection checkpoint identity mismatch')
            checkpoint = output / receipt['filename']
            if sha256_file(checkpoint) != receipt['sha256']:
                raise SelectionIntegrityError('Runtime-selection snapshot checksum mismatch')
            pin = work / 'probe.pt'
            pin.unlink(missing_ok=True)
            # This file is immutable and held under the training lock. Reuse the
            # existing inode rather than copying 10 GB for every candidate.
            os.link(checkpoint, pin)
            base = {**tuning['recommendations']['2048'],
                    'loss_backend': tuning['recommendations']['2048'].get('loss_backend', 'checkpoint'),
                    'loss_chunk_tokens': tuning['recommendations']['2048'].get('loss_chunk_tokens', config.get('loss_chunk_tokens', 256))}
            incumbent = tuning.get('foundation_recommendations', {}).get('2048', base)
            best, best_rate, baseline, best_result = incumbent, 0., None, None
            # An incumbent that cannot be measured (crash, timeout) is kept: a
            # transient failure must not silently revert an earlier winner.
            keep_incumbent = False
            try:
                available = list(options(base))
                pending = list(previous.get('pending', [name for name, _ in available]))
                # Correctness-only reference: fp32 activations, recompute on,
                # small microbatch for memory. Regrouping is near-exact in fp32.
                reference_choice = {**base, 'checkpoint_mode': 'core', 'micro_batch_size': 2,
                                    'compile_core': False, 'loss_backend': 'checkpoint', 'precision': 'fp32'}
                choices = [('baseline', lambda best: base), (FP32_REFERENCE, lambda best: reference_choice)]
                if incumbent != base:
                    choices.append(('incumbent', lambda best: incumbent))
                choices += [(name, build) for name, build in available if name in pending]
                report['pending'] = pending
                report['duplicates'] = []
                report['fp32_reference'] = {'status': 'not_measured', 'scale': FP32_SCALE, 'floor': FP32_FLOOR}
                report['status'] = 'selecting'
                atomic_json(report_path, report)
                fp32, measured = None, {}
                for name, build in choices:
                    remaining = seconds - (time.monotonic() - started)
                    if interrupted or remaining < 45:
                        break
                    choice = build(best)
                    if name not in REFERENCE_PROBES:
                        key = runtime_key(choice)
                        if key in measured:
                            # Identical runtime already measured in this attempt.
                            report['duplicates'].append({'name': name, 'same_as': measured[key]})
                            if name in pending:
                                pending.remove(name)
                            report['pending'] = pending
                            atomic_json(report_path, report)
                            continue
                    if name != FP32_REFERENCE:
                        measured.setdefault(runtime_key(choice), name)
                    result_path = work / f'runtime-a{attempt}-{name}.json'
                    command = [sys.executable, '-m', 'training20b.runtime_select', '--config', config['_config_path'],
                               '--work', str(work), '--candidate', json.dumps(choice), '--result', str(result_path)]
                    entry = {'name': name, 'choice': choice}
                    probe_started = time.monotonic()
                    try:
                        with (work / f'runtime-a{attempt}-{name}.log').open('w') as stream:
                            active = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                            try:
                                status = active.wait(timeout=min(candidate_timeout(name, choice), remaining))
                            except subprocess.TimeoutExpired:
                                os.killpg(active.pid, signal.SIGKILL)
                                active.wait()
                                entry['timed_out'] = True
                                raise RuntimeError('Candidate exceeded its startup time allowance; eligible for bounded retry')
                        if status:
                            raise RuntimeError(f'Candidate exited {status}; see runtime-a{attempt}-{name}.log')
                        candidate = read(result_path)
                        if name == FP32_REFERENCE:
                            _, baseline_distance = agreement(candidate, baseline)
                            fp32 = candidate
                            entry.update(baseline_fp32_parity=baseline_distance,
                                         peak_memory_fraction=candidate['peak_memory_fraction'])
                            report['fp32_reference'].update(status='measured', baseline_parity=baseline_distance)
                        else:
                            if baseline is None:
                                baseline = candidate
                            passed, errors = accepted(baseline, candidate)
                            score = rate(candidate, config['phases'][0])
                            entry.update(passes=passed, tokens_per_second=score, parity=errors,
                                         peak_memory_fraction=candidate['peak_memory_fraction'])
                            if passed:
                                entry['rule'] = 'bf16_vs_baseline'
                            elif name != 'baseline':
                                memory = candidate['peak_memory_fraction']
                                memory_ok = math.isfinite(memory) and memory <= .85
                                if fp32 is not None:
                                    ok, distance, _ = reference_agreement(fp32, baseline, candidate)
                                    entry['fp32_parity'] = distance
                                    if ok and gross_agreement(errors) and memory_ok:
                                        passed = True
                                        entry.update(passes=True, rule='fp32_reference')
                                elif gross_agreement(errors) and memory_ok:
                                    # Gradient-detail mismatch with no fp32 reference
                                    # available: leave it for the bounded retry.
                                    entry['awaiting_reference'] = True
                            if passed and math.isfinite(score) and (best_result is None or improvement(best_result, candidate, config['phases'][0])):
                                best, best_rate, best_result = choice, score, candidate
                    except Exception as exc:
                        entry['error'] = str(exc)
                        if name == FP32_REFERENCE:
                            report['fp32_reference'].update(status='unavailable', error=str(exc))
                    finally:
                        active = None
                        entry['probe_seconds'] = time.monotonic() - probe_started
                    report['candidates'].append(entry)
                    if (name in pending and not entry.get('timed_out') and not entry.get('awaiting_reference')
                            and not interrupted):
                        pending.remove(name)
                    report['pending'] = pending
                    atomic_json(report_path, report)
                    print(json.dumps({'runtime_selection': {k: v for k, v in entry.items()
                                                            if k not in ('parity', 'fp32_parity', 'baseline_fp32_parity')}}), flush=True)
                    if baseline is None or not report['candidates'][0].get('passes'):
                        break
                    if name == 'incumbent' and 'passes' not in entry:
                        # Without a valid incumbent timing, later candidates
                        # could only be compared with the baseline. Stop here.
                        keep_incumbent = True
                        best = incumbent
                        break
                if keep_incumbent:
                    report['kept_incumbent'] = True
                elif best_rate:
                    report['selected_speedup'] = best_rate / rate(baseline, config['phases'][0])
                    # Other phases retain their own qualified runtime. In
                    # particular, compiled foundation graphs do not silently
                    # carry over to SFT's variable supervised-token shapes.
                    tuning['foundation_recommendations'] = {'2048': best}
                    tuning['runtime_selection'] = str(report_path)
                    atomic_json(tuning_path, tuning)
                retry = (interrupted or keep_incumbent or baseline is None or not report['candidates']
                         or not report['candidates'][0].get('passes') or bool(pending))
                report.update(status=('retry_pending' if attempt < 2 else 'budget_exhausted') if retry else 'finished', selected=best,
                              interrupted=interrupted,
                              elapsed_seconds=time.monotonic() - started)
                atomic_json(report_path, report)
            finally:
                pin.unlink(missing_ok=True)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    return interrupted


def optional_selection(config, work):
    """Tuning is optional; integrity failures and user interrupts are not."""
    try:
        return select(config, work)
    except SelectionIntegrityError:
        raise
    except Exception as exc:
        # The normal trainer still performs its own code/GPU/torch/checkpoint
        # validation before any optimizer updates. Do not swallow those checks.
        fallback = {'code_id': code_identity(), 'config_id': config_identity(config),
                    'status': 'retry_pending', 'error': f'{type(exc).__name__}: {exc}'}
        try:
            atomic_json(work / 'runtime-report.json', fallback)
        except Exception as log_error:
            print(f'Could not write selection fallback report: {log_error}', flush=True)
        print(f'Optional runtime selection failed; continuing with saved runtime: {exc}', flush=True)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--candidate')
    parser.add_argument('--result', type=Path)
    parser.add_argument('--segment-seconds', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.candidate:
        probe(config, args.work, json.loads(args.candidate), args.result)
        return
    started = time.monotonic()
    verify_resume_inputs(config, args.work)
    interrupted = optional_selection(config, args.work)
    remaining = 0 if interrupted else max(0, args.segment_seconds - int(time.monotonic() - started))
    os.execv(sys.executable, [sys.executable, '-m', 'training20b.distributed',
        '--config', args.config, '--segment-seconds', str(remaining), '--gpus', '1'])


if __name__ == '__main__':
    main()
