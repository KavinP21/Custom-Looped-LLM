#!/usr/bin/env python3
"""Arm an upgrade of the already-running ICE direct chain at its next boundary."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from training20b.config import config_identity, load_config
from training20b.pace.submit import resource_args
from training20b.utils import atomic_json, code_identity, exclusive_lock, identity, sha256_file

UPGRADE = Path(__file__).resolve().parent
ROOT = UPGRADE.parent
CONFIG = ROOT / 'training20b/configs/campaign.json'
LOGS = ROOT / 'logs'
STATE = LOGS / 'ice-chain.json'
CLUSTER = ROOT / 'training20b/pace/cluster.local.json'
MARKER = '# ICE efficiency handoff: future workers only'


def read(path):
    return json.loads(Path(path).read_text())


def run(command):
    return subprocess.check_output(command, text=True, timeout=60).strip()


def status(job):
    rows = run(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i %T'])
    return next((state for number, state in (row.split() for row in rows.splitlines())
                 if number == str(job)), '')


def source_id(package):
    root = package / 'training20b'
    return identity({str(p.relative_to(root)): sha256_file(p)
                     for p in sorted(root.rglob('*.py')) if 'tests' not in p.parts})


def stopped(output):
    if (output / 'quality_gate_failed.json').exists() or (output / 'complete.json').exists():
        raise ValueError('Campaign complete or stopped by a quality gate. No continuation submitted.')


def event(output, name, **fields):
    with (output / 'timing.jsonl').open('a') as stream:
        stream.write(json.dumps({'event': name, 'timestamp_unix': time.time(),
            'job_id': os.environ.get('SLURM_JOB_ID'), **fields}, allow_nan=False) + '\n')


def submit(work, after=None):
    args = resource_args(read(CLUSTER), gpu=True)
    args[args.index('--signal') + 1] = 'USR1@600'
    command = ['sbatch', '--parsable', '--chdir', str(ROOT), '--job-name', 'rd20b-efficient-train',
               '--output', str(LOGS / '%x-%j.log'), *args]
    if after:
        command += ['--dependency', f'afterok:{after}', '--kill-on-invalid-dep=yes']
    entry = [sys.executable, str(Path(__file__).resolve()), 'worker', '--work', str(work)]
    job = run([*command, '--wrap', 'exec ' + shlex.join(entry)]).split(';')[0]
    if not re.fullmatch(r'\d+', job):
        raise RuntimeError(f'Unexpected job ID: {job}')
    print(f'Queued training successor {job}' + (f' after {after}' if after else ''), flush=True)
    return job


def install_hook(source, entry, work, previous_work, skip_job, stage=True):
    """Redirect future workers of the previous package to this one.

    stage=True matches the direct-upgrade launcher (ice-speed.py ... --stage train);
    stage=False matches an earlier efficiency package (ice-efficiency.py worker).
    """
    footer = "if __name__ == '__main__':\n    main()"
    # Look for an installed hook line, not the MARKER constant that an earlier
    # efficiency package defines in its own source.
    if f'\n    {MARKER}\n' in source or source.count(footer) != 1:
        raise ValueError('Launcher is already patched or has an unexpected layout.')
    stage_test = ("\n            and '--stage' in sys.argv and sys.argv[sys.argv.index('--stage') + 1] == 'train'"
                  if stage else '')
    hook = f'''if __name__ == '__main__':
    {MARKER}
    if (sys.argv[1:2] == ['worker'] and '--work' in sys.argv{stage_test}
            and str(Path(sys.argv[sys.argv.index('--work') + 1]).resolve()) == {str(previous_work)!r}
            and os.environ.get('SLURM_JOB_ID')
            and os.environ['SLURM_JOB_ID'] != {skip_job!r}):
        os.execv(sys.executable, [sys.executable, {str(entry)!r}, 'worker', '--work', {str(work)!r}])
    main()'''
    result = source.replace(footer, hook)
    compile(result, 'launcher.py', 'exec')
    return result


SELECTION_KEYS = ('foundation_recommendations', 'runtime_selection')


def qualification_core(tuning):
    """Tuning identity excluding what an earlier package's runtime selection may update."""
    return identity({k: v for k, v in tuning.items() if k not in SELECTION_KEYS})


def previous_launcher(previous_code, previous_work):
    """(launcher path, matches --stage) for the package that owns the chain."""
    efficiency = previous_code / 'ice-efficiency.py'
    if previous_work.name.startswith('efficiency-') and efficiency.is_file():
        return efficiency, False
    return previous_code / 'ice-speed.py', True


def prepare(work):
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    stopped(output)
    request = read(work / 'request.json')
    receipt = read(output / 'latest.json')
    if request['to_code'] != code_identity() or receipt['config_id'] != config_identity(config):
        raise ValueError('Upgrade code or campaign configuration changed.')
    if receipt['code_id'] == code_identity():
        tuning = read(work / 'tuning-1.json')
        if tuning['code_id'] != code_identity() or tuning['config_id'] != config_identity(config):
            raise ValueError('Continuation tuning belongs to different code/configuration')
        return
    old_path = Path(request['previous_tuning'])
    tuning = read(old_path)
    # A previous efficiency package may finish its own runtime selection after
    # arming; that may change only its selected foundation runtime.
    tuning_ok = (sha256_file(old_path) == request['qualification_sha256']
                 or (request.get('qualification_core') is not None
                     and qualification_core(tuning) == request['qualification_core']))
    if (receipt['code_id'] != request['from_code'] or request['config_id'] != receipt['config_id']
            or source_id(Path(request['previous_code'])) != request['from_code'] or not tuning_ok
            or tuning.get('code_id') != request['from_code']):
        raise ValueError('Previous code, tuning or configuration changed after arming.')
    if tuning.get('world_size', 1) != 1 or not tuning.get('qualified'):
        raise ValueError('Expected existing qualified one-GPU tuning')
    # Preserve a finished selection when retrying a segment that never saved.
    if not (work / 'runtime-report.json').exists():
        atomic_json(work / 'tuning-1.json', {**tuning, 'code_id': code_identity(),
            'qualification_origin': {'kind': 'inherited_with_bounded_runtime_selection',
                                     'from_code': receipt['code_id'], 'sha256': request['qualification_sha256']}})
    atomic_json(work / 'migration.json', {'config_id': receipt['config_id'], 'from_code': receipt['code_id'],
        'to_code': code_identity(), 'checkpoint_sha256': receipt['sha256']})


def arm(previous_code):
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    # The old live worker uses a nonblocking chain lock. Arming only patches a
    # future entry point, so do not contend with its end-of-segment submission.
    with exclusive_lock(LOGS / '.ice-efficiency-arm.lock'):
        stopped(output)
        ledger = read(STATE)
        if not ledger.get('upgrade'):
            raise ValueError('This package upgrades an existing direct-upgrade chain.')
        previous_work = Path(ledger['upgrade']).resolve()
        tuning_path = previous_work / 'tuning-1.json'
        tuning = read(tuning_path)
        receipt = read(output / 'latest.json')
        original_id = source_id(previous_code)
        if (original_id != receipt['code_id'] or tuning['code_id'] != original_id
                or receipt['config_id'] != config_identity(config) or tuning['config_id'] != receipt['config_id']
                or not tuning.get('qualified') or tuning.get('world_size', 1) != 1):
            raise ValueError('The active package, snapshot and one-GPU tuning must match before arming.')
        state = status(ledger['job_id'])
        if state not in ('', 'RUNNING', 'PENDING', 'COMPLETING'):
            raise ValueError(f'Job is {state}; inspect it before upgrading.')
        work = ROOT / 'runs/ice-speed' / ('efficiency-' + code_identity()[:12])
        if (work / 'request.json').exists():
            raise ValueError(f'Handoff already recorded at {work}; do not arm it twice.')
        launcher, stage = previous_launcher(previous_code, previous_work)
        source = launcher.read_text()
        patched = install_hook(source, Path(__file__).resolve(), work, previous_work,
                               ledger['job_id'] if state in ('RUNNING', 'COMPLETING') else '', stage=stage)
        atomic_json(work / 'request.json', {'from_code': original_id, 'to_code': code_identity(),
            'config_id': config_identity(config), 'previous_code': str(previous_code),
            'previous_launcher': str(launcher),
            'previous_tuning': str(tuning_path), 'qualification_sha256': sha256_file(tuning_path),
            'qualification_core': qualification_core(tuning),
            'previous_work': str(previous_work), 'original_job': ledger['job_id'], 'original_state': state})
        if state:
            (work / (launcher.stem + '.before.py')).write_text(source)
            temporary = launcher.with_suffix('.py.efficiency.tmp')
            with temporary.open('w') as stream:
                stream.write(patched); stream.flush(); os.fsync(stream.fileno())
            temporary.chmod(launcher.stat().st_mode)
            os.replace(temporary, launcher)
            if state == 'PENDING':
                print(f'Armed before pending job {ledger["job_id"]} starts; that job will run this upgrade.', flush=True)
            else:
                print(f'Armed after current job {ledger["job_id"]} ({state}). Current training stays active; '
                      'the next job runs this upgrade.', flush=True)
        else:
            with exclusive_lock(LOGS / '.ice-chain.lock'), exclusive_lock(output / '.train.lock'):
                if read(STATE) != ledger or status(ledger['job_id']):
                    raise ValueError('Chain changed while preparing the upgrade; inspect before retrying.')
                prepare(work)
                atomic_json(STATE, {**ledger, 'upgrade': str(work)})
                job = submit(work)
                atomic_json(STATE, {'job_id': job, 'stage': 'train', 'upgrade': str(work)})
        print(f'Handoff directory: {work}\nRuntime selection: 600 seconds per allocation, at most two attempts total.', flush=True)


def cancel_successor(job):
    if job:
        subprocess.run(['scancel', '--state=PENDING', str(job)], check=True, timeout=60)


def worker(work):
    started = time.monotonic()
    job = os.environ['SLURM_JOB_ID']
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    next_job = None
    with exclusive_lock(LOGS / '.ice-chain.lock'), exclusive_lock(output / '.train.lock'):
        ledger = read(STATE)
        if ledger['job_id'] != job or ledger['stage'] != 'train':
            raise ValueError('This allocation does not own the chain.')
        request = read(work / 'request.json')
        if request['original_state'] in ('RUNNING', 'COMPLETING') and job == request['original_job']:
            raise ValueError('The old segment must finish before activation.')
        prepare(work)
        before = read(output / 'latest.json')
        event(output, 'allocation_start', additional_tokens=before.get('additional_tokens'), step=before['step'])
        ledger = {**ledger, 'upgrade': str(work)}
        ledger.pop('next_job_id', None)
        atomic_json(STATE, ledger)
        try:
            next_job = submit(work, after=job)
            atomic_json(STATE, {**ledger, 'next_job_id': next_job})
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f'Early successor submission unavailable; will retry at segment end: {exc}', flush=True)
    cluster = read(CLUSTER)
    env = {**os.environ, 'RD20B_TUNING_PATH': str(work / 'tuning-1.json'),
           'RD20B_MIGRATION_PATH': str(work / 'migration.json')}
    command = ['srun', '--ntasks=1', '--cpus-per-task', str(cluster['cpus']),
               'bash', '-l', str(UPGRADE / 'speed-job.sh'), '-m', 'training20b.runtime_select',
               '--config', str(CONFIG), '--work', str(work), '--segment-seconds',
               str(max(0, cluster['segment_seconds'] - int(time.monotonic() - started)))]
    print('Efficiency upgrade: resume full checkpoint, then continue the dependency chain.', flush=True)
    try:
        subprocess.run(command, check=True, env=env)
        with exclusive_lock(LOGS / '.ice-chain.lock'):
            if read(STATE)['job_id'] != job:
                raise RuntimeError('Chain owner changed during training')
            if (output / 'quality_gate_failed.json').exists():
                raise RuntimeError('Training stopped at a quality gate')
            if (output / 'complete.json').exists():
                cancel_successor(next_job)
                atomic_json(STATE, {**ledger, 'complete': True})
                after = read(output / 'latest.json')
                event(output, 'allocation_end', seconds=time.monotonic() - started,
                      additional_tokens=after.get('additional_tokens'), step=after['step'], complete=True)
                print('Campaign complete; cancelled unused successor.', flush=True)
                return
            after = read(output / 'latest.json')
            if after['step'] <= before['step'] and after['phase_index'] <= before['phase_index']:
                raise RuntimeError('Segment made no saved progress')
            if not next_job or status(next_job) != 'PENDING':
                next_job = submit(work, after=job)
            atomic_json(STATE, {'job_id': next_job, 'stage': 'train', 'after': job, 'upgrade': str(work)})
            event(output, 'allocation_end', seconds=time.monotonic() - started,
                  additional_tokens=after.get('additional_tokens'), step=after['step'], next_job_id=next_job)
    except BaseException:
        cancel_successor(next_job)
        raise


def resume(work):
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    with exclusive_lock(LOGS / '.ice-chain.lock'), exclusive_lock(output / '.train.lock'):
        stopped(output)
        ledger = read(STATE)
        if ledger.get('upgrade') != str(work) or status(ledger['job_id']):
            raise ValueError('Resume requires this upgrade with no active chain job.')
        if ledger.get('next_job_id') and status(ledger['next_job_id']):
            raise ValueError('A successor is still queued; inspect it before resuming.')
        prepare(work)
        job = submit(work)
        atomic_json(STATE, {'job_id': job, 'stage': 'train', 'upgrade': str(work)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['arm', 'worker', 'resume'])
    parser.add_argument('--previous-code', type=lambda x: Path(x).resolve(), default=ROOT / 'ice-efficiency-upgrade-v3')
    parser.add_argument('--work', type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    if args.action != 'arm' and args.work is None:
        parser.error('--work is required')
    try:
        if args.action == 'arm':
            arm(args.previous_code)
        elif args.action == 'worker':
            worker(args.work)
        else:
            resume(args.work)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
