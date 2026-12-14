#!/usr/bin/env python3
"""Arm and run the Path A-lite upgrade on the active ICE Slurm chain."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from training20b.audit import revalidate_audit
from training20b.config import config_identity, load_config
from training20b.pace.submit import resource_args
from training20b.utils import atomic_json, code_identity, exclusive_lock, identity, sha256_file

UPGRADE = Path(__file__).resolve().parent
ROOT = UPGRADE.parent
CONFIG = (UPGRADE / 'campaign-path-a-lite.json'
          if (UPGRADE / 'campaign-path-a-lite.json').is_file()
          else UPGRADE / 'training20b/configs/campaign_path_a_lite.json')
LOGS = ROOT / 'logs'
STATE = LOGS / 'ice-chain.json'
CLUSTER = ROOT / 'training20b/pace/cluster.local.json'
MARKER = '# ICE Path A-lite handoff: future workers only'
SELECTION_KEYS = ('foundation_recommendations', 'runtime_selection')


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
    command = ['sbatch', '--parsable', '--chdir', str(ROOT), '--job-name', 'rd20b-path-a-lite',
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
    """Redirect future workers of the previous package to this one."""
    footer = "if __name__ == '__main__':\n    main()"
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


def qualification_core(tuning):
    """Tuning identity excluding what an earlier package's runtime selection may update."""
    return identity({k: v for k, v in tuning.items() if k not in SELECTION_KEYS})


def previous_launcher(previous_code, previous_work):
    """(launcher path, matches --stage) for the package that owns the chain."""
    for prefix, filename in (('path-a-lite-', 'ice-path-a-lite.py'), ('efficiency-', 'ice-efficiency.py')):
        candidate = previous_code / filename
        if previous_work.name.startswith(prefix) and candidate.is_file():
            return candidate, False
    return previous_code / 'ice-speed.py', True


def find_previous_code(explicit, expected_code_id):
    if explicit is not None:
        return explicit
    candidates = [ROOT / 'ice-path-a-lite', ROOT / 'ice-efficiency-upgrade-v4'] + sorted(
        p for p in ROOT.glob('ice-*') if p.is_dir() and p.resolve() != UPGRADE)
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not (resolved / 'training20b').is_dir():
            continue
        seen.add(resolved)
        if expected_code_id is None or source_id(resolved) == expected_code_id:
            return resolved
    return (ROOT / 'ice-efficiency-upgrade-v4').resolve()


def _verify_source_order(config, phase_index=0):
    run_campaign = Path(config['output_dir']) / 'campaign.json'
    target_phase = config['phases'][phase_index]
    if run_campaign.is_file():
        old_phases = read(run_campaign)['config']['phases']
        if phase_index >= len(old_phases) or old_phases[phase_index]['name'] != target_phase['name']:
            return
        old_sources = list(old_phases[phase_index]['sources'])
    else:
        old_campaign = ROOT / 'training20b/configs/campaign.json'
        if not old_campaign.is_file() or phase_index != 0:
            return
        old_sources = list(read(old_campaign)['phases'][0]['sources'])
    new_sources = list(target_phase['sources'])
    if old_sources != new_sources:
        raise ValueError(
            f'Phase {phase_index} source key order mismatch (breaks sampler seeds): {new_sources} != {old_sources}')


def prepare(work):
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    stopped(output)
    request = read(work / 'request.json')
    receipt = read(output / 'latest.json')
    expected_code, expected_config = code_identity(), config_identity(config)
    if request['to_code'] != expected_code or request['to_config'] != expected_config:
        raise ValueError('Path A-lite code or campaign configuration changed after arming.')
    source_audit = Path(request.get('source_audit', output / 'data_audit.json'))
    revalidate_audit(config, source_audit, work / 'data_audit.json',
                     expected_from_config=request['from_config'])
    if receipt['code_id'] == expected_code and receipt['config_id'] == expected_config:
        tuning = read(work / 'tuning-1.json')
        if tuning['code_id'] != expected_code or tuning['config_id'] != expected_config:
            raise ValueError('Continuation tuning belongs to different code/configuration')
        return
    old_path = Path(request['previous_tuning'])
    tuning = read(old_path)
    tuning_ok = (sha256_file(old_path) == request['qualification_sha256']
                 or (request.get('qualification_core') is not None
                     and qualification_core(tuning) == request['qualification_core']))
    if (receipt['code_id'] != request['from_code']
            or receipt['config_id'] != request['from_config']
            or source_id(Path(request['previous_code'])) != request['from_code']
            or not tuning_ok
            or tuning.get('code_id') != request['from_code']
            or tuning.get('config_id') != request['from_config']):
        raise ValueError('Previous code, tuning or configuration changed after arming.')
    if tuning.get('world_size', 1) != 1 or not tuning.get('qualified'):
        raise ValueError('Expected existing qualified one-GPU tuning')
    if not (work / 'runtime-report.json').exists():
        atomic_json(work / 'tuning-1.json', {
            **tuning,
            'code_id': expected_code,
            'config_id': expected_config,
            'qualification_origin': {
                'kind': 'inherited_with_bounded_runtime_selection',
                'from_code': receipt['code_id'],
                'from_config': receipt['config_id'],
                'sha256': request['qualification_sha256'],
            },
        })
    atomic_json(work / 'migration.json', {
        'from_config': receipt['config_id'],
        'to_config': expected_config,
        'from_code': receipt['code_id'],
        'to_code': expected_code,
        'checkpoint_sha256': receipt['sha256'],
    })


def arm(previous_code_arg=None):
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    with exclusive_lock(LOGS / '.ice-path-a-lite-arm.lock'):
        stopped(output)
        ledger = read(STATE)
        if not ledger.get('upgrade'):
            raise ValueError('This package upgrades an existing efficiency or direct-upgrade chain.')
        previous_work = Path(ledger['upgrade']).resolve()
        tuning_path = previous_work / 'tuning-1.json'
        tuning = read(tuning_path)
        receipt = read(output / 'latest.json')
        previous_code = find_previous_code(previous_code_arg, receipt.get('code_id'))
        original_id = source_id(previous_code)
        if (original_id != receipt['code_id'] or tuning['code_id'] != original_id
                or tuning['config_id'] != receipt['config_id']
                or not tuning.get('qualified') or tuning.get('world_size', 1) != 1):
            raise ValueError('The active package, snapshot and one-GPU tuning must match before arming.')
        phase_index = receipt.get('phase_index', 0)
        if (phase_index not in (0, 1) or phase_index >= len(config['phases'])
                or receipt.get('additional_tokens', 0) >= config['additional_tokens']):
            raise ValueError('Boundary handoff requires active progress in foundation or anneal under total budget.')
        _verify_source_order(config, phase_index=phase_index)
        state = status(ledger['job_id'])
        if state not in ('', 'RUNNING', 'PENDING', 'COMPLETING'):
            raise ValueError(f'Job is {state}; inspect it before upgrading.')
        work = ROOT / 'runs/ice-speed' / ('path-a-lite-' + code_identity()[:12])
        if (work / 'request.json').exists():
            raise ValueError(f'Handoff already recorded at {work}; do not arm it twice.')
        source_audit = (previous_work / 'data_audit.json'
                        if (previous_work / 'data_audit.json').is_file()
                        else output / 'data_audit.json')
        revalidate_audit(config, source_audit, work / 'data_audit.json',
                         expected_from_config=receipt['config_id'])
        launcher, stage = previous_launcher(previous_code, previous_work)
        source = launcher.read_text()
        skip_job = ledger['job_id'] if state in ('RUNNING', 'COMPLETING') else ''
        patched = install_hook(source, Path(__file__).resolve(), work, previous_work, skip_job, stage=stage)
        atomic_json(work / 'request.json', {
            'from_config': receipt['config_id'],
            'to_config': config_identity(config),
            'from_code': original_id,
            'to_code': code_identity(),
            'previous_code': str(previous_code),
            'previous_launcher': str(launcher),
            'previous_tuning': str(tuning_path),
            'source_audit': str(source_audit),
            'qualification_sha256': sha256_file(tuning_path),
            'qualification_core': qualification_core(tuning),
            'previous_work': str(previous_work),
            'original_job': ledger['job_id'],
            'original_state': state,
        })
        if state:
            (work / (launcher.stem + '.before.py')).write_text(source)
            temporary = launcher.with_suffix('.py.pathalite.tmp')
            with temporary.open('w') as stream:
                stream.write(patched); stream.flush(); os.fsync(stream.fileno())
            temporary.chmod(launcher.stat().st_mode)
            os.replace(temporary, launcher)
            if state == 'PENDING':
                print(f'Armed before pending job {ledger["job_id"]} starts; that job will run Path A-lite immediately.', flush=True)
            else:
                print(f'Armed after current job {ledger["job_id"]} ({state}). Current training finishes on v4; '
                      'its successor will run Path A-lite.', flush=True)
        else:
            with exclusive_lock(LOGS / '.ice-chain.lock'), exclusive_lock(output / '.train.lock'):
                if read(STATE) != ledger or status(ledger['job_id']):
                    raise ValueError('Chain changed while preparing the upgrade; inspect before retrying.')
                prepare(work)
                atomic_json(STATE, {**ledger, 'upgrade': str(work)})
                job = submit(work)
                atomic_json(STATE, {'job_id': job, 'stage': 'train', 'upgrade': str(work)})
        print(f'Handoff directory: {work}\nPath A-lite: R=[4,6,8] full BPTT, 15B foundation + 4.25B anneal + 0.5B 8K + 0.25B SFT.', flush=True)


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
    env = {
        **os.environ,
        'RD20B_TUNING_PATH': str(work / 'tuning-1.json'),
        'RD20B_MIGRATION_PATH': str(work / 'migration.json'),
        'RD20B_AUDIT_PATH': str(work / 'data_audit.json'),
    }
    command = [
        'srun', '--ntasks=1', '--cpus-per-task', str(cluster['cpus']),
        'bash', '-l', str(UPGRADE / 'speed-job.sh'), '-m', 'training20b.runtime_select',
        '--config', str(CONFIG), '--work', str(work), '--segment-seconds',
        str(max(0, cluster['segment_seconds'] - int(time.monotonic() - started))),
    ]
    print('Path A-lite upgrade: resume full checkpoint, re-select R=[4,6,8] runtime, and continue chain.', flush=True)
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
    parser.add_argument('--previous-code', type=lambda x: Path(x).resolve(), default=None)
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
