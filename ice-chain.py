#!/usr/bin/env python3
"""Run the packaged 20B ICE campaign as a rolling Slurm dependency chain."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from training20b.config import load_config
from training20b.pace.submit import resource_args
from training20b.utils import atomic_json, exclusive_lock

ROOT = Path(__file__).resolve().parent
PACE = ROOT / 'training20b/pace'
CONFIG = ROOT / 'training20b/configs/campaign.json'
RECIPE = ROOT / 'training20b/configs/data_recipe.json'
LOCAL = PACE / 'cluster.local.json'
LOGS = ROOT / 'logs'
STATE = LOGS / 'ice-chain.json'
INTERPRETER = sys.executable


def read_json(path):
    return json.loads(path.read_text())


def choose_stage(config):
    output = Path(config['output_dir'])
    if (output / 'quality_gate_failed.json').exists():
        raise RuntimeError('Training quality gate stopped the chain. Inspect the run and its logs.')
    if (output / 'complete.json').exists():
        if read_json(output / 'complete.json')['additional_tokens'] != config['additional_tokens']:
            raise RuntimeError('Completion marker does not match the requested token budget.')
        return None
    if not (ROOT / 'environment/setup.json').is_file() or not (ROOT / '.venv-ice/bin/python').is_file():
        return 'setup'
    prepared = Path(config['data_root']) / 'complete.json'
    sources = {item['name'] for item in read_json(RECIPE)['sources']}
    if not prepared.exists() or set(read_json(prepared)['sources']) != sources:
        return 'prepare'
    audit = output / 'data_audit.json'
    if not audit.exists() or not read_json(audit)['ok']:
        return 'audit'
    if not (output / 'qualification/tuning.json').exists():
        return 'qualify'
    return 'train'


def submit(cluster, stage, *, after=None, test=False):
    args = resource_args(cluster, gpu=stage in ('qualify', 'train'))
    # Slurm sends the warning to the srun step, where job.sh execs the worker.
    args[args.index('--signal') + 1] = 'USR1@600'
    command = ['sbatch', '--test-only' if test else '--parsable', '--chdir', str(ROOT),
               '--job-name', 'rd20b-chain-' + stage, '--output', str(LOGS / '%x-%j.log'), *args]
    if after:
        command += ['--dependency', f'afterok:{after}', '--kill-on-invalid-dep=yes']
    command += ['--wrap', 'exec ' + shlex.join([INTERPRETER, str(Path(__file__).resolve()), '--worker', stage])]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f'Slurm rejected {stage}: {result.stderr.strip() or result.stdout.strip()}')
    if test:
        return
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected sbatch response: ' + result.stdout)
    atomic_json(STATE, {'job_id': job, 'stage': stage, 'after': after})
    print(f'Queued {stage} as {job}', flush=True)


def launch(args):
    LOGS.mkdir(exist_ok=True)
    with exclusive_lock(LOGS / '.ice-chain.lock'):
        if STATE.exists():
            previous = read_json(STATE)['job_id']
            active = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i'], text=True)
            if previous in active.splitlines():
                raise RuntimeError(f'Chain already active as job {previous}.')
        stage = choose_stage(load_config(CONFIG))
        if stage is None:
            print('Campaign complete. See runs/20b/complete.json.')
            return
        if LOCAL.exists():
            cluster = read_json(LOCAL)
        else:
            cluster = read_json(PACE / 'cluster.example.json')
            cluster.update(cpu_partition='ice-cpu', gpu_partition='ice-gpu', walltime='08:00:00')
        for key in ('cpu_partition', 'gpu_partition', 'gpu_gres', 'account', 'qos', 'python'):
            value = getattr(args, key)
            if value is not None:
                cluster[key] = value
        if args.module:
            cluster['modules'] = args.module
        if args.python is None and not LOCAL.exists() and not args.module:
            cluster['python'] = shutil.which('python3.12') or INTERPRETER
        modules = PACE / 'modules.local.sh'
        lines = ['export TRAIN20B_PYTHON=' + shlex.quote(cluster['python'])]
        lines.extend('module load ' + shlex.quote(module) for module in cluster['modules'])
        modules.write_text('\n'.join(lines) + '\n')
        if stage == 'setup':
            check = 'set -e; source "$1"; "$TRAIN20B_PYTHON" -c "import sys; assert sys.version_info[:2] == (3, 12)"'
            if subprocess.run(['bash', '-lc', check, 'check-python', str(modules)]).returncode:
                raise RuntimeError('Setup needs Python 3.12. Run module spider python, then pass --module with its exact name or --python with the interpreter path.')
        atomic_json(LOCAL, cluster)
        submit(cluster, 'prepare', test=True)
        submit(cluster, 'train', test=True)
        submit(cluster, stage)


def worker(stage):
    job = os.environ['SLURM_JOB_ID']
    cluster = read_json(LOCAL)
    config = load_config(CONFIG)
    output = Path(config['output_dir'])
    progress = {'prepare': Path(config['data_root']) / 'progress.json', 'train': output / 'latest.json'}.get(stage)
    before = progress.read_bytes() if progress is not None and progress.exists() else None
    if stage == 'setup':
        # Surface any compute-node submission restriction in the first job.
        submit(cluster, 'prepare', test=True)
    subprocess.run(['srun', '--ntasks=1', '--cpus-per-task', str(cluster['cpus']),
                    'bash', '-l', str(PACE / 'job.sh'), stage, str(CONFIG), str(ROOT)], check=True)
    with exclusive_lock(LOGS / '.ice-chain.lock'):
        if read_json(STATE)['job_id'] != job:
            raise RuntimeError('The active chain job changed while this worker was running.')
        next_stage = choose_stage(config)
        if next_stage is None:
            print('Campaign complete. See runs/20b/complete.json.', flush=True)
            return
        if stage == next_stage:
            if progress is None or not progress.exists() or progress.read_bytes() == before:
                raise RuntimeError(f'{stage} completed without advancing its saved progress.')
        submit(cluster, next_stage, after=job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('cpu-partition', 'gpu-partition', 'gpu-gres', 'account', 'qos', 'python'):
        parser.add_argument('--' + flag)
    parser.add_argument('--module', action='append')
    parser.add_argument('--worker', choices=['setup', 'prepare', 'audit', 'qualify', 'train'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            worker(args.worker)
        else:
            launch(args)
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
