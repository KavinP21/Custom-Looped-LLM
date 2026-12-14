#!/usr/bin/env python3
"""PACE ICE Slurm submitter and resumable runner for SFT+ -> RPO-DPO -> Dr. GRPO post-training."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from training20b.pace.submit import resource_args


def find_cluster_config(root: Path, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f'Cluster config not found: {p}')
        return p
    for cand in (
        root / 'training20b/pace/cluster.local.json',
        root.parent / 'training20b/pace/cluster.local.json',
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        'Could not find training20b/pace/cluster.local.json. '
        'Run from your ICE workspace root or pass --cluster-config.'
    )


def find_base_checkpoint(workspace: Path, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f'Checkpoint not found: {p}')
        return p
    exports = workspace / 'runs/20b/exports'
    for name in ('instruction_8k.pt', 'instruction_2k.pt', 'context_8k.pt', 'anneal.pt'):
        cand = exports / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f'No exported checkpoint found in {exports}. Wait for pre-training to finish or pass --checkpoint.'
    )


def build_sbatch_command(
    *,
    mode: str,
    cluster: dict,
    workspace: Path,
    kit_dir: Path,
    after: str | None = None,
    checkpoint: str | None = None,
    data_dir: str = 'data/posttrain',
    output_dir: str = 'runs/posttrain',
    grpo_steps: int = 400,
) -> list[str]:
    gpu = (mode == 'train')
    job_name = 'rd20b-posttrain' if gpu else 'rd20b-posttrain-data'
    cmd = [
        'sbatch', '--parsable',
        '--chdir', str(workspace),
        '--job-name', job_name,
        '--output', str(workspace / 'logs/%x-%j.log'),
        *resource_args(cluster, gpu),
    ]
    if after:
        if not str(after).isdigit():
            raise ValueError(f'--after must be a numeric Slurm job ID, got {after!r}')
        cmd += ['--dependency', f'afterok:{after}', '--kill-on-invalid-dep', 'yes']
    cmd += [
        str(kit_dir / 'ice_posttrain_job.sh'),
        mode,
        str(workspace),
        str(kit_dir),
        data_dir,
        output_dir,
        checkpoint or '',
        str(grpo_steps),
    ]
    return cmd


def submit_job(args, mode: str) -> str:
    workspace = Path(args.workspace).resolve()
    kit_dir = Path(__file__).resolve().parent
    cluster_path = find_cluster_config(workspace, args.cluster_config)
    cluster = json.loads(cluster_path.read_text())
    (workspace / 'logs').mkdir(parents=True, exist_ok=True)

    cmd = build_sbatch_command(
        mode=mode,
        cluster=cluster,
        workspace=workspace,
        kit_dir=kit_dir,
        after=args.after,
        checkpoint=getattr(args, 'checkpoint', None),
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        grpo_steps=getattr(args, 'grpo_steps', 400),
    )
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 'DRY_RUN_1'
    res = subprocess.run(cmd, text=True, capture_output=True, check=True)
    job_id = res.stdout.strip().split(';')[0]
    if not job_id.isdigit():
        raise RuntimeError(f'Unexpected sbatch output: {res.stdout!r}')
    print(f'Submitted {mode} job: {job_id}', flush=True)
    return job_id


def _run_stage(cmd: list[str], env: dict[str, str], label: str) -> None:
    print(f'\n========== [{label}] ==========\n' + shlex.join(cmd) + '\n', flush=True)
    subprocess.run(cmd, env=env, check=True)


def run_all_stages(args) -> None:
    workspace = Path(args.workspace).resolve()
    kit_dir = Path(__file__).resolve().parent
    py = sys.executable
    data_dir = (workspace / args.data_dir) if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    out_dir = (workspace / args.output_dir) if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    tok_dir = workspace / 'assets/tokenizer'

    sft_data = data_dir / 'distilled_sft.jsonl'
    dpo_data = data_dir / 'dpo_pairs.jsonl'
    grpo_data = data_dir / 'verifiable_prompts.jsonl'
    for p in (sft_data, dpo_data, grpo_data):
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f'Missing or empty post-training dataset: {p}. Run submit-data first.')

    base_ckpt = find_base_checkpoint(workspace, args.checkpoint or None)
    print(f'[posttrain] Base checkpoint: {base_ckpt}', flush=True)
    print(f'[posttrain] Datasets dir:    {data_dir}', flush=True)
    print(f'[posttrain] Output dir:      {out_dir}', flush=True)

    env = os.environ.copy()
    env['PYTHONPATH'] = f'{kit_dir}:{env.get("PYTHONPATH", "")}'.rstrip(':')
    colab_cli = str(kit_dir / 'colab_train.py')

    # Stage 1: SFT+ (Per-loop LoRA + multi-depth R=4/6/8 + HaltingGate + kv_share_interval=2 + NEFTune)
    sft_out = out_dir / 'sft_plus'
    sft_final = sft_out / 'sft_plus_final.pt'
    if sft_final.is_file():
        print(f'[Stage 1/3 SFT+] Already complete: {sft_final} — skipping.', flush=True)
    else:
        _run_stage([
            py, colab_cli, 'sft-plus',
            '--checkpoint', str(base_ckpt),
            '--dataset', str(sft_data),
            '--output', str(sft_out),
            '--tokenizer', str(tok_dir),
            '--context', '2048',
            '--loop-lora-rank', '16',
            '--depths', '4', '6', '8',
            '--depth-weights', '0.2', '0.3', '0.5',
            '--kv-share-interval', '2',
            '--neftune-alpha', '5.0',
            '--verify-traces',
            '--batch-size', '8',
            '--epochs', '1',
            '--lr', '1e-5',
            '--save-every', '200',
        ], env, 'Stage 1/3: SFT+ (Loop-LoRA + HaltingGate + KV-Share)')

    # Stage 2: RPO-Anchored DPO
    dpo_out = out_dir / 'dpo'
    dpo_final = dpo_out / 'dpo_final.pt'
    if dpo_final.is_file():
        print(f'[Stage 2/3 RPO-DPO] Already complete: {dpo_final} — skipping.', flush=True)
    else:
        _run_stage([
            py, colab_cli, 'dpo',
            '--checkpoint', str(sft_final),
            '--dataset', str(dpo_data),
            '--output', str(dpo_out),
            '--tokenizer', str(tok_dir),
            '--context', '2048',
            '--beta', '0.1',
            '--sft-coef', '0.1',
            '--batch-size', '8',
            '--epochs', '1',
            '--lr', '5e-7',
            '--save-every', '100',
        ], env, 'Stage 2/3: RPO-DPO (Preference & Safety Alignment)')

    # Stage 3: Batched Verifiable Dr. GRPO / RLVR
    grpo_out = out_dir / 'grpo'
    grpo_final = grpo_out / 'grpo_final.pt'
    if grpo_final.is_file():
        print(f'[Stage 3/3 Dr. GRPO] Already complete: {grpo_final} — skipping.', flush=True)
    else:
        _run_stage([
            py, colab_cli, 'grpo',
            '--checkpoint', str(dpo_final),
            '--dataset', str(grpo_data),
            '--output', str(grpo_out),
            '--tokenizer', str(tok_dir),
            '--context', '2048',
            '--group-size', '8',
            '--steps', str(args.grpo_steps),
            '--dr-grpo',
            '--kv-cache-type', 'int8',
            '--lr', '5e-7',
            '--save-every', '50',
        ], env, 'Stage 3/3: Batched Verifiable Dr. GRPO (Math + Code + Constraints)')

    print(f'\n[DONE] Final post-trained model ready at: {grpo_final}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    for name in ('submit-data', 'submit-train'):
        sp = sub.add_parser(name)
        sp.add_argument('--workspace', default='.', help='ICE workspace root (contains runs/, assets/, .venv-ice/)')
        sp.add_argument('--cluster-config', default=None, help='Path to cluster.local.json (auto-detected by default)')
        sp.add_argument('--data-dir', default='data/posttrain')
        sp.add_argument('--output-dir', default='runs/posttrain')
        sp.add_argument('--after', default=None, help='Optional Slurm job ID to wait for (afterok)')
        sp.add_argument('--dry-run', action='store_true')
        if name == 'submit-train':
            sp.add_argument('--checkpoint', default=None, help='Override starting checkpoint (default: runs/20b/exports/instruction_8k.pt)')
            sp.add_argument('--grpo-steps', type=int, default=400)

    rp = sub.add_parser('run-all')
    rp.add_argument('--workspace', default='.')
    rp.add_argument('--data-dir', default='data/posttrain')
    rp.add_argument('--output-dir', default='runs/posttrain')
    rp.add_argument('--checkpoint', default=None)
    rp.add_argument('--grpo-steps', type=int, default=400)

    args = p.parse_args()
    if args.cmd == 'submit-data':
        submit_job(args, 'data')
    elif args.cmd == 'submit-train':
        submit_job(args, 'train')
    elif args.cmd == 'run-all':
        run_all_stages(args)


if __name__ == '__main__':
    main()
