#!/usr/bin/env python3
"""Colab Pro+ (G4 / H100 / A100) qualification, training, Drive sync, and post-training runner."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import torch

from training20b.audit import audit, revalidate_audit
from training20b.checkpoint import matches_migration
from training20b.config import config_identity, load_config
from training20b.posttrain import run_aopd, run_dpo, run_grpo, run_sft_plus
from training20b.profile import checkpoint_parity, parity, qualify as full_qualify
from training20b.train import train as run_train
from training20b.utils import atomic_json, code_identity


def has_linear_ce():
    return hasattr(torch.nn.functional, 'linear_cross_entropy') and hasattr(torch.nn, 'LinearCrossEntropyOptions')


def recommend_for_vram(vram_gib, *, linear_ce=None, allow_compile=True):
    """Select safe, fast BF16 runtime presets sized for G4 (96G), H100/A100 (80G), or A100 (40G)."""
    if linear_ce is None:
        linear_ce = has_linear_ce()
    backend = 'linear' if linear_ce else 'checkpoint'
    if vram_gib >= 75:
        rec_2k = {
            'micro_batch_size': 4,
            'checkpoint_mode': 'none' if allow_compile else 'core',
            'compile_core': bool(allow_compile),
            'loss_backend': backend,
            'loss_chunk_tokens': 1024,
        }
        rec_8k = {
            'micro_batch_size': 1,
            'checkpoint_mode': 'core',
            'compile_core': False,
            'loss_backend': backend,
            'loss_chunk_tokens': 512,
        }
    else:
        rec_2k = {
            'micro_batch_size': 2,
            'checkpoint_mode': 'core',
            'compile_core': False,
            'loss_backend': backend,
            'loss_chunk_tokens': 1024,
        }
        rec_8k = {
            'micro_batch_size': 1,
            'checkpoint_mode': 'core',
            'compile_core': False,
            'loss_backend': backend,
            'loss_chunk_tokens': 256,
        }
    return {
        'recommendations': {'2048': dict(rec_2k), '8192': rec_8k},
        'foundation_recommendations': {'2048': dict(rec_2k)},
    }


def build_colab_config(base_config_path, *, mode, checkpoint, data_root, tokenizer_path, output_dir):
    raw = json.loads(Path(base_config_path).read_text())
    raw.pop('initial_checkpoint_sha256', None)
    raw['initial_checkpoint'] = str(Path(checkpoint).resolve()) if checkpoint else str(Path(output_dir).resolve() / 'unused.pt')
    raw['data_root'] = str(Path(data_root).resolve())
    raw['tokenizer_path'] = str(Path(tokenizer_path).resolve())
    raw['output_dir'] = str(Path(output_dir).resolve())
    if mode == 'sft-only':
        raw['phases'] = [p for p in raw['phases'] if p['name'] in ('instruction_2k', 'instruction_8k')]
        raw['additional_tokens'] = sum(p['tokens'] for p in raw['phases'])
        raw['eval_every_tokens'] = 50_000_000
        raw['save_every_seconds'] = 900
    elif mode != 'resume-full':
        raise ValueError(f'Unknown mode: {mode}')
    return raw


def _atomic_copy(src, dst, *, skip_unchanged=False):
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        return
    if skip_unchanged and dst.is_file():
        s_stat, d_stat = src.stat(), dst.stat()
        if s_stat.st_size == d_stat.st_size and int(s_stat.st_mtime) == int(d_stat.st_mtime):
            return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    shutil.copystat(src, tmp)
    os.replace(tmp, dst)


def sync_outputs(output_dir, drive_dir):
    """Mirror compact exports, latest full snapshot, and run state to Drive safely."""
    if not drive_dir:
        return
    src_dir, dst_dir = Path(output_dir), Path(drive_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for name in ('latest.json', 'complete.json', 'metrics.jsonl', 'timing.jsonl',
                 'data_audit.json', 'campaign.json', 'quality_gate_failed.json',
                 'sft_plus_metrics.jsonl', 'sft_plus_summary.json',
                 'dpo_metrics.jsonl', 'dpo_summary.json', 'grpo_metrics.jsonl', 'grpo_summary.json',
                 'advantage_aopd_metrics.jsonl', 'advantage_aopd_summary.json',
                 'vanilla_opd_metrics.jsonl', 'vanilla_opd_summary.json',
                 'asymmetric_aopd_metrics.jsonl', 'asymmetric_aopd_summary.json',
                 'rl_opd_metrics.jsonl', 'rl_opd_summary.json'):
        _atomic_copy(src_dir / name, dst_dir / name)

    for pat in ('*.baseline.json', '*.validation.json', '*.retention*.json'):
        for item in src_dir.glob(pat):
            _atomic_copy(item, dst_dir / item.name)

    latest_file = None
    latest_json = src_dir / 'latest.json'
    if latest_json.is_file():
        receipt = json.loads(latest_json.read_text())
        if receipt.get('filename'):
            latest_file = src_dir / receipt['filename']
    if latest_file is None or not latest_file.is_file():
        candidates = sorted(src_dir.glob('step-*.pt'))
        latest_file = candidates[-1] if candidates else None
    if latest_file is not None and latest_file.is_file():
        _atomic_copy(latest_file, dst_dir / latest_file.name, skip_unchanged=True)
        sidecar = latest_file.with_suffix('.pt.json')
        _atomic_copy(sidecar, dst_dir / sidecar.name, skip_unchanged=True)

    exports = src_dir / 'exports'
    if exports.is_dir():
        for pt in sorted(exports.glob('*.pt')):
            _atomic_copy(pt, dst_dir / 'exports' / pt.name, skip_unchanged=True)

    for pt in sorted(src_dir.glob('*_final.pt')) + sorted(src_dir.glob('*_step_*.pt')):
        _atomic_copy(pt, dst_dir / pt.name, skip_unchanged=True)


def cmd_make_config(args):
    cfg = build_colab_config(
        args.base_config,
        mode=args.mode,
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        tokenizer_path=args.tokenizer,
        output_dir=args.output,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2, sort_keys=False) + '\n')
    load_config(out)
    print(f'Wrote Colab config ({args.mode}, {cfg["additional_tokens"]:,} tokens) -> {out}', flush=True)


def cmd_qualify(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Colab qualification requires a BF16-capable CUDA GPU (e.g. G4, H100, or A100)')
    cfg = load_config(args.config)
    if args.full_profile:
        full_qualify(cfg)
        return
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    parity_res = parity(device='cuda', compiled=False)
    ckpt_res = None if args.skip_parity else checkpoint_parity(cfg)
    presets = recommend_for_vram(vram_gib, allow_compile=not args.no_compile)
    tuning_path = Path(args.output) if args.output else Path(cfg['output_dir']) / 'qualification/tuning.json'
    tuning = {
        'qualified': True,
        'world_size': 1,
        'code_id': code_identity(),
        'config_id': config_identity(cfg),
        'torch_version': torch.__version__,
        'gpu': gpu_name,
        'vram_gib': round(vram_gib, 2),
        'parity': parity_res,
        'checkpoint_parity': ckpt_res,
        **presets,
    }
    atomic_json(tuning_path, tuning)
    print(f'Qualified on {gpu_name} ({vram_gib:.1f} GiB) -> {tuning_path}', flush=True)


def _prepare_migration(output_dir, cfg, work_dir):
    latest_path = output_dir / 'latest.json'
    if not latest_path.is_file():
        return None
    receipt = json.loads(latest_path.read_text())
    expected_cfg, expected_code = config_identity(cfg), code_identity()
    if receipt.get('config_id') == expected_cfg and receipt.get('code_id') == expected_code:
        return None
    if receipt.get('config_id') == expected_cfg:
        mig = {
            'config_id': expected_cfg,
            'from_code': receipt.get('code_id'),
            'to_code': expected_code,
            'checkpoint_sha256': receipt['sha256'],
        }
    else:
        mig = {
            'from_config': receipt.get('config_id'),
            'to_config': expected_cfg,
            'from_code': receipt.get('code_id'),
            'to_code': expected_code,
            'checkpoint_sha256': receipt['sha256'],
        }
    if not matches_migration(receipt, expected_cfg, expected_code, mig):
        raise RuntimeError('Failed to build a valid checkpoint migration record')
    mig_path = work_dir / 'migration.json'
    atomic_json(mig_path, mig)
    return mig_path


def _ensure_audit(cfg, output_dir, work_dir, source_audit=None):
    expected_cfg = config_identity(cfg)
    audit_path = output_dir / 'data_audit.json'
    if audit_path.is_file():
        existing = json.loads(audit_path.read_text())
        if existing.get('ok') and existing.get('full_checksums') and existing.get('config_id') == expected_cfg:
            return audit_path
    src = Path(source_audit) if source_audit else audit_path
    if src.is_file():
        try:
            revised_path = work_dir / 'data_audit.json'
            revalidate_audit(cfg, src, revised_path)
            return revised_path
        except Exception as exc:
            print(f'Fast audit revalidation skipped ({exc}); running full shard audit...', flush=True)
    audit(cfg, hashes=True)
    return audit_path


def cmd_train(args):
    cfg = load_config(args.config)
    output_dir = Path(cfg['output_dir'])
    work_dir = output_dir / 'colab_work'
    work_dir.mkdir(parents=True, exist_ok=True)
    audit_path = _ensure_audit(cfg, output_dir, work_dir, source_audit=args.source_audit)
    mig_path = _prepare_migration(output_dir, cfg, work_dir)
    tuning_path = Path(args.tuning) if args.tuning else output_dir / 'qualification/tuning.json'
    if not tuning_path.is_file():
        raise FileNotFoundError(f'Missing {tuning_path}; run `colab_train.py qualify --config {args.config}` first')

    os.environ['RD20B_AUDIT_PATH'] = str(audit_path)
    os.environ['RD20B_TUNING_PATH'] = str(tuning_path)
    if mig_path is not None:
        os.environ['RD20B_MIGRATION_PATH'] = str(mig_path)
    else:
        os.environ.pop('RD20B_MIGRATION_PATH', None)

    try:
        run_train(cfg, segment_seconds=args.segment_seconds)
    finally:
        sync_outputs(output_dir, args.drive_dir)


def cmd_sft_plus(args):
    try:
        run_sft_plus(
            args.checkpoint, args.dataset, args.output,
            tokenizer_path=args.tokenizer, device=args.device, context=args.context,
            lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            depths=tuple(args.depths), depth_weights=tuple(args.depth_weights),
            loop_lora_rank=args.loop_lora_rank, loop_lora_alpha=args.loop_lora_alpha,
            lora_only=args.lora_only, train_halting=not args.no_halting,
            halt_loss_coef=args.halt_loss_coef, learned_init_state=args.learned_init_state,
            kv_share_interval=args.kv_share_interval, neftune_alpha=args.neftune_alpha,
            verify_traces=args.verify_traces, seed=args.seed, save_every=args.save_every,
            max_steps=args.max_steps,
        )
    finally:
        sync_outputs(args.output, args.drive_dir)


def cmd_dpo(args):
    try:
        run_dpo(
            args.checkpoint, args.dataset, args.output,
            tokenizer_path=args.tokenizer, device=args.device, context=args.context,
            beta=args.beta, sft_coef=args.sft_coef, lr=args.lr, epochs=args.epochs,
            batch_size=args.batch_size, depths=tuple(args.depths), seed=args.seed,
            save_every=args.save_every, max_steps=args.max_steps,
        )
    finally:
        sync_outputs(args.output, args.drive_dir)


def cmd_grpo(args):
    try:
        run_grpo(
            args.checkpoint, args.dataset, args.output,
            tokenizer_path=args.tokenizer, device=args.device, context=args.context,
            group_size=args.group_size, kl_coef=args.kl_coef, lr=args.lr,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
            depths=tuple(args.depths), steps=args.steps, dr_grpo=args.dr_grpo,
            kv_cache_type=args.kv_cache_type, seed=args.seed, save_every=args.save_every,
        )
    finally:
        sync_outputs(args.output, args.drive_dir)


def cmd_aopd(args):
    try:
        run_aopd(
            args.checkpoint, args.dataset, args.output,
            tokenizer_path=args.tokenizer, device=args.device, context=args.context,
            mode=args.aopd_mode, teacher_mode=args.teacher_mode, group_size=args.group_size,
            dist_coef=args.dist_coef, fkl_coef=args.fkl_coef, kl_coef=args.kl_coef,
            topk_support=args.topk_support, importance_cap=args.importance_cap,
            lr=args.lr, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_p=args.top_p, student_depths=tuple(args.depths), teacher_depth=args.teacher_depth,
            steps=args.steps, grad_accum_prompts=args.grad_accum_prompts,
            budget_mode=args.budget_mode, kv_cache_type=args.kv_cache_type, seed=args.seed,
            save_every=args.save_every,
        )
    finally:
        sync_outputs(args.output, args.drive_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_cfg = sub.add_parser('make-config', help='Generate a Colab campaign JSON for SFT or full resume.')
    p_cfg.add_argument('--base-config', default='training20b/configs/campaign_path_a_lite.json')
    p_cfg.add_argument('--mode', choices=('sft-only', 'resume-full'), default='sft-only')
    p_cfg.add_argument('--checkpoint', default='', help='Starting exports/*.pt checkpoint (required for sft-only).')
    p_cfg.add_argument('--data-root', required=True)
    p_cfg.add_argument('--tokenizer', required=True)
    p_cfg.add_argument('--output', required=True)
    p_cfg.add_argument('--out', required=True)

    p_qual = sub.add_parser('qualify', help='Verify BF16 CUDA parity and write Colab GPU tuning.json.')
    p_qual.add_argument('--config', required=True)
    p_qual.add_argument('--output', default='')
    p_qual.add_argument('--full-profile', action='store_true')
    p_qual.add_argument('--no-compile', action='store_true')
    p_qual.add_argument('--skip-parity', action='store_true')

    p_train = sub.add_parser('train', help='Audit, migrate if needed, train, and mirror checkpoints to Drive.')
    p_train.add_argument('--config', required=True)
    p_train.add_argument('--tuning', default='')
    p_train.add_argument('--source-audit', default='')
    p_train.add_argument('--segment-seconds', type=int, default=41400)
    p_train.add_argument('--drive-dir', default='')

    for name in ('sft-plus', 'dpo', 'grpo', 'aopd'):
        p = sub.add_parser(name, help=f'Run {name.upper()} post-training and sync outputs to Drive.')
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--dataset', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--tokenizer', default='assets/tokenizer')
        p.add_argument('--device', default='cuda')
        p.add_argument('--context', type=int, default=2048)
        p.add_argument('--lr', type=float, default=1e-5 if name == 'sft-plus' else 5e-7)
        p.add_argument('--depths', type=int, nargs='+', default=[4, 8] if name == 'aopd' else ([4, 6, 8] if name != 'grpo' else [6, 8]))
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--save-every', type=int, default=200 if name == 'sft-plus' else 100 if name == 'dpo' else 50)
        p.add_argument('--drive-dir', default='')
        if name == 'sft-plus':
            p.add_argument('--epochs', type=int, default=1)
            p.add_argument('--batch-size', type=int, default=8)
            p.add_argument('--depth-weights', type=float, nargs='+', default=[0.2, 0.3, 0.5])
            p.add_argument('--loop-lora-rank', type=int, default=16)
            p.add_argument('--loop-lora-alpha', type=float, default=32.0)
            p.add_argument('--lora-only', action='store_true')
            p.add_argument('--no-halting', action='store_true')
            p.add_argument('--halt-loss-coef', type=float, default=0.1)
            p.add_argument('--learned-init-state', choices=('learned', 'hybrid'), default=None)
            p.add_argument('--kv-share-interval', type=int, default=1)
            p.add_argument('--neftune-alpha', type=float, default=5.0)
            p.add_argument('--verify-traces', action='store_true')
            p.add_argument('--max-steps', type=int)
        elif name == 'dpo':
            p.add_argument('--beta', type=float, default=0.1)
            p.add_argument('--sft-coef', type=float, default=0.1)
            p.add_argument('--epochs', type=int, default=1)
            p.add_argument('--batch-size', type=int, default=8)
            p.add_argument('--max-steps', type=int)
        elif name == 'grpo':
            p.add_argument('--group-size', type=int, default=4)
            p.add_argument('--kl-coef', type=float, default=0.0)
            p.add_argument('--max-new-tokens', type=int, default=384)
            p.add_argument('--temperature', type=float, default=1.0)
            p.add_argument('--top-p', type=float, default=1.0)
            p.add_argument('--steps', type=int, default=100)
            p.add_argument('--dr-grpo', action='store_true')
            p.add_argument('--kv-cache-type', choices=('bf16', 'int8'), default='bf16')
        else:
            p.add_argument('--aopd-mode', choices=('vanilla_opd', 'asymmetric_aopd', 'advantage_aopd', 'rl_opd'), default='advantage_aopd')
            p.add_argument('--teacher-mode', choices=('current', 'frozen'), default='current')
            p.add_argument('--group-size', type=int, default=4)
            p.add_argument('--dist-coef', type=float, default=0.5)
            p.add_argument('--fkl-coef', type=float, default=1.0)
            p.add_argument('--kl-coef', type=float, default=0.0)
            p.add_argument('--topk-support', type=int, default=32)
            p.add_argument('--importance-cap', type=float, default=4.0)
            p.add_argument('--teacher-depth', type=int, default=8)
            p.add_argument('--max-new-tokens', type=int, default=384)
            p.add_argument('--temperature', type=float, default=1.0)
            p.add_argument('--top-p', type=float, default=1.0)
            p.add_argument('--steps', type=int, default=100)
            p.add_argument('--grad-accum-prompts', type=int, default=4)
            p.add_argument('--budget-mode', choices=('updates', 'groups'), default='updates')
            p.add_argument('--kv-cache-type', choices=('bf16', 'int8'), default='bf16')

    args = parser.parse_args()
    handlers = {
        'make-config': cmd_make_config,
        'qualify': cmd_qualify,
        'train': cmd_train,
        'sft-plus': cmd_sft_plus,
        'dpo': cmd_dpo,
        'grpo': cmd_grpo,
        'aopd': cmd_aopd,
    }
    try:
        handlers[args.cmd](args)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f'Error: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
