#!/usr/bin/env python3
"""Benchmark 850M-Looped H100 training throughput & MFU across 5 progressive optimization stages.

Stages (identical 850M-Looped architecture, synthetic token batch, full forward+backward+AdamW):
  0. Eager BF16 + checkpoint_mode='core'   (original pre-selector baseline)
  1. Eager BF16 + checkpoint_mode='none'   (runtime-selected BF16 eager baseline)
  2. + Fused Triton (SandwichNorm + AddRMSNorm + SwiGLU + Fused Linear CE)
  3. + torch.compile (compiled recurrent core + Triton + Fused Linear CE)
  4. + Hopper FP8 GEMMs + torch.compile    (torchao float8 or native torch._scaled_mm)

Prints loss parity vs Stage 0, grad norm, tok/s, TFLOP/s, causal & PaLM MFU (SXM5 989T / PCIe 756T),
peak CUDA memory, and projected wall hours for 20B tokens.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training20b.fp8 import fp8_hardware_supported
from training20b.model import TrainingModel, attention_context, make_optimizer
from training20b.reference.config import ModelConfig
from training20b.triton_kernels import triton_available


def _config_850m(smoke: bool = False) -> ModelConfig:
    if smoke:
        return ModelConfig(
            vocab_size=256, d_model=64, d_ff=128, n_heads=4, n_kv_heads=2,
            prelude_layers=1, core_layers=2, coda_layers=1, block_size=64,
            mean_recurrence=2, tbptt_steps=4, dropout=0.0, qk_bias=True,
            tie_embeddings=True, architecture='recurrent', injection_type='concat',
        )
    return ModelConfig(
        vocab_size=49152, d_model=2816, d_ff=7936, n_heads=44, n_kv_heads=11,
        prelude_layers=2, core_layers=4, coda_layers=2, block_size=2048,
        mean_recurrence=6, tbptt_steps=8, dropout=0.0, qk_bias=True,
        tie_embeddings=True, architecture='recurrent', injection_type='concat',
    )


def _flops_per_token(cfg: ModelConfig, depth: int, seq_len: int) -> tuple[float, float, float]:
    d = cfg.d_model
    d_ff = cfg.d_ff
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    block_mat = d * (q_dim + 2 * kv_dim) + d * d + d * (2 * d_ff) + d_ff * d
    adapter = (2 * d) * d
    emb = cfg.vocab_size * d
    l_eff = cfg.prelude_layers + depth * cfg.core_layers + cfg.coda_layers
    n_eff = l_eff * block_mat + depth * adapter + emb
    flops_causal = 6.0 * n_eff + 6.0 * l_eff * d * seq_len
    flops_palm = 6.0 * n_eff + 12.0 * l_eff * d * seq_len
    return n_eff, flops_causal, flops_palm


def _bench_stage(
    name: str,
    cfg: ModelConfig,
    *,
    dev: torch.device,
    depth: int,
    micro_batch: int,
    seq_len: int,
    warmup: int,
    iters: int,
    checkpoint_mode: str,
    use_triton: bool,
    use_fp8: bool,
    fp8_backend: str,
    fp8_recipe: str,
    compile_core: bool,
    fused_ce: bool,
    ref_loss: float | None,
) -> dict:
    torch.manual_seed(42)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(42)
        torch.cuda.reset_peak_memory_stats()

    model = TrainingModel(cfg, initialize=True).to(dev)
    model.set_rope(seq_len, 1.0, original_context=seq_len)
    model.config.tbptt_steps = max(cfg.tbptt_steps, depth)

    if use_triton or use_fp8 or compile_core or fused_ce:
        rt = model.enable_fast_training(
            use_triton=use_triton,
            use_fp8=use_fp8,
            fp8_backend=fp8_backend,
            fp8_recipe=fp8_recipe,
            checkpoint_mode=checkpoint_mode,
            compile_core=compile_core,
            fused_ce=fused_ce,
        )
    else:
        model.configure_runtime(checkpoint_mode=checkpoint_mode, compile_core=False)
        model.loss_backend = 'checkpoint'
        rt = {'triton_cuda_active': False, 'fp8': 'off', 'checkpoint_mode': checkpoint_mode, 'compile_core': False, 'loss_backend': 'checkpoint'}

    opt = make_optimizer(model, lr=1e-4, weight_decay=0.1)
    gen = torch.Generator(device='cpu').manual_seed(1234)
    tokens = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len + 1), generator=gen).to(dev)
    inp = tokens[:, :-1].contiguous()
    tgt = tokens[:, 1:].contiguous()
    n_toks = micro_batch * seq_len

    # Fixed initial state for exact apples-to-apples loss parity check on step 0
    s_gen = torch.Generator(device='cpu').manual_seed(999)
    init_state = model.initialize_state(
        torch.empty((micro_batch, seq_len, cfg.d_model), dtype=torch.float32), generator=s_gen
    ).to(device=dev, dtype=model.embedding.weight.dtype)

    model.train()
    first_loss = None
    first_gnorm = None

    def _one_step():
        opt.zero_grad(set_to_none=True)
        with attention_context(dev):
            with (torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else torch.enable_grad()):
                loss = model.loss_sum(inp, tgt, depth=depth, chunk_tokens=1024, initial_state=init_state) / n_toks
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True).item())
        opt.step()
        return float(loss.detach().item()), gnorm

    for i in range(warmup):
        l_val, g_val = _one_step()
        if i == 0:
            first_loss, first_gnorm = l_val, g_val

    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _one_step()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    tps = (iters * n_toks) / max(elapsed, 1e-9)
    n_eff, flops_causal, flops_palm = _flops_per_token(cfg, depth, seq_len)
    tflops_causal = (flops_causal * tps) / 1e12
    tflops_palm = (flops_palm * tps) / 1e12
    peak_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == 'cuda' else 0.0

    res = {
        'stage': name,
        'depth': depth,
        'runtime': rt,
        'tokens_per_sec': round(tps, 1),
        'tflops_causal': round(tflops_causal, 1),
        'mfu_sxm5_causal_pct': round(100.0 * tflops_causal / 989.0, 2),
        'mfu_sxm5_palm_pct': round(100.0 * tflops_palm / 989.0, 2),
        'mfu_pcie_causal_pct': round(100.0 * tflops_causal / 756.0, 2),
        'peak_cuda_gib': round(peak_gib, 2),
        'step0_loss': round(first_loss, 5),
        'loss_diff_vs_stage0': round(abs(first_loss - ref_loss), 5) if ref_loss is not None else 0.0,
        'step0_grad_norm': round(first_gnorm, 4),
        'hours_for_20b': round((20e9 / max(tps, 1.0)) / 3600.0, 1),
    }

    del model, opt, tokens, inp, tgt, init_state
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depths', type=int, nargs='+', default=[4, 8])
    parser.add_argument('--micro-batch', type=int, default=8)
    parser.add_argument('--seq-len', type=int, default=2048)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--iters', type=int, default=10)
    parser.add_argument('--fp8-backend', choices=('auto', 'torchao', 'native'), default='auto')
    parser.add_argument('--fp8-recipe', choices=('tensorwise', 'rowwise'), default='tensorwise')
    parser.add_argument('--smoke', action='store_true', help='Tiny CPU/GPU smoke check')
    parser.add_argument('--output', default=None, help='Optional JSON output path')
    args = parser.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = _config_850m(smoke=args.smoke)
    if args.smoke:
        args.depths = [2]
        args.micro_batch = 2
        args.seq_len = 32
        args.warmup = 1
        args.iters = 2

    gpu_name = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'
    print(f'[bench] Device: {gpu_name} | torch={torch.__version__} | triton={triton_available()} | fp8_hw={fp8_hardware_supported(dev)}', flush=True)

    stages = [
        ('0. Eager BF16 (ckpt=core)',          dict(checkpoint_mode='core', use_triton=False, use_fp8=False, compile_core=False, fused_ce=False)),
        ('1. Eager BF16 (ckpt=none)',          dict(checkpoint_mode='none', use_triton=False, use_fp8=False, compile_core=False, fused_ce=False)),
        ('2. + Fused Triton + Fused CE',       dict(checkpoint_mode='none', use_triton=True,  use_fp8=False, compile_core=False, fused_ce=True)),
        ('3. + torch.compile (Inductor BF16)', dict(checkpoint_mode='none', use_triton=False, use_fp8=False, compile_core=True,  fused_ce=True)),
    ]
    if fp8_hardware_supported(dev) or args.smoke:
        stages.append(('4. + Hopper FP8 + Fused Triton',  dict(checkpoint_mode='none', use_triton=True,  use_fp8=True, compile_core=False, fused_ce=True)))
        stages.append(('5. + Hopper FP8 + torch.compile', dict(checkpoint_mode='none', use_triton=False, use_fp8=True, compile_core=True,  fused_ce=True)))

    all_results = []
    for depth in args.depths:
        print(f'\n### 850M-Looped H100 MFU Benchmark (R={depth}, B={args.micro_batch}, T={args.seq_len})', flush=True)
        print('| Stage | tok/s | TFLOP/s | SXM5 MFU (Causal / PaLM) | PCIe MFU | Peak VRAM | Step0 Loss (Δ) | 20B Hrs |')
        print('| :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |')
        ref_loss = None
        for label, kw in stages:
            try:
                r = _bench_stage(
                    label, cfg, dev=dev, depth=depth,
                    micro_batch=args.micro_batch, seq_len=args.seq_len,
                    warmup=args.warmup, iters=args.iters,
                    fp8_backend=args.fp8_backend, fp8_recipe=args.fp8_recipe,
                    ref_loss=ref_loss, **kw,
                )
                if ref_loss is None:
                    ref_loss = r['step0_loss']
                all_results.append(r)
                print(
                    f"| {label} | **{r['tokens_per_sec']:,.0f}** | {r['tflops_causal']:.1f} | "
                    f"**{r['mfu_sxm5_causal_pct']:.1f}%** / {r['mfu_sxm5_palm_pct']:.1f}% | "
                    f"{r['mfu_pcie_causal_pct']:.1f}% | {r['peak_cuda_gib']:.1f} GB | "
                    f"{r['step0_loss']:.4f} ({r['loss_diff_vs_stage0']:.4f}) | {r['hours_for_20b']:.1f}h |",
                    flush=True,
                )
            except Exception as exc:
                print(f'| {label} | ERROR: {exc} | - | - | - | - | - | - |', flush=True)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({'gpu': gpu_name, 'results': all_results}, indent=2) + '\n')
        print(f'\nSaved benchmark JSON -> {out_path}')


if __name__ == '__main__':
    main()
