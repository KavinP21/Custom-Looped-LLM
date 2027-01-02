"""Hopper / Blackwell FP8 dynamic linear training for 850M-Looped.

Supports two backends with 100% checkpoint state_dict compatibility:
  1. `torchao` (preferred if installed): official `torchao.float8.convert_to_float8_training`
     (tensorwise / rowwise dynamic FP8 recipe compatible with torch.compile).
  2. `native` (zero external dependencies): PyTorch native `torch._scaled_mm` FP8Linear
     using E4M3FN for activations & weights and E5M2 for backward grad_output.

Embeddings, tied LM head, norms, and HaltingGate are intentionally kept in BF16/FP32.
All 850M-Looped transformer projections (2816, 4224, 5632, 7936, 15872) are exact
multiples of 64, satisfying Hopper FP8 Tensor Core 16-byte alignment with zero padding.
"""
from __future__ import annotations

import torch
from torch import nn

_E4M3_MAX = 448.0
_E5M2_MAX = 57344.0


def fp8_hardware_supported(device: torch.device | str | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device('cuda')
    if dev.type != 'cuda':
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (major, minor) >= (8, 9) and hasattr(torch, '_scaled_mm')


def _quantize_fp8(x: torch.Tensor, fp8_dtype: torch.dtype, max_val: float) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().amax().float().clamp(min=1e-12)
    scale = amax / max_val
    inv_scale = 1.0 / scale
    q = (x.float() * inv_scale).clamp(-max_val, max_val).to(fp8_dtype)
    return q, scale.to(torch.float32)


class _NativeFP8MatmulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        m, k = x_2d.shape
        n = weight.shape[0]
        if (m % 16) != 0 or (k % 16) != 0 or (n % 16) != 0 or not x_2d.is_cuda:
            out = torch.nn.functional.linear(x, weight, bias)
            ctx.used_fp8 = False
            ctx.save_for_backward(x, weight)
            ctx.has_bias = bias is not None
            return out

        x_q, sx = _quantize_fp8(x_2d, torch.float8_e4m3fn, _E4M3_MAX)
        w_q, sw = _quantize_fp8(weight.contiguous(), torch.float8_e4m3fn, _E4M3_MAX)
        # torch._scaled_mm expects A row-major [M, K] and B col-major [K, N] (i.e. [N, K].t()).
        y = torch._scaled_mm(
            x_q, w_q.t(),
            scale_a=sx, scale_b=sw,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        if bias is not None:
            y = y + bias.to(y.dtype)
        ctx.used_fp8 = True
        ctx.save_for_backward(x_2d, weight)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        return y.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_saved, weight = ctx.saved_tensors
        if not ctx.used_fp8:
            orig_shape = x_saved.shape
            dy_2d = grad_output.contiguous().view(-1, weight.shape[0])
            x_2d = x_saved.contiguous().view(-1, orig_shape[-1])
            dx = (dy_2d @ weight.to(dy_2d.dtype)).view(orig_shape).to(x_saved.dtype)
            dw = (dy_2d.t() @ x_2d.to(dy_2d.dtype)).to(weight.dtype)
            db = dy_2d.sum(dim=0) if ctx.has_bias else None
            return dx, dw, db

        m, k = x_saved.shape
        n = weight.shape[0]
        dy_2d = grad_output.contiguous().view(m, n)

        # dX = dY [M, N] @ W [N, K]
        dy_q, sdy = _quantize_fp8(dy_2d, torch.float8_e5m2, _E5M2_MAX)
        wt_q, sw = _quantize_fp8(weight.t().contiguous(), torch.float8_e4m3fn, _E4M3_MAX)
        dx = torch._scaled_mm(
            dy_q, wt_q.t(),
            scale_a=sdy, scale_b=sw,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        ).view(ctx.orig_shape).to(x_saved.dtype)

        # dW = dY^T [N, M] @ X [M, K] -> B col-major [M, K] is X^T [K, M] contiguous then .t()
        dyt_q, sdyt = _quantize_fp8(dy_2d.t().contiguous(), torch.float8_e5m2, _E5M2_MAX)
        xt_q, sx = _quantize_fp8(x_saved.t().contiguous(), torch.float8_e4m3fn, _E4M3_MAX)
        dw = torch._scaled_mm(
            dyt_q, xt_q.t(),
            scale_a=sdyt, scale_b=sx,
            out_dtype=torch.float32,
            use_fast_accum=False,
        ).to(weight.dtype)

        db = dy_2d.float().sum(dim=0) if ctx.has_bias else None
        return dx, dw, db


class FP8Linear(nn.Module):
    """Drop-in replacement for nn.Linear preserving exact state_dict parameter names."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _NativeFP8MatmulFn.apply(x, self.weight, self.bias)


def _should_convert_linear(fqn: str, mod: nn.Module) -> bool:
    if not isinstance(mod, nn.Linear):
        return False
    if fqn in ('lm_head', 'embedding') or 'lm_head' in fqn or 'halting_gate' in fqn or 'loop_adapters' in fqn:
        return False
    return (mod.in_features % 16) == 0 and (mod.out_features % 16) == 0


def convert_model_to_fp8(model: nn.Module, *, backend: str = 'auto', recipe: str = 'tensorwise') -> str:
    """Convert eligible transformer Linear layers to Hopper FP8 training in-place.

    Returns the active backend name ('torchao' or 'native').
    """
    if backend not in ('auto', 'torchao', 'native'):
        raise ValueError(f'Unknown FP8 backend: {backend}')

    if backend in ('auto', 'torchao'):
        try:
            from torchao.float8 import Float8LinearConfig, convert_to_float8_training
            cfg = Float8LinearConfig.from_recipe_name(recipe)
            convert_to_float8_training(
                model,
                config=cfg,
                module_filter_fn=lambda mod, fqn: _should_convert_linear(fqn, mod),
            )
            return f'torchao:{recipe}'
        except Exception:
            if backend == 'torchao':
                raise

    replaced = 0
    for fqn, mod in list(model.named_modules()):
        if not _should_convert_linear(fqn, mod):
            continue
        parent_name, _, attr = fqn.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, FP8Linear(mod))
        replaced += 1
    if replaced == 0:
        raise RuntimeError('No eligible Linear layers found for FP8 conversion')
    return f'native:{replaced}_layers'
