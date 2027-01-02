"""Fused Triton kernels for 850M-Looped SandwichBlock training (forward + backward).

Eliminates intermediate HBM round-trips in eager PyTorch for:
  1. RMSNorm (single-pass SRAM/register forward + backward)
  2. Fused Residual Add + RMSNorm (the 2x/block SandwichBlock hot path)
  3. Fused SwiGLU over packed gate_up [B, T, 2*d_ff] -> [B, T, d_ff]
  4. Fused Linear Cross-Entropy (Liger-Kernel or native PyTorch linear_cross_entropy)

All functions fall back transparently to exact PyTorch math on CPU/MPS or when
Triton is not installed, so CPU unit tests run identically everywhere.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss as _LigerFLCE
    _HAS_LIGER = True
except Exception:
    _LigerFLCE = None
    _HAS_LIGER = False


def triton_available() -> bool:
    return bool(_HAS_TRITON and torch.cuda.is_available())


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if _HAS_TRITON:
    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, Rstd_ptr,
        stride_x_row, stride_y_row,
        N, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(Rstd_ptr + row, rstd)
        y = (x * rstd) * w
        tl.store(Y_ptr + row * stride_y_row + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        X_ptr, W_ptr, DY_ptr, Rstd_ptr, DX_ptr, DW_partial_ptr,
        stride_x_row, stride_dy_row, stride_dx_row,
        M, N,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        for row in range(pid, M, num_progs):
            x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd_ptr + row).to(tl.float32)
            x_norm = x * rstd
            dw_acc += dy * x_norm
            dy_w = dy * w
            dot = tl.sum(dy_w * x_norm, axis=0) / N
            dx = (dy_w - x_norm * dot) * rstd
            tl.store(DX_ptr + row * stride_dx_row + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

        tl.store(DW_partial_ptr + pid * N + cols, dw_acc, mask=mask)

    @triton.jit
    def _add_rms_norm_fwd_kernel(
        X_ptr, Res_ptr, W_ptr, Y_ptr, H_ptr, Rstd_ptr,
        stride_x_row, stride_res_row, stride_y_row, stride_h_row,
        N, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(Res_ptr + row * stride_res_row + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + res
        tl.store(H_ptr + row * stride_h_row + cols, h.to(H_ptr.dtype.element_ty), mask=mask)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(h * h, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(Rstd_ptr + row, rstd)
        y = (h * rstd) * w
        tl.store(Y_ptr + row * stride_y_row + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(
        GU_ptr, Out_ptr,
        stride_gu_row, stride_out_row,
        D,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < D
        base = GU_ptr + row * stride_gu_row
        g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(Out_ptr + row * stride_out_row + cols, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        GU_ptr, DOut_ptr, DGU_ptr,
        stride_gu_row, stride_dout_row, stride_dgu_row,
        D,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < D
        base = GU_ptr + row * stride_gu_row
        g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(DOut_ptr + row * stride_dout_row + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dout * silu_g
        dg = dout * u * sig * (1.0 + g * (1.0 - sig))
        d_base = DGU_ptr + row * stride_dgu_row
        tl.store(d_base + cols, dg.to(DGU_ptr.dtype.element_ty), mask=mask)
        tl.store(d_base + D + cols, du.to(DGU_ptr.dtype.element_ty), mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        m, n = x_2d.shape
        block_size = _next_power_of_2(n)
        y = torch.empty_like(x_2d)
        rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
        num_warps = 8 if block_size >= 2048 else 4
        _rms_norm_fwd_kernel[(m,)](
            x_2d, weight, y, rstd,
            x_2d.stride(0), y.stride(0),
            n, float(eps),
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        m, n = x_2d.shape
        dy_2d = dy.contiguous().view(m, n)
        dx = torch.empty_like(x_2d)
        num_progs = min(m, 256)
        dw_partial = torch.empty((num_progs, n), device=x_2d.device, dtype=torch.float32)
        _rms_norm_bwd_kernel[(num_progs,)](
            x_2d, weight, dy_2d, rstd, dx, dw_partial,
            x_2d.stride(0), dy_2d.stride(0), dx.stride(0),
            m, n,
            BLOCK_SIZE=ctx.block_size, num_warps=ctx.num_warps,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), dw, None


class _TritonAddRMSNormFn(torch.autograd.Function):
    """Fuses y = RMSNorm(x + residual, weight, eps) in one forward kernel + one backward kernel."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = torch.promote_types(x.dtype, residual.dtype)
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        r_2d = residual.contiguous().view(-1, orig_shape[-1])
        m, n = x_2d.shape
        block_size = _next_power_of_2(n)
        y = torch.empty((m, n), device=x.device, dtype=out_dtype)
        h = torch.empty((m, n), device=x.device, dtype=out_dtype)
        rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
        num_warps = 8 if block_size >= 2048 else 4
        _add_rms_norm_fwd_kernel[(m,)](
            x_2d, r_2d, weight, y, h, rstd,
            x_2d.stride(0), r_2d.stride(0), y.stride(0), h.stride(0),
            n, float(eps),
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
        ctx.save_for_backward(h, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.r_dtype = residual.dtype
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h_2d, weight, rstd = ctx.saved_tensors
        m, n = h_2d.shape
        dy_2d = dy.contiguous().view(m, n)
        dh = torch.empty_like(h_2d)
        num_progs = min(m, 256)
        dw_partial = torch.empty((num_progs, n), device=h_2d.device, dtype=torch.float32)
        _rms_norm_bwd_kernel[(num_progs,)](
            h_2d, weight, dy_2d, rstd, dh, dw_partial,
            h_2d.stride(0), dy_2d.stride(0), dh.stride(0),
            m, n,
            BLOCK_SIZE=ctx.block_size, num_warps=ctx.num_warps,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        dh_out = dh.view(ctx.orig_shape)
        return dh_out.to(ctx.x_dtype), dh_out.to(ctx.r_dtype), dw, None


class _TritonSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        d = orig_shape[-1] // 2
        gu_2d = gate_up.contiguous().view(-1, 2 * d)
        m = gu_2d.shape[0]
        out = torch.empty((m, d), device=gate_up.device, dtype=gate_up.dtype)
        block_size = 1024
        grid = (m, triton.cdiv(d, block_size))
        _swiglu_fwd_kernel[grid](
            gu_2d, out, gu_2d.stride(0), out.stride(0), d,
            BLOCK_SIZE=block_size, num_warps=4,
        )
        ctx.save_for_backward(gu_2d)
        ctx.orig_shape = orig_shape
        ctx.d = d
        return out.view(*orig_shape[:-1], d)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (gu_2d,) = ctx.saved_tensors
        m = gu_2d.shape[0]
        d = ctx.d
        dout_2d = dout.contiguous().view(m, d)
        dgu = torch.empty_like(gu_2d)
        block_size = 1024
        grid = (m, triton.cdiv(d, block_size))
        _swiglu_bwd_kernel[grid](
            gu_2d, dout_2d, dgu,
            gu_2d.stride(0), dout_2d.stride(0), dgu.stride(0), d,
            BLOCK_SIZE=block_size, num_warps=4,
        )
        return dgu.view(ctx.orig_shape)


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if _HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        return _TritonRMSNormFn.apply(x, weight, eps)
    dtype = x.dtype
    normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(dtype) * weight


def triton_add_rms_norm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if _HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        return _TritonAddRMSNormFn.apply(x, residual, weight, eps)
    h = x + residual
    dtype = h.dtype
    normalized = h.float() * torch.rsqrt(h.float().square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(dtype) * weight


def triton_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and gate_up.is_cuda:
        return _TritonSwiGLUFn.apply(gate_up)
    gate, val = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * val


def fused_linear_cross_entropy_sum(
    h_flat: torch.Tensor,
    weight: torch.Tensor,
    labels_flat: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Memory-efficient fused linear + cross-entropy returning exact token loss SUM."""
    if _HAS_LIGER and h_flat.is_cuda:
        fn = _LigerFLCE(ignore_index=ignore_index, reduction='sum')
        return fn(weight, h_flat, labels_flat).float()
    if hasattr(F, 'linear_cross_entropy') and hasattr(torch.nn, 'LinearCrossEntropyOptions'):
        amp = torch.is_autocast_enabled(h_flat.device.type)
        dtype = torch.get_autocast_dtype(h_flat.device.type) if amp else h_flat.dtype
        with torch.autocast(h_flat.device.type, enabled=False):
            options = torch.nn.LinearCrossEntropyOptions(
                batch_chunk_size=chunk_tokens,
                chunking_method=None,
                acc_dtype=torch.float32,
                acc_policy='compact' if h_flat.is_cuda else 'accurate',
            )
            return F.linear_cross_entropy(
                h_flat.to(dtype), weight.to(dtype), labels_flat,
                reduction='sum', ignore_index=ignore_index, options=options,
            ).float()
    loss = h_flat.new_zeros((), dtype=torch.float32)
    for offset in range(0, len(labels_flat), chunk_tokens):
        logits = F.linear(h_flat[offset:offset + chunk_tokens], weight).float()
        loss = loss + F.cross_entropy(logits, labels_flat[offset:offset + chunk_tokens],
                                      ignore_index=ignore_index, reduction='sum')
    return loss
