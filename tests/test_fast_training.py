"""Lightweight CPU unit tests for Triton fallback parity, FP8 state_dict compatibility, and bench smoke."""
from __future__ import annotations

import torch

from training20b.fp8 import FP8Linear, convert_model_to_fp8
from training20b.model import TrainingModel
from training20b.reference.config import ModelConfig
from training20b.triton_kernels import (
    fused_linear_cross_entropy_sum,
    triton_add_rms_norm,
    triton_rms_norm,
    triton_swiglu,
)


def _tiny_cfg():
    return ModelConfig(
        vocab_size=128, d_model=64, d_ff=128, n_heads=4, n_kv_heads=2,
        prelude_layers=1, core_layers=2, coda_layers=1, block_size=32,
        mean_recurrence=2, tbptt_steps=4, dropout=0.0, qk_bias=True,
        tie_embeddings=True, architecture='recurrent', injection_type='concat',
    )


def test_triton_fallback_exact_parity_and_gradients():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, requires_grad=True)
    r = torch.randn(2, 8, 64, requires_grad=True)
    w = torch.ones(64, requires_grad=True)

    y = triton_add_rms_norm(x, r, w, 1e-6)
    y_ref = triton_rms_norm(x + r, w, 1e-6)
    assert torch.allclose(y, y_ref, atol=1e-6)
    y.sum().backward()
    assert x.grad is not None and r.grad is not None and w.grad is not None

    gu = torch.randn(2, 8, 128, requires_grad=True)
    s = triton_swiglu(gu)
    g, u = gu.chunk(2, dim=-1)
    assert torch.allclose(s, torch.nn.functional.silu(g) * u, atol=1e-6)
    s.sum().backward()
    assert gu.grad is not None


def test_fast_training_preserves_state_dict_keys_and_loss_parity():
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    m_ref = TrainingModel(cfg, initialize=True)
    m_fast = TrainingModel(cfg, initialize=False)
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)

    rt = m_fast.enable_fast_training(
        use_triton=True, use_fp8=True, fp8_backend='native',
        checkpoint_mode='none', compile_core=False, fused_ce=True,
    )
    assert rt['fp8'].startswith('native:')
    assert set(m_fast.state_dict().keys()) == set(m_ref.state_dict().keys())
    assert isinstance(m_fast.core[0].mlp.gate_up, FP8Linear)
    assert not isinstance(m_fast.lm_head, FP8Linear)

    inp = torch.randint(0, cfg.vocab_size, (2, 16))
    tgt = torch.randint(0, cfg.vocab_size, (2, 16))
    st = torch.zeros(2, 16, cfg.d_model)
    l_ref = m_ref.loss_sum(inp, tgt, depth=2, initial_state=st)
    l_fast = m_fast.loss_sum(inp, tgt, depth=2, initial_state=st)
    assert torch.allclose(l_ref, l_fast, atol=1e-4), f'{l_ref} vs {l_fast}'
    l_fast.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_fast.parameters() if p.requires_grad)


if __name__ == '__main__':
    test_triton_fallback_exact_parity_and_gradients()
    test_fast_training_preserves_state_dict_keys_and_loss_parity()
    print('ALL test_fast_training PASSED')
