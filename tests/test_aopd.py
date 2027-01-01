"""Lightweight CPU unit tests for AOPD (Asymmetric + Advantage-Weighted OPSD)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from training20b.posttrain import (
    _build_privileged_teacher_messages,
    aopd_chunked_token_loss,
)


def test_privileged_teacher_messages():
    row = {
        'kind': 'math',
        'prompt': 'What is 6 * 7?',
        'teacher_response': 'Multiply 6 by 7 to get \\boxed{42}.',
        'answer': '42',
    }
    msgs = _build_privileged_teacher_messages(row)
    assert msgs[0]['role'] == 'system'
    assert '42' in msgs[0]['content']
    assert msgs[1] == {'role': 'user', 'content': 'What is 6 * 7?'}


def test_aopd_asymmetric_fixes_exploration_black_hole():
    """On a non-positive advantage token where student misses the teacher peak,
    Asymmetric AOPD / full AOPD must push probability mass onto the teacher's token
    via localized forward KL, whereas vanilla reverse-KL PG only penalizes the sampled token.
    """
    torch.manual_seed(0)
    t_len, d_model, vocab = 8, 16, 64
    w_s = torch.randn(vocab, d_model, requires_grad=True)
    w_t = torch.randn(vocab, d_model)
    h_s = torch.randn(t_len, d_model, requires_grad=True)
    h_t = torch.randn(t_len, d_model)
    h_r = h_s.detach().clone()
    targets = torch.randint(0, vocab, (t_len,))

    for mode in ('vanilla_opd', 'asymmetric_aopd', 'aopd'):
        w_s.grad = None
        h_s.grad = None
        loss, stats = aopd_chunked_token_loss(
            h_s, h_t, h_r, targets, w_s, w_t,
            rl_adv=-0.5, reward=0.0, mode=mode,
            dist_coef=0.5, fkl_coef=0.5, kl_coef=0.02,
            topk_support=16, chunk_tokens=4, use_checkpoint=False,
        )
        assert torch.isfinite(loss), f'{mode} produced non-finite loss'
        loss.backward()
        assert w_s.grad is not None and torch.isfinite(w_s.grad).all()
        assert h_s.grad is not None and torch.isfinite(h_s.grad).all()
        assert stats['entropy'] > 0.0
        assert stats['teacher_kl'] >= 0.0

    # Verify gradient step under 'aopd' strictly reduces localized forward KL to teacher.
    h_fixed = torch.randn(4, d_model)
    w_opt = torch.randn(vocab, d_model, requires_grad=True)
    opt = torch.optim.SGD([w_opt], lr=0.2)
    _, init_stats = aopd_chunked_token_loss(
        h_fixed, h_t[:4], None, targets[:4], w_opt, w_t,
        rl_adv=-1.0, reward=0.0, mode='aopd', dist_coef=0.0, fkl_coef=1.0, kl_coef=0.0,
        topk_support=16, chunk_tokens=4, use_checkpoint=False,
    )
    for _ in range(10):
        opt.zero_grad()
        loss, _ = aopd_chunked_token_loss(
            h_fixed, h_t[:4], None, targets[:4], w_opt, w_t,
            rl_adv=-1.0, reward=0.0, mode='aopd', dist_coef=0.0, fkl_coef=1.0, kl_coef=0.0,
            topk_support=16, chunk_tokens=4, use_checkpoint=False,
        )
        loss.backward()
        opt.step()
    _, after_stats = aopd_chunked_token_loss(
        h_fixed, h_t[:4], None, targets[:4], w_opt, w_t,
        rl_adv=-1.0, reward=0.0, mode='aopd', dist_coef=0.0, fkl_coef=1.0, kl_coef=0.0,
        topk_support=16, chunk_tokens=4, use_checkpoint=False,
    )
    assert after_stats['teacher_kl'] < init_stats['teacher_kl'] * 0.5
