"""Comprehensive CPU unit tests verifying every mathematical & engineering invariant of OPD / AOPD."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F

from prepare_posttrain_data import Decontaminator, build_decontaminator
from training20b.cache import QuantizedStaticKVCache
from training20b.model import TrainingModel
from training20b.posttrain import (
    _build_privileged_teacher_messages,
    _deterministic_state,
    _parse_math_number,
    _sample_multi_prompt_batch,
    _sample_rollout_batch,
    _supervised_hidden,
    _verify_code,
    _verify_math,
    aopd_chunked_token_loss,
    build_humaneval_program,
)
from training20b.reference.config import ModelConfig


def _tiny_model(*, kv_share_interval=2, lora_rank=4, max_loops=4, learned_init_state=None):
    cfg = ModelConfig(
        architecture='recurrent',
        vocab_size=64,
        block_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        mean_recurrence=4,
        tbptt_steps=4,
        injection_type='concat',
        tie_embeddings=True,
    )
    torch.manual_seed(7)
    m = TrainingModel(cfg, initialize=True)
    m.apply_enhancements_from_dict({
        'loop_adapters': {'rank': lora_rank, 'alpha': 8.0, 'max_loops': max_loops} if lora_rank else None,
        'halting_gate': True,
        'learned_init_state': {'mode': learned_init_state} if learned_init_state else None,
        'kv_share_interval': kv_share_interval,
    })
    # Give LoRA B nonzero weights so adapters actively participate in parity/gradient checks.
    if m.loop_adapters is not None:
        with torch.no_grad():
            for p in m.loop_adapters.parameters():
                p.normal_(0.0, 0.05)
    m.set_rope(64, 1.0)
    return m


def test_vanilla_opd_sign_and_reward_independence():
    """Positive OPD advantage increases sampled token prob; negative decreases it; reward is ignored."""
    d, v = 8, 12
    h_s = torch.randn(2, d)
    w_s = torch.randn(v, d, requires_grad=True)
    h_t = torch.randn(2, d)
    w_t = torch.randn(v, d)
    # Force teacher > student on token 0 (pos), teacher < student on token 1 (neg).
    with torch.no_grad():
        logits_s = F.linear(h_s, w_s)
        logits_t = logits_s.clone()
        logits_t[0, 0] += 3.0
        logits_t[1, 1] -= 3.0
        # Build exact identity lm_head weights to inject logits directly
    w_eye_s = torch.eye(v, requires_grad=True)
    w_eye_t = torch.eye(v)
    y = torch.tensor([0, 1])

    # Check exact reward independence across rl_adv = -1.0 vs +1.0
    grads = []
    losses = []
    for rl_adv in (-1.0, 1.0):
        ls_in = logits_s.detach().clone().requires_grad_(True)
        loss, _, _ = aopd_chunked_token_loss(
            ls_in, logits_t.detach(), None, y, w_eye_s.detach(), w_eye_t,
            rl_adv=rl_adv, mode='vanilla_opd', kl_coef=0.0, chunk_tokens=2, use_checkpoint=False,
        )
        loss.backward()
        losses.append(float(loss.item()))
        grads.append(ls_in.grad.clone())
    assert abs(losses[0] - losses[1]) == 0.0
    assert torch.equal(grads[0], grads[1])
    # Gradient descent step (-grad) should increase logit of token 0 (pos adv) and decrease token 1 (neg adv)
    assert grads[0][0, 0].item() < 0.0, 'Positive OPD adv must push logit UP (negative grad)'
    assert grads[0][1, 1].item() > 0.0, 'Negative OPD adv must push logit DOWN (positive grad)'


def test_asymmetric_aopd_routing_and_identical_distribution_zero_grad():
    """Asymmetric AOPD routes strictly on teacher-vs-student preference (not rl_adv),
    and full-support T == S yields zero divergence and zero gradient.
    """
    v = 8
    w_eye = torch.eye(v)
    logits = torch.tensor([[1.0, 0.5, -0.2, 0.0, -1.0, 0.3, 0.1, -0.5]], requires_grad=True)
    y = torch.tensor([0])
    # Identical T == S on full support (topk_support == v) must have 0 loss & 0 gradient!
    loss, stats, _ = aopd_chunked_token_loss(
        logits, logits.detach(), None, y, w_eye, w_eye,
        rl_adv=-0.75, mode='asymmetric_aopd', topk_support=v, kl_coef=0.0, use_checkpoint=False,
    )
    loss.backward()
    assert abs(float(loss.item())) < 1e-6
    assert abs(stats['teacher_kl']) < 1e-6
    assert logits.grad.abs().max().item() < 1e-6

    # Routing must depend ONLY on teacher vs student (even with strong opposite rl_adv).
    logits_t = logits.detach().clone()
    logits_t[0, 0] -= 2.0  # Teacher disfavors sampled token 0 -> non-positive opd_adv -> imitation branch
    g_list = []
    for rl_adv in (-0.75, 0.75):
        ls = logits.detach().clone().requires_grad_(True)
        l_val, st, _ = aopd_chunked_token_loss(
            ls, logits_t, None, y, w_eye, w_eye,
            rl_adv=rl_adv, mode='asymmetric_aopd', topk_support=4, kl_coef=0.0, use_checkpoint=False,
        )
        assert st['pos_frac'] == 0.0
        l_val.backward()
        g_list.append(ls.grad.clone())
    assert torch.allclose(g_list[0], g_list[1], atol=1e-7)


def test_advantage_aopd_exact_counterfactual_estimator():
    """Verify advantage_aopd matches exact paper equations (arXiv:2610.31563 eq. 3.5-3.8)
    with matching importance cap c=4.0 across both terms, and verify exact expected gradient
    when enumerated over all actions on a tiny 5-token vocabulary.
    """
    torch.manual_seed(11)
    v = 5
    c_cap = 4.0
    w_eye = torch.eye(v)
    z_s = torch.tensor([[0.8, -0.4, 0.2, -1.5, 0.1]])
    z_t = torch.tensor([[-0.2, 1.8, -0.5, 2.2, -0.1]])  # Token 3 triggers ratio > 4 clipping!
    p_s = F.softmax(z_s, dim=-1)[0]
    p_t = F.softmax(z_t, dim=-1)[0]
    assert (p_t[3] / p_s[3]).item() > c_cap, 'Test must actively exercise importance clipping'

    # 1. Exact per-action formula verification for both positive and negative centered rewards
    for rl_adv in (0.75, -0.25):
        for tok in range(v):
            ls = z_s.clone().requires_grad_(True)
            loss, _, _ = aopd_chunked_token_loss(
                ls, z_t, None, torch.tensor([tok]), w_eye, w_eye,
                rl_adv=rl_adv, mode='advantage_aopd', importance_cap=c_cap, kl_coef=0.0, use_checkpoint=False,
            )
            loss.backward()
            # Manual reference from eq. 3.5-3.8
            ls_ref = z_s.clone().requires_grad_(True)
            lp_s = F.log_softmax(ls_ref, dim=-1)[0]
            w_tok = min((p_t[tok] / p_s[tok]).item(), c_cap)
            t_clip = torch.minimum(p_t, c_cap * p_s)
            ref_loss = -rl_adv * (w_tok * lp_s[tok] - (t_clip * lp_s).sum())
            ref_loss.backward()
            assert torch.allclose(loss, ref_loss, atol=1e-6)
            assert torch.allclose(ls.grad, ls_ref.grad, atol=1e-6)

    # 2. Exact expectation check: for a constant reward R, E_{a~S}[w_a * grad log S(a) - sum_v T_clip(v) * grad log S(v)] == 0!
    exp_grad = torch.zeros_like(z_s)
    for tok in range(v):
        ls = z_s.clone().requires_grad_(True)
        loss, _, _ = aopd_chunked_token_loss(
            ls, z_t, None, torch.tensor([tok]), w_eye, w_eye,
            rl_adv=1.0, mode='advantage_aopd', importance_cap=c_cap, kl_coef=0.0, use_checkpoint=False,
        )
        loss.backward()
        exp_grad = exp_grad + p_s[tok] * ls.grad
    assert exp_grad.abs().max().item() < 1e-6, f'Expected zero baseline drift, got {exp_grad}'


def test_checkpoint_parity_and_no_redundant_teacher_projections():
    """Gradient checkpointing with uneven chunks matches uncheckpointed grads AND runs teacher projection ONCE."""
    torch.manual_seed(3)
    t_len, d, v = 7, 16, 32
    h_t = torch.randn(t_len, d)
    h_r = torch.randn(t_len, d)
    w_t = torch.randn(v, d)
    w_r = torch.randn(v, d)
    y = torch.randint(0, v, (t_len,))

    for mode in ('vanilla_opd', 'asymmetric_aopd', 'advantage_aopd'):
        h_s1 = torch.randn(t_len, d, requires_grad=True)
        w_s1 = torch.randn(v, d, requires_grad=True)
        h_s2 = h_s1.detach().clone().requires_grad_(True)
        w_s2 = w_s1.detach().clone().requires_grad_(True)

        l1, st1, p1 = aopd_chunked_token_loss(
            h_s1, h_t, h_r, y, w_s1, w_t, ref_lm_head=w_r,
            rl_adv=0.5, mode=mode, kl_coef=0.02, topk_support=8, chunk_tokens=3, use_checkpoint=False,
        )
        l1.backward()

        # Count F.linear calls on teacher weight under checkpointing (must be exactly ceil(7/3)=3, not 9!).
        orig_linear = F.linear
        teacher_calls = 0

        def counting_linear(inp, weight, bias=None):
            nonlocal teacher_calls
            if weight.data_ptr() == w_t.data_ptr():
                teacher_calls += 1
            return orig_linear(inp, weight, bias)

        F.linear = counting_linear
        try:
            l2, st2, p2 = aopd_chunked_token_loss(
                h_s2, h_t, h_r, y, w_s2, w_t, ref_lm_head=w_r,
                rl_adv=0.5, mode=mode, kl_coef=0.02, topk_support=8, chunk_tokens=3, use_checkpoint=True,
            )
            l2.backward()
        finally:
            F.linear = orig_linear

        assert teacher_calls == 3, f'Expected 3 teacher linear calls (once per chunk), got {teacher_calls}'
        assert torch.allclose(l1, l2, atol=1e-5)
        assert torch.allclose(h_s1.grad, h_s2.grad, atol=1e-5)
        assert torch.allclose(w_s1.grad, w_s2.grad, atol=1e-5)
        assert torch.allclose(p1, p2, atol=1e-6)
        assert abs(st1['entropy'] - st2['entropy']) < 1e-5


def test_kv_sharing_group_checkpoint_parity_and_replay_parity():
    """KV-sharing group checkpointing matches uncheckpointed grads; on-policy rollout matches training replay."""
    m1 = _tiny_model(kv_share_interval=2, lora_rank=4, max_loops=4)
    m2 = copy.deepcopy(m1)
    m1.configure_runtime('none', False)
    m2.configure_runtime('core', False)
    ids = torch.randint(3, 60, (1, 10))
    init_s = _deterministic_state(m1, 10, m1.config.d_model, torch.device('cpu'), torch.float32, 99)

    h1 = m1.hidden(ids, depth=4, initial_state=init_s)
    h2 = m2.hidden(ids, depth=4, initial_state=init_s)
    assert torch.allclose(h1, h2, atol=1e-5)
    h1.sum().backward()
    h2.sum().backward()
    for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-5), f'Grad mismatch on {n1}'

    # Rollout vs training replay log-prob parity at temperature=1.0, top_p=1.0, bf16 cache
    class DummyTok:
        def decode(self, toks, skip_special_tokens=True):
            return ' '.join(map(str, toks))

    m1.eval()
    prompt = [3, 7, 11, 15]
    tail_seeds = [501, 502]
    r_seeds = [101, 102]
    out = _sample_rollout_batch(
        m1, DummyTok(), prompt, 2, 4, 6, 1.0, 1.0, r_seeds, torch.device('cpu'),
        kv_cache_type='bf16', aligned_tail_seeds=tail_seeds, return_logprobs=True,
    )
    for (gen_ids, r_seed, _, old_lps), t_seed in zip(out, tail_seeds):
        if not gen_ids:
            continue
        full = prompt + gen_ids
        lbl = [-100] * len(prompt) + gen_ids
        s_state = _deterministic_state(
            m1, len(full), m1.config.d_model, torch.device('cpu'), torch.float32,
            r_seed, aligned_tail_len=len(gen_ids) + 1, tail_seed=t_seed,
        )
        h_sup, y_sup = _supervised_hidden(m1, torch.tensor([full]), torch.tensor([lbl]), depth=4, initial_state=s_state)
        logits = F.linear(h_sup, m1.lm_head.weight).float()
        replay_lps = F.log_softmax(logits, dim=-1).gather(-1, y_sup.unsqueeze(-1)).squeeze(-1)
        max_diff = (replay_lps - torch.tensor(old_lps)).abs().max().item()
        assert max_diff < 1e-4, f'Rollout/replay log-prob mismatch: {max_diff}'


def test_aligned_tail_noise_and_frozen_ref_isolation():
    """Different student/teacher prompt lengths share identical completion s_0 noise,
    and updating student learned_init_state does not move frozen reference state.
    """
    m = _tiny_model(learned_init_state='hybrid')
    ref = copy.deepcopy(m)
    s_short = _deterministic_state(m, 12, 32, torch.device('cpu'), torch.float32, 11, aligned_tail_len=6, tail_seed=777)
    s_long = _deterministic_state(m, 25, 32, torch.device('cpu'), torch.float32, 22, aligned_tail_len=6, tail_seed=777)
    assert torch.equal(s_short[:, -6:], s_long[:, -6:])

    ref_before = _deterministic_state(ref, 10, 32, torch.device('cpu'), torch.float32, 42)
    with torch.no_grad():
        for p in m.learned_init_state.parameters():
            p.add_(2.5)
    ref_after = _deterministic_state(ref, 10, 32, torch.device('cpu'), torch.float32, 42)
    assert torch.equal(ref_before, ref_after)


def test_int8_kv_cache_does_not_retain_dequantized_entries():
    cache = QuantizedStaticKVCache(capacity=16)
    with torch.no_grad():
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        cache.append(('core', 0, 0), k, v)
        got = cache.get_kv(('core', 0, 0), dtype=torch.float32)
    assert len(cache.entries) == 0
    assert got is not None and got[0].shape == k.shape
    assert torch.allclose(got[0], k, atol=0.05)


def test_math_verifier_humaneval_and_fail_closed_decontam():
    # All reproduced Astra MATH-500 & GSM8K counterexamples (zero eval/SymPy!)
    assert _verify_math('\\boxed{2}', '\\sqrt{2}') == 0.0
    assert _verify_math('\\boxed{2}', 'x^7') == 0.0
    assert _verify_math('\\boxed{2}', '-\\frac{1}{2}') == 0.0
    assert _verify_math('\\boxed{\\pi}', '\\pi') == 1.0
    assert _verify_math('\\boxed{2}', '70\\sqrt{2}') == 0.0
    assert _verify_math('\\boxed{1/0}', '0') == 0.0
    assert _verify_math('\\boxed{357}', '3, 5, 7') == 0.0
    assert _verify_math('\\boxed{-21}', '-2,1') == 0.0
    assert _verify_math('\\boxed{12}', '1,2') == 0.0
    assert _verify_math('\\boxed{12}', '1 2') == 0.0
    assert _verify_math('\\boxed{1 2}', '2') == 0.0
    assert _verify_math('\\boxed{3 4}', '12') == 0.0
    assert _verify_math('\\boxed{1.2.3}', '0.36') == 0.0
    assert _verify_math('\\boxed{-2^2}', '4') == 0.0
    assert _verify_math('\\boxed{-2^2}', '-4') == 1.0
    assert _verify_math('\\boxed{(-2)^2}', '4') == 1.0
    assert _verify_math('\\boxed{1450001}', '1,450,000') == 0.0
    assert _verify_math('\\boxed{2880001}', '2880000') == 0.0
    assert _verify_math('\\boxed{0}', '0.0000009') == 0.0
    assert _verify_math('\\boxed{\\frac12}', '1/2') == 1.0
    assert _verify_math('\\boxed{\\frac{\\sqrt{2}}{2}}', '1/\\sqrt{2}') == 1.0
    assert _verify_math('step 1 #### 10\nfinal #### 42', '42') == 1.0
    assert _parse_math_number('9' * 400 + '/1') is None
    assert _verify_math('\\boxed{\\frac{2}{4}}', '0.5') == 1.0
    assert _verify_math('\\boxed{\\frac{1}{2}}', '\\dfrac{2}{4}') == 1.0
    assert _verify_math('\\boxed{1,450,000}', '1450000') == 1.0

    # HumanEval reconstruction preserves starter imports, helper functions, and body indentation
    starter = 'from typing import List\n\ndef helper(x):\n    return x + 1\n\ndef target(xs: List[int]) -> int:\n    """doc"""\n'
    full_resp = '```python\ndef target(xs):\n    return helper(sum(xs))\n```'
    prog_full = build_humaneval_program(starter, full_resp, 'target')
    assert 'def helper(x):' in prog_full and 'from typing import List' in prog_full
    body_resp = '```python\n    return helper(sum(xs))\n```'
    assert _verify_code(body_resp, {'prompt_code': starter, 'entry_point': 'target', 'test': 'def check(f): assert f([1,2]) == 4'}) == 1.0
    assert _verify_code('import sys; sys.exit(0)', {'test': 'assert False'}) == 0.0

    # Embedded short-prompt (<13 words) decontamination + fail-closed minimum count enforcement
    dec = Decontaminator(n=13)
    dec.add_text('Find x if 2x + 3 = 7.')
    assert dec.is_contaminated('Find x if 2x + 3 = 7.')
    assert dec.is_contaminated('Problem: Find x if 2x + 3 = 7. Show steps.')
    try:
        build_decontaminator(lambda *a, **kw: [{'question': 'q', 'prompt': 'p', 'problem': 'pr', 'text': 't'}], strict=True)
        assert False, 'Expected strict decontaminator to reject incomplete 1-row suites'
    except RuntimeError:
        pass

    # Privileged teacher preserves existing system prompt
    row = {
        'kind': 'math',
        'messages': [{'role': 'system', 'content': 'Original sys.'}, {'role': 'user', 'content': 'What is 6 * 7?'}],
        'teacher_response': 'Multiply 6 by 7 to get \\boxed{42}.',
        'answer': '42',
    }
    msgs = _build_privileged_teacher_messages(row)
    assert msgs[0]['role'] == 'system'
    assert 'Original sys.' in msgs[0]['content'] and '42' in msgs[0]['content']


def test_ablation_script_import_mcnemar_mbpp_and_dropout_guard():
    import scripts.run_aopd_ablation as ab
    from training20b.posttrain import _assert_zero_dropout

    # B1: FastExactEngine import works cleanly
    assert ab.FastExactEngine is not None
    # B10: MBPP AST signature skips class __init__ and never leaks inline function bodies
    mbpp_code = 'class Pair:\n    def __init__(self, a, b):\n        self.a = a\n\ndef max_chain_length(arr, n): return n\n'
    sig = ab._extract_mbpp_signature(mbpp_code, ['assert max_chain_length([], 0) == 0'])
    assert sig == 'def max_chain_length(arr, n):'
    # B8: Ultra-short 2-word MATH-500 prompts caught even when prefixed
    dec2 = Decontaminator(n=13)
    dec2.add_text('Compute 5!')
    assert dec2.is_contaminated('Problem: Compute 5! now.')
    # P12: Overflow-safe log-space McNemar at 1200 discordant pairs
    p = ab._exact_mcnemar_p([1] * 600 + [0] * 600, [0] * 600 + [1] * 600)
    assert 0.99 <= p <= 1.0
    # B5: Dropout guard catches float attention dropout
    m = _tiny_model()
    m.core[0].attention.dropout = 0.2
    try:
        _assert_zero_dropout(m)
        assert False, 'Expected dropout guard to reject attention.dropout=0.2'
    except ValueError:
        pass
    # B4: Extreme tiny log-prob (e^-35) preserves exact ratio 1.0 when T == S (no 1e-12 floor distortion)
    v = 3
    w_eye = torch.eye(v)
    z = torch.tensor([[0.0, 0.0, -35.0]])
    ls = z.clone().requires_grad_(True)
    loss, _, _ = aopd_chunked_token_loss(
        ls, z, None, torch.tensor([2]), w_eye, w_eye,
        rl_adv=1.0, mode='advantage_aopd', importance_cap=4.0, kl_coef=0.0, use_checkpoint=False,
    )
    # Since T == S, w_sample == 1.0 and T_clip == S, so loss = -(1.0 * log S(2) - sum S(v) log S(v)) ~= 35.0 - log(2)
    assert float(loss.item()) > 30.0, f'Expected ~34.3 without 1e-12 floor distortion, got {loss.item()}'


def test_multi_prompt_heterogeneous_rollout_exact_replay_parity():
    """Verify multi-prompt left-padded batched rollouts (different prompt lengths + active compaction)
    match B=1 training replay log-probabilities bit-accurately (<1e-4) for every prompt & rollout.
    """
    class DummyTok:
        def decode(self, toks, skip_special_tokens=True):
            return ' '.join(map(str, toks))

    m = _tiny_model(kv_share_interval=2, lora_rank=4, max_loops=4)
    m.eval()
    prompts = [[3, 7, 11, 15], [4, 8, 12, 16, 20, 24, 28, 32, 36], [5, 9, 13, 17, 21, 25]]
    r_seeds = [[101, 102], [201, 202], [301, 302]]
    t_seeds = [[501, 502], [601, 602], [701, 702]]

    grouped = _sample_multi_prompt_batch(
        m, DummyTok(), prompts, 2, 4, 10, 1.0, 1.0, r_seeds, torch.device('cpu'),
        aligned_tail_seeds_per_prompt=t_seeds, sync_every=2,
    )
    assert len(grouped) == 3
    for prompt_ids, p_out, p_tseeds in zip(prompts, grouped, t_seeds):
        assert len(p_out) == 2
        for (gen_ids, r_seed, _, old_lps), t_seed in zip(p_out, p_tseeds):
            assert len(gen_ids) == len(old_lps)
            if not gen_ids:
                continue
            full = prompt_ids + gen_ids
            lbl = [-100] * len(prompt_ids) + gen_ids
            s_state = _deterministic_state(
                m, len(full), m.config.d_model, torch.device('cpu'), torch.float32,
                r_seed, aligned_tail_len=len(gen_ids) + 1, tail_seed=t_seed,
            )
            h_sup, y_sup = _supervised_hidden(m, torch.tensor([full]), torch.tensor([lbl]), depth=4, initial_state=s_state)
            logits = F.linear(h_sup, m.lm_head.weight).float()
            replay_lps = F.log_softmax(logits, dim=-1).gather(-1, y_sup.unsqueeze(-1)).squeeze(-1)
            max_diff = (replay_lps - torch.tensor(old_lps)).abs().max().item()
            assert max_diff < 1e-4, f'Multi-prompt heterogeneous rollout replay mismatch: {max_diff}'


def test_multi_prompt_eos_compaction_and_replay_parity():
    """Force real mid-batch EOS compaction (including shrinking to 1 active row) and verify exact replay parity."""
    from training20b.cache import BatchedStaticKVCache

    class DummyTok:
        def decode(self, toks, skip_special_tokens=True):
            return ' '.join(map(str, toks))

    m = _tiny_model(kv_share_interval=2, lora_rank=4, max_loops=4)
    # Boost EOS token (id=2) logit scale slightly so rows finish at staggered steps (1..10) and trigger compact().
    with torch.no_grad():
        m.lm_head.weight[2].mul_(4.0)
    m.eval()

    compact_calls = []
    orig_compact = BatchedStaticKVCache.compact

    def _spy_compact(self, keep_indices):
        compact_calls.append((self.batch_size, int(keep_indices.numel())))
        return orig_compact(self, keep_indices)

    BatchedStaticKVCache.compact = _spy_compact
    try:
        prompts = [[3, 7, 11], [4, 8, 12, 16, 20, 24, 28], [5, 9, 13, 17, 21], [6, 10, 14, 18]]
        r_seeds = [[11, 12], [21, 22], [31, 32], [41, 42]]
        t_seeds = [[111, 112], [121, 122], [131, 132], [141, 142]]
        grouped = _sample_multi_prompt_batch(
            m, DummyTok(), prompts, 2, 4, 14, 1.0, 1.0, r_seeds, torch.device('cpu'),
            aligned_tail_seeds_per_prompt=t_seeds, sync_every=2,
        )
    finally:
        BatchedStaticKVCache.compact = orig_compact

    lens = [len(gen_ids) for p_out in grouped for gen_ids, _, _, _ in p_out]
    assert min(lens) < max(lens), f'Expected staggered EOS lengths to test compaction, got {lens}'
    assert len(compact_calls) >= 1, f'Expected BatchedStaticKVCache.compact() to fire, lengths={lens}'

    for prompt_ids, p_out, p_tseeds in zip(prompts, grouped, t_seeds):
        for (gen_ids, r_seed, _, old_lps), t_seed in zip(p_out, p_tseeds):
            assert len(gen_ids) == len(old_lps) and len(gen_ids) > 0
            full = prompt_ids + gen_ids
            lbl = [-100] * len(prompt_ids) + gen_ids
            s_state = _deterministic_state(
                m, len(full), m.config.d_model, torch.device('cpu'), torch.float32,
                r_seed, aligned_tail_len=len(gen_ids) + 1, tail_seed=t_seed,
            )
            h_sup, y_sup = _supervised_hidden(m, torch.tensor([full]), torch.tensor([lbl]), depth=4, initial_state=s_state)
            logits = F.linear(h_sup, m.lm_head.weight).float()
            replay_lps = F.log_softmax(logits, dim=-1).gather(-1, y_sup.unsqueeze(-1)).squeeze(-1)
            max_diff = (replay_lps - torch.tensor(old_lps)).abs().max().item()
            assert max_diff < 1e-4, f'Compacted EOS rollout replay mismatch: {max_diff}'


def test_multi_prompt_grpo_and_aopd_strict_on_policy_end_to_end():
    """Verify run_grpo and run_aopd never produce stale off-policy rollouts even when
    rollout_batch_prompts > grad_accum_prompts and flat-reward skips occur mid-accumulation.
    """
    import json
    import tempfile
    from pathlib import Path
    from unittest import mock
    import training20b.posttrain as pt

    class DummyTok:
        def encode(self, text, add_special_tokens=False):
            return [3 + (ord(ch) % 24) for ch in text[:12]] or [3, 4]

        def decode(self, toks, skip_special_tokens=True):
            return ' '.join(map(str, toks))

    def fake_encode_chat(messages, tokenizer, generation=False):
        ids = [1]
        for msg in messages:
            ids.extend(tokenizer.encode(msg['content']))
        if generation:
            ids.append(5)
        return ids, [-100] * len(ids)

    base_model = _tiny_model(kv_share_interval=2, lora_rank=4, max_loops=4)
    meta = {'tokens_seen': 1000, 'supported_context': 128, 'rope_presets': {'128': 1}, 'tokenizer_sha256': 'dummy'}

    def fake_load_policy_only(*args, **kwargs):
        return copy.deepcopy(base_model), DummyTok(), dict(meta)

    # Alternate flat-reward (skip) and informative-reward groups to exercise partial accumulation windows.
    score_calls = {'n': 0}

    def fake_score_rollout(text, row):
        idx = score_calls['n']
        score_calls['n'] += 1
        group_id = idx // 2
        slot_id = idx % 2
        # Every 3rd group is flat (0, 0), others are informative (1, 0)
        return 0.0 if (group_id % 3 == 0) else (1.0 if slot_id == 0 else 0.0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_path = tmp_path / 'prompts.jsonl'
        rows = [
            {'prompt': f'Problem {i} ' + ('x' * (i % 5)), 'answer': str(i), 'teacher_response': f'Ref {i}'}
            for i in range(12)
        ]
        ds_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')

        with mock.patch.object(pt, 'load_policy_only', side_effect=fake_load_policy_only), \
             mock.patch.object(pt, 'encode_chat', side_effect=fake_encode_chat), \
             mock.patch.object(pt, 'score_rollout', side_effect=fake_score_rollout):
            # 1) Dr. GRPO with rollout_batch_prompts=3 > grad_accum_prompts=2 and tight replay tol 1e-3
            grpo_dir = tmp_path / 'grpo'
            pt.run_grpo(
                'dummy.pt', ds_path, grpo_dir,
                device='cpu', context=128, group_size=2, depths=(4,),
                steps=2, grad_accum_prompts=2, rollout_batch_prompts=3,
                max_new_tokens=6, strict_on_policy=True, max_replay_tol=1e-3,
                save_every=0, seed=7,
            )
            g_sum = json.loads((grpo_dir / 'grpo_summary.json').read_text())
            assert g_sum['optimizer_updates'] == 2 and g_sum['completed_budget'] is True
            assert g_sum['skipped_groups'] >= 1

            # 2) Advantage-AOPD (sparse) + Asymmetric-AOPD (dense) with rollout_batch_prompts=3 > grad_accum_prompts=2
            for mode in ('advantage_aopd', 'asymmetric_aopd'):
                score_calls['n'] = 0
                arm_dir = tmp_path / mode
                pt.run_aopd(
                    'dummy.pt', ds_path, arm_dir,
                    device='cpu', context=128, mode=mode, teacher_mode='current',
                    group_size=2, student_depths=(4,), teacher_depth=4,
                    steps=2, grad_accum_prompts=2, rollout_batch_prompts=3,
                    max_new_tokens=6, strict_on_policy=True, max_replay_tol=1e-3,
                    save_every=0, seed=11,
                )
                a_sum = json.loads((arm_dir / f'{mode}_summary.json').read_text())
                assert a_sum['optimizer_updates'] == 2 and a_sum['completed_budget'] is True
                m_rows = [json.loads(l) for l in (arm_dir / f'{mode}_metrics.jsonl').read_text().splitlines() if l.strip()]
                active = [r for r in m_rows if not r.get('skipped')]
                assert len(active) == 2
                assert max(r['max_replay_diff'] for r in active) < 1e-4
                assert max(r['mean_replay_diff'] for r in active) < 1e-4
