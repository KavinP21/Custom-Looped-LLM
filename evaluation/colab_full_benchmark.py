#!/usr/bin/env python3
"""Full, Mathematically Exact Benchmark Suite for kavin251/850M-Looped (Colab L4 / CUDA / MPS / CPU).

Evaluates all 10 official full benchmark splits with batched GPU acceleration that is
mathematically equivalent to batch_size=1:
  - Right-padded causal MCQA (Flash SDPA + exact per-sequence seed=42 initial states +
    single-pass multi-depth tapping via hidden_at_depths for compute-scaling sweeps)
  - Left-padded KV-cached autoregressive generation (exact per-sequence RoPE position IDs,
    exact left-pad key masking with NaN-free diagonal padding queries, exact per-sequence
    seed=42 initial states, pre-allocated static KV cache, dynamic active-batch compaction,
    full loop_adapters + kv_share_interval=2 support)

Benchmarks (Full Official Splits):
  1.  Performance & Throughput Scaling (R = 4, 6, 8, 16; single-stream & batched)
  2.  ARC-Challenge Compute Scaling (R = 1, 2, 4, 6, 8, 16; full 1,172 test)
  3.  ARC-Easy (full 2,376 test)
  4.  OpenBookQA (full 500 test)
  5.  PIQA (full 1,838 validation)
  6.  HellaSwag (full 10,042 validation)
  7.  MMLU 5-shot (full 14,042 test across all 57 subjects)
  8.  HumanEval (full 164 problems, isolated subprocess unit-test Pass@1, ChatML)
  9.  GSM8K (full 1,319 test problems, exact numeric match after ####, ChatML)
  10. MATH-500 (full 500 test problems, balanced \\boxed{} + symbolic equivalence, ChatML)
  11. IFEval (full 541 prompts, official Google instruction_following_eval strict/loose, ChatML)

Usage on Google Colab (L4):
  python colab_full_benchmark.py --repo_id kavin251/850M-Looped --output /content/drive/MyDrive/850m_looped_full_results.json

Usage locally:
  python evaluation/colab_full_benchmark.py --checkpoint checkpoints/grpo_final.pt --tokenizer assets/tokenizer --device mps --output results/full_local.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


# ==============================================================================
# Statistical & Formatting Helpers
# ==============================================================================

def wilson_ci95(correct: int, total: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (exact, valid near 0% and 100%)."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def format_ci(correct: int, total: int) -> str:
    lo, hi = wilson_ci95(correct, total)
    p = (correct / total) if total > 0 else 0.0
    half = max(p - lo, hi - p) * 100.0
    return f"{p * 100:.2f}% ± {half:.2f}%"


def sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


# ==============================================================================
# Model & Official IFEval Verifier Resolution
# ==============================================================================

def resolve_model_paths(repo_id: str | None, checkpoint: str | None, tokenizer: str | None) -> tuple[Path, Path, Path | None]:
    """Resolve local or Hugging Face checkpoint, tokenizer, and training20b package root."""
    if checkpoint:
        ckpt_path = Path(checkpoint).resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        if tokenizer:
            tok_path = Path(tokenizer).resolve()
        else:
            candidates = [ckpt_path.parent / 'tokenizer', ckpt_path.parent.parent / 'assets' / 'tokenizer', Path('assets/tokenizer')]
            tok_path = next((p for p in candidates if p.exists()), None)
            if tok_path is None:
                raise FileNotFoundError("Could not locate tokenizer; pass --tokenizer explicitly.")
        pkg_root = None
        for cand in (ckpt_path.parent, ckpt_path.parent.parent, Path(__file__).resolve().parents[1], Path.cwd()):
            if (cand / 'training20b' / 'model.py').exists():
                pkg_root = cand
                break
        return ckpt_path, tok_path, pkg_root

    if not repo_id:
        raise ValueError("Provide either --checkpoint or --repo_id.")

    from huggingface_hub import snapshot_download
    print(f"[Setup] Downloading snapshot from Hugging Face: {repo_id} ...", flush=True)
    snap_dir = Path(snapshot_download(repo_id=repo_id))
    ckpt_candidates = [snap_dir / 'grpo_final.pt', *sorted(snap_dir.glob('*.pt'))]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"No .pt checkpoint found in {snap_dir}")
    tok_path = snap_dir / 'tokenizer'
    if not tok_path.exists():
        tok_path = snap_dir
    pkg_root = snap_dir if (snap_dir / 'training20b' / 'model.py').exists() else None
    return ckpt_path, tok_path, pkg_root


def ensure_ifeval_verifier(extra_roots: list[Path]) -> Any:
    """Locate or download Google Research's official Apache-2.0 instruction_following_eval."""
    for root in extra_roots:
        vendor_dir = root / 'training20b' / 'vendor'
        if (vendor_dir / 'instruction_following_eval' / 'evaluation_lib.py').exists():
            if str(vendor_dir) not in sys.path:
                sys.path.insert(0, str(vendor_dir))
            from instruction_following_eval import evaluation_lib
            return evaluation_lib

    cache_vendor = Path(tempfile.gettempdir()) / 'ifeval_official_vendor'
    pkg_dir = cache_vendor / 'instruction_following_eval'
    files = ('evaluation_lib.py', 'instructions.py', 'instructions_registry.py', 'instructions_util.py')
    if not all((pkg_dir / f).exists() for f in files):
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / '__init__.py').write_text('')
        base_url = 'https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/'
        print("[Setup] Fetching official Google Research instruction_following_eval verifier...", flush=True)
        for fname in files:
            urllib.request.urlretrieve(base_url + fname, pkg_dir / fname)

    if str(cache_vendor) not in sys.path:
        sys.path.insert(0, str(cache_vendor))

    import nltk
    for res in ('punkt_tab', 'punkt'):
        try:
            nltk.data.find(f'tokenizers/{res}')
        except LookupError:
            try:
                nltk.download(res, quiet=True)
            except Exception:
                pass

    from instruction_following_eval import evaluation_lib
    return evaluation_lib


# ==============================================================================
# Exact Batched Inference Engine (100% Mathematically Equivalent to B=1)
# ==============================================================================

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def _apply_rope_batched(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D]; cos, sin: [B, 1, S, D]
    c = cos.to(dtype=x.dtype)
    s = sin.to(dtype=x.dtype)
    return x * c + _rotate_half(x) * s


class BatchedStaticKVCache:
    """Pre-allocated static KV cache with dynamic compaction for finished batch items."""

    def __init__(self, batch_size: int, n_kv_heads: int, capacity: int, head_dim: int,
                 device: torch.device, dtype: torch.dtype):
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.capacity = capacity
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.entries: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.position = 0

    def append(self, key: tuple[str, int, int], k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = k.shape[-2]
        end = self.position + length
        if end > self.capacity:
            raise ValueError(f"BatchedStaticKVCache overflow: {end} > {self.capacity}")
        if key not in self.entries:
            k_buf = torch.empty((self.batch_size, self.n_kv_heads, self.capacity, self.head_dim),
                                device=self.device, dtype=self.dtype)
            v_buf = torch.empty((self.batch_size, self.n_kv_heads, self.capacity, self.head_dim),
                                device=self.device, dtype=self.dtype)
            self.entries[key] = (k_buf, v_buf)
        k_buf, v_buf = self.entries[key]
        k_buf[:, :, self.position:end, :] = k
        v_buf[:, :, self.position:end, :] = v
        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def compact(self, keep_indices: torch.Tensor) -> None:
        self.batch_size = int(keep_indices.numel())
        for key, (k_buf, v_buf) in list(self.entries.items()):
            self.entries[key] = (
                k_buf.index_select(0, keep_indices).contiguous(),
                v_buf.index_select(0, keep_indices).contiguous(),
            )


class FastExactEngine:
    """Exact batched evaluation engine for TrainingModel checkpoints with enhancements."""

    def __init__(self, checkpoint_path: Path, tokenizer_path: Path, device: str = 'cuda',
                 context: int = 2048, dtype_override: str | None = None):
        from transformers import AutoTokenizer
        from training20b.formatting import encode_chat, tokenizer_identity, validate_tokenizer
        from training20b.model import TrainingModel
        from training20b.reference.config import ModelConfig

        self._encode_chat = encode_chat
        self.device = torch.device(device)
        if dtype_override == 'float32':
            self.dtype = torch.float32
        elif dtype_override == 'bfloat16':
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.bfloat16 if self.device.type in ('cuda', 'mps') else torch.float32

        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        print(f"[Model] Loading {checkpoint_path} on {self.device} ({self.dtype})...", flush=True)
        saved = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=False)
        cfg = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
        supported = int(saved.get('supported_context', 2048))
        if context > supported:
            raise ValueError(f"Requested context={context} exceeds supported_context={supported}")

        self.model = TrainingModel(cfg, initialize=False)
        self.model.apply_enhancements_from_dict(saved.get('enhancements'))
        self.model.load_state_dict(saved['model'], strict=True)
        self.model.to(device=self.device, dtype=self.dtype).eval()
        # Keep RoPE cos/sin in float32 AFTER casting model weights (exact match to training20b.inference)
        self.model.set_rope(context, context / 2048)

        self.context = context
        self.supported_context = supported
        self.tokens_seen = saved.get('tokens_seen')
        self.phase = saved.get('phase')
        self.enhancements = self.model.enhancements_config()

        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        validate_tokenizer(self.tokenizer)
        tok_hash = tokenizer_identity(self.tokenizer)
        expected = saved.get('tokenizer_sha256')
        if expected and expected != tok_hash:
            raise ValueError(f"Checkpoint/tokenizer SHA-256 mismatch: {expected} != {tok_hash}")

        self.stop_tokens = {0, 1, 2}
        print(
            f"[Model] Ready | d_model={cfg.d_model}, heads={cfg.n_heads}/{cfg.n_kv_heads}, "
            f"context={context} (rope_factor={self.model.rope_factor}), enhancements={self.enhancements}",
            flush=True,
        )

    def _single_initial_state(self, length: int, seed: int = 42) -> torch.Tensor:
        """Exact bitwise match to GRPOEngine / Generator._build_states(1, length, rng)."""
        rng = torch.Generator(device=self.device).manual_seed(seed)
        dummy = torch.empty(1, length, self.model.config.d_model, device=self.device, dtype=self.dtype)
        return self.model.resolve_initial_state(dummy, generator=rng)

    def encode_chat_prompt(self, user_prompt: str) -> list[int]:
        return self._encode_chat([{'role': 'user', 'content': user_prompt}], self.tokenizer, generation=True)[0]

    # ------------------------------------------------------------------
    # 1. Exact Batched Right-Padded Log-Likelihood (MCQA)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def score_continuations_batched(
        self,
        items: list[tuple[list[int], list[int]]],
        depths: tuple[int, ...] = (8,),
        max_batch_tokens: int = 8192,
        max_batch_size: int = 64,
        seed: int = 42,
    ) -> dict[int, list[tuple[float, float]]]:
        """Exact batched (sum_ll, mean_ll) for (ctx_ids, cont_ids) pairs at one or more depths.

        Uses length-sorted right-padding with strictly causal Flash SDPA (is_causal=True)
        and per-sequence seed=42 initial states, which is mathematically identical to B=1.
        Computes all requested `depths` in a SINGLE forward pass via `hidden_at_depths`.
        """
        n = len(items)
        depth_list = tuple(sorted({int(d) for d in depths}))
        out: dict[int, list[tuple[float, float]]] = {d: [(0.0, 0.0)] * n for d in depth_list}
        if n == 0:
            return out

        order = sorted(range(n), key=lambda idx: len(items[idx][0]) + len(items[idx][1]))
        pos = 0
        while pos < n:
            batch_indices = []
            max_len = 0
            while pos < n and len(batch_indices) < max_batch_size:
                idx = order[pos]
                seq_len = len(items[idx][0]) + len(items[idx][1])
                new_max = max(max_len, seq_len)
                if batch_indices and new_max * (len(batch_indices) + 1) > max_batch_tokens:
                    break
                batch_indices.append(idx)
                max_len = new_max
                pos += 1

            bsz = len(batch_indices)
            batch_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
            init_states = torch.zeros((bsz, max_len, self.model.config.d_model), dtype=self.dtype, device=self.device)
            ctx_lens = []
            cont_lens = []
            for b, idx in enumerate(batch_indices):
                ctx_ids, cont_ids = items[idx]
                full = ctx_ids + cont_ids
                L = len(full)
                if L > self.context:
                    raise ValueError(f"MCQA sequence length {L} exceeds context {self.context}")
                batch_ids[b, :L] = torch.tensor(full, dtype=torch.long, device=self.device)
                init_states[b, :L] = self._single_initial_state(L, seed=seed)[0]
                ctx_lens.append(len(ctx_ids))
                cont_lens.append(len(cont_ids))

            hiddens = self.model.hidden_at_depths(batch_ids, depths=depth_list, initial_state=init_states)

            # Gather ONLY continuation hidden positions to avoid materializing [B, S, V] logits
            b_idx_list = []
            t_idx_list = []
            target_list = []
            for b, idx in enumerate(batch_indices):
                c_len = ctx_lens[b]
                k_len = cont_lens[b]
                cont_ids = items[idx][1]
                for j in range(k_len):
                    b_idx_list.append(b)
                    t_idx_list.append(c_len - 1 + j)
                    target_list.append(cont_ids[j])

            b_idx_t = torch.tensor(b_idx_list, dtype=torch.long, device=self.device)
            t_idx_t = torch.tensor(t_idx_list, dtype=torch.long, device=self.device)
            targets_t = torch.tensor(target_list, dtype=torch.long, device=self.device)

            for d in depth_list:
                h_cont = hiddens[d][b_idx_t, t_idx_t]  # [N_cont, D]
                logits = self.model.lm_head(h_cont).float()
                losses = F.cross_entropy(logits, targets_t, reduction='none').cpu().tolist()
                cursor = 0
                for b, idx in enumerate(batch_indices):
                    k_len = cont_lens[b]
                    seg = losses[cursor:cursor + k_len]
                    cursor += k_len
                    sum_ll = -sum(seg)
                    mean_ll = sum_ll / max(1, k_len)
                    out[d][idx] = (sum_ll, mean_ll)

        return out

    @torch.inference_mode()
    def score_next_token_batched(
        self,
        prompts_ids: list[list[int]],
        candidate_ids: list[int],
        depth: int = 8,
        max_batch_tokens: int = 8192,
        max_batch_size: int = 32,
        seed: int = 42,
    ) -> list[list[float]]:
        """Exact batched next-token log-probabilities (e.g., MMLU ' A'/' B'/' C'/' D')."""
        n = len(prompts_ids)
        out: list[list[float]] = [[] for _ in range(n)]
        if n == 0:
            return out

        cand_t = torch.tensor(candidate_ids, dtype=torch.long, device=self.device)
        order = sorted(range(n), key=lambda idx: len(prompts_ids[idx]))
        pos = 0
        while pos < n:
            batch_indices = []
            max_len = 0
            while pos < n and len(batch_indices) < max_batch_size:
                idx = order[pos]
                seq_len = len(prompts_ids[idx])
                new_max = max(max_len, seq_len)
                if batch_indices and new_max * (len(batch_indices) + 1) > max_batch_tokens:
                    break
                batch_indices.append(idx)
                max_len = new_max
                pos += 1

            bsz = len(batch_indices)
            batch_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
            init_states = torch.zeros((bsz, max_len, self.model.config.d_model), dtype=self.dtype, device=self.device)
            last_positions = []
            for b, idx in enumerate(batch_indices):
                seq = prompts_ids[idx]
                L = len(seq)
                batch_ids[b, :L] = torch.tensor(seq, dtype=torch.long, device=self.device)
                init_states[b, :L] = self._single_initial_state(L, seed=seed)[0]
                last_positions.append(L - 1)

            h = self.model.hidden(batch_ids, depth=depth, initial_state=init_states)
            b_idx_t = torch.arange(bsz, device=self.device)
            last_t = torch.tensor(last_positions, dtype=torch.long, device=self.device)
            h_last = h[b_idx_t, last_t]  # [B, D]
            logits = self.model.lm_head(h_last).float()  # [B, V]
            log_probs = F.log_softmax(logits, dim=-1)[:, cand_t].cpu().tolist()
            for b, idx in enumerate(batch_indices):
                out[idx] = log_probs[b]

        return out

    # ------------------------------------------------------------------
    # 2. Exact Batched Left-Padded KV-Cached Autoregressive Generation
    # ------------------------------------------------------------------

    def _batched_attention(
        self,
        attn,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        cache: BatchedStaticKVCache,
        cache_key: tuple[str, int, int] | None,
        lora=None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ):
        b, length, width = x.shape
        q_size = attn.n_heads * attn.head_dim
        kv_size = attn.n_kv_heads * attn.head_dim
        if shared_kv is not None:
            q = F.linear(x, attn.qkv.weight[:q_size])
            if lora is not None:
                q = q + lora.qkv_lora(x)[..., :q_size]
            q = q.view(b, length, attn.n_heads, attn.head_dim).transpose(1, 2)
            if attn.q_bias is not None:
                q = q + attn.q_bias[None, :, None, :].to(q.dtype)
            q = _apply_rope_batched(q, cos, sin)
            k, v = shared_kv
        else:
            qkv = attn.qkv(x)
            if lora is not None:
                qkv = qkv + lora.qkv_lora(x)
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = q.view(b, length, attn.n_heads, attn.head_dim).transpose(1, 2)
            k = k.view(b, length, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            v = v.view(b, length, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            if attn.q_bias is not None:
                q = q + attn.q_bias[None, :, None, :].to(q.dtype)
                k = k + attn.k_bias[None, :, None, :].to(k.dtype)
            q = _apply_rope_batched(q, cos, sin)
            k = _apply_rope_batched(k, cos, sin)
            k, v = cache.append(cache_key, k, v)

        kv_out = (k, v) if return_kv else None
        if x.device.type == 'cuda':
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                dropout_p=0.0,
                enable_gqa=(attn.n_heads != attn.n_kv_heads),
            )
        else:
            repeat = attn.n_heads // attn.n_kv_heads
            y = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(repeat, dim=1),
                v.repeat_interleave(repeat, dim=1),
                attn_mask=attn_mask,
                is_causal=is_causal,
                dropout_p=0.0,
            )
        y_flat = y.transpose(1, 2).contiguous().view(b, length, width)
        out = attn.out_proj(y_flat)
        if lora is not None:
            out = out + lora.out_lora(y_flat)
        return (out, kv_out) if return_kv else out

    def _batched_sandwich_block(
        self,
        block,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        cache: BatchedStaticKVCache,
        cache_key: tuple[str, int, int] | None = None,
        lora=None,
        shared_kv=None,
        return_kv: bool = False,
    ):
        attn_in = block.norm1(x)
        attn_res = self._batched_attention(
            block.attention, attn_in, cos, sin,
            attn_mask=attn_mask, is_causal=is_causal,
            cache=cache, cache_key=cache_key,
            lora=lora, shared_kv=shared_kv, return_kv=return_kv,
        )
        if return_kv:
            attn_out, kv_out = attn_res
        else:
            attn_out, kv_out = attn_res, None
        x = block.norm2(x + attn_out)
        mlp_in = block.norm3(x)
        if lora is None:
            mlp_out = block.mlp(mlp_in)
        else:
            gu = block.mlp.gate_up(mlp_in) + lora.gate_up_lora(mlp_in)
            gate, value = gu.chunk(2, dim=-1)
            act = F.silu(gate) * value
            mlp_out = block.mlp.down_proj(act) + lora.down_lora(act)
        out = block.norm4(x + mlp_out)
        return (out, kv_out) if return_kv else out

    def _batched_cached_step(
        self,
        ids: torch.Tensor,
        pos_ids: torch.Tensor,
        step_states: torch.Tensor,
        cache: BatchedStaticKVCache,
        depth: int,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
    ) -> torch.Tensor:
        model = self.model
        # pos_ids: [B, S] -> cos/sin: [B, 1, S, head_dim]
        cos = model.rope_cos[pos_ids].unsqueeze(1)
        sin = model.rope_sin[pos_ids].unsqueeze(1)

        h = model.embedding(ids) * model.embedding_multiplier
        for i, block in enumerate(model.prelude):
            h = self._batched_sandwich_block(
                block, h, cos, sin,
                attn_mask=attn_mask, is_causal=is_causal,
                cache=cache, cache_key=('prelude', 0, i),
            )

        state = step_states
        interval = model.kv_share_interval
        group_kvs = None
        for r in range(depth):
            cat = torch.cat((state, h), dim=-1)
            state = model.adapter(cat)
            loop_idx = model.loop_adapters.clamp_loop(r) if model.loop_adapters is not None else None
            if loop_idx is not None:
                state = state + model.loop_adapters.adapter_loras[loop_idx](cat)
            share_owner = (r % interval) == 0
            new_kvs = [] if (interval > 1 and share_owner) else None
            for i, block in enumerate(model.core):
                lora = model.loop_adapters.block_loras[loop_idx][i] if loop_idx is not None else None
                if interval == 1:
                    state = self._batched_sandwich_block(
                        block, state, cos, sin,
                        attn_mask=attn_mask, is_causal=is_causal,
                        cache=cache, cache_key=('core', r, i), lora=lora,
                    )
                elif share_owner:
                    state, kv_i = self._batched_sandwich_block(
                        block, state, cos, sin,
                        attn_mask=attn_mask, is_causal=is_causal,
                        cache=cache, cache_key=('core', r, i), lora=lora, return_kv=True,
                    )
                    new_kvs.append(kv_i)
                else:
                    state = self._batched_sandwich_block(
                        block, state, cos, sin,
                        attn_mask=attn_mask, is_causal=is_causal,
                        cache=cache, cache_key=None, lora=lora, shared_kv=group_kvs[i],
                    )
            if new_kvs is not None:
                group_kvs = new_kvs

        x = model.final_norm(state)
        for i, block in enumerate(model.coda):
            x = self._batched_sandwich_block(
                block, x, cos, sin,
                attn_mask=attn_mask, is_causal=is_causal,
                cache=cache, cache_key=('coda', 0, i),
            )
        x = model.final_norm(x)
        cache.position += ids.shape[1]
        return model.lm_head(x[:, -1]).float()

    @torch.inference_mode()
    def generate_batch_greedy(
        self,
        prompts_ids: list[list[int]],
        *,
        depth: int = 8,
        max_new_tokens: int = 512,
        seed: int = 42,
        compact: bool = True,
    ) -> list[dict[str, Any]]:
        """Exact batched greedy generation mathematically equivalent to B=1 Generator.generate."""
        bsz = len(prompts_ids)
        if bsz == 0:
            return []

        lens = [len(p) for p in prompts_ids]
        p_max = max(lens)
        pads = [p_max - l for l in lens]
        if p_max + max_new_tokens > self.context:
            raise ValueError(f"Batch max_prompt({p_max}) + max_new_tokens({max_new_tokens}) > context({self.context})")

        d_model = self.model.config.d_model
        input_ids = torch.zeros((bsz, p_max), dtype=torch.long, device=self.device)
        prefill_pos = torch.zeros((bsz, p_max), dtype=torch.long, device=self.device)
        prefill_states = torch.zeros((bsz, p_max, d_model), dtype=self.dtype, device=self.device)
        decode_states = torch.zeros((bsz, max_new_tokens, d_model), dtype=self.dtype, device=self.device)
        valid_keys = torch.ones((bsz, p_max + max_new_tokens), dtype=torch.bool, device=self.device)

        for b, (seq, L, pad) in enumerate(zip(prompts_ids, lens, pads)):
            input_ids[b, pad:] = torch.tensor(seq, dtype=torch.long, device=self.device)
            prefill_pos[b, pad:] = torch.arange(L, dtype=torch.long, device=self.device)
            if pad > 0:
                valid_keys[b, :pad] = False
            full_state = self._single_initial_state(L + max_new_tokens, seed=seed)[0]
            prefill_states[b, pad:] = full_state[:L]
            decode_states[b] = full_state[L:L + max_new_tokens]

        cache = BatchedStaticKVCache(
            batch_size=bsz,
            n_kv_heads=self.model.config.n_kv_heads,
            capacity=p_max + max_new_tokens,
            head_dim=self.model.config.head_dim,
            device=self.device,
            dtype=self.dtype,
        )

        # Prefill mask: exact causal mask intersected with valid_keys, plus diagonal so left-pad
        # query rows never have an all-False softmax row (prevents NaNs in KV buffers).
        has_padding = any(p > 0 for p in pads)
        if has_padding:
            causal_grid = torch.ones((p_max, p_max), dtype=torch.bool, device=self.device).tril()
            diag = torch.eye(p_max, dtype=torch.bool, device=self.device)
            prefill_mask = (valid_keys[:, None, None, :p_max] & causal_grid[None, None, :, :]) | diag[None, None, :, :]
            logits = self._batched_cached_step(
                input_ids, prefill_pos, prefill_states, cache, depth,
                attn_mask=prefill_mask, is_causal=False,
            )
        else:
            logits = self._batched_cached_step(
                input_ids, prefill_pos, prefill_states, cache, depth,
                attn_mask=None, is_causal=(p_max > 1),
            )

        generated: list[list[int]] = [[] for _ in range(bsz)]
        active_orig = list(range(bsz))
        next_pos = torch.tensor(lens, dtype=torch.long, device=self.device)  # [active_B]

        for step in range(max_new_tokens):
            tokens = logits.argmax(dim=-1)  # [active_B]
            tok_list = tokens.tolist()

            still_active_local = []
            for local_i, tok in enumerate(tok_list):
                orig_i = active_orig[local_i]
                if tok not in self.stop_tokens:
                    generated[orig_i].append(tok)
                    still_active_local.append(local_i)

            if not still_active_local or step + 1 == max_new_tokens:
                break

            # Compact active batch when finished sequences accumulate (100% bit-exact)
            if compact and len(still_active_local) < len(active_orig):
                keep_t = torch.tensor(still_active_local, dtype=torch.long, device=self.device)
                cache.compact(keep_t)
                valid_keys = valid_keys.index_select(0, keep_t).contiguous()
                next_pos = next_pos.index_select(0, keep_t).contiguous()
                decode_states = decode_states.index_select(0, keep_t).contiguous()
                tokens = tokens.index_select(0, keep_t).contiguous()
                active_orig = [active_orig[j] for j in still_active_local]
                has_padding = bool((~valid_keys[:, :p_max]).any().item())

            step_ids = tokens.unsqueeze(1)  # [active_B, 1]
            step_pos = next_pos.unsqueeze(1)  # [active_B, 1]
            step_st = decode_states[:, step:step + 1, :]  # [active_B, 1, D]
            k_len = cache.position + 1
            decode_mask = valid_keys[:, None, None, :k_len] if has_padding else None

            logits = self._batched_cached_step(
                step_ids, step_pos, step_st, cache, depth,
                attn_mask=decode_mask, is_causal=False,
            )
            next_pos = next_pos + 1

        results = []
        for i in range(bsz):
            toks = generated[i]
            results.append({
                'token_ids': toks,
                'text': self.tokenizer.decode(toks, skip_special_tokens=True),
                'input_tokens': lens[i],
                'generated_tokens': len(toks),
            })
        return results

    def generate_chat_all(
        self,
        user_prompts: list[str],
        *,
        depth: int = 8,
        max_new_tokens: int = 512,
        batch_size: int = 64,
        seed: int = 42,
        label: str = '',
    ) -> list[str]:
        """Length-sorted exact batched ChatML generation for a full benchmark split."""
        n = len(user_prompts)
        encoded = [self.encode_chat_prompt(p) for p in user_prompts]
        # Truncate any anomalously long prompt ONLY if needed to fit context - max_new_tokens
        max_prompt_len = self.context - max_new_tokens
        for i, ids in enumerate(encoded):
            if len(ids) > max_prompt_len:
                encoded[i] = ids[:max_prompt_len]

        order = sorted(range(n), key=lambda i: len(encoded[i]))
        outputs: list[str] = [''] * n
        t0 = time.perf_counter()
        total_gen_toks = 0
        done = 0

        for start in range(0, n, batch_size):
            chunk_idx = order[start:start + batch_size]
            chunk_ids = [encoded[i] for i in chunk_idx]
            res_list = self.generate_batch_greedy(
                chunk_ids, depth=depth, max_new_tokens=max_new_tokens, seed=seed, compact=True,
            )
            for idx, res in zip(chunk_idx, res_list):
                outputs[idx] = res['text'].strip()
                total_gen_toks += res['generated_tokens']
            done += len(chunk_idx)
            dt = max(1e-6, time.perf_counter() - t0)
            if label and (done == n or done % (batch_size * 2) == 0 or start == 0):
                print(
                    f"  [{label}] {done}/{n} generated | {total_gen_toks / dt:.1f} agg tok/s | elapsed {dt:.1f}s",
                    flush=True,
                )
        return outputs


# ==============================================================================
# Answer Extraction & Grading Utilities (GSM8K, MATH-500, HumanEval, IFEval)
# ==============================================================================

def extract_gsm8k_numeric(text: str | None) -> str | None:
    if text is None:
        return None
    tail = text.rsplit('####', 1)[-1] if '####' in text else text
    numbers = re.findall(r'-?\d[\d,]*(?:\.\d+)?', tail)
    if not numbers:
        return None
    try:
        return str(Decimal(numbers[-1].replace(',', '')).normalize())
    except InvalidOperation:
        return None


def extract_boxed(text: str | None) -> str | None:
    if text is None:
        return None
    idx = text.rfind('\\boxed{')
    if idx != -1:
        depth = 0
        start = idx + len('\\boxed{')
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    return extract_gsm8k_numeric(text)


def normalize_math_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = ans.strip()
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('$', '').replace('\\,', '').replace('\\!', '').replace('\\left', '').replace('\\right', '')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = s.replace('^{\\circ}', '').replace('^\\circ', '').replace(' ', '')
    if s.endswith('.'):
        s = s[:-1]
    if re.fullmatch(r'-?\d+(?:,\d{3})*(?:\.\d+)?', s):
        try:
            return str(Decimal(s.replace(',', '')).normalize())
        except InvalidOperation:
            pass
    return s


def _latex_to_sympy_expr(expr_str: str):
    """Best-effort safe conversion of simple LaTeX math answers to sympy expressions."""
    import sympy as sp
    s = expr_str.strip()
    if not s or len(s) > 120:
        return None
    # Replace \frac{a}{b} (non-nested and simple nested) iteratively
    for _ in range(4):
        new_s = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'((\1)/(\2))', s)
        if new_s == s:
            break
        s = new_s
    for _ in range(4):
        new_s = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', s)
        if new_s == s:
            break
        s = new_s
    s = s.replace('\\pi', 'pi').replace('\\cdot', '*').replace('\\times', '*').replace('^', '**')
    s = s.replace('{', '(').replace('}', ')')
    if '\\' in s:
        return None
    try:
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
        return parse_expr(s, transformations=standard_transformations + (implicit_multiplication_application,))
    except Exception:
        return None


def math_answers_equal(pred_raw: str | None, gt_raw: str | None) -> bool:
    pred = normalize_math_answer(pred_raw)
    gt = normalize_math_answer(gt_raw)
    if pred is None or gt is None:
        return False
    if pred == gt:
        return True
    try:
        import sympy as sp
        e1 = _latex_to_sympy_expr(pred)
        e2 = _latex_to_sympy_expr(gt)
        if e1 is not None and e2 is not None:
            diff = sp.simplify(e1 - e2)
            if diff == 0:
                return True
    except Exception:
        pass
    return False


def extract_code_block(response: str) -> str:
    fenced = re.search(r'```(?:python|py)?[^\S\n]*\n(.*?)(?:```|\Z)', response, re.S | re.I)
    return (fenced[1] if fenced else response).strip()


def build_humaneval_program(prompt_code: str, response: str, entry_point: str) -> str:
    extracted = extract_code_block(response)
    marker = f"def {entry_point}"
    if marker in extracted:
        prefix = prompt_code.split(marker)[0].strip()
        if prefix and prefix not in extracted:
            if 'def ' in prefix:
                # Preserve starter helper functions (e.g. encode_cyclic, poly) defined before entry_point
                return prefix + "\n\n" + extracted
            missing_imports = [
                line for line in prefix.splitlines()
                if (line.startswith('import ') or line.startswith('from ')) and line not in extracted
            ]
            if missing_imports:
                return "\n".join(missing_imports) + "\n\n" + extracted
        return extracted
    return prompt_code + "\n" + extracted


def execute_humaneval_code(code_str: str, test_str: str, entry_point: str, timeout: int = 5) -> tuple[bool, str]:
    full_script = f"{code_str}\n\n{test_str}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(full_script)
        temp_path = f.name
    try:
        res = subprocess.run(
            [sys.executable, '-I', temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        passed = (res.returncode == 0)
        reason = "passed" if passed else f"returncode_{res.returncode}: {res.stderr.strip()[:120]}"
    except subprocess.TimeoutExpired:
        passed, reason = False, "timeout"
    except Exception as exc:
        passed, reason = False, str(exc)[:120]
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass
    return passed, reason


# ==============================================================================
# Dataset Loaders (datasets 3.x / 4.x / 5.x Parquet-safe + offline fallback)
# ==============================================================================

def load_piqa_validation() -> list[dict[str, Any]]:
    from datasets import load_dataset
    # 1. Local HF cache parquet (when running offline locally)
    local_parquets = glob.glob(os.path.expanduser(
        '~/.cache/huggingface/hub/datasets--ybisk--piqa/snapshots/*/plain_text/validation/*.parquet'
    ))
    if local_parquets:
        return list(load_dataset('parquet', data_files={'validation': local_parquets[0]}, split='validation'))

    # 2. Parquet-native mirror on Hugging Face (compatible with datasets >= 3.0)
    errors = []
    for loader in (
        lambda: load_dataset('baber/piqa', split='validation'),
        lambda: load_dataset(
            'parquet',
            data_files={'validation': 'hf://datasets/ybisk/piqa@refs/convert/parquet/plain_text/validation/0000.parquet'},
            split='validation',
        ),
        lambda: load_dataset('ybisk/piqa', split='validation'),
    ):
        try:
            return list(loader())
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError(f"Failed to load PIQA validation split: {errors}")


def load_mmlu_splits() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from datasets import load_dataset
    dev_local = glob.glob(os.path.expanduser(
        '~/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all/dev-*.parquet'
    ))
    test_local = glob.glob(os.path.expanduser(
        '~/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all/test-*.parquet'
    ))
    if dev_local and test_local:
        dev = list(load_dataset('parquet', data_files={'dev': dev_local[0]}, split='dev'))
        test = list(load_dataset('parquet', data_files={'test': test_local[0]}, split='test'))
        return dev, test
    dev = list(load_dataset('cais/mmlu', 'all', split='dev'))
    test = list(load_dataset('cais/mmlu', 'all', split='test'))
    return dev, test


def load_local_or_hf_json(local_rel: str, hf_loader) -> list[dict[str, Any]]:
    for base in (Path.cwd(), Path(__file__).resolve().parents[1]):
        p = base / local_rel
        if p.exists():
            return json.loads(p.read_text())['records']
    return list(hf_loader())


# ==============================================================================
# Individual Full Benchmark Runners
# ==============================================================================

def bench_performance(eng: FastExactEngine, depths=(4, 6, 8, 16), gen_len: int = 64) -> dict[str, Any]:
    print(f"\n[Bench 1/11] Performance & Throughput Scaling (R={list(depths)}, gen_len={gen_len})...", flush=True)
    prompt = "The deep architecture of neural networks allows for multi-step reasoning through latent state iterations."
    ids = eng.tokenizer.encode(prompt, add_special_tokens=False)
    # Warmup
    _ = eng.generate_batch_greedy([ids], depth=4, max_new_tokens=4, seed=42)
    sync_device(eng.device)

    results = {}
    for r in depths:
        t0 = time.perf_counter()
        res = eng.generate_batch_greedy([ids], depth=r, max_new_tokens=gen_len, seed=42)[0]
        sync_device(eng.device)
        dt = time.perf_counter() - t0
        toks = max(1, res['generated_tokens'])
        tok_s = toks / dt
        ms_tok = (dt / toks) * 1000.0
        eff_layers = 2 + 4 * r + 2
        results[f"R={r}"] = {
            'recurrence': r,
            'effective_layers': eff_layers,
            'ms_per_token': round(ms_tok, 2),
            'tokens_per_sec': round(tok_s, 2),
            'generated_tokens': toks,
        }
        print(f"  R={r:<2d} | {eff_layers:2d} eff layers | {tok_s:6.1f} tok/s ({ms_tok:5.2f} ms/tok)", flush=True)
    return results


def bench_arc_multi_depth(
    eng: FastExactEngine,
    dataset_name: str = 'ARC-Challenge',
    depths: tuple[int, ...] = (1, 2, 4, 6, 8, 16),
    limit: int | None = None,
    max_batch_tokens: int = 8192,
) -> dict[str, Any]:
    from datasets import load_dataset
    t0 = time.perf_counter()
    ds = list(load_dataset('allenai/ai2_arc', dataset_name, split='test'))
    if limit:
        ds = ds[:limit]

    items: list[tuple[list[int], list[int]]] = []
    q_spans: list[tuple[int, int, int]] = []  # (start_idx, num_choices, label_idx)
    for row in ds:
        labels = row['choices']['label']
        if row['answerKey'] not in labels:
            continue
        label_idx = labels.index(row['answerKey'])
        ctx_ids = eng.tokenizer.encode(f"Question: {row['question']}\nAnswer:")
        start = len(items)
        for ch in row['choices']['text']:
            c_ids = eng.tokenizer.encode(" " + ch.strip(), add_special_tokens=False)
            items.append((ctx_ids, c_ids))
        q_spans.append((start, len(row['choices']['text']), label_idx))

    print(
        f"\n[Bench] {dataset_name} (N={len(q_spans)} questions, {len(items)} sequences, depths={list(depths)})...",
        flush=True,
    )
    scores_by_depth = eng.score_continuations_batched(items, depths=depths, max_batch_tokens=max_batch_tokens)

    out = {}
    for d in sorted(depths):
        c_raw = c_norm = 0
        d_scores = scores_by_depth[d]
        for start, k, label_idx in q_spans:
            seg = d_scores[start:start + k]
            pred_raw = max(range(k), key=lambda j: seg[j][0])
            pred_norm = max(range(k), key=lambda j: seg[j][1])
            c_raw += int(pred_raw == label_idx)
            c_norm += int(pred_norm == label_idx)
        total = len(q_spans)
        lo, hi = wilson_ci95(c_norm, total)
        out[f"R={d}"] = {
            'accuracy': c_raw / total,
            'accuracy_norm': c_norm / total,
            'correct_raw': c_raw,
            'correct': c_norm,
            'total': total,
            'ci95_norm': [round(lo, 4), round(hi, 4)],
        }
        print(
            f"  {dataset_name} R={d:<2d} | Raw={c_raw/total*100:.2f}% | "
            f"Length-Norm={format_ci(c_norm, total)} ({c_norm}/{total})",
            flush=True,
        )
    print(f"  Elapsed: {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def bench_openbookqa(eng: FastExactEngine, depth: int = 8, limit: int | None = None, max_batch_tokens: int = 8192) -> dict[str, Any]:
    from datasets import load_dataset
    t0 = time.perf_counter()
    ds = list(load_dataset('allenai/openbookqa', 'main', split='test'))
    if limit:
        ds = ds[:limit]
    items, q_spans = [], []
    for row in ds:
        labels = row['choices']['label']
        if row['answerKey'] not in labels:
            continue
        label_idx = labels.index(row['answerKey'])
        ctx_ids = eng.tokenizer.encode(row['question_stem'])
        start = len(items)
        for ch in row['choices']['text']:
            items.append((ctx_ids, eng.tokenizer.encode(" " + ch.strip(), add_special_tokens=False)))
        q_spans.append((start, len(row['choices']['text']), label_idx))

    print(f"\n[Bench] OpenBookQA (N={len(q_spans)}, R={depth})...", flush=True)
    d_scores = eng.score_continuations_batched(items, depths=(depth,), max_batch_tokens=max_batch_tokens)[depth]
    c_raw = c_norm = 0
    for start, k, label_idx in q_spans:
        seg = d_scores[start:start + k]
        c_raw += int(max(range(k), key=lambda j: seg[j][0]) == label_idx)
        c_norm += int(max(range(k), key=lambda j: seg[j][1]) == label_idx)
    total = len(q_spans)
    lo, hi = wilson_ci95(c_norm, total)
    print(f"  OpenBookQA R={depth} | Raw={c_raw/total*100:.2f}% | Length-Norm={format_ci(c_norm, total)} ({c_norm}/{total}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct_raw': c_raw, 'correct': c_norm, 'total': total, 'ci95_norm': [round(lo, 4), round(hi, 4)]}


def bench_piqa(eng: FastExactEngine, depth: int = 8, limit: int | None = None, max_batch_tokens: int = 8192) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds = load_piqa_validation()
    if limit:
        ds = ds[:limit]
    items, q_spans = [], []
    for row in ds:
        label = int(row['label'])
        ctx_ids = eng.tokenizer.encode(f"Question: {row['goal']}\nAnswer:")
        start = len(items)
        for sol in (row['sol1'], row['sol2']):
            items.append((ctx_ids, eng.tokenizer.encode(" " + sol.strip(), add_special_tokens=False)))
        q_spans.append((start, 2, label))

    print(f"\n[Bench] PIQA (N={len(q_spans)}, R={depth})...", flush=True)
    d_scores = eng.score_continuations_batched(items, depths=(depth,), max_batch_tokens=max_batch_tokens)[depth]
    c_raw = c_norm = 0
    for start, k, label_idx in q_spans:
        seg = d_scores[start:start + k]
        c_raw += int(max(range(k), key=lambda j: seg[j][0]) == label_idx)
        c_norm += int(max(range(k), key=lambda j: seg[j][1]) == label_idx)
    total = len(q_spans)
    lo, hi = wilson_ci95(c_norm, total)
    print(f"  PIQA R={depth} | Raw={c_raw/total*100:.2f}% | Length-Norm={format_ci(c_norm, total)} ({c_norm}/{total}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct_raw': c_raw, 'correct': c_norm, 'total': total, 'ci95_norm': [round(lo, 4), round(hi, 4)]}


def bench_hellaswag(eng: FastExactEngine, depth: int = 8, limit: int | None = None, max_batch_tokens: int = 8192) -> dict[str, Any]:
    from datasets import load_dataset
    t0 = time.perf_counter()
    ds = list(load_dataset('Rowan/hellaswag', split='validation'))
    if limit:
        ds = ds[:limit]
    items, q_spans = [], []
    for row in ds:
        label = int(row['label'])
        ctx_ids = eng.tokenizer.encode(row['ctx'])
        start = len(items)
        for end in row['endings']:
            items.append((ctx_ids, eng.tokenizer.encode(" " + end.lstrip(), add_special_tokens=False)))
        q_spans.append((start, len(row['endings']), label))

    print(f"\n[Bench] HellaSwag (N={len(q_spans)}, {len(items)} sequences, R={depth})...", flush=True)
    d_scores = eng.score_continuations_batched(items, depths=(depth,), max_batch_tokens=max_batch_tokens)[depth]
    c_raw = c_norm = 0
    for start, k, label_idx in q_spans:
        seg = d_scores[start:start + k]
        c_raw += int(max(range(k), key=lambda j: seg[j][0]) == label_idx)
        c_norm += int(max(range(k), key=lambda j: seg[j][1]) == label_idx)
    total = len(q_spans)
    lo, hi = wilson_ci95(c_norm, total)
    print(f"  HellaSwag R={depth} | Raw={c_raw/total*100:.2f}% | Length-Norm={format_ci(c_norm, total)} ({c_norm}/{total}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {'accuracy': c_raw / total, 'accuracy_norm': c_norm / total, 'correct_raw': c_raw, 'correct': c_norm, 'total': total, 'ci95_norm': [round(lo, 4), round(hi, 4)]}


def bench_mmlu_5shot(eng: FastExactEngine, depth: int = 8, per_subject: int | None = None, max_batch_tokens: int = 8192) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev_ds, test_ds = load_mmlu_splits()
    dev_by_subj: dict[str, list[dict[str, Any]]] = {}
    test_by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in dev_ds:
        dev_by_subj.setdefault(row['subject'], []).append(row)
    for row in test_ds:
        test_by_subj.setdefault(row['subject'], []).append(row)

    letters = ['A', 'B', 'C', 'D']
    cand_ids = [eng.tokenizer.encode(f" {l}", add_special_tokens=False)[-1] for l in letters]
    stem_kw = ('math', 'physics', 'chemistry', 'biology', 'computer', 'engineering',
               'statistics', 'astronomy', 'algebra', 'calculus', 'geometry', 'medicine')

    def format_q(r, include_ans: bool = True) -> str:
        s = r['question'].strip() + "\n"
        for idx, ch in enumerate(r['choices']):
            s += f"{letters[idx]}. {ch.strip()}\n"
        s += "Answer:"
        if include_ans:
            s += f" {letters[int(r['answer'])]}\n\n"
        return s

    prompts_ids: list[list[int]] = []
    meta: list[tuple[str, int, bool]] = []
    for subj, rows in sorted(test_by_subj.items()):
        shots = dev_by_subj.get(subj, [])[:5]
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        is_stem = any(k in subj for k in stem_kw)
        subset = rows[:per_subject] if per_subject else rows
        for row in subset:
            q_str = format_q(row, False)
            # Fit inside context by reducing shots only if needed (exact match to eval_grpo_final)
            ids = None
            for k_shots in (5, 3, 2, 1, 0):
                fewshot = header + "".join(format_q(ex, True) for ex in shots[:k_shots])
                cand = eng.tokenizer.encode(fewshot + q_str, add_special_tokens=False)
                if len(cand) <= eng.context - 16:
                    ids = cand
                    break
            if ids is None:
                ids = eng.tokenizer.encode(q_str, add_special_tokens=False)[-(eng.context - 16):]
            prompts_ids.append(ids)
            meta.append((subj, int(row['answer']), is_stem))

    print(f"\n[Bench] MMLU 5-Shot (N={len(prompts_ids)} across {len(test_by_subj)} subjects, R={depth})...", flush=True)
    # Process in chunks of 2000 for live progress reporting
    all_scores: list[list[float]] = []
    chunk_sz = 2000
    for start in range(0, len(prompts_ids), chunk_sz):
        sub = prompts_ids[start:start + chunk_sz]
        all_scores.extend(eng.score_next_token_batched(sub, cand_ids, depth=depth, max_batch_tokens=max_batch_tokens))
        done = min(len(prompts_ids), start + chunk_sz)
        print(f"  [MMLU] {done}/{len(prompts_ids)} scored | elapsed {time.perf_counter()-t0:.1f}s", flush=True)

    correct = total = stem_correct = stem_total = 0
    subj_stats: dict[str, list[int]] = {}
    for scores, (subj, gt, is_stem) in zip(all_scores, meta):
        pred = max(range(4), key=lambda j: scores[j])
        ok = int(pred == gt)
        correct += ok
        total += 1
        if is_stem:
            stem_correct += ok
            stem_total += 1
        st = subj_stats.setdefault(subj, [0, 0])
        st[0] += ok
        st[1] += 1

    lo, hi = wilson_ci95(correct, total)
    print(
        f"  MMLU 5-Shot R={depth} | Overall={format_ci(correct, total)} ({correct}/{total}) | "
        f"STEM={stem_correct/max(1,stem_total)*100:.2f}% ({stem_correct}/{stem_total}) | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        'accuracy': correct / total,
        'correct': correct,
        'total': total,
        'ci95': [round(lo, 4), round(hi, 4)],
        'stem_accuracy': stem_correct / max(1, stem_total),
        'stem_correct': stem_correct,
        'stem_total': stem_total,
        'per_subject': {k: {'correct': v[0], 'total': v[1], 'accuracy': round(v[0] / v[1], 4)} for k, v in sorted(subj_stats.items())},
    }


def bench_humaneval(eng: FastExactEngine, depth: int = 8, limit: int | None = None, batch_size: int = 32) -> dict[str, Any]:
    from datasets import load_dataset
    t0 = time.perf_counter()
    records = load_local_or_hf_json(
        'assets/evaluation/humaneval.json',
        lambda: load_dataset('openai/openai_humaneval', split='test'),
    )
    if limit:
        records = records[:limit]

    prompts = [
        (
            "Complete the following Python function. Return only the complete function and any necessary imports in one Python code block.\n\n"
            f"```python\n{item['prompt'].rstrip()}\n```"
        )
        for item in records
    ]
    print(f"\n[Bench] HumanEval Coding ChatML (N={len(records)}, R={depth}, B={batch_size})...", flush=True)
    responses = eng.generate_chat_all(prompts, depth=depth, max_new_tokens=512, batch_size=batch_size, label='HumanEval')

    correct = 0
    details = []
    for item, resp in zip(records, responses):
        full_code = build_humaneval_program(item['prompt'], resp, item['entry_point'])
        passed, reason = execute_humaneval_code(full_code, item['test'], item['entry_point'], timeout=5)
        if passed:
            correct += 1
        details.append({'task_id': item['task_id'], 'passed': passed, 'reason': reason})

    total = len(records)
    lo, hi = wilson_ci95(correct, total)
    print(f"  HumanEval R={depth} | Pass@1={format_ci(correct, total)} ({correct}/{total}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        'pass_at_1': correct / total,
        'correct': correct,
        'total': total,
        'ci95': [round(lo, 4), round(hi, 4)],
        'mode': 'chatml',
        'details': details,
    }


def bench_gsm8k(eng: FastExactEngine, depth: int = 8, limit: int | None = None, batch_size: int = 64) -> dict[str, Any]:
    from datasets import load_dataset
    t0 = time.perf_counter()
    records = load_local_or_hf_json(
        'assets/evaluation/gsm8k.json',
        lambda: load_dataset('openai/gsm8k', 'main', split='test'),
    )
    if limit:
        records = records[:limit]

    prompts = [
        f"{item['question']}\nExplain your reasoning briefly, then write the final numeric answer after ####."
        for item in records
    ]
    print(f"\n[Bench] GSM8K ChatML (N={len(records)}, R={depth}, B={batch_size})...", flush=True)
    responses = eng.generate_chat_all(prompts, depth=depth, max_new_tokens=384, batch_size=batch_size, label='GSM8K')

    correct = 0
    for item, resp in zip(records, responses):
        gt = extract_gsm8k_numeric(item['answer'])
        pred = extract_gsm8k_numeric(resp)
        if pred is not None and gt is not None and pred == gt:
            correct += 1

    total = len(records)
    lo, hi = wilson_ci95(correct, total)
    print(f"  GSM8K R={depth} | Acc={format_ci(correct, total)} ({correct}/{total}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        'accuracy': correct / total,
        'correct': correct,
        'total': total,
        'ci95': [round(lo, 4), round(hi, 4)],
        'mode': 'chatml',
    }


def bench_math500(eng: FastExactEngine, depth: int = 8, limit: int | None = None, batch_size: int = 64) -> dict[str, Any]:
    from datasets import load_dataset
    t0 = time.perf_counter()
    records = list(load_dataset('HuggingFaceH4/MATH-500', split='test'))
    if limit:
        records = records[:limit]

    prompts = [
        f"Solve the following math problem concisely and put your final answer inside \\boxed{{}}.\n\n{item['problem']}"
        for item in records
    ]
    print(f"\n[Bench] MATH-500 ChatML (N={len(records)}, R={depth}, B={batch_size})...", flush=True)
    responses = eng.generate_chat_all(prompts, depth=depth, max_new_tokens=512, batch_size=batch_size, label='MATH-500')

    correct = 0
    level_stats: dict[str, list[int]] = {}
    for item, resp in zip(records, responses):
        ok = math_answers_equal(extract_boxed(resp), item['answer'])
        if ok:
            correct += 1
        lvl = str(item.get('level', 'unknown'))
        st = level_stats.setdefault(lvl, [0, 0])
        st[0] += int(ok)
        st[1] += 1

    total = len(records)
    lo, hi = wilson_ci95(correct, total)
    print(f"  MATH-500 R={depth} | Acc={format_ci(correct, total)} ({correct}/{total}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        'accuracy': correct / total,
        'correct': correct,
        'total': total,
        'ci95': [round(lo, 4), round(hi, 4)],
        'mode': 'chatml',
        'by_level': {k: {'correct': v[0], 'total': v[1], 'accuracy': round(v[0] / v[1], 4)} for k, v in sorted(level_stats.items())},
    }


def bench_ifeval(eng: FastExactEngine, eval_lib, depth: int = 8, limit: int | None = None, batch_size: int = 64) -> dict[str, Any]:
    from datasets import load_dataset
    from langdetect import DetectorFactory

    t0 = time.perf_counter()
    records = load_local_or_hf_json(
        'assets/evaluation/ifeval.json',
        lambda: load_dataset('google/IFEval', split='train'),
    )
    if limit:
        records = records[:limit]

    prompts = [row['prompt'] for row in records]
    print(f"\n[Bench] IFEval Official (N={len(records)}, R={depth}, B={batch_size})...", flush=True)
    responses = eng.generate_chat_all(prompts, depth=depth, max_new_tokens=512, batch_size=batch_size, label='IFEval')

    strict_ok = loose_ok = inst_strict_ok = inst_loose_ok = inst_total = 0
    for row, resp in zip(records, responses):
        DetectorFactory.seed = 0
        random.seed(0)
        cleaned_kwargs = [{k: v for k, v in spec.items() if v is not None} for spec in row['kwargs']]
        inp = eval_lib.InputExample(
            key=row['key'],
            instruction_id_list=row['instruction_id_list'],
            prompt=row['prompt'],
            kwargs=cleaned_kwargs,
        )
        strict = eval_lib.test_instruction_following_strict(inp, {row['prompt']: resp})
        loose = eval_lib.test_instruction_following_loose(inp, {row['prompt']: resp})
        strict_ok += int(strict.follow_all_instructions)
        loose_ok += int(loose.follow_all_instructions)
        inst_strict_ok += sum(strict.follow_instruction_list)
        inst_loose_ok += sum(loose.follow_instruction_list)
        inst_total += len(row['instruction_id_list'])

    total = len(records)
    lo_s, hi_s = wilson_ci95(strict_ok, total)
    lo_l, hi_l = wilson_ci95(loose_ok, total)
    print(
        f"  IFEval R={depth} | Strict Prompt={format_ci(strict_ok, total)} | "
        f"Loose Prompt={format_ci(loose_ok, total)} | "
        f"Strict Inst={inst_strict_ok/max(1,inst_total)*100:.2f}% | "
        f"Loose Inst={inst_loose_ok/max(1,inst_total)*100:.2f}% | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        'strict_prompt_accuracy': strict_ok / total,
        'loose_prompt_accuracy': loose_ok / total,
        'strict_prompt_correct': strict_ok,
        'loose_prompt_correct': loose_ok,
        'ci95_strict_prompt': [round(lo_s, 4), round(hi_s, 4)],
        'ci95_loose_prompt': [round(lo_l, 4), round(hi_l, 4)],
        'strict_instruction_accuracy': inst_strict_ok / max(1, inst_total),
        'loose_instruction_accuracy': inst_loose_ok / max(1, inst_total),
        'instruction_total': inst_total,
        'total': total,
    }


# ==============================================================================
# Markdown Summary Table Printer
# ==============================================================================

def print_summary_markdown(rec: dict[str, Any]) -> str:
    lines = [
        "\n### Full Official Benchmark Summary (`kavin251/850M-Looped`)",
        "",
        "| Benchmark | Split Size | Metric | Score (95% CI) | Correct / Total |",
        "| :--- | :---: | :--- | :---: | :---: |",
    ]
    rows = [
        ("HumanEval", 'humaneval', 'Pass@1 (ChatML)', 'pass_at_1'),
        ("GSM8K", 'gsm8k', 'Exact Match (ChatML)', 'accuracy'),
        ("MATH-500", 'math500', 'Boxed Match (ChatML)', 'accuracy'),
        ("IFEval (Strict Prompt)", 'ifeval', 'Strict Prompt Acc', 'strict_prompt_accuracy'),
        ("IFEval (Loose Prompt)", 'ifeval', 'Loose Prompt Acc', 'loose_prompt_accuracy'),
        ("PIQA", 'piqa', 'Length-Norm Acc', 'accuracy_norm'),
        ("ARC-Challenge (R=8)", 'arc_challenge', 'Length-Norm Acc', 'accuracy_norm'),
        ("ARC-Challenge (R=16)", 'arc_challenge_r16', 'Length-Norm Acc', 'accuracy_norm'),
        ("ARC-Easy", 'arc_easy', 'Length-Norm Acc', 'accuracy_norm'),
        ("HellaSwag", 'hellaswag', 'Length-Norm Acc', 'accuracy_norm'),
        ("OpenBookQA", 'openbookqa', 'Length-Norm Acc', 'accuracy_norm'),
        ("MMLU (5-shot)", 'mmlu_5shot', '5-shot Acc (57 subj)', 'accuracy'),
    ]
    for title, key, metric, field in rows:
        d = rec.get(key)
        if not d:
            continue
        tot = d.get('total', 0)
        if key == 'ifeval' and 'Strict' in title:
            corr = d.get('strict_prompt_correct', round(d[field] * tot))
        elif key == 'ifeval':
            corr = d.get('loose_prompt_correct', round(d[field] * tot))
        else:
            corr = d.get('correct', round(d[field] * tot))
        lines.append(f"| **{title}** | {tot:,} | {metric} | **{format_ci(corr, tot)}** | {corr:,} / {tot:,} |")

    if 'compute_scaling_arc_challenge' in rec:
        lines.extend([
            "",
            "#### ARC-Challenge Test-Time Compute Scaling (Full Split)",
            "| Depth | Effective Layers | Raw Acc | Length-Norm Acc (95% CI) |",
            "| :---: | :---: | :---: | :---: |",
        ])
        for k, v in rec['compute_scaling_arc_challenge'].items():
            r = int(k.split('=')[1])
            lines.append(
                f"| `{k}` | {2 + 4 * r + 2} | {v['accuracy'] * 100:.2f}% | "
                f"**{format_ci(v['correct'], v['total'])}** |"
            )

    md = "\n".join(lines)
    print(md, flush=True)
    return md


# ==============================================================================
# Main Entrypoint
# ==============================================================================

ALL_SUITES = [
    'perf',
    'arc_challenge',
    'arc_easy',
    'openbookqa',
    'piqa',
    'hellaswag',
    'mmlu',
    'humaneval',
    'gsm8k',
    'math500',
    'ifeval',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo_id', default='kavin251/850M-Looped', help='Hugging Face repo ID (ignored if --checkpoint is set)')
    parser.add_argument('--checkpoint', default=None, help='Optional local path to grpo_final.pt')
    parser.add_argument('--tokenizer', default=None, help='Optional local path to tokenizer directory')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    parser.add_argument('--context', type=int, default=2048, help='RoPE context length (2048 = native rope_factor=1.0)')
    parser.add_argument('--depth', type=int, default=8, help='Default recurrence depth R')
    parser.add_argument('--batch_size_gen', type=int, default=64, help='Batch size for generative benchmarks (64 ideal on L4)')
    parser.add_argument('--max_batch_tokens_mc', type=int, default=8192, help='Token budget per batch for MCQA benchmarks')
    parser.add_argument('--suites', nargs='+', default=['all'], help=f'Suites to run: all or subset of {ALL_SUITES}')
    parser.add_argument('--limit', type=int, default=None, help='Optional cap per suite (for quick smoke tests; omit for full official splits)')
    parser.add_argument('--output', default='full_benchmark_results.json', help='Output JSON path (resumable)')
    parser.add_argument('--overwrite', action='store_true', help='Re-run suites even if already present in --output')
    parser.add_argument('--offline', action='store_true', help='Set HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1')
    args = parser.parse_args()

    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_DATASETS_OFFLINE'] = '1'

    selected = ALL_SUITES if 'all' in args.suites else args.suites
    unknown = [s for s in selected if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"Unknown suites: {unknown}. Choose from {ALL_SUITES}")

    ckpt_path, tok_path, pkg_root = resolve_model_paths(args.repo_id, args.checkpoint, args.tokenizer)
    if pkg_root is not None and str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.overwrite:
        results = json.loads(out_path.read_text())
        print(f"[Resume] Loaded existing results from {out_path}", flush=True)
    else:
        results = {}

    eng = FastExactEngine(ckpt_path, tok_path, device=args.device, context=args.context)

    gpu_name = torch.cuda.get_device_name(0) if eng.device.type == 'cuda' else eng.device.type
    results['metadata'] = {
        'repo_id': None if args.checkpoint else args.repo_id,
        'checkpoint': str(ckpt_path),
        'device': str(eng.device),
        'hardware': gpu_name,
        'torch_version': torch.__version__,
        'dtype': str(eng.dtype),
        'context': args.context,
        'rope_factor': eng.model.rope_factor,
        'default_depth': args.depth,
        'tokens_seen': eng.tokens_seen,
        'phase': eng.phase,
        'enhancements': eng.enhancements,
        'limit': args.limit,
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    rec = results.setdefault('benchmarks', {})

    def save():
        tmp = out_path.with_suffix(out_path.suffix + '.tmp')
        tmp.write_text(json.dumps(results, indent=2))
        tmp.replace(out_path)

    save()
    t_all = time.perf_counter()

    if 'perf' in selected and (args.overwrite or 'performance_scaling' not in rec):
        rec['performance_scaling'] = bench_performance(eng)
        save()

    if 'arc_challenge' in selected and (args.overwrite or 'compute_scaling_arc_challenge' not in rec):
        arc_depths = tuple(sorted({1, 2, 4, 6, 8, 16, args.depth}))
        rec['compute_scaling_arc_challenge'] = bench_arc_multi_depth(
            eng, 'ARC-Challenge', depths=arc_depths, limit=args.limit, max_batch_tokens=args.max_batch_tokens_mc,
        )
        rec['arc_challenge'] = rec['compute_scaling_arc_challenge'][f"R={args.depth}"]
        if 'R=16' in rec['compute_scaling_arc_challenge']:
            rec['arc_challenge_r16'] = rec['compute_scaling_arc_challenge']['R=16']
        save()

    if 'arc_easy' in selected and (args.overwrite or 'arc_easy' not in rec):
        rec['arc_easy'] = bench_arc_multi_depth(
            eng, 'ARC-Easy', depths=(args.depth,), limit=args.limit, max_batch_tokens=args.max_batch_tokens_mc,
        )[f"R={args.depth}"]
        save()

    if 'openbookqa' in selected and (args.overwrite or 'openbookqa' not in rec):
        rec['openbookqa'] = bench_openbookqa(
            eng, depth=args.depth, limit=args.limit, max_batch_tokens=args.max_batch_tokens_mc,
        )
        save()

    if 'piqa' in selected and (args.overwrite or 'piqa' not in rec):
        rec['piqa'] = bench_piqa(
            eng, depth=args.depth, limit=args.limit, max_batch_tokens=args.max_batch_tokens_mc,
        )
        save()

    if 'hellaswag' in selected and (args.overwrite or 'hellaswag' not in rec):
        rec['hellaswag'] = bench_hellaswag(
            eng, depth=args.depth, limit=args.limit, max_batch_tokens=args.max_batch_tokens_mc,
        )
        save()

    if 'mmlu' in selected and (args.overwrite or 'mmlu_5shot' not in rec):
        per_subj = max(1, args.limit // 57) if args.limit else None
        rec['mmlu_5shot'] = bench_mmlu_5shot(
            eng, depth=args.depth, per_subject=per_subj, max_batch_tokens=args.max_batch_tokens_mc,
        )
        save()

    if 'humaneval' in selected and (args.overwrite or 'humaneval' not in rec):
        rec['humaneval'] = bench_humaneval(
            eng, depth=args.depth, limit=args.limit, batch_size=min(args.batch_size_gen, 32),
        )
        save()

    if 'gsm8k' in selected and (args.overwrite or 'gsm8k' not in rec):
        rec['gsm8k'] = bench_gsm8k(
            eng, depth=args.depth, limit=args.limit, batch_size=args.batch_size_gen,
        )
        save()

    if 'math500' in selected and (args.overwrite or 'math500' not in rec):
        rec['math500'] = bench_math500(
            eng, depth=args.depth, limit=args.limit, batch_size=args.batch_size_gen,
        )
        save()

    if 'ifeval' in selected and (args.overwrite or 'ifeval' not in rec):
        roots = [p for p in (pkg_root, Path(__file__).resolve().parents[1], Path.cwd()) if p is not None]
        eval_lib = ensure_ifeval_verifier(roots)
        rec['ifeval'] = bench_ifeval(
            eng, eval_lib, depth=args.depth, limit=args.limit, batch_size=args.batch_size_gen,
        )
        save()

    total_min = (time.perf_counter() - t_all) / 60.0
    results['metadata']['total_elapsed_minutes'] = round(total_min, 2)
    results['markdown_summary'] = print_summary_markdown(rec)
    save()
    print(f"\n[DONE] Completed in {total_min:.2f} min. Full results saved to {out_path}", flush=True)


if __name__ == '__main__':
    main()
