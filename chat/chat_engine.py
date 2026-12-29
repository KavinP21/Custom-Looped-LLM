"""Chat Engine for Recurrent-Depth 850M Models (Base Pretrain, SFT, and Enhanced Checkpoints).

Features:
- Preallocated O(1) static KV cache (BF16/FP32 or symmetric per-head-token INT8 ~2x smaller)
- O(1) KV cache rollback on stop-strings so multi-turn base_qa chat stays clean
- Automatic checkpoint detection (foundation.pt, anneal.pt, context_8k.pt, SFT/DPO/GRPO)
- Float32 YaRN RoPE supporting 2K and 8K trained checkpoints
- Anti-repetition min-p sampling, real-time token streaming, and live telemetry
"""

import os
os.environ['HF_HUB_OFFLINE'] = '1'
import math
from pathlib import Path
import time
from typing import Generator, Dict, Any, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer


def default_checkpoint_path() -> str:
    """Prefer the latest post-trained checkpoint (safetensors or .pt), falling back to older snapshots."""
    for candidate in (
        "checkpoints/model.safetensors",
        "checkpoints/grpo_final.safetensors",
        "checkpoints/grpo_final.pt",
        "checkpoints/foundation.pt",
        "checkpoints/step-000052788-phase-00.pt",
        "checkpoints/step-000022944-phase-00.pt",
    ):
        if Path(candidate).is_file():
            return candidate
    if (Path("hf_export") / "model.safetensors").is_file():
        return "hf_export"
    return "checkpoints/grpo_final.pt"


# ==============================================================================
# 1. Float32 RoPE / YaRN Tables
# ==============================================================================

def precompute_dynamic_ntk_freqs(dim: int = 64, max_position: int = 2048, base_theta: float = 50000.0, base_len: int = 2048):
    """Standard RoPE (when max_position <= base_len) or legacy NTK table."""
    inv_freqs_base = 1.0 / (base_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = []
    for pos in range(max_position):
        if pos < base_len:
            freqs.append(pos * inv_freqs_base)
        else:
            scale = pos / base_len
            scaled_theta = base_theta * (scale ** (dim / (dim - 2)))
            inv_freqs_scaled = 1.0 / (scaled_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            freqs.append(pos * inv_freqs_scaled)
    freqs_tensor = torch.stack(freqs, dim=0)
    return torch.cos(freqs_tensor), torch.sin(freqs_tensor)


def precompute_yarn_freqs(dim: int = 64, max_position: int = 2048, base_theta: float = 50000.0,
                          original_context: int = 2048, factor: float = 1.0):
    """Exact YaRN frequency table matching training20b/model.py (float32)."""
    inv = 1.0 / (base_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    magnitude = 1.0
    if factor > 1.0:
        def _corr(rotations):
            return dim * math.log(original_context / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base_theta))
        low = max(math.floor(_corr(32)), 0)
        high = min(math.ceil(_corr(1)), dim - 1)
        if low == high:
            high += 0.001
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0.0, 1.0)
        inv = inv * (1.0 - ramp) + (inv / factor) * ramp
        magnitude = 1.0 + 0.1 * math.log(factor)
    positions = torch.arange(max_position, dtype=torch.float32)
    angles = torch.outer(positions, inv)
    return torch.cos(angles) * magnitude, torch.sin(angles) * magnitude


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    B, S, H, D = x.shape
    x_r2 = x.view(B, S, H, D // 2, 2)
    x0, x1 = x_r2[..., 0], x_r2[..., 1]
    cos_s, sin_s = cos[:S, None, :], sin[:S, None, :]
    out0 = x0 * cos_s - x1 * sin_s
    out1 = x1 * cos_s + x0 * sin_s
    return torch.stack([out0, out1], dim=-1).flatten(3).type_as(x)


# ==============================================================================
# 2. Preallocated O(1) Static / INT8 KV Cache
# ==============================================================================

class ChatKVCache:
    """Preallocated static KV cache (BF16/FP32 or symmetric per-head-token INT8).

    Eliminates per-token O(N^2) torch.cat reallocations, supports O(1) rollback via
    truncate(), and exposes dict-like cache['prelude'|'core'|'coda'] views for
    backward compatibility with tests and inspection utilities.
    """

    def __init__(self, max_context: int, num_prelude: int, num_core_steps: int,
                 num_core_layers: int, num_coda: int, kv_cache_type: str = 'bf16'):
        if kv_cache_type not in ('bf16', 'int8'):
            raise ValueError(f'Unknown kv_cache_type: {kv_cache_type}')
        self.max_context = int(max_context)
        self.num_prelude = int(num_prelude)
        self.num_core_steps = int(num_core_steps)
        self.num_core_layers = int(num_core_layers)
        self.num_coda = int(num_coda)
        self.kv_cache_type = kv_cache_type
        self.position = 0
        self._buffers: Dict[Tuple[str, int, int], Any] = {}
        self._lengths: Dict[Tuple[str, int, int], int] = {}
        self._dtype: Optional[torch.dtype] = None

    @staticmethod
    def _quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(x.float() / scale).clamp(-127.0, 127.0).to(torch.int8)
        return q, scale.to(torch.float16)

    def append(self, key: Tuple[str, int, int], k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        length = self._lengths.get(key, 0)
        if length != self.position:
            raise ValueError('KV cache length does not match the conversation position.')
        S = k.shape[2]
        end = length + S
        if end > self.max_context:
            raise ValueError(f'KV cache capacity ({self.max_context}) exceeded.')
        self._dtype = k.dtype
        if self.kv_cache_type == 'bf16':
            if key not in self._buffers:
                shape = (k.shape[0], k.shape[1], self.max_context, k.shape[3])
                self._buffers[key] = (k.new_empty(shape), v.new_empty(shape))
            bk, bv = self._buffers[key]
            bk[:, :, length:end, :].copy_(k)
            bv[:, :, length:end, :].copy_(v)
            self._lengths[key] = end
            return bk[:, :, :end, :], bv[:, :, :end, :]
        else:
            k_q, k_s = self._quantize(k)
            v_q, v_s = self._quantize(v)
            if key not in self._buffers:
                q_shape = (k.shape[0], k.shape[1], self.max_context, k.shape[3])
                s_shape = (k.shape[0], k.shape[1], self.max_context, 1)
                self._buffers[key] = (
                    torch.empty(q_shape, dtype=torch.int8, device=k.device),
                    torch.empty(q_shape, dtype=torch.int8, device=v.device),
                    torch.empty(s_shape, dtype=torch.float16, device=k.device),
                    torch.empty(s_shape, dtype=torch.float16, device=v.device),
                )
            bk, bv, bks, bvs = self._buffers[key]
            bk[:, :, length:end, :].copy_(k_q)
            bv[:, :, length:end, :].copy_(v_q)
            bks[:, :, length:end, :].copy_(k_s)
            bvs[:, :, length:end, :].copy_(v_s)
            self._lengths[key] = end
            k_out = bk[:, :, :end, :].to(k.dtype) * bks[:, :, :end, :].to(k.dtype)
            v_out = bv[:, :, :end, :].to(v.dtype) * bvs[:, :, :end, :].to(v.dtype)
            return k_out, v_out

    def advance(self, steps: int):
        self.position += int(steps)

    def truncate(self, new_len: int):
        """O(1) rollback of all cached KV slots (used when trimming stop-string tokens)."""
        if new_len < 0 or new_len > self.position:
            raise ValueError(f'Invalid cache truncate length {new_len} (current {self.position})')
        self.position = int(new_len)
        for key in self._lengths:
            self._lengths[key] = self.position

    def get_pair(self, key: Tuple[str, int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        end = self.position
        buf = self._buffers[key]
        if self.kv_cache_type == 'bf16':
            return buf[0][:, :, :end, :], buf[1][:, :, :end, :]
        dtype = self._dtype or torch.float32
        bk, bv, bks, bvs = buf
        return (bk[:, :, :end, :].to(dtype) * bks[:, :, :end, :].to(dtype),
                bv[:, :, :end, :].to(dtype) * bvs[:, :, :end, :].to(dtype))

    def __contains__(self, group: str) -> bool:
        return group in ('prelude', 'core', 'coda')

    def __getitem__(self, group: str):
        if group == 'prelude':
            return [self.get_pair(('prelude', 0, l)) for l in range(self.num_prelude)]
        if group == 'coda':
            return [self.get_pair(('coda', 0, l)) for l in range(self.num_coda)]
        if group == 'core':
            return [
                [self.get_pair(('core', r, l)) for l in range(self.num_core_layers)]
                for r in range(self.num_core_steps)
            ]
        raise KeyError(group)

    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for grp in self._buffers.values() for t in grp)

    def active_bytes(self) -> int:
        if self.max_context == 0:
            return 0
        return int(self.allocated_bytes() * (self.position / self.max_context))


# ==============================================================================
# 3. Model Architecture with Stateful Multi-Layer KV Cache
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        return ((x_f32 * torch.rsqrt(variance + self.eps)) * self.weight.float()).to(input_dtype)


class GatedMLP(nn.Module):
    def __init__(self, d_model: int = 2816, d_ff: int = 7936):
        super().__init__()
        self.gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Attention(nn.Module):
    def __init__(self, d_model: int = 2816, n_heads: int = 44, n_kv_heads: int = 11):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.qkv = nn.Linear(d_model, (n_heads + 2 * n_kv_heads) * self.head_dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.k_bias = nn.Parameter(torch.zeros(n_kv_heads, self.head_dim))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache=None,
                cache_key: Optional[Tuple[str, int, int]] = None):
        B, S, E = x.shape
        qkv = self.qkv(x)
        q_len = self.n_heads * self.head_dim
        kv_len = self.n_kv_heads * self.head_dim
        q = qkv[:, :, :q_len].view(B, S, self.n_heads, self.head_dim) + self.q_bias
        k = qkv[:, :, q_len:q_len + kv_len].view(B, S, self.n_kv_heads, self.head_dim) + self.k_bias
        v = qkv[:, :, q_len + kv_len:].view(B, S, self.n_kv_heads, self.head_dim)

        q = apply_rotary_emb(q, cos, sin).transpose(1, 2)
        k = apply_rotary_emb(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)

        if isinstance(kv_cache, ChatKVCache):
            k, v = kv_cache.append(cache_key, k, v)
            new_cache = kv_cache
        else:
            if kv_cache is not None:
                past_k, past_v = kv_cache
                if past_k is not None:
                    k = torch.cat([past_k, k], dim=2)
                    v = torch.cat([past_v, v], dim=2)
            new_cache = (k, v)

        k_rep = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_rep = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        # SDPA's non-square causal mask is upper-left aligned. With cached
        # history, query i must see keys through past_len + i instead.
        past_len = k.shape[2] - S
        mask = None
        if past_len > 0 and S > 1:
            query_positions = past_len + torch.arange(S, device=x.device)
            key_positions = torch.arange(k.shape[2], device=x.device)
            mask = key_positions[None, :] <= query_positions[:, None]
        out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=mask, is_causal=(past_len == 0 and S > 1)
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, S, E)), new_cache


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 2816, n_heads: int = 44, n_kv_heads: int = 11, d_ff: int = 7936, eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps)
        self.attention = Attention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model, eps)
        self.norm3 = RMSNorm(d_model, eps)
        self.mlp = GatedMLP(d_model, d_ff)
        self.norm4 = RMSNorm(d_model, eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache=None,
                cache_key: Optional[Tuple[str, int, int]] = None):
        attn_out, new_cache = self.attention(self.norm1(x), cos, sin, kv_cache=kv_cache, cache_key=cache_key)
        x = self.norm2(attn_out + x)
        x = self.norm4(self.mlp(self.norm3(x)) + x)
        return x, new_cache


class SuperchargedRecurrentModel(nn.Module):
    def __init__(self, d_model=2816, vocab_size=49152, n_heads=44, n_kv_heads=11,
                 d_ff=7936, prelude_layers=2, core_layers=4, coda_layers=2,
                 max_context=2048, tie_embeddings=True, rope_factor=1.0):
        super().__init__()
        self.d_model = d_model
        self.max_context = int(max_context)
        self.rope_factor = float(rope_factor)
        self.embedding = nn.Embedding(vocab_size, d_model)
        def block():
            return TransformerBlock(d_model, n_heads, n_kv_heads, d_ff)
        self.prelude = nn.ModuleList([block() for _ in range(prelude_layers)])
        self.adapter = nn.Linear(d_model * 2, d_model, bias=False)
        self.core = nn.ModuleList([block() for _ in range(core_layers)])
        self.coda = nn.ModuleList([block() for _ in range(coda_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        cos, sin = precompute_yarn_freqs(
            dim=d_model // n_heads, max_position=self.max_context,
            base_theta=50000.0, original_context=2048, factor=self.rope_factor,
        )
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def _apply(self, fn, recurse=True):
        # A model-wide bf16 cast must not round the position tables.
        cos, sin = self.cos, self.sin
        super()._apply(fn, recurse)
        self.cos = cos.to(device=self.embedding.weight.device, dtype=torch.float32)
        self.sin = sin.to(device=self.embedding.weight.device, dtype=torch.float32)
        return self

    def initial_state(self, h, pos_offset, state_seed):
        # Match training20b/reference/model.py: exact N(0, 2/5) truncated at 3 sigma
        # (std = sqrt(2/5) ≈ 0.6325, aligned with embedding_scale = sqrt(d_model)).
        std = math.sqrt(2.0 / 5.0)
        lower = 0.5 * (1.0 + math.erf(-3.0 / math.sqrt(2.0)))
        upper = 0.5 * (1.0 + math.erf(3.0 / math.sqrt(2.0)))
        if state_seed is None:
            uniform = torch.rand(h.shape, device=h.device, dtype=torch.float32)
            uniform = lower + (upper - lower) * uniform
            state = torch.erfinv(2.0 * uniform - 1.0) * (std * math.sqrt(2.0))
            return state.to(h.dtype)
        # One CPU RNG stream per absolute position: identical state whether
        # prefilling a whole conversation, appending a turn, or decoding a token.
        gen = torch.Generator(device='cpu')
        rows = []
        for pos in range(pos_offset, pos_offset + h.shape[1]):
            gen.manual_seed(state_seed + pos)
            u = lower + (upper - lower) * torch.rand((h.shape[0], self.d_model), dtype=torch.float32, generator=gen)
            rows.append(torch.erfinv(2.0 * u - 1.0) * (std * math.sqrt(2.0)))
        return torch.stack(rows, dim=1).to(device=h.device, dtype=h.dtype)

    @torch.inference_mode()
    def forward_step(self, input_ids: torch.Tensor, pos_offset: int, caches=None, num_steps: int = 16,
                     state_seed: int = 42, logits_to_keep: int = 0, kv_cache_type: str = 'bf16'):
        B, S = input_ids.shape
        if S < 1 or pos_offset < 0 or pos_offset + S > self.max_context:
            raise ValueError(f"Input exceeds the {self.max_context}-token context window.")
        if num_steps < 1:
            raise ValueError('Recurrent depth must be positive.')

        use_static = caches is None or isinstance(caches, ChatKVCache)
        if caches is None:
            if pos_offset != 0:
                raise ValueError('A nonzero position requires the preceding KV cache.')
            caches = ChatKVCache(
                self.max_context, len(self.prelude), num_steps, len(self.core), len(self.coda),
                kv_cache_type=kv_cache_type,
            )
        elif isinstance(caches, ChatKVCache):
            if (caches.num_prelude != len(self.prelude)
                    or caches.num_core_steps != num_steps
                    or caches.num_core_layers != len(self.core)
                    or caches.num_coda != len(self.coda)):
                raise ValueError('Cache depth does not match the model; rebuild from history.')
            if caches.position != pos_offset:
                raise ValueError('KV cache length does not match the conversation position.')
        else:
            if (len(caches['prelude']) != len(self.prelude)
                    or len(caches['core']) != num_steps
                    or any(len(step) != len(self.core) for step in caches['core'])
                    or len(caches['coda']) != len(self.coda)):
                raise ValueError('Cache depth does not match the model; rebuild from history.')
            entries = caches['prelude'] + [c for step in caches['core'] for c in step] + caches['coda']
            if any(k.shape[2] != pos_offset or v.shape[2] != pos_offset for k, v in entries):
                raise ValueError('KV cache length does not match the conversation position.')

        cos, sin = self.cos[pos_offset:pos_offset + S], self.sin[pos_offset:pos_offset + S]
        h = self.embedding(input_ids) * math.sqrt(self.d_model)

        if use_static:
            for l, block in enumerate(self.prelude):
                h, _ = block(h, cos, sin, kv_cache=caches, cache_key=('prelude', 0, l))
            state = self.initial_state(h, pos_offset, state_seed)
            for r in range(num_steps):
                state = self.adapter(torch.cat([state, h], dim=-1))
                for l, block in enumerate(self.core):
                    state, _ = block(state, cos, sin, kv_cache=caches, cache_key=('core', r, l))
            x = self.final_norm(state)
            for l, block in enumerate(self.coda):
                x, _ = block(x, cos, sin, kv_cache=caches, cache_key=('coda', 0, l))
            x = self.final_norm(x)
            caches.advance(S)
            if logits_to_keep < 0:
                raise ValueError('logits_to_keep must be nonnegative')
            logits = self.lm_head(x[:, -logits_to_keep:] if logits_to_keep else x)
            return logits, caches

        # Legacy dict cache path
        new_prelude_caches = []
        for l, block in enumerate(self.prelude):
            h, c = block(h, cos, sin, kv_cache=caches['prelude'][l])
            new_prelude_caches.append(c)
        state = self.initial_state(h, pos_offset, state_seed)
        new_core_caches = []
        for r in range(num_steps):
            state = self.adapter(torch.cat([state, h], dim=-1))
            step_r_caches = []
            for l, block in enumerate(self.core):
                state, c = block(state, cos, sin, kv_cache=caches['core'][r][l])
                step_r_caches.append(c)
            new_core_caches.append(step_r_caches)
        x = self.final_norm(state)
        new_coda_caches = []
        for l, block in enumerate(self.coda):
            x, c = block(x, cos, sin, kv_cache=caches['coda'][l])
            new_coda_caches.append(c)
        x = self.final_norm(x)
        if logits_to_keep < 0:
            raise ValueError('logits_to_keep must be nonnegative')
        logits = self.lm_head(x[:, -logits_to_keep:] if logits_to_keep else x)
        return logits, {'prelude': new_prelude_caches, 'core': new_core_caches, 'coda': new_coda_caches}


# ==============================================================================
# 4. Sampling and Routing
# ==============================================================================

def route_depth_budget(prompt_text: str) -> Tuple[int, str]:
    p = prompt_text.lower()
    deep_signals = ['why', 'explain', 'mechanism', 'solve', 'calculate', 'how many', 'math',
                    'proof', 'step by step', 'python', 'code', 'science', 'physics', 'what is', 'compare']
    if any(sig in p for sig in deep_signals):
        return 8, "Auto route (R=8)"
    creative_signals = ['write', 'story', 'poem', 'description', 'creative', 'draft', 'compose', 'engaging', 'dialogue']
    if any(sig in p for sig in creative_signals):
        return 6, "Auto route (R=6)"
    return 4, "Auto route (R=4)"


def sample_next_token(logits: torch.Tensor, generated_tokens: List[int], temperature: float = 0.7,
                      min_p: float = 0.05, repetition_penalty: float = 1.15, no_repeat_ngram_size: int = 4) -> int:
    logits = logits.clone()

    if repetition_penalty > 1.0 and len(generated_tokens) > 0:
        seen = torch.tensor(sorted(set(generated_tokens[-64:])), device=logits.device)
        values = logits[0, seen]
        logits[0, seen] = torch.where(values > 0, values / repetition_penalty,
                                      values * repetition_penalty)

    if no_repeat_ngram_size > 0 and len(generated_tokens) >= no_repeat_ngram_size:
        prefix = tuple(generated_tokens[-(no_repeat_ngram_size - 1):]) if no_repeat_ngram_size > 1 else ()
        banned = []
        for i in range(len(generated_tokens) - no_repeat_ngram_size + 1):
            if tuple(generated_tokens[i:i + no_repeat_ngram_size - 1]) == prefix:
                banned.append(generated_tokens[i + no_repeat_ngram_size - 1])
        if banned:
            logits[0, banned] = -1e9

    if temperature <= 0.01:
        return int(logits.argmax(dim=-1).item())

    probs = F.softmax(logits.float() / temperature, dim=-1)

    if min_p > 0.0:
        p_max = probs.max().item()
        threshold = p_max * min_p
        probs[probs < threshold] = 0.0
        sum_p = probs.sum()
        if sum_p > 0:
            probs = probs / sum_p
        else:
            return int(logits.argmax(dim=-1).item())

    return int(torch.multinomial(probs, num_samples=1).item())


# ==============================================================================
# 5. Multi-Turn Chat Session
# ==============================================================================

class ChatSession:
    """Stateful Multi-Turn Chatting Session with static/INT8 KV cache & clean rollback."""

    MAX_CONTEXT = 2048
    BASE_CONTEXT = 2048

    BASE_QA_ANCHOR = (
        "The following is a helpful, accurate, and concise conversation between a User and an AI Assistant.\n\n"
        "User: Write a Python function that checks if a number is even.\n"
        "Assistant: ```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```\n\n"
        "User: Hi! Who are you?\n"
        "Assistant: Hello! I'm an AI assistant. I can answer questions, explain ideas, and help with writing, math, and code.\n\n"
        "User: Explain in two sentences why the sky looks blue.\n"
        "Assistant: Sunlight contains all colors of the visible spectrum, and molecules in Earth's atmosphere scatter shorter blue wavelengths much more strongly than longer red wavelengths. That scattered blue light reaches our eyes from every direction in the sky.\n\n"
        "User: What is the capital of France?\n"
        "Assistant: The capital of France is Paris.\n\n"
    )

    def __init__(self, model: SuperchargedRecurrentModel, tokenizer: AutoTokenizer,
                 device: str = 'mps', is_base_model: bool = False, kv_cache_type: str = 'bf16'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.is_base_model = is_base_model
        self.kv_cache_type = kv_cache_type
        self.MAX_CONTEXT = model.max_context
        self.BASE_CONTEXT = model.max_context
        self.stop_tokens = {0, 2}  # <|endoftext|>, <|im_end|>
        self.reset()

    def set_kv_cache_type(self, kv_cache_type: str):
        if kv_cache_type not in ('bf16', 'int8'):
            raise ValueError('kv_cache_type must be "bf16" or "int8"')
        if kv_cache_type != self.kv_cache_type:
            self.kv_cache_type = kv_cache_type
            # Rebuild existing KV cache cleanly on next turn if conversation already started
            if self.seq_len > 0 and self.conversation_tokens:
                full_past = torch.tensor([self.conversation_tokens], device=self.device, dtype=torch.long)
                _, self.cache = self.model.forward_step(
                    full_past, pos_offset=0, caches=None, num_steps=self.last_depth_used,
                    logits_to_keep=1, kv_cache_type=self.kv_cache_type,
                )

    def reset(self):
        """Reset conversation memory, KV cache, and turn statistics."""
        self.cache = None
        self.seq_len = 0
        self.conversation_tokens = []
        self.turns_history = []
        self.total_prompt_tokens = 0
        self.total_generated_tokens = 0
        self.last_depth_used = 6 if self.is_base_model else 8
        self.last_prompt_mode = "auto"

    def _kv_cache_mb(self, r_cap: int) -> Tuple[float, float]:
        """Return (active_mb, reserved_mb) from real static cache buffers."""
        if isinstance(self.cache, ChatKVCache):
            return (self.cache.active_bytes() / (1024 * 1024),
                    self.cache.allocated_bytes() / (1024 * 1024))
        total_layers = 4 + 4 * r_cap
        bytes_per_elem = 1.125 if self.kv_cache_type == 'int8' else 2.0
        bytes_per_token = total_layers * 2 * (11 * 64 * bytes_per_elem)
        mb = (bytes_per_token * self.seq_len) / (1024 * 1024)
        return mb, mb

    @torch.inference_mode()
    def stream_chat(
        self,
        user_message: str,
        depth_mode: str = "6",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        min_p: float = 0.05,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 0,
        prompt_mode: str = "auto",
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream assistant response token by token, yielding tokens and stats."""
        if str(depth_mode).isdigit() and int(depth_mode) in (4, 5, 6, 8, 16):
            r_cap = int(depth_mode)
            route_name = f"Manual Override (R={r_cap})"
        else:
            r_cap, route_name = route_depth_budget(user_message)

        resolved_mode = prompt_mode
        if resolved_mode == "auto":
            resolved_mode = "base_qa" if self.is_base_model else "chatml"

        if resolved_mode == "raw":
            prompt_turn = user_message if self.seq_len == 0 else ("\n" + user_message)
            eos_text = ""
            stop_strings = ()
        elif resolved_mode == "base_qa":
            prefix = self.BASE_QA_ANCHOR if self.seq_len == 0 else ""
            prompt_turn = f"{prefix}User: {user_message.strip()}\nAssistant:"
            eos_text = "\n\n"
            stop_strings = ("\nUser:", "\nHuman:", "\nQuestion:", "\nuser:", "\n\n\n",
                            "\n\ndef ", "\n\nimport ", "\n\nclass ", "\n\nfrom ")
        else:
            prompt_turn = f"<|im_start|>user\n{user_message.strip()}<|im_end|>\n<|im_start|>assistant\n"
            eos_text = "<|im_end|>\n"
            stop_strings = ()

        turn_ids = self.tokenizer.encode(prompt_turn, add_special_tokens=False)
        eos_ids = self.tokenizer.encode(eos_text, add_special_tokens=False) if eos_text else []
        available = self.MAX_CONTEXT - self.seq_len - len(turn_ids) - len(eos_ids)
        if max_new_tokens < 1 or available < 1:
            yield {'type': 'error', 'message': (
                f'Not enough space in the {self.MAX_CONTEXT:,}-token context window. '
                'Reset the conversation or shorten the message; max tokens must be positive.'
            )}
            return
        max_new_tokens = min(max_new_tokens, available)

        # Rebuild cache cleanly if recurrent depth changed mid-session
        if self.seq_len > 0 and self.cache is not None and self.last_depth_used != r_cap:
            full_past = torch.tensor([self.conversation_tokens], device=self.device, dtype=torch.long)
            _, self.cache = self.model.forward_step(
                full_past, pos_offset=0, caches=None, num_steps=r_cap,
                logits_to_keep=1, kv_cache_type=self.kv_cache_type,
            )
        self.last_depth_used = r_cap

        turn_tensor = torch.tensor([turn_ids], device=self.device, dtype=torch.long)
        effective_layers = 4 + 4 * r_cap

        yield {
            "type": "start",
            "depth": r_cap,
            "route_name": route_name,
            "prompt_mode": resolved_mode,
            "kv_cache_type": self.kv_cache_type,
            "effective_layers": effective_layers,
            "prompt_tokens": len(turn_ids),
            "prev_context_tokens": self.seq_len,
        }

        if self.device == 'mps':
            torch.mps.synchronize()
        t_prefill_start = time.perf_counter()
        logits, self.cache = self.model.forward_step(
            turn_tensor,
            pos_offset=self.seq_len,
            caches=self.cache,
            num_steps=r_cap,
            logits_to_keep=1,
            kv_cache_type=self.kv_cache_type,
        )
        if self.device == 'mps':
            torch.mps.synchronize()
        prefill_duration = time.perf_counter() - t_prefill_start
        self.seq_len += len(turn_ids)
        self.conversation_tokens.extend(turn_ids)
        self.total_prompt_tokens += len(turn_ids)
        pre_gen_len = self.seq_len

        new_tokens = []
        curr_logits = logits[:, -1, :].clone()
        t_decode_start = time.perf_counter()
        first_token_time = None
        full_text_so_far = ""

        for step in range(max_new_tokens):
            next_token = sample_next_token(
                curr_logits,
                generated_tokens=new_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

            if next_token in self.stop_tokens:
                break

            new_tokens.append(next_token)
            curr_full_text = self.tokenizer.decode(new_tokens, skip_special_tokens=False).replace("<|im_end|>", "")
            hit_stop = None
            if stop_strings:
                for s in stop_strings:
                    if s in curr_full_text:
                        hit_stop = s
                        break
            if hit_stop is not None:
                clean_text = curr_full_text.split(hit_stop, 1)[0]
                delta = clean_text[len(full_text_so_far):]
                full_text_so_far = clean_text
                # Roll back any stop-string prefix tokens from KV cache in O(1) so Turn 2+ stays clean!
                keep_k = len(new_tokens) - 1
                while keep_k > 0:
                    prefix_text = self.tokenizer.decode(new_tokens[:keep_k], skip_special_tokens=False)
                    if len(prefix_text) <= len(clean_text) and not any(s in prefix_text for s in stop_strings):
                        break
                    keep_k -= 1
                new_tokens = new_tokens[:keep_k]
                target_len = pre_gen_len + keep_k
                if isinstance(self.cache, ChatKVCache) and target_len <= self.cache.position:
                    self.cache.truncate(target_len)
                self.seq_len = target_len
                self.conversation_tokens = self.conversation_tokens[:target_len]
                if delta:
                    yield {"type": "token", "delta": delta, "token_id": next_token, "step": step + 1}
                break

            safe_end = len(curr_full_text)
            if stop_strings:
                for s in stop_strings:
                    for k in range(min(len(s) - 1, len(curr_full_text)), 0, -1):
                        if curr_full_text.endswith(s[:k]):
                            safe_end = min(safe_end, len(curr_full_text) - k)
                            break

            safe_text = curr_full_text[:safe_end]
            delta = safe_text[len(full_text_so_far):]
            full_text_so_far = safe_text

            tok_tensor = torch.tensor([[next_token]], device=self.device, dtype=torch.long)
            out_logits, self.cache = self.model.forward_step(
                tok_tensor,
                pos_offset=self.seq_len,
                caches=self.cache,
                num_steps=r_cap,
                logits_to_keep=1,
                kv_cache_type=self.kv_cache_type,
            )
            self.seq_len += 1
            self.conversation_tokens.append(next_token)
            curr_logits = out_logits[:, -1, :].clone()
            if step == 0:
                if self.device == 'mps':
                    torch.mps.synchronize()
                first_token_time = time.perf_counter()
            if delta:
                yield {"type": "token", "delta": delta, "token_id": next_token, "step": step + 1}

        # Flush any buffered non-stop suffix if generation ended via EOS or max_new_tokens
        if stop_strings and new_tokens:
            final_decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=False).replace("<|im_end|>", "")
            if len(final_decoded) > len(full_text_so_far):
                rem = final_decoded[len(full_text_so_far):]
                full_text_so_far = final_decoded
                yield {"type": "token", "delta": rem, "token_id": new_tokens[-1], "step": len(new_tokens)}

        if self.device == 'mps':
            torch.mps.synchronize()
        t_decode_end = time.perf_counter()
        decode_duration = max(0.001, t_decode_end - t_decode_start)
        gen_tokens_count = len(new_tokens)
        self.total_generated_tokens += gen_tokens_count

        # Close assistant turn cleanly in cache for subsequent turns
        if eos_ids and self.seq_len + len(eos_ids) <= self.MAX_CONTEXT:
            eos_tensor = torch.tensor([eos_ids], device=self.device, dtype=torch.long)
            _, self.cache = self.model.forward_step(
                eos_tensor, pos_offset=self.seq_len, caches=self.cache,
                num_steps=r_cap, logits_to_keep=1, kv_cache_type=self.kv_cache_type,
            )
            self.seq_len += len(eos_ids)
            self.conversation_tokens.extend(eos_ids)

        total_time = prefill_duration + decode_duration
        ttft_ms = (first_token_time - t_prefill_start) * 1000 if first_token_time else (prefill_duration * 1000)
        tok_speed = gen_tokens_count / decode_duration if gen_tokens_count > 0 else 0.0
        prefill_speed = len(turn_ids) / prefill_duration if prefill_duration > 0 else 0.0
        kv_active_mb, kv_reserved_mb = self._kv_cache_mb(r_cap)

        stats = {
            "prompt_tokens": len(turn_ids),
            "generated_tokens": gen_tokens_count,
            "turn_tokens": len(turn_ids) + gen_tokens_count,
            "context_tokens": self.seq_len,
            "max_context": self.MAX_CONTEXT,
            "base_context": self.BASE_CONTEXT,
            "context_pct": round((self.seq_len / self.MAX_CONTEXT) * 100, 2),
            "is_ntk_active": self.seq_len > self.BASE_CONTEXT,
            "prefill_time_ms": round(prefill_duration * 1000, 1),
            "prefill_speed_tok_s": round(prefill_speed, 1),
            "decode_time_s": round(decode_duration, 2),
            "decode_speed_tok_s": round(tok_speed, 1),
            "ttft_ms": round(ttft_ms, 1),
            "total_time_s": round(total_time, 2),
            "recurrent_depth": r_cap,
            "route_name": route_name,
            "effective_layers": effective_layers,
            "kv_cache_type": self.kv_cache_type,
            "kv_cache_mb": round(kv_active_mb, 2),
            "kv_reserved_mb": round(kv_reserved_mb, 2),
            "full_response": full_text_so_far.strip(),
        }

        self.turns_history.append({
            "user": user_message,
            "assistant": full_text_so_far.strip(),
            "stats": stats,
        })

        yield {"type": "stats", "stats": stats}


# ==============================================================================
# 6. Engine Loader
# ==============================================================================

BASE_PHASE_NAMES = {'foundation', 'anneal', 'context_8k', 'context_16k', 'context_32k'}


class EnhancedRecurrentAdapter:
    """Wraps training20b.inference.Generator for checkpoints with loop_adapters/halting_gate/kv_share_interval."""

    def __init__(self, checkpoint_path: str, tokenizer_path: str, device: str, context: int = 8192, kv_cache_type: str = 'bf16'):
        import sys
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from training20b.inference import Generator
        from training20b.cache import StaticKVCache, QuantizedStaticKVCache

        self._StaticKVCache = StaticKVCache
        self._QuantizedStaticKVCache = QuantizedStaticKVCache
        self.gen = Generator(
            checkpoint_path,
            tokenizer_path=tokenizer_path,
            device=device,
            context=context,
            kv_cache_type=kv_cache_type,
        )
        self.max_context = self.gen.context
        self.device = device
        self._states = None
        self._state_seed = None

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        pos_offset: int,
        caches=None,
        num_steps: int = 8,
        state_seed: int = 42,
        logits_to_keep: Optional[int] = None,
        kv_cache_type: str = 'bf16',
    ):
        if caches is None:
            cache_cls = self._QuantizedStaticKVCache if kv_cache_type == 'int8' else self._StaticKVCache
            caches = cache_cls(self.max_context)
            rng = torch.Generator(device=self.gen.device).manual_seed(state_seed)
            self._states = self.gen._build_states(input_ids.size(0), self.max_context, rng)
            self._state_seed = state_seed
        logits = self.gen.cached_logits(input_ids, caches, self._states, depth=num_steps)
        return logits.unsqueeze(1), caches


class ModelEngine:
    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None,
                 kv_cache_type: str = 'bf16'):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        else:
            self.device = device
        self.checkpoint_path = checkpoint_path or default_checkpoint_path()
        self.kv_cache_type = kv_cache_type
        self.is_base_model = False
        self.step = None
        self.tokens_seen = None
        self.phase_name = None
        self._load()

    def _load(self):
        import gc
        import sys
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from training20b.checkpoint import load_checkpoint_bundle

        ckpt_path = Path(self.checkpoint_path)
        local_tok = repo_root / 'assets/tokenizer'
        if ckpt_path.is_dir() and (ckpt_path / 'tokenizer.json').is_file():
            tok_source = str(ckpt_path)
        elif ckpt_path.parent.is_dir() and (ckpt_path.parent / 'tokenizer.json').is_file():
            tok_source = str(ckpt_path.parent)
        else:
            tok_source = str(local_tok) if local_tok.is_dir() else 'HuggingFaceTB/SmolLM2-360M'
        print(f"[Loading] Initializing tokenizer from {tok_source}...")
        self.tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=True)

        print(f"[Loading] Loading checkpoint from {self.checkpoint_path} to {self.device.upper()}...")
        ckpt = load_checkpoint_bundle(self.checkpoint_path)

        self.step = ckpt.get('step')
        base_tok = ckpt.get('base_tokens', 0)
        add_tok = ckpt.get('additional_tokens', 0)
        self.tokens_seen = ckpt.get('tokens_seen') or (base_tok + add_tok) or None

        cfg = ckpt.get('config', {})
        phases = cfg.get('phases', []) if isinstance(cfg, dict) else []
        phase_idx = ckpt.get('phase_index')
        if ckpt.get('phase'):
            self.phase_name = str(ckpt['phase'])
            self.is_base_model = self.phase_name in BASE_PHASE_NAMES
        elif phase_idx is not None and isinstance(phases, list) and phase_idx < len(phases):
            phase_cfg = phases[phase_idx]
            self.phase_name = phase_cfg.get('name')
            self.is_base_model = (phase_cfg.get('mode') in ('pretrain', 'long'))
        elif 'alignment' not in ckpt and any(tok in str(self.checkpoint_path).lower() for tok in ('phase-00', 'foundation', 'anneal')):
            self.is_base_model = True

        max_ctx = int(ckpt.get('supported_context', 2048))
        rope_factor = float(ckpt.get('rope_factor', max(1.0, max_ctx / 2048.0)))
        enhancements = ckpt.get('enhancements')

        if enhancements:
            del ckpt
            gc.collect()
            self.model = EnhancedRecurrentAdapter(
                self.checkpoint_path,
                tokenizer_path=tok_source,
                device=self.device,
                context=max_ctx,
                kv_cache_type=self.kv_cache_type,
            )
            self.tokenizer = self.model.gen.tokenizer
        else:
            model_cfg = ckpt.get('model_config') or (cfg.get('model') if isinstance(cfg, dict) else None) or {}
            tied = torch.equal(
                ckpt['model']['embedding.weight'],
                ckpt['model'].get('lm_head.weight', ckpt['model']['embedding.weight']),
            )
            dtype = torch.bfloat16 if self.device in ('mps', 'cuda') else torch.float32
            self.model = SuperchargedRecurrentModel(
                d_model=int(model_cfg.get('d_model', 2816)),
                vocab_size=int(model_cfg.get('vocab_size', 49152)),
                n_heads=int(model_cfg.get('n_heads', 44)),
                n_kv_heads=int(model_cfg.get('n_kv_heads', 11)),
                d_ff=int(model_cfg.get('d_ff', 7936)),
                prelude_layers=int(model_cfg.get('prelude_layers', 2)),
                core_layers=int(model_cfg.get('core_layers', 4)),
                coda_layers=int(model_cfg.get('coda_layers', 2)),
                max_context=max_ctx,
                tie_embeddings=tied,
                rope_factor=rope_factor,
            ).to(device=self.device, dtype=dtype)
            self.model.load_state_dict({k: v.to(dtype) for k, v in ckpt['model'].items()})
            self.model.eval()

            for p in self.model.parameters():
                p.requires_grad = False

            del ckpt
            gc.collect()
        if self.device == 'mps':
            torch.mps.empty_cache()

        mode_label = f"Base Pretrain ({self.phase_name or 'Phase 0'}, Base Q&A default)" if self.is_base_model else f"ChatML ({self.phase_name or 'Aligned'})"
        tok_str = f", {self.tokens_seen/1e9:.2f}B tokens" if self.tokens_seen else ""
        print(f"[Ready] Loaded ({self.model.max_context:,}-tok ctx | Static {self.kv_cache_type.upper()} KV | {mode_label}{tok_str}).\n")

    def create_session(self) -> ChatSession:
        return ChatSession(
            self.model, self.tokenizer, device=self.device,
            is_base_model=self.is_base_model, kv_cache_type=self.kv_cache_type,
        )
