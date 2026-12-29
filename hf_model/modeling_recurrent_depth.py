"""Standalone HuggingFace AutoModelForCausalLM implementation for Recurrent-Depth 850M (850M-Looped).

Loads directly from model.safetensors + config.json with trust_remote_code=True,
supporting per-loop LoRA adapters, cross-loop KV sharing (kv_share_interval=2),
O(1) learned HaltingGate early exit, YaRN RoPE (2K -> 8K), and transformers .generate().
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
try:
    from transformers.cache_utils import DynamicLayer
except ImportError:  # transformers < 4.55
    DynamicLayer = None
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_recurrent_depth import RecurrentDepthConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos[None, None, :, :].to(dtype=x.dtype)
    sin = sin[None, None, :, :].to(dtype=x.dtype)
    return x * cos + _rotate_half(x) * sin


def _yarn_frequencies(dim: int, base: float, original_length: int, factor: float) -> tuple[torch.Tensor, float]:
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if factor <= 1.0:
        return inv, 1.0

    def correction(rotations: float) -> float:
        return dim * math.log(original_length / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

    low = max(math.floor(correction(32.0)), 0)
    high = min(math.ceil(correction(1.0)), dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0.0, 1.0)
    return inv * (1.0 - ramp) + (inv / factor) * ramp, 1.0 + 0.1 * math.log(factor)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        normed = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(dtype) * self.weight


class LoopLoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float = 32.0) -> None:
        super().__init__()
        self.scale = float(alpha) / int(rank)
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B) * self.scale


class PerLoopBlockAdapter(nn.Module):
    def __init__(self, config: RecurrentDepthConfig, rank: int, alpha: float = 32.0) -> None:
        super().__init__()
        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim
        self.qkv_lora = LoopLoRALinear(config.hidden_size, q_size + 2 * kv_size, rank, alpha)
        self.out_lora = LoopLoRALinear(config.hidden_size, config.hidden_size, rank, alpha)
        self.gate_up_lora = LoopLoRALinear(config.hidden_size, 2 * config.intermediate_size, rank, alpha)
        self.down_lora = LoopLoRALinear(config.intermediate_size, config.hidden_size, rank, alpha)


class PerLoopCoreAdapters(nn.Module):
    def __init__(self, config: RecurrentDepthConfig, max_loops: int = 8, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.max_loops = int(max_loops)
        self.adapter_loras = nn.ModuleList(
            LoopLoRALinear(2 * config.hidden_size, config.hidden_size, rank, alpha)
            for _ in range(self.max_loops)
        )
        self.block_loras = nn.ModuleList(
            nn.ModuleList(PerLoopBlockAdapter(config, rank, alpha) for _ in range(config.core_layers))
            for _ in range(self.max_loops)
        )

    def clamp_loop(self, iteration: int) -> int:
        return min(int(iteration), self.max_loops - 1)


class HaltingGate(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class LearnedInitState(nn.Module):
    def __init__(self, hidden_size: int, mode: str = "learned") -> None:
        super().__init__()
        self.mode = mode
        self.state = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.blend_logit = nn.Parameter(torch.tensor(0.0))

    def build(self, h: torch.Tensor, noise_fn=None) -> torch.Tensor:
        learned = self.state.to(dtype=h.dtype, device=h.device).expand_as(h)
        if self.mode == "learned" or noise_fn is None:
            return learned
        alpha = torch.sigmoid(self.blend_logit).to(dtype=h.dtype, device=h.device)
        return alpha * learned + (1.0 - alpha) * noise_fn(h)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: RecurrentDepthConfig) -> None:
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        q_size = self.n_heads * self.head_dim
        kv_size = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(config.hidden_size, q_size + 2 * kv_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        if config.qk_bias:
            self.q_bias = nn.Parameter(torch.zeros(self.n_heads, self.head_dim))
            self.k_bias = nn.Parameter(torch.zeros(self.n_kv_heads, self.head_dim))
        else:
            self.register_parameter("q_bias", None)
            self.register_parameter("k_bias", None)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        layer_idx: Optional[int] = None,
        lora: Optional[PerLoopBlockAdapter] = None,
        shared_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        batch, length, width = x.shape
        q_size = self.n_heads * self.head_dim
        kv_size = self.n_kv_heads * self.head_dim
        past_len = 0

        if shared_kv is not None:
            q = F.linear(x, self.qkv.weight[:q_size])
            if lora is not None:
                q = q + lora.qkv_lora(x)[..., :q_size]
            q = q.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
            if self.q_bias is not None:
                q = q + self.q_bias[None, :, None, :].to(q.dtype)
            q = _apply_rope_single(q, cos, sin)
            k, v = shared_kv
            past_len = k.shape[-2] - length
        else:
            qkv = self.qkv(x)
            if lora is not None:
                qkv = qkv + lora.qkv_lora(x)
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = q.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.q_bias is not None:
                q = q + self.q_bias[None, :, None, :].to(q.dtype)
                k = k + self.k_bias[None, :, None, :].to(k.dtype)
            q = _apply_rope_single(q, cos, sin)
            k = _apply_rope_single(k, cos, sin)
            if past_key_values is not None and layer_idx is not None:
                past_len = past_key_values.get_seq_length(layer_idx)
                k, v = past_key_values.update(k, v, layer_idx)

        kv_out = (k, v) if return_kv else None
        total_kv = k.shape[-2]
        mask = None
        is_causal = False
        if attention_mask is not None and attention_mask.ndim == 2:
            key_ok = attention_mask[:, None, None, :total_kv].bool()
            if length > 1:
                q_pos = past_len + torch.arange(length, device=x.device)
                k_pos = torch.arange(total_kv, device=x.device)
                causal = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
                mask = key_ok & causal
            else:
                mask = key_ok
        elif past_len > 0 and length > 1:
            q_pos = past_len + torch.arange(length, device=x.device)
            k_pos = torch.arange(total_kv, device=x.device)
            mask = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
        elif past_len == 0 and length > 1:
            is_causal = True

        if x.device.type == "cuda":
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=is_causal,
                enable_gqa=(self.n_heads != self.n_kv_heads),
            )
        else:
            repeat = self.n_heads // self.n_kv_heads
            y = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(repeat, dim=1),
                v.repeat_interleave(repeat, dim=1),
                attn_mask=mask,
                is_causal=is_causal,
            )

        y_flat = y.transpose(1, 2).contiguous().view(batch, length, width)
        out = self.out_proj(y_flat)
        if lora is not None:
            out = out + lora.out_lora(y_flat)
        return (out, kv_out) if return_kv else out


class GatedMLP(nn.Module):
    def __init__(self, config: RecurrentDepthConfig) -> None:
        super().__init__()
        self.gate_up = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, lora: Optional[PerLoopBlockAdapter] = None) -> torch.Tensor:
        gu = self.gate_up(x)
        if lora is not None:
            gu = gu + lora.gate_up_lora(x)
        gate, up = gu.chunk(2, dim=-1)
        act = F.silu(gate) * up
        out = self.down_proj(act)
        if lora is not None:
            out = out + lora.down_lora(act)
        return out


class SandwichBlock(nn.Module):
    def __init__(self, config: RecurrentDepthConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm3 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = GatedMLP(config)
        self.norm4 = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        layer_idx: Optional[int] = None,
        lora: Optional[PerLoopBlockAdapter] = None,
        shared_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        attn_res = self.attention(
            self.norm1(x),
            cos,
            sin,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            layer_idx=layer_idx,
            lora=lora,
            shared_kv=shared_kv,
            return_kv=return_kv,
        )
        if return_kv:
            attn_out, kv_out = attn_res
        else:
            attn_out, kv_out = attn_res, None
        x = self.norm2(x + attn_out)
        x = self.norm4(x + self.mlp(self.norm3(x), lora=lora))
        return (x, kv_out) if return_kv else x


class RecurrentDepthForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = RecurrentDepthConfig
    base_model_prefix = ""
    _tied_weights_keys = {"lm_head.weight": "embedding.weight"}
    supports_gradient_checkpointing = False

    def __init__(self, config: RecurrentDepthConfig) -> None:
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList(SandwichBlock(config) for _ in range(config.prelude_layers))
        if config.injection_type in {"concat", "first_only"}:
            self.adapter: nn.Module = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        else:
            self.adapter = nn.Identity()
        self.core = nn.ModuleList(SandwichBlock(config) for _ in range(config.core_layers))
        self.coda = nn.ModuleList(SandwichBlock(config) for _ in range(config.coda_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.loop_adapters: Optional[PerLoopCoreAdapters] = (
            PerLoopCoreAdapters(config, **config.loop_adapters) if config.loop_adapters else None
        )
        self.halting_gate: Optional[HaltingGate] = (
            HaltingGate(config.hidden_size) if config.halting_gate else None
        )
        self.learned_init_state: Optional[LearnedInitState] = (
            LearnedInitState(config.hidden_size, **config.learned_init_state)
            if config.learned_init_state
            else None
        )
        self.kv_share_interval = max(1, int(config.kv_share_interval))

        self._rope_cos: Optional[torch.Tensor] = None
        self._rope_sin: Optional[torch.Tensor] = None
        self._rope_ctx: int = 0
        self._state_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embedding = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def _get_rope(self, seq_len: int, start_pos: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = start_pos + seq_len
        if self._rope_cos is None or self._rope_cos.device != device or need > self._rope_ctx:
            target = max(self.config.original_max_position_embeddings, need)
            factor = 1.0 if target <= self.config.original_max_position_embeddings else max(
                float(self.config.rope_factor),
                float(target) / float(self.config.original_max_position_embeddings),
            )
            inv, mag = _yarn_frequencies(
                self.config.head_dim,
                self.config.rope_theta,
                self.config.original_max_position_embeddings,
                factor,
            )
            angles = torch.outer(torch.arange(target, dtype=torch.float32), inv).repeat_interleave(2, dim=-1)
            self._rope_cos = (angles.cos() * mag).to(device=device)
            self._rope_sin = (angles.sin() * mag).to(device=device)
            self._rope_ctx = target
        return self._rope_cos[start_pos : start_pos + seq_len], self._rope_sin[start_pos : start_pos + seq_len]

    def _sample_init_state(self, h: torch.Tensor, *, state_seed: Optional[int] = None) -> torch.Tensor:
        if self.config.state_init == "zero":
            return torch.zeros_like(h)
        std = math.sqrt(2.0 / 5.0)
        lower = 0.5 * (1.0 + math.erf(-3.0 / math.sqrt(2.0)))
        upper = 0.5 * (1.0 + math.erf(3.0 / math.sqrt(2.0)))
        gen = None
        if state_seed is not None:
            gen = torch.Generator(device=h.device).manual_seed(int(state_seed))
        uniform = torch.rand(h.shape, device=h.device, dtype=torch.float32, generator=gen)
        uniform = lower + (upper - lower) * uniform
        state = torch.erfinv(2.0 * uniform - 1.0) * (std * math.sqrt(2.0))
        return state.to(dtype=h.dtype)

    def _resolve_init_state(
        self,
        h: torch.Tensor,
        *,
        start_pos: int,
        past_key_values: Optional[Cache],
        state_seed: int,
    ) -> torch.Tensor:
        if self.learned_init_state is not None and self.learned_init_state.mode == "learned":
            return self.learned_init_state.build(h)
        if past_key_values is not None:
            key = (id(past_key_values), int(state_seed))
            buf = self._state_cache.get(key)
            need = start_pos + h.shape[1]
            if buf is None or buf.shape[0] != h.shape[0] or buf.shape[1] < need or buf.device != h.device:
                cap = max(need, self.config.max_position_embeddings)
                dummy = torch.empty(h.shape[0], cap, h.shape[2], device=h.device, dtype=h.dtype)
                buf = (
                    self.learned_init_state.build(dummy, noise_fn=lambda x: self._sample_init_state(x, state_seed=state_seed))
                    if self.learned_init_state is not None
                    else self._sample_init_state(dummy, state_seed=state_seed)
                )
                self._state_cache.clear()
                self._state_cache[key] = buf
            return buf[:, start_pos : start_pos + h.shape[1]]
        if self.learned_init_state is not None:
            return self.learned_init_state.build(h, noise_fn=lambda x: self._sample_init_state(x, state_seed=state_seed))
        return self._sample_init_state(h, state_seed=state_seed)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        recurrence_depth: Optional[int] = None,
        halt_threshold: Optional[float] = None,
        min_depth: int = 4,
        state_seed: int = 42,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        depth = int(recurrence_depth if recurrence_depth is not None else self.config.default_recurrence)
        if depth < 1:
            raise ValueError("recurrence_depth must be >= 1")

        use_cache = self.config.use_cache if use_cache is None else use_cache
        interval = self.kv_share_interval
        kv_groups = (depth + interval - 1) // interval
        coda_offset = self.config.prelude_layers + kv_groups * self.config.core_layers
        total_kv_layers = coda_offset + self.config.coda_layers
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if past_key_values is not None and DynamicLayer is not None and hasattr(past_key_values, "layers"):
            while len(past_key_values.layers) < total_kv_layers:
                past_key_values.layers.append(DynamicLayer())

        start_pos = past_key_values.get_seq_length(0) if past_key_values is not None else 0
        seq_len = input_ids.shape[1]
        cos, sin = self._get_rope(seq_len, start_pos, input_ids.device)

        emb_mult = math.sqrt(self.config.hidden_size) if self.config.embedding_scale else 1.0
        h = self.embedding(input_ids) * emb_mult

        for i, block in enumerate(self.prelude):
            h = block(
                h, cos, sin,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                layer_idx=i,
            )

        state = self._resolve_init_state(h, start_pos=start_pos, past_key_values=past_key_values, state_seed=state_seed)
        use_gate = halt_threshold is not None and self.halting_gate is not None
        group_kvs = None
        exit_r = depth - 1

        for r in range(depth):
            cat = torch.cat((state, h), dim=-1)
            state = self.adapter(cat)
            loop_idx = self.loop_adapters.clamp_loop(r) if self.loop_adapters is not None else None
            if loop_idx is not None:
                state = state + self.loop_adapters.adapter_loras[loop_idx](cat)

            share_owner = (r % interval) == 0
            new_kvs = [] if (interval > 1 and share_owner) else None
            group_base = self.config.prelude_layers + (r // interval) * self.config.core_layers
            for i, block in enumerate(self.core):
                lora = self.loop_adapters.block_loras[loop_idx][i] if loop_idx is not None else None
                if interval == 1:
                    state = block(
                        state, cos, sin,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        layer_idx=group_base + i,
                        lora=lora,
                    )
                elif share_owner:
                    state, kv_i = block(
                        state, cos, sin,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        layer_idx=group_base + i,
                        lora=lora,
                        return_kv=True,
                    )
                    new_kvs.append(kv_i)
                else:
                    state = block(
                        state, cos, sin,
                        attention_mask=attention_mask,
                        lora=lora,
                        shared_kv=group_kvs[i],
                    )
            if new_kvs is not None:
                group_kvs = new_kvs

            if use_gate and (r + 1) >= min_depth and (r + 1) < depth:
                gate_prob = float(torch.sigmoid(self.halting_gate(self.final_norm(state[:, -1]))).min().item())
                if gate_prob >= float(halt_threshold):
                    exit_r = r
                    break

        if past_key_values is not None and exit_r < depth - 1:
            src_group = exit_r // interval
            for r_rem in range(exit_r + 1, depth):
                if r_rem % interval != 0:
                    continue
                dst_group = r_rem // interval
                for i in range(self.config.core_layers):
                    src_idx = self.config.prelude_layers + src_group * self.config.core_layers + i
                    dst_idx = self.config.prelude_layers + dst_group * self.config.core_layers + i
                    if hasattr(past_key_values, "layers"):
                        k_src = past_key_values.layers[src_idx].keys
                        v_src = past_key_values.layers[src_idx].values
                    else:
                        k_src, v_src = past_key_values[src_idx]
                    past_key_values.update(k_src[..., -seq_len:, :], v_src[..., -seq_len:, :], dst_idx)

        x = self.final_norm(state)
        for i, block in enumerate(self.coda):
            x = block(
                x, cos, sin,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                layer_idx=coda_offset + i,
            )
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        if past_key_values is not None and past_key_values.get_seq_length(0) > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
            "recurrence_depth": kwargs.get("recurrence_depth", self.config.default_recurrence),
            "halt_threshold": kwargs.get("halt_threshold", None),
            "min_depth": kwargs.get("min_depth", 4),
            "state_seed": kwargs.get("state_seed", 42),
        }
