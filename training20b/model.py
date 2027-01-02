"""Checkpoint-compatible recurrent training model; reference retained for parity.

CUDA uses PyTorch's native Flash SDPA with grouped query attention. No external
inference framework or third-party fused-kernel build is required.
"""
from __future__ import annotations
import contextlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .enhancements import HaltingGate, LearnedInitState, PerLoopCoreAdapters
from .fp8 import convert_model_to_fp8
from .reference.config import ModelConfig
from .reference.model import (
    CausalSelfAttention,
    GatedMLP,
    RMSNorm,
    RecurrentDepthLM,
    SandwichBlock,
    _rotate_half,
    apply_rope,
)
from .triton_kernels import (
    fused_linear_cross_entropy_sum,
    triton_add_rms_norm,
    triton_available,
    triton_rms_norm,
    triton_swiglu,
)


class FusedRMSNorm(RMSNorm):
    def forward(self, x):
        return triton_rms_norm(x, self.weight, self.eps)


class FusedGatedMLP(GatedMLP):
    def forward(self, x):
        return self.down_proj(triton_swiglu(self.gate_up(x)))


class FusedSandwichBlock(SandwichBlock):
    def forward(self, x, cos, sin, *, attention_mask=None, cache=None, cache_key=None):
        attn_out = self.attention(
            self.norm1(x), cos, sin,
            attention_mask=attention_mask, cache=cache, cache_key=cache_key,
        )
        x = triton_add_rms_norm(x, attn_out, self.norm2.weight, self.norm2.eps)
        mlp_out = self.mlp(self.norm3(x))
        return triton_add_rms_norm(x, mlp_out, self.norm4.weight, self.norm4.eps)


def _apply_rope_single(x, cos, sin):
    cos = cos[None, None, :, :].to(dtype=x.dtype)
    sin = sin[None, None, :, :].to(dtype=x.dtype)
    return x * cos + _rotate_half(x) * sin


def yarn_frequencies(dim, base, original_length, factor):
    if factor < 1:
        raise ValueError('RoPE factor must be >= 1')
    inv = 1 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if factor == 1:
        return inv, 1.0
    def correction(rotations):
        return dim * math.log(original_length / (rotations * 2 * math.pi)) / (2 * math.log(base))
    low = max(math.floor(correction(32)), 0)
    high = min(math.ceil(correction(1)), dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    return inv * (1 - ramp) + inv / factor * ramp, 1 + 0.1 * math.log(factor)


class FastAttention(CausalSelfAttention):
    flash_required = False

    def forward(self, x, cos, sin, *, attention_mask=None, cache=None, cache_key=None,
                lora=None, shared_kv=None, return_kv=False):
        if attention_mask is not None and lora is None and shared_kv is None and not return_kv:
            return super().forward(x, cos, sin, attention_mask=attention_mask,
                                   cache=cache, cache_key=cache_key)
        b, length, width = x.shape
        q_size, kv_size = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        if shared_kv is not None:
            q = F.linear(x, self.qkv.weight[:q_size])
            if lora is not None:
                q = q + lora.qkv_lora(x)[..., :q_size]
            q = q.view(b, length, self.n_heads, self.head_dim).transpose(1, 2)
            if self.q_bias is not None:
                q = q + self.q_bias[None, :, None, :].to(q.dtype)
            q = _apply_rope_single(q, cos, sin)
            k, v = shared_kv
            past = cache.position if cache is not None else 0
        else:
            qkv = self.qkv(x)
            if lora is not None:
                qkv = qkv + lora.qkv_lora(x)
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = q.view(b, length, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.q_bias is not None:
                q = q + self.q_bias[None, :, None, :].to(q.dtype)
                k = k + self.k_bias[None, :, None, :].to(k.dtype)
            q, k = apply_rope(q, k, cos, sin)
            past = 0
            if cache is not None:
                if cache_key is None:
                    raise ValueError('cache_key is required when using a KV cache')
                past = cache.position
                k, v = cache.append(cache_key, k, v)
        kv_out = (k, v) if return_kv else None
        mask = None
        if attention_mask is not None:
            if past:
                raise ValueError('padding masks with a populated cache are not supported')
            key_ok = attention_mask[:, None, None, :].bool()
            causal_grid = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
            mask = key_ok & causal_grid[None, None, :, :]
            causal = False
        elif past and length > 1:
            query = past + torch.arange(length, device=x.device)
            keys = torch.arange(past + length, device=x.device)
            mask = keys[None, :] <= query[:, None]
            causal = False
        else:
            causal = past == 0 and length > 1
        if x.device.type == 'cuda':
            # The caller enforces Flash SDPA for the whole forward/backward region.
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=self.n_heads != self.n_kv_heads)
        else:
            repeat = self.n_heads // self.n_kv_heads
            y = F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, 1),
                v.repeat_interleave(repeat, 1), attn_mask=mask, is_causal=causal,
                dropout_p=self.dropout if self.training else 0.0)
        y_flat = y.transpose(1, 2).contiguous().view(b, length, width)
        out = self.out_proj(y_flat)
        if lora is not None:
            out = out + lora.out_lora(y_flat)
        return (out, kv_out) if return_kv else out


def run_sandwich_block(block, x, cos, sin, *, lora=None, cache=None, cache_key=None,
                       shared_kv=None, return_kv=False):
    """Run a SandwichBlock with optional per-loop LoRA and cross-loop KV reuse."""
    if lora is None and shared_kv is None and not return_kv:
        return block(x, cos, sin, cache=cache, cache_key=cache_key)
    attn_in = block.norm1(x)
    attn_res = block.attention(attn_in, cos, sin, cache=cache, cache_key=cache_key,
                               lora=lora, shared_kv=shared_kv, return_kv=return_kv)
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


class TrainingModel(RecurrentDepthLM):
    def __init__(self, config: ModelConfig, *, initialize=True):
        self._initialize = initialize
        super().__init__(config)
        for block in (*self.prelude, *self.core, *self.coda):
            block.attention.__class__ = FastAttention
        self.checkpoint_mode = 'core'
        self.rope_factor = 1.0
        self.original_context = 2048
        self._core_callable = self._core_plain
        self.loss_backend = 'checkpoint'
        self.supervised_only = False
        self.loop_adapters = None
        self.halting_gate = None
        self.learned_init_state = None
        self.kv_share_interval = 1

    def enable_loop_adapters(self, *, max_loops=8, rank=16, alpha=32.0):
        device = self.embedding.weight.device
        dtype = self.embedding.weight.dtype
        self.loop_adapters = PerLoopCoreAdapters(
            self.config, max_loops=max_loops, rank=rank, alpha=alpha
        ).to(device=device, dtype=dtype)
        return self.loop_adapters

    def enable_halting_gate(self):
        device = self.embedding.weight.device
        dtype = self.embedding.weight.dtype
        self.halting_gate = HaltingGate(self.config.d_model).to(device=device, dtype=dtype)
        return self.halting_gate

    def enable_learned_init_state(self, *, mode='learned'):
        device = self.embedding.weight.device
        dtype = self.embedding.weight.dtype
        self.learned_init_state = LearnedInitState(self.config.d_model, mode=mode).to(device=device, dtype=dtype)
        return self.learned_init_state

    def set_kv_share_interval(self, interval: int):
        if int(interval) < 1:
            raise ValueError('kv_share_interval must be >= 1')
        self.kv_share_interval = int(interval)

    def enhancements_config(self):
        if (self.loop_adapters is None and self.halting_gate is None
                and self.learned_init_state is None and self.kv_share_interval == 1):
            return None
        return {
            'loop_adapters': self.loop_adapters.config_dict() if self.loop_adapters is not None else None,
            'halting_gate': self.halting_gate is not None,
            'learned_init_state': self.learned_init_state.config_dict() if self.learned_init_state is not None else None,
            'kv_share_interval': self.kv_share_interval,
        }

    def apply_enhancements_from_dict(self, enh):
        if not enh:
            return
        if enh.get('loop_adapters'):
            self.enable_loop_adapters(**enh['loop_adapters'])
        if enh.get('halting_gate'):
            self.enable_halting_gate()
        if enh.get('learned_init_state'):
            self.enable_learned_init_state(**enh['learned_init_state'])
        if enh.get('kv_share_interval'):
            self.set_kv_share_interval(int(enh['kv_share_interval']))

    def resolve_initial_state(self, h, initial_state=None, *, generator=None):
        if initial_state is not None:
            return initial_state
        if self.learned_init_state is not None:
            return self.learned_init_state.build(
                h, noise_fn=lambda x: self.initialize_state(x, generator=generator)
            )
        return self.initialize_state(h, generator=generator)

    def reset_parameters(self):
        if self._initialize:
            super().reset_parameters()

    def set_rope(self, length, factor=1.0, original_context=2048):
        if length > original_context * factor:
            raise ValueError('Context length exceeds selected RoPE scaling factor')
        self.original_context = original_context
        self.rope_factor = factor
        inv, magnitude = yarn_frequencies(self.config.head_dim, self.config.rope_base,
                                         original_context, factor)
        angles = torch.outer(torch.arange(length, dtype=torch.float32), inv).repeat_interleave(2, -1)
        self.rope_cos = (angles.cos() * magnitude).to(self.embedding.weight.device)
        self.rope_sin = (angles.sin() * magnitude).to(self.embedding.weight.device)
        self.config.block_size = length

    def configure_runtime(self, checkpoint_mode='core', compile_core=False, *, fullgraph=True):
        if checkpoint_mode not in ('core', 'block', 'none'):
            raise ValueError('Unknown checkpoint mode')
        self.checkpoint_mode = checkpoint_mode
        # Recurrence is outside the compiled graph: changing R does not unroll or
        # recompile an entire model. Fixed length/batch variants are profiled first.
        self._core_callable = (torch.compile(self._core_plain, fullgraph=fullgraph, dynamic=False)
                               if compile_core else self._core_plain)

    def enable_fast_training(
        self,
        *,
        use_triton: bool = True,
        use_fp8: bool = False,
        fp8_backend: str = 'auto',
        fp8_recipe: str = 'tensorwise',
        checkpoint_mode: str = 'none',
        compile_core: bool = False,
        fused_ce: bool = True,
    ) -> dict:
        """Enable fused Triton SandwichBlock ops, Hopper FP8 GEMMs, fused CE, and torch.compile.

        Preserves 100% checkpoint state_dict compatibility (no parameter names change).
        """
        triton_active = False
        if use_triton:
            for block in (*self.prelude, *self.core, *self.coda):
                block.__class__ = FusedSandwichBlock
                block.norm1.__class__ = FusedRMSNorm
                block.norm2.__class__ = FusedRMSNorm
                block.norm3.__class__ = FusedRMSNorm
                block.norm4.__class__ = FusedRMSNorm
                block.mlp.__class__ = FusedGatedMLP
            self.final_norm.__class__ = FusedRMSNorm
            triton_active = triton_available()

        fp8_active = 'off'
        if use_fp8:
            fp8_active = convert_model_to_fp8(self, backend=fp8_backend, recipe=fp8_recipe)

        if fused_ce:
            self.loss_backend = 'fused'
        # Custom autograd.Function Triton/native-FP8 ops require fullgraph=False under Dynamo;
        # pure Inductor BF16 or torchao float8 compiles cleanly with fullgraph=True.
        allow_fullgraph = (not use_triton) and (not fp8_active.startswith('native:'))
        self.configure_runtime(
            checkpoint_mode=checkpoint_mode,
            compile_core=compile_core,
            fullgraph=allow_fullgraph,
        )
        return {
            'triton_enabled': bool(use_triton),
            'triton_cuda_active': triton_active,
            'fp8': fp8_active,
            'checkpoint_mode': self.checkpoint_mode,
            'compile_core': bool(compile_core),
            'fullgraph': allow_fullgraph,
            'loss_backend': self.loss_backend,
        }

    def _core_plain(self, state, embedded, cos, sin):
        state = self.adapter(torch.cat((state, embedded), -1))
        for block in self.core:
            if self.checkpoint_mode == 'block' and self.training and torch.is_grad_enabled():
                state = checkpoint(block, state, cos, sin, use_reentrant=False)
            else:
                state = block(state, cos, sin)
        return state

    def _core_step_enhanced(self, iteration, state, embedded, cos, sin, group_kvs):
        cat = torch.cat((state, embedded), -1)
        state = self.adapter(cat)
        loop_idx = self.loop_adapters.clamp_loop(iteration) if self.loop_adapters is not None else None
        if loop_idx is not None:
            state = state + self.loop_adapters.adapter_loras[loop_idx](cat)
        share_owner = (iteration % self.kv_share_interval) == 0
        new_kvs = [] if (self.kv_share_interval > 1 and share_owner) else None
        for i, block in enumerate(self.core):
            lora = self.loop_adapters.block_loras[loop_idx][i] if loop_idx is not None else None
            shared_kv = None if (self.kv_share_interval == 1 or share_owner) else group_kvs[i]
            want_kv = self.kv_share_interval > 1 and share_owner
            if self.checkpoint_mode == 'block' and self.training and torch.is_grad_enabled() and not want_kv and shared_kv is None:
                state = checkpoint(
                    lambda s, c, si, _b=block, _l=lora: run_sandwich_block(_b, s, c, si, lora=_l),
                    state, cos, sin, use_reentrant=False,
                )
            else:
                res = run_sandwich_block(block, state, cos, sin, lora=lora, shared_kv=shared_kv, return_kv=want_kv)
                if want_kv:
                    state, kv_i = res
                    new_kvs.append(kv_i)
                else:
                    state = res
        return state, (new_kvs if new_kvs is not None else group_kvs)

    def _run_coda(self, state, cos, sin):
        x = self.final_norm(state)
        for block in self.coda:
            x = (checkpoint(block, x, cos, sin, use_reentrant=False)
                 if self.training and self.checkpoint_mode != 'none' else block(x, cos, sin))
        return self.final_norm(x)

    def hidden_at_depths(self, ids, *, depths, initial_state=None, neftune_alpha=0.0, return_states=False):
        if self.config.injection_type != 'concat' or self.config.architecture != 'recurrent':
            raise ValueError('This optimized trainer supports the supplied concat recurrent checkpoint')
        depth_list = sorted({int(d) for d in depths})
        if not depth_list or depth_list[0] < 1:
            raise ValueError('Depths must be positive')
        max_depth = depth_list[-1]
        depth_set = set(depth_list)
        cos, sin = self._rope(ids.shape[1], 0, ids.device)
        h = self.embedding(ids) * self.embedding_multiplier
        if self.training and neftune_alpha > 0.0:
            mag = float(neftune_alpha) / math.sqrt(max(1, ids.shape[1] * self.config.d_model))
            h = h + torch.empty_like(h).uniform_(-mag, mag)
        for block in self.prelude:
            h = (checkpoint(block, h, cos, sin, use_reentrant=False)
                 if self.training and self.checkpoint_mode != 'none' else block(h, cos, sin))
        state = self.resolve_initial_state(h, initial_state=initial_state)
        no_grad = max(0, max_depth - self.config.tbptt_steps) if self.training else 0
        plain_core = (self.loop_adapters is None and self.kv_share_interval == 1)
        group_kvs = None
        hiddens = {}
        states_out = {}
        iteration = 0
        while iteration < max_depth:
            if iteration < no_grad:
                with torch.no_grad():
                    if plain_core:
                        state = self._core_callable(state, h, cos, sin)
                    else:
                        state, group_kvs = self._core_step_enhanced(iteration, state, h, cos, sin, group_kvs)
                d = iteration + 1
                if d in depth_set:
                    hiddens[d] = self._run_coda(state, cos, sin)
                    if return_states:
                        states_out[d] = state
                iteration += 1
                continue

            if plain_core and self.training and self.checkpoint_mode == 'core':
                state = checkpoint(self._core_callable, state, h, cos, sin, use_reentrant=False)
                d = iteration + 1
                if d in depth_set:
                    hiddens[d] = self._run_coda(state, cos, sin)
                    if return_states:
                        states_out[d] = state
                iteration += 1
            elif plain_core:
                state = self._core_callable(state, h, cos, sin)
                d = iteration + 1
                if d in depth_set:
                    hiddens[d] = self._run_coda(state, cos, sin)
                    if return_states:
                        states_out[d] = state
                iteration += 1
            elif self.kv_share_interval == 1 and self.training and self.checkpoint_mode == 'core':
                state = checkpoint(
                    lambda s, emb, c, si, _it=iteration: self._core_step_enhanced(_it, s, emb, c, si, None)[0],
                    state, h, cos, sin, use_reentrant=False,
                )
                d = iteration + 1
                if d in depth_set:
                    hiddens[d] = self._run_coda(state, cos, sin)
                    if return_states:
                        states_out[d] = state
                iteration += 1
            elif (self.kv_share_interval > 1 and self.training and self.checkpoint_mode == 'core'
                  and (iteration % self.kv_share_interval) == 0):
                # Checkpoint the entire KV-sharing group (owner + followers) as one pure function.
                group_end = min(max_depth, iteration + self.kv_share_interval)
                has_mid_output = any(mid in depth_set for mid in range(iteration + 1, group_end))
                if not has_mid_output:
                    def _run_kv_group(s, emb, c, si, _start=iteration, _end=group_end):
                        g_kvs = None
                        for it in range(_start, _end):
                            s, g_kvs = self._core_step_enhanced(it, s, emb, c, si, g_kvs)
                        return s

                    state = checkpoint(_run_kv_group, state, h, cos, sin, use_reentrant=False)
                    group_kvs = None
                    if group_end in depth_set:
                        hiddens[group_end] = self._run_coda(state, cos, sin)
                        if return_states:
                            states_out[group_end] = state
                    iteration = group_end
                else:
                    state, group_kvs = self._core_step_enhanced(iteration, state, h, cos, sin, group_kvs)
                    d = iteration + 1
                    if d in depth_set:
                        hiddens[d] = self._run_coda(state, cos, sin)
                        if return_states:
                            states_out[d] = state
                    iteration += 1
            else:
                state, group_kvs = self._core_step_enhanced(iteration, state, h, cos, sin, group_kvs)
                d = iteration + 1
                if d in depth_set:
                    hiddens[d] = self._run_coda(state, cos, sin)
                    if return_states:
                        states_out[d] = state
                iteration += 1
        return (hiddens, states_out) if return_states else hiddens

    def hidden(self, ids, *, depth, initial_state=None):
        if (self.loop_adapters is not None or self.learned_init_state is not None
                or self.kv_share_interval > 1):
            return self.hidden_at_depths(ids, depths=(depth,), initial_state=initial_state)[depth]
        if self.config.injection_type != 'concat' or self.config.architecture != 'recurrent':
            raise ValueError('This optimized trainer supports the supplied concat recurrent checkpoint')
        if depth < 1:
            raise ValueError('Depth must be positive')
        cos, sin = self._rope(ids.shape[1], 0, ids.device)
        h = self.embedding(ids) * self.embedding_multiplier
        for block in self.prelude:
            h = (checkpoint(block, h, cos, sin, use_reentrant=False)
                 if self.training and self.checkpoint_mode != 'none' else block(h, cos, sin))
        state = self.initialize_state(h) if initial_state is None else initial_state
        no_grad = max(0, depth - self.config.tbptt_steps) if self.training else 0
        for iteration in range(depth):
            if iteration < no_grad:
                with torch.no_grad():
                    state = self._core_callable(state, h, cos, sin)
            elif self.training and self.checkpoint_mode == 'core':
                state = checkpoint(self._core_callable, state, h, cos, sin, use_reentrant=False)
            else:
                state = self._core_callable(state, h, cos, sin)
        return self._run_coda(state, cos, sin)

    def _chunked_ce_sum(self, h_flat, labels_flat, chunk_tokens):
        if chunk_tokens < 1:
            raise ValueError('chunk_tokens must be positive')
        if self.supervised_only:
            supervised = labels_flat != -100
            h_flat, labels_flat = h_flat[supervised], labels_flat[supervised]
            if labels_flat.numel() == 0:
                return h_flat.sum().float() * 0 + self.lm_head.weight.reshape(-1)[0].float() * 0
        if self.training and self.loss_backend == 'fused':
            return fused_linear_cross_entropy_sum(
                h_flat, self.lm_head.weight, labels_flat, ignore_index=-100, chunk_tokens=chunk_tokens,
            )
        if self.training and self.loss_backend == 'linear':
            amp = torch.is_autocast_enabled(h_flat.device.type)
            dtype = torch.get_autocast_dtype(h_flat.device.type) if amp else h_flat.dtype
            with torch.autocast(h_flat.device.type, enabled=False):
                options = nn.LinearCrossEntropyOptions(
                    batch_chunk_size=chunk_tokens, chunking_method=None,
                    acc_dtype=torch.float32, acc_policy='compact' if h_flat.is_cuda else 'accurate')
                return F.linear_cross_entropy(
                    h_flat.to(dtype), self.lm_head.weight.to(dtype), labels_flat, reduction='sum',
                    ignore_index=-100, options=options).float()
        def chunk_loss(features, weight, targets):
            logits = F.linear(features, weight).float()
            return F.cross_entropy(logits, targets, ignore_index=-100, reduction='sum')
        loss = h_flat.new_zeros((), dtype=torch.float32)
        for offset in range(0, len(labels_flat), chunk_tokens):
            args = (h_flat[offset:offset + chunk_tokens], self.lm_head.weight,
                    labels_flat[offset:offset + chunk_tokens])
            loss = loss + (checkpoint(chunk_loss, *args, use_reentrant=False)
                           if self.training else chunk_loss(*args))
        return loss

    def loss_sum(self, ids, labels, *, depth, chunk_tokens=256, initial_state=None):
        """Labels are already shifted; return a SUM for correct token weighting."""
        h = self.hidden(ids, depth=depth, initial_state=initial_state).flatten(0, 1)
        return self._chunked_ce_sum(h, labels.flatten(), chunk_tokens)

    @torch.no_grad()
    def _chunked_argmax(self, h_flat, chunk_tokens):
        preds = []
        for offset in range(0, len(h_flat), chunk_tokens):
            preds.append(F.linear(h_flat[offset:offset + chunk_tokens], self.lm_head.weight).argmax(dim=-1))
        return torch.cat(preds, dim=0) if preds else h_flat.new_empty((0,), dtype=torch.long)

    def multi_depth_loss_sum(self, ids, labels, *, depths=(4, 6, 8), depth_weights=(0.2, 0.3, 0.5),
                             chunk_tokens=256, initial_state=None, neftune_alpha=0.0, halt_loss_coef=0.0):
        """Single-pass multi-depth CE loss SUM with optional self-supervised HaltingGate BCE."""
        if len(depths) != len(depth_weights) or not depths:
            raise ValueError('depths and depth_weights must be nonempty and equal length')
        w_total = float(sum(depth_weights))
        if w_total <= 0:
            raise ValueError('depth_weights must sum to a positive number')
        want_halt = halt_loss_coef > 0.0 and self.halting_gate is not None and len(depths) > 1
        res = self.hidden_at_depths(
            ids, depths=depths, initial_state=initial_state,
            neftune_alpha=neftune_alpha, return_states=want_halt,
        )
        hiddens, states = res if want_halt else (res, {})
        labels_flat = labels.flatten()
        total = ids.new_zeros((), dtype=torch.float32)
        for d, w in zip(depths, depth_weights):
            total = total + (float(w) / w_total) * self._chunked_ce_sum(
                hiddens[int(d)].flatten(0, 1), labels_flat, chunk_tokens
            )
        if want_halt:
            d_max = max(int(d) for d in depths)
            valid = labels_flat != -100
            if valid.any():
                max_pred = self._chunked_argmax(hiddens[d_max].flatten(0, 1)[valid], chunk_tokens)
                inter = [int(d) for d in depths if int(d) < d_max]
                halt_sum = ids.new_zeros((), dtype=torch.float32)
                for d in inter:
                    d_pred = self._chunked_argmax(hiddens[d].flatten(0, 1)[valid], chunk_tokens)
                    target = (d_pred == max_pred).float()
                    st_valid = states[d].flatten(0, 1)[valid].detach()
                    gate_logits = self.halting_gate(self.final_norm(st_valid)).squeeze(-1).float()
                    halt_sum = halt_sum + F.binary_cross_entropy_with_logits(gate_logits, target, reduction='sum')
                total = total + float(halt_loss_coef) * (halt_sum / len(inter))
        return total

    @torch.no_grad()
    def logits(self, ids, *, depth, initial_state=None):
        return self.lm_head(self.hidden(ids, depth=depth, initial_state=initial_state)).float()


def attention_context(device):
    if torch.device(device).type != 'cuda':
        return contextlib.nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION)


def make_optimizer(model, lr, weight_decay=0.1):
    # named_parameters removes the tied head duplicate. Norms and biases should
    # not receive matrix weight decay.
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{'params': decay, 'weight_decay': weight_decay},
              {'params': no_decay, 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8,
                             fused=next(model.parameters()).device.type == 'cuda')
