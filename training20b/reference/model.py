from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


@dataclass
class ModelOutput:
    logits: Tensor
    loss: Tensor | None
    recurrent_steps: int
    no_grad_steps: int
    grad_steps: int
    trajectory: Tensor | None = None


@dataclass
class AdaptiveOutput:
    logits: Tensor
    state: Tensor
    steps: int
    exit_value: float
    exited: bool
    trajectory: Tensor | None = None
    logits_by_step: Tensor | None = None


@dataclass
class GenerationOutput:
    token_ids: Tensor
    recurrence_per_token: list[int]
    exit_values: list[float]


class KVCache:
    """Per-layer KV cache, including a distinct slot for every core iteration."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, int, int], tuple[Tensor, Tensor]] = {}
        self.position = 0

    def append(self, key: tuple[str, int, int], k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if key in self.entries:
            old_k, old_v = self.entries[key]
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        self.entries[key] = (k, v)
        return k, v

    def clear(self) -> None:
        self.entries.clear()
        self.position = 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype) * self.weight


def _rotate_half(x: Tensor) -> Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    # q/k: [batch, heads, time, head_dim]; cos/sin: [time, head_dim]
    cos = cos[None, None, :, :].to(dtype=q.dtype)
    sin = sin[None, None, :, :].to(dtype=q.dtype)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        q_size = config.n_heads * self.head_dim
        kv_size = config.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(config.d_model, q_size + 2 * kv_size, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        if config.qk_bias:
            self.q_bias = nn.Parameter(torch.zeros(config.n_heads, self.head_dim))
            self.k_bias = nn.Parameter(torch.zeros(config.n_kv_heads, self.head_dim))
        else:
            self.register_parameter("q_bias", None)
            self.register_parameter("k_bias", None)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        attention_mask: Tensor | None = None,
        cache: KVCache | None = None,
        cache_key: tuple[str, int, int] | None = None,
    ) -> Tensor:
        batch, q_len, width = x.shape
        q_size = self.n_heads * self.head_dim
        kv_size = self.n_kv_heads * self.head_dim
        q, k, v = self.qkv(x).split((q_size, kv_size, kv_size), dim=-1)
        q = q.view(batch, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_bias is not None:
            q = q + self.q_bias[None, :, None, :].to(q.dtype)
            k = k + self.k_bias[None, :, None, :].to(k.dtype)
        q, k = apply_rope(q, k, cos, sin)

        past_len = 0
        if cache is not None:
            if cache_key is None:
                raise ValueError("cache_key is required when using KVCache")
            if cache_key in cache.entries:
                past_len = cache.entries[cache_key][0].shape[-2]
            k, v = cache.append(cache_key, k, v)

        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        attn_mask: Tensor | None = None
        is_causal = past_len == 0 and q_len > 1
        if attention_mask is not None:
            if past_len:
                raise ValueError("padding masks with a populated cache are not supported")
            key_ok = attention_mask[:, None, None, :].bool()
            causal = torch.ones(q_len, q_len, dtype=torch.bool, device=x.device).tril()
            attn_mask = key_ok & causal[None, None, :, :]
            is_causal = False
        elif past_len and q_len > 1:
            q_pos = torch.arange(past_len, past_len + q_len, device=x.device)[:, None]
            k_pos = torch.arange(past_len + q_len, device=x.device)[None, :]
            attn_mask = (q_pos >= k_pos)[None, None, :, :]

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(batch, q_len, width)
        return self.out_proj(y)


class GatedMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_up = nn.Linear(config.d_model, 2 * config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * value)


class SandwichBlock(nn.Module):
    """The four-RMSNorm block used by Geiping et al."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.attention = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.norm3 = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = GatedMLP(config)
        self.norm4 = RMSNorm(config.d_model, config.norm_eps)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        attention_mask: Tensor | None = None,
        cache: KVCache | None = None,
        cache_key: tuple[str, int, int] | None = None,
    ) -> Tensor:
        x = self.norm2(
            x
            + self.attention(
                self.norm1(x),
                cos,
                sin,
                attention_mask=attention_mask,
                cache=cache,
                cache_key=cache_key,
            )
        )
        return self.norm4(x + self.mlp(self.norm3(x)))


class RecurrentDepthLM(nn.Module):
    """Prelude–core–coda decoder with a weight-shared recurrent core."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.prelude = nn.ModuleList(SandwichBlock(config) for _ in range(config.prelude_layers))
        self.adapter: nn.Module
        if config.injection_type in {"concat", "first_only"}:
            self.adapter = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        else:
            self.adapter = nn.Identity()
        self.core = nn.ModuleList(SandwichBlock(config) for _ in range(config.core_layers))
        self.coda = nn.ModuleList(SandwichBlock(config) for _ in range(config.coda_layers))
        # The authors' reference model uses this same norm before and after the coda.
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        inv_freq = 1.0 / (
            config.rope_base ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        positions = torch.arange(config.block_size, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        width = self.config.d_model
        base_std = math.sqrt(2.0 / (5.0 * width))
        out_std = math.sqrt(1.0 / (5.0 * width * self.config.expected_effective_layers))
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, std=base_std, a=-3 * base_std, b=3 * base_std)
            elif isinstance(module, nn.Linear):
                std = out_std if module is not self.adapter and self._is_output_projection(module) else base_std
                nn.init.trunc_normal_(module.weight, std=std, a=-3 * std, b=3 * std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def _is_output_projection(self, candidate: nn.Linear) -> bool:
        for block in (*self.prelude, *self.core, *self.coda):
            if candidate is block.attention.out_proj or candidate is block.mlp.down_proj:
                return True
        return False

    @property
    def embedding_multiplier(self) -> float:
        return math.sqrt(self.config.d_model) if self.config.embedding_scale else 1.0

    def sample_recurrence(self, *, device: torch.device | None = None, generator: torch.Generator | None = None) -> int:
        if self.config.architecture == "fixed":
            return 1
        if self.config.recurrence_sampling == "fixed":
            return self.config.mean_recurrence
        if self.config.low_depth_probability and torch.rand((), device=device, generator=generator).item() < self.config.low_depth_probability:
            return 2 ** int(torch.randint(0, 4, (), device=device, generator=generator).item())
        sigma = self.config.recurrence_sigma
        # E[lognormal(mu, sigma)] = mean_recurrence. The +1 below follows the paper.
        mu = math.log(float(self.config.mean_recurrence)) - 0.5 * sigma**2
        normal = torch.randn((), device=device, generator=generator)
        rate = torch.exp(normal * sigma + mu)
        return int(torch.poisson(rate, generator=generator).item()) + 1

    def initialize_state(
        self,
        like: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if self.config.architecture == "fixed" or self.config.state_init == "zero":
            return torch.zeros_like(like)
        # Exact N(0, 2/5) truncated at 3 sigma, sampled through inverse-CDF so a
        # caller-owned generator can make path-independence experiments exact.
        std = math.sqrt(2.0 / 5.0)
        lower = 0.5 * (1.0 + math.erf(-3.0 / math.sqrt(2.0)))
        upper = 0.5 * (1.0 + math.erf(3.0 / math.sqrt(2.0)))
        uniform = torch.rand(like.shape, device=like.device, dtype=torch.float32, generator=generator)
        uniform = lower + (upper - lower) * uniform
        state = torch.erfinv(2.0 * uniform - 1.0) * (std * math.sqrt(2.0))
        return state.to(like.dtype)

    def _rope(self, length: int, start: int, device: torch.device) -> tuple[Tensor, Tensor]:
        end = start + length
        if end > self.config.block_size:
            raise ValueError(f"position {end} exceeds block_size={self.config.block_size}")
        return self.rope_cos[start:end].to(device), self.rope_sin[start:end].to(device)

    def embed_inputs(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None,
        cache: KVCache | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        start = cache.position if cache is not None else 0
        cos, sin = self._rope(input_ids.shape[1], start, input_ids.device)
        embedded = self.embedding(input_ids) * self.embedding_multiplier
        for layer_idx, block in enumerate(self.prelude):
            embedded = block(
                embedded,
                cos,
                sin,
                attention_mask=attention_mask,
                cache=cache,
                cache_key=("prelude", 0, layer_idx),
            )
        return embedded, cos, sin

    def _core_step(
        self,
        state: Tensor,
        embedded: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        step_idx: int,
        attention_mask: Tensor | None,
        cache: KVCache | None,
    ) -> Tensor:
        if self.config.injection_type == "add":
            state = state + embedded
        elif self.config.injection_type == "first_only" and step_idx > 0:
            state = self.adapter(torch.cat((state, torch.zeros_like(embedded)), dim=-1))
        else:
            state = self.adapter(torch.cat((state, embedded), dim=-1))
        for layer_idx, block in enumerate(self.core):
            state = block(
                state,
                cos,
                sin,
                attention_mask=attention_mask,
                cache=cache,
                cache_key=("core", step_idx, layer_idx),
            )
        return state

    def decode_state(
        self,
        state: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        attention_mask: Tensor | None = None,
        cache: KVCache | None = None,
    ) -> Tensor:
        x = self.final_norm(state)
        for layer_idx, block in enumerate(self.coda):
            x = block(
                x,
                cos,
                sin,
                attention_mask=attention_mask,
                cache=cache,
                cache_key=("coda", 0, layer_idx),
            )
        return self.lm_head(self.final_norm(x)).float()

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        num_steps: int | None = None,
        initial_state: Tensor | None = None,
        state_generator: torch.Generator | None = None,
        cache: KVCache | None = None,
        return_trajectory: bool = False,
    ) -> ModelOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if cache is not None and (self.training or attention_mask is not None):
            raise ValueError("KV caching is inference-only and currently requires an unpadded batch")
        embedded, cos, sin = self.embed_inputs(input_ids, attention_mask=attention_mask, cache=cache)

        if self.config.architecture == "fixed":
            total_steps = 1
            state = embedded if initial_state is None else initial_state
        else:
            total_steps = self.sample_recurrence(device=input_ids.device, generator=state_generator) if num_steps is None else int(num_steps)
            if total_steps < 1:
                raise ValueError("num_steps must be positive")
            state = self.initialize_state(embedded, generator=state_generator) if initial_state is None else initial_state

        use_tbptt = self.training and self.config.architecture == "recurrent"
        no_grad_steps = max(total_steps - self.config.tbptt_steps, 0) if use_tbptt else 0
        grad_steps = total_steps - no_grad_steps
        trajectory: list[Tensor] | None = [] if return_trajectory else None

        if no_grad_steps:
            with torch.no_grad():
                for step_idx in range(no_grad_steps):
                    state = self._core_step(
                        state,
                        embedded,
                        cos,
                        sin,
                        step_idx=step_idx,
                        attention_mask=attention_mask,
                        cache=None,
                    )
                    if trajectory is not None:
                        trajectory.append(state.detach())

        for step_idx in range(no_grad_steps, total_steps):
            if self.config.gradient_checkpointing and self.training and cache is None:
                def core_fn(current: Tensor, injected: Tensor, idx: int = step_idx) -> Tensor:
                    return self._core_step(
                        current,
                        injected,
                        cos,
                        sin,
                        step_idx=idx,
                        attention_mask=attention_mask,
                        cache=None,
                    )

                state = checkpoint(core_fn, state, embedded, use_reentrant=False)
            else:
                state = self._core_step(
                    state,
                    embedded,
                    cos,
                    sin,
                    step_idx=step_idx,
                    attention_mask=attention_mask,
                    cache=cache,
                )
            if trajectory is not None:
                trajectory.append(state.detach())

        logits = self.decode_state(state, cos, sin, attention_mask=attention_mask, cache=cache)
        if cache is not None:
            cache.position += input_ids.shape[1]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
        stacked = torch.stack(trajectory, dim=0) if trajectory else None
        return ModelOutput(logits, loss, total_steps, no_grad_steps, grad_steps, stacked)

    @torch.no_grad()
    def adaptive_forward(
        self,
        input_ids: Tensor,
        *,
        max_steps: int,
        min_steps: int = 4,
        criterion: Literal["kl", "latent", "hybrid"] = "hybrid",
        kl_threshold: float = 5e-4,
        latent_threshold: float = 1e-3,
        patience: int = 2,
        check_every: int = 1,
        state_generator: torch.Generator | None = None,
        return_trajectory: bool = True,
    ) -> AdaptiveOutput:
        if input_ids.shape[0] != 1:
            raise ValueError("adaptive evaluation must use batch_size=1 to avoid cross-example cache leakage")
        if self.config.architecture != "recurrent":
            raise ValueError("adaptive recurrence is only defined for recurrent models")
        embedded, cos, sin = self.embed_inputs(input_ids, attention_mask=None, cache=None)
        state = self.initialize_state(embedded, generator=state_generator)
        previous_state: Tensor | None = None
        previous_log_probs: Tensor | None = None
        stable_checks = 0
        exit_value = math.inf
        states: list[Tensor] = []
        logits_steps: list[Tensor] = []
        final_logits: Tensor | None = None
        last_decoded_step = 0
        exited = False

        for step_idx in range(max_steps):
            state = self._core_step(
                state,
                embedded,
                cos,
                sin,
                step_idx=step_idx,
                attention_mask=None,
                cache=None,
            )
            if return_trajectory:
                states.append(state.detach())
            should_check = step_idx + 1 >= min_steps and (step_idx + 1 - min_steps) % check_every == 0
            if not should_check:
                continue
            final_logits = self.decode_state(state, cos, sin)
            last_decoded_step = step_idx + 1
            step_logits = final_logits[:, -1, :]
            logits_steps.append(step_logits.detach())
            log_probs = F.log_softmax(step_logits.float(), dim=-1)
            kl = math.inf
            if previous_log_probs is not None:
                kl = float((previous_log_probs.exp() * (previous_log_probs - log_probs)).sum(dim=-1).item())
            latent_delta = math.inf
            if previous_state is not None:
                delta = (state[:, -1] - previous_state[:, -1]).float().norm(dim=-1)
                scale = state[:, -1].float().norm(dim=-1).clamp_min(1e-8)
                latent_delta = float((delta / scale).item())
            if criterion == "kl":
                exit_value = kl / kl_threshold
            elif criterion == "latent":
                exit_value = latent_delta / latent_threshold
            else:
                exit_value = max(kl / kl_threshold, latent_delta / latent_threshold)
            stable_checks = stable_checks + 1 if exit_value <= 1.0 else 0
            previous_log_probs = log_probs
            previous_state = state.detach()
            if stable_checks >= patience:
                exited = True
                break

        # The final iteration may not align with a checking step. Decode that
        # actual state rather than returning logits from the last earlier check.
        if final_logits is None or last_decoded_step != step_idx + 1:
            final_logits = self.decode_state(state, cos, sin)
            logits_steps.append(final_logits[:, -1, :].detach())
        return AdaptiveOutput(
            logits=final_logits,
            state=state,
            steps=step_idx + 1,
            exit_value=exit_value,
            exited=exited,
            trajectory=torch.stack(states) if states else None,
            logits_by_step=torch.stack(logits_steps) if logits_steps else None,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int,
        eos_id: int | None = None,
        num_steps: int | None = None,
        temperature: float = 0.0,
        use_cache: bool = True,
        state_seed: int = 0,
        forced_prefix: list[int] | None = None,
    ) -> GenerationOutput:
        if input_ids.shape[0] != 1:
            raise ValueError("the research generation path currently supports batch_size=1")
        generated: list[Tensor] = []
        cache = KVCache() if use_cache else None
        context = input_ids
        generator: torch.Generator | None
        if input_ids.device.type in {"cpu", "cuda"}:
            generator = torch.Generator(device=input_ids.device).manual_seed(state_seed)
        else:
            # torch.Generator does not support every accelerator backend (notably
            # MPS on some PyTorch releases); the backend-global seed still makes
            # local exploratory generation repeatable.
            torch.manual_seed(state_seed)
            generator = None
        recurrence = 1 if self.config.architecture == "fixed" else int(num_steps or self.config.mean_recurrence)
        forced_prefix = forced_prefix or []
        for token_index in range(max_new_tokens):
            model_input = context[:, -1:] if cache is not None and cache.position else context
            output = self(model_input, num_steps=recurrence, cache=cache, state_generator=generator)
            next_logits = output.logits[:, -1, :]
            if token_index < len(forced_prefix):
                next_token = input_ids.new_tensor([[forced_prefix[token_index]]])
            elif temperature > 0:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1, generator=generator)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            context = torch.cat((context, next_token), dim=1)
            if eos_id is not None and int(next_token.item()) == eos_id:
                break
        tokens = torch.cat(generated, dim=1) if generated else input_ids.new_empty((1, 0))
        return GenerationOutput(tokens, [recurrence] * tokens.shape[1], [math.nan] * tokens.shape[1])

    @torch.no_grad()
    def generate_adaptive(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int,
        max_steps: int,
        eos_id: int | None = None,
        state_seed: int = 0,
        **adaptive_kwargs: object,
    ) -> GenerationOutput:
        context = input_ids
        generated: list[Tensor] = []
        recurrences: list[int] = []
        exit_values: list[float] = []
        generator: torch.Generator | None
        if input_ids.device.type in {"cpu", "cuda"}:
            generator = torch.Generator(device=input_ids.device).manual_seed(state_seed)
        else:
            torch.manual_seed(state_seed)
            generator = None
        for _ in range(max_new_tokens):
            output = self.adaptive_forward(
                context,
                max_steps=max_steps,
                state_generator=generator,
                return_trajectory=False,
                **adaptive_kwargs,
            )
            next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            recurrences.append(output.steps)
            exit_values.append(output.exit_value)
            context = torch.cat((context, next_token), dim=1)
            if eos_id is not None and int(next_token.item()) == eos_id:
                break
        tokens = torch.cat(generated, dim=1) if generated else input_ids.new_empty((1, 0))
        return GenerationOutput(tokens, recurrences, exit_values)

    def num_parameters(self, *, trainable_only: bool = False) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (parameter for parameter in parameters if parameter.requires_grad)
        # Tied tensors occur only once in parameters().
        return sum(parameter.numel() for parameter in parameters)


class FixedDepthLM(RecurrentDepthLM):
    """Parameter-matched token-reasoning control.

    It has the exact same unique parameterization as its recurrent counterpart,
    but executes the core once with a deterministic input-derived state. Extra
    test-time compute must therefore come from generated scratchpad/pause tokens.
    """

    def __init__(self, config: ModelConfig) -> None:
        if config.architecture != "fixed":
            config = ModelConfig.from_dict({**config.to_dict(), "architecture": "fixed"})
        super().__init__(config)
