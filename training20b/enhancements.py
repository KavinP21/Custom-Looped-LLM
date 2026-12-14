"""Opt-in, zero-initialized recurrent-depth enhancements for post-training and inference.

Every component here is strictly additive and opt-in so standard pretrained 84-tensor
checkpoints load with exact bitwise parity at step 0.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .reference.config import ModelConfig


class LoopLoRALinear(nn.Module):
    """Low-rank delta W_delta = (alpha / rank) * B @ A with B initialized to exact zero."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float = 32.0):
        super().__init__()
        if rank < 1:
            raise ValueError('LoRA rank must be positive')
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B) * self.scale


class PerLoopBlockAdapter(nn.Module):
    """Depth-indexed LoRA adapters for one SandwichBlock inside the shared recurrent core."""

    def __init__(self, config: ModelConfig, rank: int, alpha: float = 32.0):
        super().__init__()
        q_size = config.n_heads * config.head_dim
        kv_size = config.n_kv_heads * config.head_dim
        self.qkv_lora = LoopLoRALinear(config.d_model, q_size + 2 * kv_size, rank, alpha)
        self.out_lora = LoopLoRALinear(config.d_model, config.d_model, rank, alpha)
        self.gate_up_lora = LoopLoRALinear(config.d_model, 2 * config.d_ff, rank, alpha)
        self.down_lora = LoopLoRALinear(config.d_ff, config.d_model, rank, alpha)


class PerLoopCoreAdapters(nn.Module):
    """Specialized low-rank weights per loop iteration r in [0, max_loops - 1]."""

    def __init__(self, config: ModelConfig, *, max_loops: int = 8, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        if max_loops < 1:
            raise ValueError('max_loops must be positive')
        self.max_loops = int(max_loops)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.adapter_loras = nn.ModuleList(
            LoopLoRALinear(2 * config.d_model, config.d_model, rank, alpha)
            for _ in range(self.max_loops)
        )
        self.block_loras = nn.ModuleList(
            nn.ModuleList(PerLoopBlockAdapter(config, rank, alpha) for _ in range(config.core_layers))
            for _ in range(self.max_loops)
        )

    def clamp_loop(self, iteration: int) -> int:
        return min(int(iteration), self.max_loops - 1)

    def config_dict(self) -> dict:
        return {'max_loops': self.max_loops, 'rank': self.rank, 'alpha': self.alpha}


class HaltingGate(nn.Module):
    """Lightweight O(d_model) early-exit probe trained to predict depth convergence."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, -2.0)

    def forward(self, normalized_state: torch.Tensor) -> torch.Tensor:
        return self.proj(normalized_state)


class LearnedInitState(nn.Module):
    """Learnable deterministic or hybrid initial recurrent state s_0."""

    def __init__(self, d_model: int, *, mode: str = 'learned'):
        super().__init__()
        if mode not in ('learned', 'hybrid'):
            raise ValueError(f'Unknown learned init state mode: {mode}')
        self.mode = mode
        self.state = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blend_logit = nn.Parameter(torch.tensor(0.0))

    def build(self, h: torch.Tensor, noise_fn=None) -> torch.Tensor:
        learned = self.state.to(dtype=h.dtype, device=h.device).expand_as(h)
        if self.mode == 'learned' or noise_fn is None:
            return learned
        alpha = torch.sigmoid(self.blend_logit).to(dtype=h.dtype, device=h.device)
        return alpha * learned + (1.0 - alpha) * noise_fn(h)

    def config_dict(self) -> dict:
        return {'mode': self.mode}
