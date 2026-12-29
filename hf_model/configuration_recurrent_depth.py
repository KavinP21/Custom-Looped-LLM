"""HuggingFace PretrainedConfig for Recurrent-Depth 850M (850M-Looped)."""
from __future__ import annotations

from transformers import PretrainedConfig


class RecurrentDepthConfig(PretrainedConfig):
    model_type = "recurrent_depth"

    def __init__(
        self,
        vocab_size: int = 49152,
        hidden_size: int = 2816,
        intermediate_size: int = 7936,
        num_attention_heads: int = 44,
        num_key_value_heads: int = 11,
        prelude_layers: int = 2,
        core_layers: int = 4,
        coda_layers: int = 2,
        default_recurrence: int = 8,
        max_position_embeddings: int = 8192,
        original_max_position_embeddings: int = 2048,
        rope_theta: float = 50000.0,
        rope_factor: float = 4.0,
        rms_norm_eps: float = 1e-6,
        injection_type: str = "concat",
        qk_bias: bool = True,
        tie_word_embeddings: bool = True,
        embedding_scale: bool = True,
        state_init: str = "normal",
        loop_adapters: dict | None = None,
        halting_gate: bool = False,
        learned_init_state: dict | None = None,
        kv_share_interval: int = 1,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        tokens_seen: int | None = None,
        chat_format: str = "chatml-v1",
        tokenizer_sha256: str | None = None,
        phase: str | None = None,
        **kwargs,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.prelude_layers = int(prelude_layers)
        self.core_layers = int(core_layers)
        self.coda_layers = int(coda_layers)
        self.num_hidden_layers = self.prelude_layers + self.core_layers + self.coda_layers
        self.default_recurrence = int(default_recurrence)
        self.max_position_embeddings = int(max_position_embeddings)
        self.original_max_position_embeddings = int(original_max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rope_factor = float(rope_factor)
        self.rms_norm_eps = float(rms_norm_eps)
        self.injection_type = str(injection_type)
        self.qk_bias = bool(qk_bias)
        self.embedding_scale = bool(embedding_scale)
        self.state_init = str(state_init)
        self.loop_adapters = loop_adapters
        self.halting_gate = bool(halting_gate)
        self.learned_init_state = learned_init_state
        self.kv_share_interval = int(kv_share_interval)
        self.tokens_seen = tokens_seen
        self.chat_format = chat_format
        self.tokenizer_sha256 = tokenizer_sha256
        self.phase = phase
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads
