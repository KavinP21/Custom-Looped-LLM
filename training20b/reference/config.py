from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass
class ModelConfig:
    """Architecture settings shared by the recurrent and fixed-depth controls."""

    architecture: Literal["recurrent", "fixed"] = "recurrent"
    vocab_size: int = 262
    block_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 352
    prelude_layers: int = 1
    core_layers: int = 2
    coda_layers: int = 1
    mean_recurrence: int = 8
    tbptt_steps: int = 4
    recurrence_sigma: float = 0.5
    recurrence_sampling: Literal["lognormal_poisson", "fixed"] = "lognormal_poisson"
    injection_type: Literal["concat", "add", "first_only"] = "concat"
    rope_base: float = 50_000.0
    norm_eps: float = 1e-6
    qk_bias: bool = True
    tie_embeddings: bool = True
    embedding_scale: bool = True
    state_init: Literal["normal", "zero"] = "normal"
    dropout: float = 0.0
    gradient_checkpointing: bool = True
    low_depth_probability: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.low_depth_probability <= 1:
            raise ValueError("low_depth_probability must be in [0,1]")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if min(self.prelude_layers, self.core_layers, self.coda_layers) < 0:
            raise ValueError("layer counts must be non-negative")
        if self.core_layers < 1:
            raise ValueError("core_layers must be at least one")
        if self.mean_recurrence < 1 or self.tbptt_steps < 1:
            raise ValueError("mean_recurrence and tbptt_steps must be positive")
        if self.block_size < 2 or self.vocab_size < 2:
            raise ValueError("block_size and vocab_size are too small")
        if self.dropout < 0 or self.dropout >= 1:
            raise ValueError("dropout must lie in [0, 1)")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def unique_layers(self) -> int:
        return self.prelude_layers + self.core_layers + self.coda_layers

    @property
    def expected_effective_layers(self) -> int:
        if self.architecture == "fixed":
            return self.unique_layers
        return self.prelude_layers + self.mean_recurrence * self.core_layers + self.coda_layers

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ModelConfig:
        return cls(**values)


@dataclass
class DataConfig:
    kind: Literal["synthetic", "packed"] = "synthetic"
    path: str | None = None
    validation_path: str | None = None
    tokenizer: str = "byte"
    tokenizer_revision: str | None = None
    synthetic_variant: Literal["direct", "cot", "pause"] = "direct"
    synthetic_tasks: list[str] = field(default_factory=lambda: ["addition", "modular", "boolean", "walk"])
    train_difficulty_min: int = 1
    train_difficulty_max: int = 6
    validation_difficulty_max: int = 10
    response_only_loss: bool = True
    seed: int = 17
    sampler: Literal["random", "shuffled_blocks"] = "random"
    chat_format: str | None = None


@dataclass
class TrainingConfig:
    output_dir: str = "checkpoints/debug"
    seed: int = 1337
    max_steps: int = 1_000
    global_batch_size: int = 32
    micro_batch_size: int = 8
    sequence_length: int = 256
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    schedule: Literal["cosine", "constant", "continuation"] = "cosine"
    precision: Literal["float32", "bfloat16"] = "bfloat16"
    compile: bool = False
    log_interval: int = 10
    eval_interval: int = 250
    eval_batches: int = 20
    save_interval: int = 250
    keep_last_checkpoints: int = 3
    target_tokens: int | None = None
    initial_checkpoint: str | None = None
    initial_weights_only: bool = False
    require_resume: bool = False
    reset_data_on_initial_resume: bool = False
    phase_start_step: int = 0
    phase_start_lr: float = 0.0
    phase_warmup_steps: int = 0
    segment_seconds: int | None = None
    milestone_tokens: list[int] = field(default_factory=list)
    loss_ceiling: float | None = None
    loss_ceiling_patience: int = 20

    def __post_init__(self) -> None:
        if self.schedule not in {"cosine", "constant", "continuation"}:
            raise ValueError("unknown learning-rate schedule")
        if self.min_learning_rate < 0 or self.learning_rate <= 0:
            raise ValueError("invalid learning rate")
        if self.schedule == "continuation" and not (
            0 <= self.phase_start_step < self.max_steps
            and self.phase_start_lr > 0
            and 0 <= self.phase_warmup_steps < self.max_steps - self.phase_start_step
            and self.min_learning_rate <= min(self.phase_start_lr, self.learning_rate)
        ):
            raise ValueError("invalid continuation schedule")
        if self.schedule == "continuation" and self.phase_warmup_steps == 0 and self.learning_rate != self.phase_start_lr:
            raise ValueError("a changed continuation peak requires a nonzero gradual warmup")
        if self.global_batch_size % self.micro_batch_size:
            raise ValueError("global_batch_size must be divisible by micro_batch_size")
        if self.max_steps < 1 or self.sequence_length < 2:
            raise ValueError("max_steps and sequence_length must be positive")

    @property
    def gradient_accumulation_steps(self) -> int:
        return self.global_batch_size // self.micro_batch_size


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment_name: str = "debug"

    def validate(self) -> None:
        if self.data.sampler not in {"random", "shuffled_blocks"}:
            raise ValueError("unknown data sampler")
        if self.training.sequence_length > self.model.block_size:
            raise ValueError("training sequence_length exceeds model block_size")
        if self.data.kind == "packed" and not self.data.path:
            raise ValueError("packed data requires data.path")
        if self.data.tokenizer == "byte" and self.model.vocab_size != 262:
            raise ValueError("the built-in byte tokenizer has vocab_size=262")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _set_nested(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    cursor = mapping
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            raise KeyError(f"unknown override path: {dotted_key}")
        cursor = cursor[part]
    if parts[-1] not in cursor:
        raise KeyError(f"unknown override key: {dotted_key}")
    cursor[parts[-1]] = value


def _parse_override(raw: str) -> tuple[str, Any]:
    if "=" not in raw:
        raise ValueError(f"override must be key=value, got {raw!r}")
    key, raw_value = raw.split("=", 1)
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        value = raw_value
    return key, value


def load_run_config(path: str | Path, overrides: list[str] | None = None) -> RunConfig:
    values = json.loads(Path(path).read_text())
    for raw in overrides or []:
        key, value = _parse_override(raw)
        _set_nested(values, key, value)
    cfg = RunConfig(
        model=ModelConfig.from_dict(values.get("model", {})),
        data=DataConfig(**values.get("data", {})),
        training=TrainingConfig(**values.get("training", {})),
        experiment_name=values.get("experiment_name", Path(path).stem),
    )
    cfg.validate()
    return cfg


def save_run_config(config: RunConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n")
