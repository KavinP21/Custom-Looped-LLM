#!/usr/bin/env python3
"""Export a Recurrent-Depth 850M (.pt) checkpoint into a self-contained HuggingFace Safetensors repo.

Outputs:
  - model.safetensors          (compact BF16, tied lm_head omitted, full metadata in header)
  - config.json                (RecurrentDepthConfig with auto_map for AutoModelForCausalLM)
  - generation_config.json     (ChatML EOS/BOS defaults)
  - configuration_recurrent_depth.py
  - modeling_recurrent_depth.py
  - tokenizer.json & tokenizer_config.json (with ChatML chat_template)
  - README.md                  (HuggingFace Model Card with YAML frontmatter)

Usage:
  # From a local checkpoint:
  .venv/bin/python scripts/export_safetensors.py \
      --checkpoint checkpoints/grpo_final.pt \
      --output hf_export

  # Pull directly from HuggingFace Hub, convert, verify parity, and push back:
  .venv/bin/python scripts/export_safetensors.py \
      --from-hf kavin251/850M-Looped \
      --hf-filename grpo_final.pt \
      --output hf_export \
      --push-to-hub kavin251/850M-Looped
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training20b.checkpoint import load_checkpoint_bundle, save_safetensors_weights
from training20b.model import TrainingModel
from training20b.reference.config import ModelConfig


CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] | trim + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def build_hf_config(saved: dict) -> dict:
    mcfg = saved.get("model_config") or saved["config"]["model"]
    enh = saved.get("enhancements") or {}
    supported_context = int(saved.get("supported_context", 8192))
    orig_ctx = int(mcfg.get("block_size", 2048))
    rope_factor = float(saved.get("rope_factor", max(1.0, supported_context / max(1, orig_ctx))))
    if supported_context > orig_ctx and rope_factor <= 1.0:
        rope_factor = float(supported_context) / float(orig_ctx)

    cfg = {
        "architectures": ["RecurrentDepthForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_recurrent_depth.RecurrentDepthConfig",
            "AutoModelForCausalLM": "modeling_recurrent_depth.RecurrentDepthForCausalLM",
        },
        "model_type": "recurrent_depth",
        "torch_dtype": "bfloat16",
        "vocab_size": int(mcfg["vocab_size"]),
        "hidden_size": int(mcfg["d_model"]),
        "intermediate_size": int(mcfg["d_ff"]),
        "num_attention_heads": int(mcfg["n_heads"]),
        "num_key_value_heads": int(mcfg["n_kv_heads"]),
        "prelude_layers": int(mcfg["prelude_layers"]),
        "core_layers": int(mcfg["core_layers"]),
        "coda_layers": int(mcfg["coda_layers"]),
        "num_hidden_layers": int(mcfg["prelude_layers"]) + int(mcfg["core_layers"]) + int(mcfg["coda_layers"]),
        "default_recurrence": int(mcfg.get("mean_recurrence", 8)),
        "max_position_embeddings": supported_context,
        "original_max_position_embeddings": orig_ctx,
        "rope_theta": float(mcfg.get("rope_base", 50000.0)),
        "rope_factor": rope_factor,
        "rope_presets": saved.get("rope_presets") or {"2048": 1, "8192": 4.0},
        "rms_norm_eps": float(mcfg.get("norm_eps", 1e-6)),
        "injection_type": str(mcfg.get("injection_type", "concat")),
        "qk_bias": bool(mcfg.get("qk_bias", True)),
        "tie_word_embeddings": bool(mcfg.get("tie_embeddings", True)),
        "embedding_scale": bool(mcfg.get("embedding_scale", True)),
        "state_init": str(mcfg.get("state_init", "normal")),
        "loop_adapters": enh.get("loop_adapters"),
        "halting_gate": bool(enh.get("halting_gate", False)),
        "learned_init_state": enh.get("learned_init_state"),
        "kv_share_interval": int(enh.get("kv_share_interval", 1)),
        "bos_token_id": 0,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "use_cache": True,
        "chat_format": saved.get("chat_format", "chatml-v1"),
    }
    if saved.get("tokens_seen") is not None:
        cfg["tokens_seen"] = int(saved["tokens_seen"])
    if saved.get("tokenizer_sha256"):
        cfg["tokenizer_sha256"] = str(saved["tokenizer_sha256"])
    if saved.get("phase"):
        cfg["phase"] = str(saved["phase"])
    return cfg


def build_model_card(hf_config: dict) -> str:
    tokens_b = (hf_config.get("tokens_seen") or 21_850_544_000) / 1e9
    return f"""---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- recurrent-depth
- looped-transformer
- test-time-compute
- grpo
- safetensors
- custom_code
---

# Recurrent-Depth 850M (`850M-Looped`)

An 850M-parameter Huginn-style **looped-depth language model** (`{hf_config['prelude_layers']} prelude + {hf_config['core_layers']} weight-shared core × R + {hf_config['coda_layers']} coda` layers) pre-trained through **{tokens_b:.2f}B tokens** (`2K → 8K` YaRN context) and post-trained with **multi-depth SFT+, RPO-DPO, and verifiable Dr. GRPO** on a single NVIDIA H100.

- **Code & benchmarks:** [`github.com/KavinP21/Custom-Looped-LLM`](https://github.com/KavinP21/Custom-Looped-LLM)
- **Format:** `model.safetensors` (compact BF16, weight-tied embeddings, zero pickle) + native `AutoModelForCausalLM` (`trust_remote_code=True`)

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "kavin251/850M-Looped"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="auto",
)

messages = [{{"role": "user", "content": "Solve: If 3x + 7 = 25, what is x?"}}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Scale test-time compute by changing recurrence_depth (e.g. 4, 6, 8, 16)
out = model.generate(
    **inputs,
    max_new_tokens=256,
    do_sample=False,
    recurrence_depth=8,
    eos_token_id=[tokenizer.eos_token_id, 2],
)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Architecture

| Parameter | Value |
| --- | --- |
| Unique base parameters | 849.3M (weight-tied SmolLM2 49,152-vocab BPE) |
| Dimensions | `d_model={hf_config['hidden_size']}`, `d_ff={hf_config['intermediate_size']}` (SwiGLU), `{hf_config['num_attention_heads']}Q / {hf_config['num_key_value_heads']}KV` GQA |
| Topology | `{hf_config['prelude_layers']}` prelude + `{hf_config['core_layers']}` shared core (`× R`) + `{hf_config['coda_layers']}` coda |
| Post-training modules | Per-loop rank-16 LoRA (`max_loops=8`), learned `HaltingGate`, cross-loop KV sharing (`kv_share_interval={hf_config['kv_share_interval']}`) |
| Context | `{hf_config['max_position_embeddings']}` tokens (`2048` native + YaRN `factor={hf_config['rope_factor']}`) |

## Full Official Benchmarks (`R=8`, BF16)

| Benchmark | Split Size | Result |
| --- | ---: | :---: |
| **PIQA** | 1,838 | **68.3%** norm / 67.6% raw |
| **ARC-Easy** | 2,376 | **52.5%** norm / 56.4% raw |
| **ARC-Challenge** | 1,172 | **31.8%** norm / 29.2% raw *(R=1→16: 22.5% → 29.6% raw)* |
| **HellaSwag** | 10,042 | **44.5%** norm / 36.1% raw |
| **OpenBookQA** | 500 | **35.2%** norm / 20.8% raw |
| **MMLU (5-shot)** | 14,042 | **25.3%** *(25.1% STEM)* |
| **GSM8K** | 1,319 | **16.9%** *(223 / 1,319, 13-gram decontaminated)* |
| **MATH-500** | 500 | **9.6%** *(48 / 500)* |
| **HumanEval** | 164 | **18.9%** Pass@1 *(31 / 164)* |
| **IFEval** | 541 | **18.5%** strict prompt / **28.1%** strict inst |
"""


def export_safetensors_repo(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    tokenizer_dir: str | Path | None = None,
    verify: bool = True,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved = load_checkpoint_bundle(checkpoint_path)
    state = saved["model"]
    mcfg = saved.get("model_config") or saved["config"]["model"]
    tie_embeddings = bool(mcfg.get("tie_embeddings", True))

    hf_config = build_hf_config(saved)
    metadata = {
        "model_config": mcfg,
        "enhancements": saved.get("enhancements"),
        "supported_context": hf_config["max_position_embeddings"],
        "rope_factor": hf_config["rope_factor"],
        "rope_presets": hf_config["rope_presets"],
        "tokens_seen": hf_config.get("tokens_seen"),
        "tokenizer_sha256": hf_config.get("tokenizer_sha256"),
        "chat_format": hf_config["chat_format"],
        "phase": hf_config.get("phase"),
    }

    st_path = save_safetensors_weights(
        state,
        out / "model.safetensors",
        metadata=metadata,
        tie_embeddings=tie_embeddings,
    )
    (out / "config.json").write_text(json.dumps(hf_config, indent=2, sort_keys=True) + "\n")
    (out / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 0,
                "eos_token_id": [0, 2],
                "pad_token_id": 0,
                "do_sample": False,
            },
            indent=2,
        )
        + "\n"
    )

    hf_src = REPO_ROOT / "hf_model"
    for fname in ("configuration_recurrent_depth.py", "modeling_recurrent_depth.py"):
        shutil.copy2(hf_src / fname, out / fname)

    if tokenizer_dir is not None and Path(tokenizer_dir).is_dir():
        tok_src = Path(tokenizer_dir)
        for fname in ("tokenizer.json", "contract.json"):
            if (tok_src / fname).is_file():
                shutil.copy2(tok_src / fname, out / fname)
        tok_cfg_path = tok_src / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text())
            tok_cfg["chat_template"] = CHATML_TEMPLATE
            tok_cfg["eos_token"] = "<|im_end|>"
            (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n")

    (out / "README.md").write_text(build_model_card(hf_config))

    if verify:
        verify_export_parity(saved, out)

    size_gb = st_path.stat().st_size / 1e9
    print(f"[export] Wrote {st_path} ({size_gb:.3f} GB) + HuggingFace AutoModel files in {out}")
    return out


@torch.no_grad()
def verify_export_parity(saved: dict, export_dir: Path) -> None:
    """Verify bit-exact tensor equality and forward logit parity vs TrainingModel."""
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    reloaded = load_checkpoint_bundle(export_dir)
    orig_state = saved["model"]
    new_state = reloaded["model"]

    with safe_open(str(export_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        raw_keys = set(f.keys())
    mcfg = saved.get("model_config") or saved["config"]["model"]
    if mcfg.get("tie_embeddings", True):
        assert "lm_head.weight" not in raw_keys, "Tied lm_head.weight should not be duplicated in safetensors"

    assert set(orig_state.keys()) == set(new_state.keys()), "State dict key mismatch after reload"
    for k, v in orig_state.items():
        ref = v.detach().to(device="cpu", dtype=torch.bfloat16)
        assert torch.equal(ref, new_state[k]), f"Tensor mismatch for {k}"

    # Check forward logit parity on a tiny synthetic input using float32 (CPU safe)
    cfg = ModelConfig.from_dict(mcfg)
    ref_model = TrainingModel(cfg, initialize=False)
    ref_model.apply_enhancements_from_dict(saved.get("enhancements"))
    ref_model.load_state_dict(new_state, strict=True)
    ref_model.to(device="cpu", dtype=torch.float32).eval()
    ref_model.set_rope(2048, 1.0)

    hf_model = AutoModelForCausalLM.from_pretrained(
        str(export_dir),
        trust_remote_code=True,
        dtype=torch.float32,
        local_files_only=True,
    ).eval()

    ids = torch.tensor([[1, 42, 7, 19, 3]], dtype=torch.long)
    rng = torch.Generator(device="cpu").manual_seed(42)
    dummy = torch.empty(1, ids.shape[1], cfg.d_model, dtype=torch.float32)
    init_state = ref_model.resolve_initial_state(dummy, generator=rng)
    ref_logits = ref_model.logits(ids, depth=4, initial_state=init_state)

    hf_out = hf_model(ids, use_cache=False, recurrence_depth=4, state_seed=42)
    max_diff = (ref_logits - hf_out.logits.float()).abs().max().item()
    assert max_diff < 1e-4, f"HF AutoModel logit parity failed: max_diff={max_diff}"
    print(f"[verify] Bit-exact tensors ({len(raw_keys)} saved) + HF AutoModel logit parity OK (max_diff={max_diff:.2e})")


def main() -> None:
    p = argparse.ArgumentParser(description="Export Recurrent-Depth .pt checkpoint to HuggingFace Safetensors")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to local .pt checkpoint")
    p.add_argument("--from-hf", type=str, default=None, help="HuggingFace repo_id to pull .pt from (e.g. kavin251/850M-Looped)")
    p.add_argument("--hf-filename", type=str, default="grpo_final.pt", help="Filename inside --from-hf repo")
    p.add_argument("--tokenizer", type=str, default=str(REPO_ROOT / "assets/tokenizer"), help="Tokenizer directory")
    p.add_argument("--output", type=str, default=str(REPO_ROOT / "hf_export"), help="Output directory")
    p.add_argument("--no-verify", action="store_true", help="Skip forward logit parity verification")
    p.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo_id to upload exported files to")
    p.add_argument("--delete-legacy-pt", action="store_true", help="Delete legacy .pt on Hub after uploading safetensors")
    args = p.parse_args()

    if not args.checkpoint and not args.from_hf:
        raise SystemExit("Pass either --checkpoint <path> or --from-hf <repo_id>")

    ckpt_path = args.checkpoint
    if args.from_hf:
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(repo_id=args.from_hf, filename=args.hf_filename)
        print(f"[download] Fetched {args.from_hf}/{args.hf_filename} -> {ckpt_path}")

    out = export_safetensors_repo(
        ckpt_path,
        args.output,
        tokenizer_dir=args.tokenizer,
        verify=not args.no_verify,
    )

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_folder(
            folder_path=str(out),
            repo_id=args.push_to_hub,
            repo_type="model",
            commit_message="Convert checkpoint to compact BF16 safetensors + native AutoModelForCausalLM support",
        )
        print(f"[hub] Uploaded safetensors repo to https://huggingface.co/{args.push_to_hub}")
        if args.delete_legacy_pt and args.hf_filename:
            api.delete_file(
                path_in_repo=args.hf_filename,
                repo_id=args.push_to_hub,
                repo_type="model",
                commit_message=f"Remove legacy pickle checkpoint {args.hf_filename} (replaced by model.safetensors)",
            )
            print(f"[hub] Deleted legacy {args.hf_filename} from {args.push_to_hub}")


if __name__ == "__main__":
    main()
