"""Tests for safetensors export, weight tying, native Generator loading, and HF AutoModelForCausalLM parity."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from scripts.export_safetensors import export_safetensors_repo
from training20b.checkpoint import compact_state, load_checkpoint_bundle
from training20b.model import TrainingModel
from training20b.reference.config import ModelConfig


class SafetensorsAndHFAutoModelTests(unittest.TestCase):
    def _build_tiny_checkpoint(self, root: Path) -> tuple[Path, TrainingModel]:
        torch.manual_seed(7)
        cfg = ModelConfig(
            architecture="recurrent",
            vocab_size=128,
            block_size=64,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            prelude_layers=1,
            core_layers=2,
            coda_layers=1,
            mean_recurrence=6,
            tbptt_steps=4,
            injection_type="concat",
            tie_embeddings=True,
        )
        model = TrainingModel(cfg)
        model.enable_loop_adapters(max_loops=6, rank=4, alpha=8.0)
        model.enable_halting_gate()
        model.set_kv_share_interval(2)
        # Put non-zero weights into loop LoRA B and halting gate so enhancements are actually exercised.
        with torch.no_grad():
            for lora in model.loop_adapters.adapter_loras:
                lora.B.normal_(std=0.05)
            for blocks in model.loop_adapters.block_loras:
                for b in blocks:
                    b.qkv_lora.B.normal_(std=0.05)
                    b.out_lora.B.normal_(std=0.05)
                    b.gate_up_lora.B.normal_(std=0.05)
                    b.down_lora.B.normal_(std=0.05)
            model.halting_gate.proj.weight.normal_(std=0.05)

        state = compact_state(model.state_dict())
        state["lm_head.weight"] = state["embedding.weight"]
        ckpt_path = root / "tiny_grpo.pt"
        torch.save(
            {
                "model": state,
                "model_config": cfg.to_dict(),
                "enhancements": model.enhancements_config(),
                "tokens_seen": 21_850_544_000,
                "supported_context": 256,
                "rope_factor": 4.0,
                "rope_presets": {"64": 1, "256": 4.0},
                "chat_format": "chatml-v1",
                "phase": "grpo",
            },
            ckpt_path,
        )
        return ckpt_path, model

    def test_export_safetensors_parity_and_hf_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_path, _ = self._build_tiny_checkpoint(root)
            export_dir = root / "hf_export"
            export_safetensors_repo(ckpt_path, export_dir, tokenizer_dir=None, verify=True)

            # Ensure load_checkpoint_bundle works on both directory and direct .safetensors path
            from_dir = load_checkpoint_bundle(export_dir)
            from_file = load_checkpoint_bundle(export_dir / "model.safetensors")
            self.assertEqual(from_dir["tokens_seen"], 21_850_544_000)
            self.assertEqual(from_file["enhancements"]["kv_share_interval"], 2)
            self.assertTrue(torch.equal(from_dir["model"]["embedding.weight"], from_dir["model"]["lm_head.weight"]))

            # Load via transformers AutoModelForCausalLM and verify cached vs uncached parity
            hf_model = AutoModelForCausalLM.from_pretrained(
                str(export_dir),
                trust_remote_code=True,
                dtype=torch.float32,
                local_files_only=True,
            ).eval()
            self.assertIs(hf_model.lm_head.weight, hf_model.embedding.weight)

            ids = torch.tensor([[1, 11, 22, 33, 44, 55]], dtype=torch.long)
            with torch.no_grad():
                full = hf_model(ids, use_cache=False, recurrence_depth=6, state_seed=42).logits
                prefill = hf_model(ids[:, :-1], use_cache=True, recurrence_depth=6, state_seed=42)
                step = hf_model(
                    ids[:, -1:],
                    past_key_values=prefill.past_key_values,
                    use_cache=True,
                    recurrence_depth=6,
                    state_seed=42,
                ).logits
                max_cache_diff = (full[:, -1:, :] - step).abs().max().item()
                self.assertLess(max_cache_diff, 1e-4)

                # Verify transformers .generate() runs end-to-end with recurrence_depth & KV cache
                gen = hf_model.generate(
                    ids[:, :4],
                    max_new_tokens=5,
                    do_sample=False,
                    use_cache=True,
                    recurrence_depth=6,
                    state_seed=42,
                    pad_token_id=0,
                    eos_token_id=127,
                )
                self.assertEqual(gen.shape, (1, 9))

                # Verify HaltingGate early-exit path runs cleanly with cache
                halted = hf_model(
                    ids[:, :4],
                    use_cache=True,
                    recurrence_depth=6,
                    halt_threshold=0.01,
                    min_depth=4,
                    state_seed=42,
                )
                self.assertEqual(halted.logits.shape, (1, 4, 128))


if __name__ == "__main__":
    unittest.main()
