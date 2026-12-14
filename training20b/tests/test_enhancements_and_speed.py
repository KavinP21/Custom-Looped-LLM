"""CPU tests for per-loop LoRA, KV sharing, INT8 KV cache, learned halting, batched decode, and SFT+/GRPO."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoTokenizer

from training20b.cache import QuantizedStaticKVCache, StaticKVCache
from training20b.formatting import tokenizer_identity
from training20b.inference import Generator
from training20b.model import TrainingModel
from training20b.posttrain import run_dpo, run_grpo, run_sft_plus, score_rollout
from training20b.reference.config import ModelConfig


class EnhancementsAndSpeedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.tok = AutoTokenizer.from_pretrained('assets/tokenizer', local_files_only=True)
        self.cfg = ModelConfig(
            vocab_size=49152, d_model=16, n_heads=4, n_kv_heads=2, d_ff=32,
            block_size=128, prelude_layers=1, core_layers=2, coda_layers=1, tbptt_steps=8,
        )

    def _save_ckpt(self, model, path):
        payload = {
            'model': model.state_dict(),
            'model_config': model.config.to_dict(),
            'tokens_seen': 1000,
            'supported_context': 2048,
            'tokenizer_sha256': tokenizer_identity(self.tok),
        }
        enh = model.enhancements_config()
        if enh is not None:
            payload['enhancements'] = enh
        torch.save(payload, path)
        return path

    def test_zero_init_loop_lora_exact_bitwise_parity(self):
        base = TrainingModel(self.cfg).eval()
        ids = torch.randint(3, 200, (1, 10))
        init_state = base.initialize_state(torch.empty(1, 10, self.cfg.d_model))
        with torch.no_grad():
            expected = base.logits(ids, depth=6, initial_state=init_state)

        enhanced = TrainingModel(self.cfg, initialize=False)
        enhanced.load_state_dict(base.state_dict(), strict=True)
        enhanced.enable_loop_adapters(max_loops=8, rank=4, alpha=8.0)
        enhanced.eval()
        with torch.no_grad():
            actual = enhanced.logits(ids, depth=6, initial_state=init_state)
        self.assertEqual(float((expected - actual).abs().max().item()), 0.0)

    def test_nonzero_loop_lora_and_kv_sharing_cached_parity_and_memory_savings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = TrainingModel(self.cfg)
            model.enable_loop_adapters(max_loops=6, rank=4, alpha=8.0)
            model.enable_learned_init_state(mode='learned')
            # Give loop LoRA B and learned init state non-zero values to verify exact cached parity.
            with torch.no_grad():
                for p in model.loop_adapters.parameters():
                    p.normal_(0.0, 0.05)
                model.learned_init_state.state.normal_(0.0, 0.1)
            model.set_kv_share_interval(2)
            model.eval()

            ckpt = self._save_ckpt(model, root / 'enh.pt')
            gen = Generator(ckpt, device='cpu', context=2048, kv_cache_type='bf16')
            ids = torch.randint(3, 200, (1, 12))
            rng = torch.Generator(device='cpu').manual_seed(7)
            states = gen._build_states(1, 12, rng)

            with torch.no_grad():
                full_logits = gen.model.logits(ids, depth=6, initial_state=states)[:, -1]
                cache_shared = StaticKVCache(16)
                gen.cached_logits(ids[:, :7], cache_shared, states, depth=6)
                for t in range(7, 12):
                    cached_last = gen.cached_logits(ids[:, t:t + 1], cache_shared, states, depth=6)
            self.assertLess(float((full_logits - cached_last).abs().max().item()), 1e-4)

            # Compare KV memory: kv_share_interval=2 allocates half as many core KV slots as interval=1.
            gen.model.set_kv_share_interval(1)
            cache_full = StaticKVCache(16)
            with torch.no_grad():
                gen.cached_logits(ids, cache_full, states, depth=6)
            self.assertLess(cache_shared.memory_bytes(), cache_full.memory_bytes())
            core_keys_shared = [k for k in cache_shared.buffers if k[0] == 'core']
            core_keys_full = [k for k in cache_full.buffers if k[0] == 'core']
            self.assertEqual(len(core_keys_shared) * 2, len(core_keys_full))

    def test_quantized_int8_kv_cache_accuracy_and_memory_savings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = TrainingModel(self.cfg).eval()
            ckpt = self._save_ckpt(model, root / 'base.pt')
            gen_fp = Generator(ckpt, device='cpu', context=2048, kv_cache_type='bf16')
            gen_q = Generator(ckpt, device='cpu', context=2048, kv_cache_type='int8')
            ids = torch.randint(3, 200, (1, 12))
            states = gen_fp._build_states(1, 12, torch.Generator(device='cpu').manual_seed(5))

            cache_fp = StaticKVCache(32)
            cache_q = QuantizedStaticKVCache(32)
            with torch.no_grad():
                gen_fp.cached_logits(ids[:, :8], cache_fp, states, depth=4)
                gen_q.cached_logits(ids[:, :8], cache_q, states, depth=4)
                for t in range(8, 12):
                    out_fp = gen_fp.cached_logits(ids[:, t:t + 1], cache_fp, states, depth=4)
                    out_q = gen_q.cached_logits(ids[:, t:t + 1], cache_q, states, depth=4)
            # FP32 baseline on CPU is 4 bytes/elem vs ~1.125 bytes/elem for INT8+FP16 scale (>3x smaller).
            self.assertLess(cache_q.memory_bytes(), cache_fp.memory_bytes() * 0.4)
            self.assertLess(float((out_fp - out_q).abs().max().item()), 0.05)

    def test_halting_gate_early_exit_and_multi_depth_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = TrainingModel(self.cfg)
            model.enable_loop_adapters(max_loops=6, rank=4, alpha=8.0)
            model.enable_halting_gate()
            model.set_kv_share_interval(2)
            model.train()

            ids = torch.randint(3, 200, (1, 10))
            labels = ids.clone()
            labels[:, :3] = -100
            loss = model.multi_depth_loss_sum(
                ids[:, :-1], labels[:, 1:], depths=(2, 4, 6), depth_weights=(0.2, 0.3, 0.5),
                neftune_alpha=5.0, halt_loss_coef=0.2,
            )
            loss.backward()
            self.assertIsNotNone(model.halting_gate.proj.weight.grad)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.loop_adapters.parameters()))

            # Force high halting bias so gate exits immediately at min_depth=4 without touching coda early.
            with torch.no_grad():
                model.halting_gate.proj.bias.fill_(10.0)
            model.eval()
            ckpt = self._save_ckpt(model, root / 'halt.pt')
            gen = Generator(ckpt, device='cpu', context=2048, kv_cache_type='int8')
            res = gen.generate(
                [{'role': 'user', 'content': 'Hi'}],
                depth=6, min_depth=4, halt_threshold=0.8, max_new_tokens=5, temperature=0,
            )
            self.assertTrue(all(d == 4 for d in res['depths_used']))

    def test_batched_generation_and_best_of_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self._save_ckpt(TrainingModel(self.cfg).eval(), root / 'base.pt')
            gen = Generator(ckpt, device='cpu', context=2048, kv_cache_type='int8')
            outs = gen.generate_batch(
                [{'role': 'user', 'content': 'Count.'}], n=3, depth=4, max_new_tokens=4, temperature=0.8, seed=11
            )
            self.assertEqual(len(outs), 3)
            self.assertTrue(all(o['kv_cache_bytes'] > 0 for o in outs))

            best = gen.best_of_n(
                [{'role': 'user', 'content': 'Solve.'}], n=3, depth=4, max_new_tokens=4,
                verifier=lambda txt: float(len(txt)),
            )
            self.assertEqual(len(best['candidates']), 3)
            self.assertIn('best_score', best)

    def test_sft_plus_rpo_dpo_and_batched_dr_grpo_with_new_verifiers(self):
        # Verify enhanced math (\boxed{}, fractions) and writing constraint verifiers.
        self.assertEqual(score_rollout('Therefore \\boxed{3/4}.', {'kind': 'math', 'answer': '0.75'}), 1.0)
        self.assertEqual(score_rollout('Total is 1,250.', {'kind': 'math', 'answer': '1250'}), 1.0)
        self.assertEqual(
            score_rollout('- alpha\n- beta\n', {
                'kind': 'constraint',
                'constraints': {'exact_bullets': 2, 'must_include': ['alpha'], 'forbid': ['gamma'], 'max_words': 5},
            }),
            1.0,
        )
        self.assertEqual(
            score_rollout('{"ok": true}', {'kind': 'constraint', 'constraints': {'json_only': True}}),
            1.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self._save_ckpt(TrainingModel(self.cfg).eval(), root / 'base.pt')

            # 1. SFT+ with rejection-sampling filter, loop LoRA, halting, learned s_0, KV share=2, NEFTune.
            sft_rows = [
                {'prompt': 'What is 1/2 + 1/4?', 'teacher_response': 'It is \\boxed{3/4}.', 'kind': 'math', 'answer': '0.75'},
                {'prompt': 'Bad trace filtered out', 'teacher_response': 'It is \\boxed{99}.', 'kind': 'math', 'answer': '0.75'},
            ]
            sft_ds = root / 'sft.jsonl'
            sft_ds.write_text('\n'.join(json.dumps(r) for r in sft_rows) + '\n')
            sft_ckpt = run_sft_plus(
                ckpt, sft_ds, root / 'sft_out', device='cpu', context=2048,
                batch_size=1, depths=(2, 4), depth_weights=(0.3, 0.7),
                loop_lora_rank=4, lora_only=True, train_halting=True,
                learned_init_state='learned', kv_share_interval=2,
                neftune_alpha=5.0, verify_traces=True, epochs=1, max_steps=1, save_every=0,
            )
            self.assertTrue(sft_ckpt.is_file())
            summary = json.loads((root / 'sft_out/sft_plus_summary.json').read_text())
            self.assertEqual(summary['samples'], 1)  # Bad trace filtered out!
            self.assertEqual(summary['enhancements']['kv_share_interval'], 2)

            # 2. RPO-anchored DPO continuing from the enhanced SFT+ checkpoint.
            dpo_ds = root / 'dpo.jsonl'
            dpo_ds.write_text(json.dumps({
                'messages': [{'role': 'user', 'content': '2+2?'}],
                'chosen': '4', 'rejected': '5',
            }) + '\n')
            dpo_ckpt = run_dpo(
                sft_ckpt, dpo_ds, root / 'dpo_out', device='cpu', context=2048,
                sft_coef=0.1, batch_size=1, depths=(4,), epochs=1, max_steps=1, save_every=0,
            )
            self.assertTrue(dpo_ckpt.is_file())

            # 3. Batched Dr. GRPO continuing from the enhanced DPO checkpoint with INT8 rollout KV cache.
            grpo_ds = root / 'grpo.jsonl'
            grpo_ds.write_text(json.dumps({
                'prompt': 'Give 2 bullets.', 'kind': 'constraint', 'constraints': {'exact_bullets': 2},
            }) + '\n')
            grpo_ckpt = run_grpo(
                dpo_ckpt, grpo_ds, root / 'grpo_out', device='cpu', context=2048,
                group_size=2, depths=(4,), max_new_tokens=4, steps=1,
                dr_grpo=True, kv_cache_type='int8', save_every=0,
            )
            self.assertTrue(grpo_ckpt.is_file())
            # Verify final enhanced checkpoint loads cleanly in Generator with INT8 KV + learned halting.
            gen = Generator(grpo_ckpt, device='cpu', context=2048, kv_cache_type='int8')
            self.assertEqual(gen.model.kv_share_interval, 2)
            self.assertIsNotNone(gen.model.loop_adapters)
            self.assertIsNotNone(gen.model.halting_gate)
            self.assertIsNotNone(gen.model.learned_init_state)


if __name__ == '__main__':
    unittest.main()
