"""CPU tests for DPO, verifiable GRPO/RLVR, and adaptive KL early-exit inference."""
import json
import tempfile
from pathlib import Path
import unittest

import torch
from transformers import AutoTokenizer

from training20b.cache import StaticKVCache
from training20b.formatting import tokenizer_identity
from training20b.inference import Generator
from training20b.model import TrainingModel
from training20b.posttrain import run_dpo, run_grpo, score_rollout
from training20b.reference.config import ModelConfig


class PosttrainAndAdaptiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        self.tok = AutoTokenizer.from_pretrained('assets/tokenizer', local_files_only=True)
        self.cfg = ModelConfig(
            vocab_size=49152, d_model=16, n_heads=4, n_kv_heads=2, d_ff=32,
            block_size=128, prelude_layers=1, core_layers=1, coda_layers=1, tbptt_steps=8,
        )

    def _save_tiny_ckpt(self, path):
        model = TrainingModel(self.cfg)
        torch.save({
            'model': model.state_dict(),
            'model_config': self.cfg.to_dict(),
            'tokens_seen': 1000,
            'supported_context': 2048,
            'tokenizer_sha256': tokenizer_identity(self.tok),
        }, path)
        return path

    def test_dpo_runs_and_exports_valid_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self._save_tiny_ckpt(root / 'base.pt')
            pairs = [
                {'messages': [{'role': 'user', 'content': '2 + 2?'}],
                 'chosen': '4', 'rejected': '5'},
                {'messages': [{'role': 'user', 'content': 'Say hello.'}],
                 'chosen': 'hello', 'rejected': 'banana banana banana'},
            ]
            ds = root / 'dpo.jsonl'
            ds.write_text('\n'.join(json.dumps(r) for r in pairs) + '\n')
            out_ckpt = run_dpo(ckpt, ds, root / 'dpo_out', device='cpu', context=2048,
                               batch_size=2, depths=(4, 6), epochs=2, max_steps=2, save_every=0)
            self.assertTrue(out_ckpt.is_file())
            metrics = [json.loads(line) for line in (root / 'dpo_out/dpo_metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(metrics), 2)
            self.assertTrue(all(torch.isfinite(torch.tensor(m['loss'])) for m in metrics))
            gen = Generator(out_ckpt, device='cpu', context=2048)
            res = gen.generate([{'role': 'user', 'content': 'hi'}], depth=6, max_new_tokens=4, temperature=0)
            self.assertEqual(res['depth'], 6)

    def test_grpo_verifiers_and_training_step(self):
        self.assertEqual(score_rollout('Work: 2 + 2 = 4\n#### 4', {'kind': 'math', 'answer': '4'}), 1.0)
        self.assertEqual(score_rollout('#### 5', {'kind': 'math', 'answer': '4'}), 0.0)
        self.assertEqual(
            score_rollout('```python\ndef add(a, b):\n    return a + b\n```',
                          {'kind': 'code', 'test': 'assert add(2, 3) == 5'}),
            1.0,
        )
        self.assertEqual(
            score_rollout('```python\ndef add(a, b):\n    return a - b\n```',
                          {'kind': 'code', 'test': 'assert add(2, 3) == 5'}),
            0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self._save_tiny_ckpt(root / 'base.pt')
            ds = root / 'grpo.jsonl'
            ds.write_text(json.dumps({'kind': 'math', 'prompt': '1+1?', 'answer': '2'}) + '\n')
            out_ckpt = run_grpo(ckpt, ds, root / 'grpo_out', device='cpu', context=2048,
                                group_size=2, max_new_tokens=4, depths=(4, 6), steps=2, save_every=0)
            self.assertTrue(out_ckpt.is_file())
            metrics = [json.loads(line) for line in (root / 'grpo_out/grpo_metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(metrics), 2)

    def test_adaptive_early_exit_keeps_static_cache_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._save_tiny_ckpt(Path(tmp) / 'base.pt')
            gen = Generator(ckpt, device='cpu', context=2048)
            # Trigger early exit easily with generous KL threshold, and verify zero cache corruption.
            out = gen.generate([{'role': 'user', 'content': 'Hi'}], depth=8, min_depth=4,
                               early_exit_kl=10.0, max_new_tokens=6, temperature=0)
            self.assertIn(len(out['depths_used']), (max(0, out['generated_tokens'] - 1), out['generated_tokens']))
            self.assertTrue(all(4 <= d <= 8 for d in out['depths_used']))
            # Verify staged proxy does not corrupt StaticKVCache even if early exit triggers then deeper steps run.
            model = gen.model
            cache = StaticKVCache(16)
            states = model.initialize_state(torch.empty(1, 16, self.cfg.d_model))
            gen.cached_logits(torch.tensor([[10, 11, 12]]), cache, states, 8)
            _, d1 = gen.cached_logits_adaptive(torch.tensor([[13]]), cache, states, 8, min_depth=4, early_exit_kl=1e9)
            self.assertLessEqual(d1, 5)
            # Next token can still force full depth 8 without cache shape/position mismatch.
            logits_deep = gen.cached_logits(torch.tensor([[14]]), cache, states, 8)
            self.assertEqual(logits_deep.shape, (1, 49152))
            self.assertEqual(cache.position, 5)


if __name__ == '__main__':
    unittest.main()
