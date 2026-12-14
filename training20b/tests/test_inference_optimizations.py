"""Regressions for in-place caches and sparse SFT vocabulary projection."""
import copy
import json
import tempfile
from pathlib import Path
import unittest
import torch
from training20b.cache import StaticKVCache
from training20b.inference import Generator
from training20b.model import TrainingModel
from training20b.reference.config import ModelConfig
from training20b.reference.model import KVCache


class OptimizationsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.config = ModelConfig(vocab_size=64, d_model=32, n_heads=4,
                                  n_kv_heads=2, d_ff=48, block_size=32,
                                  prelude_layers=1, core_layers=2, coda_layers=1,
                                  tbptt_steps=2)

    def test_static_cache_matches_dynamic_and_full_prefix(self):
        model = TrainingModel(self.config).eval()
        generator = object.__new__(Generator)
        generator.model = model
        ids = torch.randint(3, 64, (1, 13))
        states = model.initialize_state(torch.empty(1, 13, 32))
        with torch.no_grad():
            expected = model.logits(ids, depth=3, initial_state=states)[:, -1]
            for cache in (KVCache(), StaticKVCache(13)):
                for start, end in ((0, 4), (4, 10), (10, 11), (11, 13)):
                    actual = generator.cached_logits(ids[:, start:end], cache, states, 3)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                self.assertEqual(cache.position, 13)
            with self.assertRaises(ValueError):
                cache.append(('prelude', 0, 0), torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8))
            cache.clear()
            self.assertEqual(cache.position, 0)
            self.assertFalse(cache.buffers)

    def test_sparse_sft_loss_and_all_parameter_gradients(self):
        dense = TrainingModel(self.config).train()
        sparse = copy.deepcopy(dense)
        sparse.supervised_only = True
        ids = torch.randint(3, 64, (2, 11))
        labels = ids.clone()
        labels[:, :6] = -100
        labels[1, -2:] = -100
        states = dense.initialize_state(torch.empty(2, 11, 32))
        losses = []
        for model in (dense, sparse):
            loss = model.loss_sum(ids, labels, depth=3, chunk_tokens=4, initial_state=states)
            loss.backward()
            losses.append(loss)
        torch.testing.assert_close(*losses)
        for (name, original), (_, optimized) in zip(dense.named_parameters(), sparse.named_parameters()):
            torch.testing.assert_close(original.grad, optimized.grad, atol=2e-5, rtol=2e-5, msg=name)
        sparse.zero_grad()
        loss = sparse.loss_sum(ids, torch.full_like(labels, -100), depth=3, initial_state=states)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in sparse.parameters()))

    def test_fork_accepts_old_revision_and_records_parent(self):
        from training20b.checkpoint import save_snapshot
        from training20b.config import load_config, config_identity
        from training20b.fork_pilot import fork
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = json.loads(Path('training20b/configs/instruction_pilot.json').read_text())
            config.update(output_dir=str(root / 'parent'), data_root=str(root / 'data'),
                          tokenizer_path=str(root / 'tokenizer'), initial_checkpoint=str(root / 'base.pt'))
            source = root / 'parent.json'
            source.write_text(json.dumps(config))
            parent = load_config(source)
            model = TrainingModel(self.config)
            receipt = save_snapshot(root / 'parent', {
                'model': model.state_dict(), 'model_config': self.config.to_dict(),
                'step': 10, 'phase_index': 0, 'additional_tokens': 1200,
                'base_tokens': 100, 'tokenizer_sha256': 'test-tokenizer',
                'config_id': config_identity(parent), 'code_id': 'earlier-trainer-revision'})
            fork(source, root / 'branch.json', root / 'branch', tokens=1000)
            saved = torch.load(root / 'branch/initial.pt', weights_only=True)
            self.assertEqual(saved['tokens_seen'], 1300)
            self.assertEqual(saved['parent_checkpoint_sha256'], receipt['sha256'])
            self.assertEqual(saved['parent_code_id'], 'earlier-trainer-revision')
            self.assertTrue((root / 'parent' / receipt['filename']).exists())
            self.assertEqual(json.loads((root / 'branch.json').read_text())['additional_tokens'], 1000)

    def test_static_cache_storage_is_reused(self):
        cache = StaticKVCache(8)
        with torch.no_grad():
            k = torch.randn(1, 2, 3, 8)
            cache.append(('core', 0, 0), k, k)
            pointer = cache.buffers[('core', 0, 0)][0].data_ptr()
            cache.position = 3
            out, _ = cache.append(('core', 0, 0), k[..., :1, :], k[..., :1, :])
            self.assertEqual(pointer, out.data_ptr())
            torch.testing.assert_close(out[..., :3, :], k)
            with self.assertRaises(ValueError):
                cache.append(('core', 0, 0), k, k)


if __name__ == '__main__':
    unittest.main()
