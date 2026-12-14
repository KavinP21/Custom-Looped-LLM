"""CPU unit tests for colab_train.py helpers and BF16 GPU generalization in train.py."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import colab_train
from training20b.config import config_identity, load_config
from training20b.train import train
from training20b.utils import atomic_json, code_identity


class ColabTrainTests(unittest.TestCase):
    def test_recommend_for_vram_tiers(self):
        g4 = colab_train.recommend_for_vram(95.0, linear_ce=True)
        self.assertEqual(g4['recommendations']['2048']['micro_batch_size'], 4)
        self.assertTrue(g4['recommendations']['2048']['compile_core'])
        self.assertEqual(g4['recommendations']['2048']['loss_backend'], 'linear')
        self.assertEqual(g4['recommendations']['8192']['checkpoint_mode'], 'core')

        a100_40 = colab_train.recommend_for_vram(40.0, linear_ce=False)
        self.assertEqual(a100_40['recommendations']['2048']['micro_batch_size'], 2)
        self.assertFalse(a100_40['recommendations']['2048']['compile_core'])
        self.assertEqual(a100_40['recommendations']['2048']['loss_backend'], 'checkpoint')

    def test_build_colab_config_sft_only_and_resume_full(self):
        base = Path(__file__).resolve().parents[1] / 'training20b/configs/campaign_path_a_lite.json'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft_cfg = colab_train.build_colab_config(
                base,
                mode='sft-only',
                checkpoint=root / 'exports/context_8k.pt',
                data_root=root / 'data/20b',
                tokenizer_path=root / 'assets/tokenizer',
                output_dir=root / 'runs/sft',
            )
            p = root / 'sft.json'
            p.write_text(json.dumps(sft_cfg))
            loaded = load_config(p)
            self.assertEqual([ph['name'] for ph in loaded['phases']], ['instruction_2k', 'instruction_8k'])
            self.assertEqual(loaded['additional_tokens'], 250_000_000)
            self.assertNotIn('initial_checkpoint_sha256', loaded)

            full_cfg = colab_train.build_colab_config(
                base,
                mode='resume-full',
                checkpoint=root / 'exports/foundation.pt',
                data_root=root / 'data/20b',
                tokenizer_path=root / 'assets/tokenizer',
                output_dir=root / 'runs/20b',
            )
            p_full = root / 'full.json'
            p_full.write_text(json.dumps(full_cfg))
            loaded_full = load_config(p_full)
            self.assertEqual(len(loaded_full['phases']), 5)
            self.assertEqual(loaded_full['additional_tokens'], 20_000_000_000)

    def test_sync_outputs_mirrors_exports_latest_snapshot_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, drive = root / 'out', root / 'drive'
            (out / 'exports').mkdir(parents=True)
            (out / 'step-000100000-phase-00.pt').write_bytes(b'old-snap')
            (out / 'step-000110000-phase-01.pt').write_bytes(b'new-snap')
            (out / 'step-000110000-phase-01.pt.json').write_text('{"step": 110000}\n')
            (out / 'latest.json').write_text('{"filename": "step-000110000-phase-01.pt", "step": 110000}\n')
            (out / 'metrics.jsonl').write_text('{"step": 110000}\n')
            (out / 'exports/context_8k.pt').write_bytes(b'export-8k')

            colab_train.sync_outputs(out, drive)
            self.assertEqual((drive / 'step-000110000-phase-01.pt').read_bytes(), b'new-snap')
            self.assertFalse((drive / 'step-000100000-phase-00.pt').exists())
            self.assertEqual((drive / 'exports/context_8k.pt').read_bytes(), b'export-8k')
            self.assertTrue((drive / 'latest.json').is_file())
            self.assertTrue((drive / 'metrics.jsonl').is_file())

    def test_train_accepts_bf16_g4_and_rejects_gpu_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tok').mkdir()
            (root / 'data').mkdir()
            (root / 'run/qualification').mkdir(parents=True)
            atomic_json(root / 'tok/contract.json', {'tokenizer_sha256': 'toksha'})
            cfg = {
                'initial_checkpoint': str(root / 'base.pt'),
                'data_root': str(root / 'data'),
                'tokenizer_path': str(root / 'tok'),
                'output_dir': str(root / 'run'),
                'additional_tokens': 128,
                'seed': 7,
                'phases': [{
                    'name': 'foundation', 'tokens': 128, 'sequence_length': 16, 'mode': 'pretrain',
                    'sources': {'fixture': 1}, 'tokens_per_update': 16, 'depths': [4],
                    'depth_weights': [1.0], 'backprop_depth': 4, 'start_lr': 1e-4, 'peak_lr': 1e-4,
                    'min_lr': 1e-4, 'warmup_tokens': 0, 'decay_start_fraction': 1.0,
                }],
            }
            tuning_path = root / 'run/qualification/tuning.json'
            atomic_json(tuning_path, {
                'qualified': True,
                'world_size': 1,
                'code_id': code_identity(),
                'config_id': config_identity(cfg),
                'torch_version': torch.__version__,
                'gpu': 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
                'recommendations': {'16': {'micro_batch_size': 1, 'checkpoint_mode': 'core', 'compile_core': False}},
            })
            # Mark complete so train() exits cleanly right after passing CUDA qualification checks.
            atomic_json(root / 'run/complete.json', {'code_id': code_identity(), 'config_id': config_identity(cfg)})

            class _FakeCudaGroup:
                device = torch.device('cuda')
                rank = 0
                size = 1
                primary = True
                def barrier(self): pass

            with patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.is_bf16_supported', return_value=True), \
                 patch('torch.cuda.get_device_name', return_value='NVIDIA RTX PRO 6000 Blackwell Server Edition'), \
                 patch('torch.cuda.manual_seed_all'), \
                 patch('training20b.train.require_audit', return_value='audit-id'), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = train(cfg, group=_FakeCudaGroup())
                self.assertEqual(rc, 0)

                # Different GPU name must still fail closed.
                with patch('torch.cuda.get_device_name', return_value='NVIDIA T4'):
                    with self.assertRaises(ValueError):
                        train(cfg, group=_FakeCudaGroup())


if __name__ == '__main__':
    unittest.main()
