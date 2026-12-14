"""CPU tests for Path A-lite boundary migration, launcher handoff, and training resume."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from training20b.audit import audit, revalidate_audit
from training20b.checkpoint import load_latest
from training20b.config import config_identity, learning_rate, load_config
from training20b.model import TrainingModel
from training20b.reference.config import ModelConfig
from training20b import runtime_select as runtime
from training20b.tests.test_training import corpus
from training20b.train import train
from training20b.utils import atomic_json, code_identity, sha256_file

spec = importlib.util.spec_from_file_location('path_a_lite', Path(__file__).resolve().parents[1] / 'ice-path-a-lite.py')
pal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pal)


def _setup_v4_chain(root, job_state='PENDING'):
    previous = root / 'ice-efficiency-upgrade-v4'
    old_work = root / 'runs/ice-speed/efficiency-old'
    (previous / 'training20b').mkdir(parents=True)
    (previous / 'training20b/a.py').write_text('x = 1\n')
    # Copy the actual ice-efficiency.py from the repo to verify exact hook compatibility.
    real_eff = (Path(__file__).resolve().parents[1] / 'ice-efficiency.py').read_text()
    (previous / 'ice-efficiency.py').write_text(real_eff)
    old_id = pal.source_id(previous)

    new_pkg = root / 'ice-path-a-lite'
    new_pkg.mkdir(parents=True)
    for rel in ('data/20b', 'assets/tokenizer', 'runs/20b', 'logs'):
        (root / rel).mkdir(parents=True, exist_ok=True)
    (root / 'step-00014500.pt').write_bytes(b'stub')
    atomic_json(root / 'assets/tokenizer/contract.json', {'tokenizer_sha256': 'fixture'})
    corpus(root / 'data/20b')

    def _mk_config(depths, backprop_depth, phase_tokens=100):
        return {
            'initial_checkpoint': '../step-00014500.pt',
            'data_root': '../data/20b',
            'tokenizer_path': '../assets/tokenizer',
            'output_dir': '../runs/20b',
            'additional_tokens': phase_tokens,
            'seed': 1337,
            'phases': [{
                'name': 'foundation',
                'tokens': phase_tokens,
                'sequence_length': 16,
                'mode': 'pretrain',
                'sources': {'fixture': 1.0},
                'rope_factor': 1,
                'tokens_per_update': 16,
                'depths': depths,
                'depth_weights': [1.0 / len(depths)] * len(depths),
                'backprop_depth': backprop_depth,
                'start_lr': 3e-5,
                'peak_lr': 1e-4,
                'min_lr': 1e-4,
                'warmup_tokens': 0,
                'decay_start_fraction': 1.0,
                'max_source_epochs': 3,
                'short_replay_fraction': 0,
            }],
        }

    old_cfg_path = previous / 'campaign.json'
    old_cfg_path.write_text(json.dumps(_mk_config([8, 16, 24], 8, 200)))
    old_cfg = load_config(old_cfg_path)
    old_cfg_id = config_identity(old_cfg)

    new_cfg_path = new_pkg / 'campaign-path-a-lite.json'
    new_cfg_path.write_text(json.dumps(_mk_config([4, 6, 8], 8, 200)))
    new_cfg = load_config(new_cfg_path)

    with contextlib.redirect_stdout(io.StringIO()):
        audit_data = audit(old_cfg)
    atomic_json(root / 'runs/20b/campaign.json', {'config': old_cfg, 'config_id': old_cfg_id})

    tuning = {
        'qualified': True,
        'world_size': 1,
        'code_id': old_id,
        'config_id': old_cfg_id,
        'recommendations': {'16': {'micro_batch_size': 2, 'checkpoint_mode': 'core', 'compile_core': False}},
        'foundation_recommendations': {'16': {'micro_batch_size': 2, 'checkpoint_mode': 'none', 'compile_core': True}},
    }
    atomic_json(old_work / 'tuning-1.json', tuning)
    atomic_json(root / 'runs/20b/latest.json', {
        'filename': 'step-000000010-phase-00.pt',
        'code_id': old_id,
        'config_id': old_cfg_id,
        'sha256': 'snap-sha',
        'step': 10,
        'phase_index': 0,
        'additional_tokens': 50,
    })
    state = root / 'logs/ice-chain.json'
    atomic_json(state, {'job_id': '200', 'stage': 'train', 'upgrade': str(old_work)})
    return previous, old_work, new_pkg, new_cfg_path, old_cfg, new_cfg, state, tuning, audit_data


class PathALiteTests(unittest.TestCase):
    def test_campaign_path_a_lite_budget_and_source_order(self):
        cfg = load_config('training20b/configs/campaign_path_a_lite.json')
        self.assertEqual(sum(p['tokens'] for p in cfg['phases']), 20_000_000_000)
        self.assertEqual([p['name'] for p in cfg['phases']],
                         ['foundation', 'anneal', 'context_8k', 'instruction_2k', 'instruction_8k'])
        self.assertEqual(list(cfg['phases'][0]['sources']),
                         ['books', 'cosmopedia', 'cpp', 'java', 'javascript', 'math', 'python', 'rust', 'typescript', 'web'])
        for p in cfg['phases']:
            self.assertEqual(p['depths'], [4, 6, 8])
            self.assertEqual(p['backprop_depth'], 8)
        self.assertAlmostEqual(learning_rate(cfg['phases'][0], 1_847_721_984), 1e-4)
        self.assertAlmostEqual(learning_rate(cfg['phases'][1], 0), 1e-4)
        self.assertAlmostEqual(learning_rate(cfg['phases'][1], cfg['phases'][1]['tokens']), 1e-5)
        for p in cfg['phases']:
            self.assertAlmostEqual(sum(p['sources'].values()), 1.0, places=9)
        inst2k = cfg['phases'][3]
        self.assertLessEqual(inst2k['tokens'] * inst2k['sources']['writing'], 31_900_000)
        self.assertLessEqual(inst2k['tokens'] * inst2k['sources']['code_sft'], 30_000_000)
        self.assertLessEqual(inst2k['tokens'] * inst2k['sources']['math_sft'], 22_500_000)
        self.assertLessEqual(inst2k['tokens'] * inst2k['sources']['constraints'], 7_500_000)

    def test_arm_pending_job_redirects_real_ice_efficiency_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            previous, old_work, new_pkg, new_cfg_path, _, _, state, _, _ = _setup_v4_chain(root)
            out = io.StringIO()
            with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path,
                                LOGS=root / 'logs', STATE=state), \
                 patch.object(pal, 'code_identity', return_value='palnewcode123456'), \
                 patch.object(pal, 'status', return_value='PENDING'), \
                 contextlib.redirect_stdout(out):
                pal.arm()
            self.assertIn('pending job 200 starts', out.getvalue())
            hooked = (previous / 'ice-efficiency.py').read_text()
            self.assertIn(pal.MARKER, hooked)
            work = root / 'runs/ice-speed/path-a-lite-palnewcode12'
            self.assertTrue((work / 'data_audit.json').is_file())
            self.assertEqual(pal.read(work / 'request.json')['original_state'], 'PENDING')

            compile(hooked, str(previous / 'ice-efficiency.py'), 'exec')
            hook_main = hooked[hooked.rindex("if __name__ == '__main__':"):]
            # Verify job 200 (PENDING at arm time) IS redirected immediately; other --work args are NOT.
            class _Redirected(Exception):
                pass
            for job, work_arg, expected in [('200', old_work, True), ('201', old_work, True), ('200', root / 'other', False)]:
                calls, main_calls = [], []
                def _execv(*args):
                    calls.append(args)
                    raise _Redirected()
                with patch.dict(os.environ, {'SLURM_JOB_ID': job}), \
                     patch.object(sys, 'argv', ['ice-efficiency.py', 'worker', '--work', str(work_arg)]), \
                     patch.object(os, 'execv', side_effect=_execv):
                    try:
                        exec(hook_main, {'__name__': '__main__', 'sys': sys, 'os': os, 'Path': Path,
                                         'main': lambda: main_calls.append(True)})
                    except _Redirected:
                        pass
                self.assertEqual(bool(calls), expected)
                self.assertEqual(bool(main_calls), not expected)
                if calls:
                    self.assertEqual(calls[0][1][-2:], ['--work', str(work)])

    def test_arm_running_job_skips_running_and_redirects_successor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            previous, old_work, new_pkg, new_cfg_path, _, _, state, _, _ = _setup_v4_chain(root)
            with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path,
                                LOGS=root / 'logs', STATE=state), \
                 patch.object(pal, 'code_identity', return_value='palnewcode123456'), \
                 patch.object(pal, 'status', return_value='RUNNING'), \
                 contextlib.redirect_stdout(io.StringIO()):
                pal.arm()
            hooked = (previous / 'ice-efficiency.py').read_text()
            compile(hooked, str(previous / 'ice-efficiency.py'), 'exec')
            hook_main = hooked[hooked.rindex("if __name__ == '__main__':"):]
            class _Redirected(Exception):
                pass
            work = root / 'runs/ice-speed/path-a-lite-palnewcode12'
            for job, expected in [('200', False), ('201', True)]:
                calls, main_calls = [], []
                def _execv(*args):
                    calls.append(args)
                    raise _Redirected()
                with patch.dict(os.environ, {'SLURM_JOB_ID': job}), \
                     patch.object(sys, 'argv', ['ice-efficiency.py', 'worker', '--work', str(old_work)]), \
                     patch.object(os, 'execv', side_effect=_execv):
                    try:
                        exec(hook_main, {'__name__': '__main__', 'sys': sys, 'os': os, 'Path': Path,
                                         'main': lambda: main_calls.append(True)})
                    except _Redirected:
                        pass
                self.assertEqual(bool(calls), expected)
                self.assertEqual(bool(main_calls), not expected)

    def test_arm_rejects_source_key_order_mismatch_and_coverage_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, _, new_pkg, new_cfg_path, old_cfg, _, state, _, _ = _setup_v4_chain(root)
            # 1. Source key order mismatch must fail closed.
            bad_run_campaign = dict(old_cfg)
            bad_run_campaign['phases'] = [{**old_cfg['phases'][0], 'sources': {'other': 0.5, 'fixture': 0.5}}]
            atomic_json(root / 'runs/20b/campaign.json', {'config': bad_run_campaign, 'config_id': 'x'})
            with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path,
                                LOGS=root / 'logs', STATE=state), \
                 patch.object(pal, 'code_identity', return_value='palnewcode123456'), \
                 patch.object(pal, 'status', return_value='PENDING'):
                with self.assertRaises(ValueError):
                    pal.arm()

            # 2. Restore order, then demand too many tokens so audit coverage fails closed.
            atomic_json(root / 'runs/20b/campaign.json', {'config': old_cfg, 'config_id': config_identity(old_cfg)})
            raw = json.loads(new_cfg_path.read_text())
            raw['additional_tokens'] = 10_000_000
            raw['phases'][0]['tokens'] = 10_000_000
            new_cfg_path.write_text(json.dumps(raw))
            with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path,
                                LOGS=root / 'logs', STATE=state), \
                 patch.object(pal, 'code_identity', return_value='palnewcode123456'), \
                 patch.object(pal, 'status', return_value='PENDING'):
                with self.assertRaises(ValueError):
                    pal.arm()

    def test_prepare_accepts_v4_foundation_selection_update_and_writes_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            previous, old_work, new_pkg, new_cfg_path, old_cfg, new_cfg, _, tuning, _ = _setup_v4_chain(root)
            tune = old_work / 'tuning-1.json'
            work = root / 'runs/ice-speed/pal-work'
            atomic_json(work / 'request.json', {
                'from_config': config_identity(old_cfg),
                'to_config': config_identity(new_cfg),
                'from_code': tuning['code_id'],
                'to_code': 'palnewcode123456',
                'previous_code': str(previous),
                'previous_tuning': str(tune),
                'qualification_sha256': sha256_file(tune),
                'qualification_core': pal.qualification_core(tuning),
                'config_id': config_identity(old_cfg),
            })
            # Simulate v4 finishing its own runtime selection after arming.
            atomic_json(tune, {**tuning, 'foundation_recommendations': {'16': {'micro_batch_size': 4}},
                               'runtime_selection': '/v4/report.json'})
            with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path), \
                 patch.object(pal, 'code_identity', return_value='palnewcode123456'):
                pal.prepare(work)
                inherited = pal.read(work / 'tuning-1.json')
                self.assertEqual(inherited['foundation_recommendations'], {'16': {'micro_batch_size': 4}})
                self.assertEqual(inherited['config_id'], config_identity(new_cfg))
                self.assertEqual(inherited['code_id'], 'palnewcode123456')
                mig = pal.read(work / 'migration.json')
                self.assertEqual(mig['from_config'], config_identity(old_cfg))
                self.assertEqual(mig['to_config'], config_identity(new_cfg))
                self.assertEqual(mig['from_code'], tuning['code_id'])
                self.assertEqual(mig['to_code'], 'palnewcode123456')

    def test_end_to_end_cpu_training_migration_and_anneal_wsd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus(root / 'data')
            (root / 'tok').mkdir()
            atomic_json(root / 'tok/contract.json', {'tokenizer_sha256': 'fixture'})
            torch.manual_seed(17)
            mcfg = ModelConfig(vocab_size=49152, d_model=16, n_heads=4, n_kv_heads=2, d_ff=32,
                               block_size=16, prelude_layers=1, core_layers=1, coda_layers=1, tbptt_steps=2)
            model = TrainingModel(mcfg)
            torch.save({'model': model.state_dict(), 'config': {'model': mcfg.to_dict()}, 'tokens_seen': 100},
                       root / 'base.pt')
            old_spec = {
                'initial_checkpoint': 'base.pt',
                'initial_checkpoint_sha256': sha256_file(root / 'base.pt'),
                'data_root': 'data',
                'tokenizer_path': 'tok',
                'output_dir': 'run',
                'additional_tokens': 128,
                'seed': 23,
                'loss_chunk_tokens': 8,
                'validation_batches': 1,
                'phases': [{
                    'name': 'foundation', 'tokens': 128, 'sequence_length': 16, 'mode': 'pretrain',
                    'sources': {'fixture': 1}, 'tokens_per_update': 32, 'depths': [2, 3],
                    'depth_weights': [.5, .5], 'backprop_depth': 2,
                    'start_lr': 1e-4, 'peak_lr': 1e-4, 'min_lr': 3e-5, 'warmup_tokens': 0,
                    'decay_start_fraction': 0.75, 'max_source_epochs': 3,
                }],
            }
            atomic_json(root / 'old.json', old_spec)
            old_cfg = load_config(root / 'old.json')
            with contextlib.redirect_stdout(io.StringIO()):
                audit(old_cfg)
                train(old_cfg, cpu_smoke=True, max_steps=1)

            old_receipt = json.loads((root / 'run/latest.json').read_text())
            # Simulate an old baseline JSON containing only R8/R16 keys (like live ICE).
            atomic_json(root / 'run/foundation.baseline.json', {'fixture/length16/R8': 9.0, 'fixture/length16/R16': 9.0})

            new_spec = {
                **old_spec,
                'additional_tokens': 128,
                'phases': [
                    {
                        'name': 'foundation', 'tokens': 64, 'sequence_length': 16, 'mode': 'pretrain',
                        'sources': {'fixture': 1}, 'tokens_per_update': 32, 'depths': [1, 2, 3],
                        'depth_weights': [.5, .35, .15], 'backprop_depth': 3,
                        'start_lr': 3e-5, 'peak_lr': 1e-4, 'min_lr': 1e-4, 'warmup_tokens': 0,
                        'decay_start_fraction': 1.0, 'max_source_epochs': 3,
                    },
                    {
                        'name': 'anneal', 'tokens': 64, 'sequence_length': 16, 'mode': 'pretrain',
                        'sources': {'fixture': 1}, 'tokens_per_update': 32, 'depths': [1, 2, 3],
                        'depth_weights': [.25, .45, .3], 'backprop_depth': 3,
                        'start_lr': 1e-4, 'peak_lr': 1e-4, 'min_lr': 1e-5, 'warmup_tokens': 0,
                        'decay_start_fraction': 0.0, 'max_source_epochs': 3,
                    },
                ],
            }
            atomic_json(root / 'new.json', new_spec)
            new_cfg = load_config(root / 'new.json')
            revalidate_audit(new_cfg, root / 'run/data_audit.json', root / 'migrated_audit.json',
                             expected_from_config=config_identity(old_cfg))
            migration = {
                'from_config': config_identity(old_cfg),
                'to_config': config_identity(new_cfg),
                'from_code': old_receipt['code_id'],
                'to_code': 'new-pal-code-id',
                'checkpoint_sha256': old_receipt['sha256'],
            }
            atomic_json(root / 'migration.json', migration)
            with patch.dict(os.environ, {
                'RD20B_MIGRATION_PATH': str(root / 'migration.json'),
                'RD20B_AUDIT_PATH': str(root / 'migrated_audit.json'),
            }), patch('training20b.train.code_identity', return_value='new-pal-code-id'), \
                contextlib.redirect_stdout(io.StringIO()):
                train(new_cfg, cpu_smoke=True)

            complete = json.loads((root / 'run/complete.json').read_text())
            self.assertEqual(complete['total_tokens'], 228)
            self.assertEqual(complete['config_id'], config_identity(new_cfg))
            self.assertTrue((root / 'run/exports/foundation.pt').is_file())
            self.assertTrue((root / 'run/exports/anneal.pt').is_file())
            # Also confirm runtime_select supports 3-depth [4, 6, 8] under config+code migration.
            loaded = load_latest(root / 'run', config_identity(new_cfg), 'new-pal-code-id')
            self.assertEqual(loaded['additional_tokens'], 128)

    def test_runtime_select_supports_4_6_8_and_config_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); output = root / 'run'; work = root / 'work'; output.mkdir(); work.mkdir()
            checkpoint = output / 'saved.pt'; checkpoint.write_bytes(b'fixture')
            old_cfg = {'output_dir': str(output), 'phases': [{'depths': [8, 16, 24], 'depth_weights': [.2, .6, .2]}]}
            new_cfg = {'output_dir': str(output), '_config_path': 'fixture.json',
                       'phases': [{'depths': [4, 6, 8], 'depth_weights': [.5, .35, .15]}]}
            sha = sha256_file(checkpoint)
            atomic_json(output / 'latest.json', {
                'phase_index': 0, 'filename': checkpoint.name, 'step': 10, 'sha256': sha,
                'config_id': config_identity(old_cfg), 'code_id': 'old-code',
            })
            atomic_json(work / 'migration.json', {
                'from_config': config_identity(old_cfg), 'to_config': config_identity(new_cfg),
                'from_code': 'old-code', 'to_code': code_identity(), 'checkpoint_sha256': sha,
            })
            base = {'micro_batch_size': 8, 'checkpoint_mode': 'core', 'compile_core': False,
                    'loss_backend': 'checkpoint', 'loss_chunk_tokens': 256}
            atomic_json(work / 'tuning-1.json', {
                'qualified': True, 'world_size': 1, 'code_id': code_identity(),
                'config_id': config_identity(new_cfg), 'recommendations': {'2048': base},
            })
            runtime.verify_resume_inputs(new_cfg, work)

            def popen(command, **kwargs):
                choice = json.loads(command[command.index('--candidate') + 1])
                result_path = Path(command[command.index('--result') + 1])
                rows = [{'depth': d, 'positions': 65536, 'seconds': 2 if choice == base else 1,
                         'loss': 2., 'grad_norm': 1.,
                         **({'signature': {'norms': [1.], 'samples': [1.]}} if i < 3 else {})}
                        for i, d in enumerate((4, 6, 8) * 3)]
                atomic_json(result_path, {'measurements': rows, 'peak_memory_fraction': .5})
                class Process:
                    def wait(self, timeout=None): return 0
                return Process()

            choices = [('compile-no-recompute-4', lambda best: {**best, 'checkpoint_mode': 'none', 'micro_batch_size': 4, 'compile_core': True})]
            with patch.object(runtime, 'options', return_value=choices), \
                 patch.object(runtime.subprocess, 'Popen', side_effect=popen), \
                 contextlib.redirect_stdout(io.StringIO()):
                runtime.select(new_cfg, work)
            report = runtime.read(work / 'runtime-report.json')
            self.assertEqual(report['status'], 'finished')
            self.assertIn('R4/R6/R8', report['scope'])

    def test_worker_lifecycle_success_complete_and_failure(self):
        for outcome in ('success', 'complete', 'failure'):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                output = root / 'run'
                work = root / 'work'
                state = root / 'logs/ice-chain.json'
                cluster = root / 'cluster.json'
                pal.atomic_json(work / 'request.json', {'original_state': 'PENDING', 'original_job': '200'})
                pal.atomic_json(output / 'latest.json', {'step': 14097, 'phase_index': 0, 'additional_tokens': 1_847_721_984})
                pal.atomic_json(state, {'job_id': '200', 'stage': 'train', 'upgrade': '/old'})
                pal.atomic_json(cluster, {'cpus': 12, 'segment_seconds': 27000})
                events, seen_env = [], {}

                def _submit(w, after=None):
                    self.assertEqual(w, work)
                    self.assertEqual(after, '200')
                    events.append('submit')
                    return '201'

                def _run_srun(cmd, **kwargs):
                    self.assertEqual(events, ['submit'])
                    events.append('train')
                    self.assertEqual(pal.read(state)['next_job_id'], '201')
                    seen_env.update(kwargs['env'])
                    if outcome == 'failure':
                        raise RuntimeError('fixture failure')
                    pal.atomic_json(output / 'latest.json', {'step': 14098, 'phase_index': 0, 'additional_tokens': 1_847_853_056})
                    if outcome == 'complete':
                        pal.atomic_json(output / 'complete.json', {'step': 14098})

                with patch.multiple(pal, LOGS=root / 'logs', STATE=state, CLUSTER=cluster, UPGRADE=root / 'pkg'), \
                     patch.object(pal, 'load_config', return_value={'output_dir': str(output)}), \
                     patch.object(pal, 'prepare'), \
                     patch.object(pal, 'submit', side_effect=_submit), \
                     patch.object(pal, 'status', return_value='PENDING'), \
                     patch.object(pal.subprocess, 'run', side_effect=_run_srun), \
                     patch.object(pal, 'cancel_successor') as cancel, \
                     patch.dict(os.environ, {'SLURM_JOB_ID': '200'}), \
                     contextlib.redirect_stdout(io.StringIO()):
                    if outcome == 'failure':
                        with self.assertRaises(RuntimeError):
                            pal.worker(work)
                    else:
                        pal.worker(work)

                self.assertEqual(seen_env['RD20B_TUNING_PATH'], str(work / 'tuning-1.json'))
                self.assertEqual(seen_env['RD20B_MIGRATION_PATH'], str(work / 'migration.json'))
                self.assertEqual(seen_env['RD20B_AUDIT_PATH'], str(work / 'data_audit.json'))
                ledger = pal.read(state)
                if outcome == 'success':
                    self.assertEqual(ledger['job_id'], '201')
                    cancel.assert_not_called()
                elif outcome == 'complete':
                    self.assertEqual(ledger['job_id'], '200')
                    self.assertTrue(ledger['complete'])
                    cancel.assert_called_once_with('201')
                else:
                    self.assertEqual(ledger['job_id'], '200')
                    cancel.assert_called_once_with('201')

    def test_chain_upgrade_from_path_a_lite_uses_previous_work_audit_and_supports_anneal(self):
        real_pal_src = (Path(__file__).resolve().parents[1] / 'ice-path-a-lite.py').read_text()
        for phase_idx in (0, 1):
            with self.subTest(phase_index=phase_idx), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                prev_pkg = root / 'ice-path-a-lite'
                prev_work = root / 'runs/ice-speed/path-a-lite-old123456'
                new_pkg = root / 'ice-path-a-lite-fast'
                (prev_pkg / 'training20b').mkdir(parents=True)
                (prev_pkg / 'training20b/a.py').write_text('y = 2\n')
                (prev_pkg / 'ice-path-a-lite.py').write_text(real_pal_src)
                prev_code_id = pal.source_id(prev_pkg)

                new_pkg.mkdir(parents=True)
                for rel in ('data/20b', 'assets/tokenizer', 'runs/20b', 'logs'):
                    (root / rel).mkdir(parents=True, exist_ok=True)
                (root / 'step-00014500.pt').write_bytes(b'stub')
                atomic_json(root / 'assets/tokenizer/contract.json', {'tokenizer_sha256': 'fixture'})
                corpus(root / 'data/20b')

                def _cfg(eval_every, sources_list):
                    return {
                        'initial_checkpoint': '../step-00014500.pt',
                        'data_root': '../data/20b',
                        'tokenizer_path': '../assets/tokenizer',
                        'output_dir': '../runs/20b',
                        'additional_tokens': 200,
                        'seed': 1337,
                        'eval_every_tokens': eval_every,
                        'save_every_seconds': 900 if eval_every == 50 else 1800,
                        'phases': [
                            {
                                'name': 'foundation', 'tokens': 100, 'sequence_length': 16, 'mode': 'pretrain',
                                'sources': {k: 1.0 / len(sources_list) for k in sources_list},
                                'rope_factor': 1, 'tokens_per_update': 16, 'depths': [4, 6, 8],
                                'depth_weights': [0.5, 0.35, 0.15], 'backprop_depth': 8,
                                'start_lr': 3e-5, 'peak_lr': 1e-4, 'min_lr': 1e-4, 'warmup_tokens': 0,
                                'decay_start_fraction': 1.0, 'max_source_epochs': 3, 'short_replay_fraction': 0,
                            },
                            {
                                'name': 'anneal', 'tokens': 100, 'sequence_length': 16, 'mode': 'pretrain',
                                'sources': {k: 1.0 / len(sources_list) for k in sources_list},
                                'rope_factor': 1, 'tokens_per_update': 16, 'depths': [4, 6, 8],
                                'depth_weights': [0.25, 0.45, 0.30], 'backprop_depth': 8,
                                'start_lr': 1e-4, 'peak_lr': 1e-4, 'min_lr': 1e-5, 'warmup_tokens': 0,
                                'decay_start_fraction': 0.0, 'max_source_epochs': 3, 'short_replay_fraction': 0,
                            },
                        ],
                    }

                prev_cfg_path = prev_pkg / 'campaign-path-a-lite.json'
                prev_cfg_path.write_text(json.dumps(_cfg(50, ['fixture'])))
                prev_cfg = load_config(prev_cfg_path)
                prev_cfg_id = config_identity(prev_cfg)

                new_cfg_path = new_pkg / 'campaign-path-a-lite.json'
                new_cfg_path.write_text(json.dumps(_cfg(100, ['fixture'])))
                load_config(new_cfg_path)

                # Deliberately make runs/20b/data_audit.json hold an old v4 config_id while
                # previous_work/data_audit.json holds prev_cfg_id.
                with contextlib.redirect_stdout(io.StringIO()):
                    audit_data = audit(prev_cfg)
                stale_audit = dict(audit_data, config_id='stale-v4-config-id')
                atomic_json(root / 'runs/20b/data_audit.json', stale_audit)
                atomic_json(prev_work / 'data_audit.json', audit_data)
                atomic_json(root / 'runs/20b/campaign.json', {'config': prev_cfg, 'config_id': prev_cfg_id})

                tuning = {
                    'qualified': True, 'world_size': 1, 'code_id': prev_code_id, 'config_id': prev_cfg_id,
                    'recommendations': {'16': {'micro_batch_size': 4, 'checkpoint_mode': 'none', 'compile_core': False}},
                    'foundation_recommendations': {'16': {'micro_batch_size': 4, 'checkpoint_mode': 'none', 'compile_core': True, 'loss_backend': 'linear'}},
                }
                atomic_json(prev_work / 'tuning-1.json', tuning)
                atomic_json(root / 'runs/20b/latest.json', {
                    'filename': 'step-000100711-phase-00.pt', 'code_id': prev_code_id, 'config_id': prev_cfg_id,
                    'sha256': 'snap-sha', 'step': 100711, 'phase_index': phase_idx,
                    'additional_tokens': 80 if phase_idx == 0 else 120,
                })
                state = root / 'logs/ice-chain.json'
                atomic_json(state, {'job_id': '7604395', 'stage': 'train', 'upgrade': str(prev_work)})

                out = io.StringIO()
                with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path,
                                    LOGS=root / 'logs', STATE=state), \
                     patch.object(pal, 'code_identity', return_value='fastcode12345678'), \
                     patch.object(pal, 'status', return_value='PENDING'), \
                     contextlib.redirect_stdout(out):
                    pal.arm()

                self.assertIn('pending job 7604395 starts', out.getvalue())
                work = root / 'runs/ice-speed/path-a-lite-fastcode1234'
                req = pal.read(work / 'request.json')
                self.assertEqual(req['previous_code'], str(prev_pkg))
                self.assertEqual(req['previous_launcher'], str(prev_pkg / 'ice-path-a-lite.py'))
                self.assertEqual(req['source_audit'], str(prev_work / 'data_audit.json'))
                with patch.multiple(pal, ROOT=root, UPGRADE=new_pkg, CONFIG=new_cfg_path), \
                     patch.object(pal, 'code_identity', return_value='fastcode12345678'):
                    pal.prepare(work)
                self.assertEqual(pal.read(work / 'tuning-1.json')['foundation_recommendations']['16']['loss_backend'], 'linear')
                self.assertEqual(pal.read(work / 'migration.json')['from_code'], prev_code_id)

                hooked = (prev_pkg / 'ice-path-a-lite.py').read_text()
                compile(hooked, str(prev_pkg / 'ice-path-a-lite.py'), 'exec')


if __name__ == '__main__':
    unittest.main()
