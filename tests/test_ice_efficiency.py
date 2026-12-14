import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('efficiency', Path(__file__).resolve().parents[1] / 'ice-efficiency.py')
eff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eff)


class HandoffTests(unittest.TestCase):
    def test_arm_does_not_contend_with_live_chain_or_submit_another_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); previous = root / 'ice-direct-upgrade'; old_work = root / 'old-work'
            (previous / 'training20b').mkdir(parents=True)
            (previous / 'training20b/a.py').write_text('x = 1\n')
            (previous / 'ice-speed.py').write_text("if __name__ == '__main__':\n    main()\n")
            old_id = eff.source_id(previous)
            config = {'output_dir': str(root / 'run')}; cfg = eff.config_identity(config)
            eff.atomic_json(old_work / 'tuning-1.json', {'qualified': True, 'code_id': old_id, 'config_id': cfg})
            eff.atomic_json(root / 'run/latest.json', {'code_id': old_id, 'config_id': cfg})
            state = root / 'logs/ice-chain.json'
            ledger = {'job_id': '100', 'stage': 'train', 'upgrade': str(old_work)}
            eff.atomic_json(state, ledger)
            with patch.multiple(eff, ROOT=root, LOGS=root / 'logs', STATE=state), \
                 patch.object(eff, 'load_config', return_value=config), \
                 patch.object(eff, 'code_identity', return_value='new'), \
                 patch.object(eff, 'status', return_value='RUNNING'), patch.object(eff, 'submit') as submit, \
                 eff.exclusive_lock(root / 'logs/.ice-chain.lock'), contextlib.redirect_stdout(io.StringIO()):
                eff.arm(previous)
                submit.assert_not_called()
            self.assertEqual(eff.read(state), ledger)
            self.assertEqual(eff.source_id(previous), old_id)
            self.assertIn(eff.MARKER, (previous / 'ice-speed.py').read_text())

    def test_hook_redirects_only_the_next_matching_training_worker(self):
        source = "if __name__ == '__main__':\n    main()\n"
        hooked = eff.install_hook(source, Path('/new/ice-efficiency.py'), Path('/new-work'), Path('/old-work'), '100')
        for job, stage, work, expected in [('100', 'train', '/old-work', False),
                ('101', 'train', '/old-work', True), ('101', 'benchmark', '/old-work', False),
                ('101', 'train', '/other', False)]:
            calls = []
            with patch.dict(os.environ, {'SLURM_JOB_ID': job}), \
                 patch.object(eff.sys, 'argv', ['ice-speed.py', 'worker', '--stage', stage, '--work', work]), \
                 patch.object(os, 'execv', side_effect=lambda *args: calls.append(args)):
                exec(hooked, {'__name__': '__main__', 'sys': eff.sys, 'os': os, 'Path': Path, 'main': lambda: None})
            self.assertEqual(bool(calls), expected)

    def test_boundary_migration_uses_latest_checksum_and_retains_all_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); work = root / 'work'; previous = root / 'old'
            (previous / 'training20b').mkdir(parents=True)
            (previous / 'training20b/a.py').write_text('x = 1\n')
            old_id = eff.source_id(previous)
            config = {'output_dir': str(root / 'run')}
            cfg = eff.config_identity(config)
            tune = previous / 'tuning-1.json'
            tuning = {'qualified': True, 'code_id': old_id, 'config_id': cfg,
                      'recommendations': {'2048': {'micro_batch_size': 8}, '32768': {'micro_batch_size': 1}}}
            eff.atomic_json(tune, tuning)
            eff.atomic_json(work / 'request.json', {'from_code': old_id, 'to_code': 'new',
                'previous_code': str(previous), 'previous_tuning': str(tune),
                'qualification_sha256': eff.sha256_file(tune), 'config_id': cfg})
            receipt = {'code_id': old_id, 'config_id': cfg, 'sha256': 'newest-boundary-hash'}
            eff.atomic_json(root / 'run/latest.json', receipt)
            with patch.object(eff, 'load_config', return_value=config), patch.object(eff, 'code_identity', return_value='new'):
                eff.prepare(work)
                self.assertEqual(eff.read(work / 'migration.json')['checkpoint_sha256'], 'newest-boundary-hash')
                self.assertEqual(eff.read(work / 'tuning-1.json')['recommendations'], tuning['recommendations'])
                (previous / 'training20b/a.py').write_text('x = 2\n')
                with self.assertRaises(ValueError): eff.prepare(work)

    def _previous_efficiency_chain(self, root):
        previous = root / 'ice-efficiency-upgrade-v3'; old_work = root / 'runs/ice-speed/efficiency-old'
        (previous / 'training20b').mkdir(parents=True)
        (previous / 'training20b/a.py').write_text('x = 1\n')
        # Like the real v3 launcher: it defines MARKER itself but carries no hook.
        (previous / 'ice-efficiency.py').write_text(
            f"MARKER = {eff.MARKER!r}\n\nif __name__ == '__main__':\n    main()\n")
        (previous / 'ice-speed.py').write_text("if __name__ == '__main__':\n    main()\n")
        old_id = eff.source_id(previous)
        config = {'output_dir': str(root / 'run')}; cfg = eff.config_identity(config)
        tuning = {'qualified': True, 'code_id': old_id, 'config_id': cfg,
                  'recommendations': {'2048': {'micro_batch_size': 8}, '8192': {'micro_batch_size': 1}},
                  'foundation_recommendations': {'2048': {'micro_batch_size': 2}}}
        eff.atomic_json(old_work / 'tuning-1.json', tuning)
        eff.atomic_json(root / 'run/latest.json', {'code_id': old_id, 'config_id': cfg, 'sha256': 'snap'})
        state = root / 'logs/ice-chain.json'
        eff.atomic_json(state, {'job_id': '200', 'stage': 'train', 'after': '199', 'upgrade': str(old_work)})
        return previous, old_work, config, state, tuning

    def test_arm_from_previous_efficiency_package_redirects_its_pending_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            previous, old_work, config, state, _ = self._previous_efficiency_chain(root)
            ledger = eff.read(state)
            out = io.StringIO()
            with patch.multiple(eff, ROOT=root, LOGS=root / 'logs', STATE=state), \
                 patch.object(eff, 'load_config', return_value=config), \
                 patch.object(eff, 'code_identity', return_value='new' * 8), \
                 patch.object(eff, 'status', return_value='PENDING'), patch.object(eff, 'submit') as submit, \
                 contextlib.redirect_stdout(out):
                eff.arm(previous)
                submit.assert_not_called()
            self.assertIn('pending job 200 starts', out.getvalue())
            self.assertEqual(eff.read(state), ledger)
            work = root / 'runs/ice-speed' / ('efficiency-' + ('new' * 8)[:12])
            request = eff.read(work / 'request.json')
            self.assertEqual(request['previous_launcher'], str(previous / 'ice-efficiency.py'))
            self.assertTrue((work / 'ice-efficiency.before.py').exists())
            self.assertEqual((previous / 'ice-speed.py').read_text(), "if __name__ == '__main__':\n    main()\n")
            hooked = (previous / 'ice-efficiency.py').read_text()
            for job, work_arg, expected in [('200', old_work, True), ('201', old_work, True),
                                            ('201', root / 'other', False)]:
                calls = []
                with patch.dict(os.environ, {'SLURM_JOB_ID': job}), \
                     patch.object(eff.sys, 'argv', ['ice-efficiency.py', 'worker', '--work', str(work_arg)]), \
                     patch.object(os, 'execv', side_effect=lambda *args: calls.append(args)):
                    exec(hooked, {'__name__': '__main__', 'sys': eff.sys, 'os': os, 'Path': Path, 'main': lambda: None})
                self.assertEqual(bool(calls), expected)
                if calls:
                    self.assertEqual(calls[0][1][-2:], ['--work', str(work)])
            with self.assertRaises(ValueError):
                eff.install_hook(hooked, Path('/x.py'), work, old_work, '', stage=False)

    def test_running_previous_efficiency_job_is_not_redirected(self):
        hooked = eff.install_hook("if __name__ == '__main__':\n    main()\n", Path('/new/ice-efficiency.py'),
                                  Path('/new-work'), Path('/old-work'), '300', stage=False)
        for job, expected in [('300', False), ('301', True)]:
            calls = []
            with patch.dict(os.environ, {'SLURM_JOB_ID': job}), \
                 patch.object(eff.sys, 'argv', ['ice-efficiency.py', 'worker', '--work', '/old-work']), \
                 patch.object(os, 'execv', side_effect=lambda *args: calls.append(args)):
                exec(hooked, {'__name__': '__main__', 'sys': eff.sys, 'os': os, 'Path': Path, 'main': lambda: None})
            self.assertEqual(bool(calls), expected)

    def test_prepare_accepts_previous_selection_update_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            previous, old_work, config, _, tuning = self._previous_efficiency_chain(root)
            tune = old_work / 'tuning-1.json'; work = root / 'new-work'
            eff.atomic_json(work / 'request.json', {'from_code': tuning['code_id'], 'to_code': 'new',
                'previous_code': str(previous), 'previous_tuning': str(tune),
                'qualification_sha256': eff.sha256_file(tune), 'qualification_core': eff.qualification_core(tuning),
                'config_id': tuning['config_id']})
            # The previous package's own selection finishes after arming.
            eff.atomic_json(tune, {**tuning, 'foundation_recommendations': {'2048': {'micro_batch_size': 4}},
                                   'runtime_selection': '/old/report.json'})
            with patch.object(eff, 'load_config', return_value=config), patch.object(eff, 'code_identity', return_value='new'):
                eff.prepare(work)
                inherited = eff.read(work / 'tuning-1.json')
                self.assertEqual(inherited['foundation_recommendations'], {'2048': {'micro_batch_size': 4}})
                self.assertEqual(inherited['recommendations'], tuning['recommendations'])
                self.assertEqual(inherited['code_id'], 'new')
                self.assertEqual(eff.read(work / 'migration.json')['from_code'], tuning['code_id'])
                (work / 'tuning-1.json').unlink(); (work / 'migration.json').unlink()
                eff.atomic_json(tune, {**tuning, 'recommendations': {'2048': {'micro_batch_size': 16}}})
                with self.assertRaises(ValueError): eff.prepare(work)

    def test_successor_is_queued_before_training_and_transferred_after_save(self):
        self.run_worker('success')

    def test_completed_campaign_cancels_unused_successor(self):
        self.run_worker('complete')

    def test_failed_training_cancels_successor_and_keeps_current_owner(self):
        self.run_worker('failure')

    def run_worker(self, outcome):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); output = root / 'run'; work = root / 'work'; state = root / 'logs/ice-chain.json'
            eff.atomic_json(work / 'request.json', {'original_state': 'RUNNING', 'original_job': '99'})
            eff.atomic_json(output / 'latest.json', {'step': 10, 'phase_index': 0})
            eff.atomic_json(state, {'job_id': '100', 'stage': 'train', 'upgrade': '/old'})
            cluster = root / 'cluster.json'
            eff.atomic_json(cluster, {'cpus': 12, 'segment_seconds': 27000})
            events = []
            def submit(*args, **kwargs):
                events.append('submit'); self.assertEqual(kwargs['after'], '100'); return '101'
            def train(*args, **kwargs):
                self.assertEqual(events, ['submit']); events.append('train')
                self.assertEqual(eff.read(state)['next_job_id'], '101')
                if outcome == 'failure': raise RuntimeError('fixture failure')
                eff.atomic_json(output / 'latest.json', {'step': 11, 'phase_index': 0})
                if outcome == 'complete': eff.atomic_json(output / 'complete.json', {})
            with patch.multiple(eff, LOGS=root / 'logs', STATE=state, CLUSTER=cluster), \
                 patch.object(eff, 'load_config', return_value={'output_dir': str(output)}), \
                 patch.object(eff, 'prepare'), patch.object(eff, 'submit', side_effect=submit), \
                 patch.object(eff, 'status', return_value='PENDING'), \
                 patch.object(eff.subprocess, 'run', side_effect=train), \
                 patch.object(eff, 'cancel_successor') as cancel, \
                 patch.dict(os.environ, {'SLURM_JOB_ID': '100'}), contextlib.redirect_stdout(io.StringIO()):
                if outcome == 'failure':
                    with self.assertRaises(RuntimeError): eff.worker(work)
                else: eff.worker(work)
                ledger = eff.read(state)
                if outcome == 'success':
                    self.assertEqual(ledger['job_id'], '101'); cancel.assert_not_called()
                else:
                    self.assertEqual(ledger['job_id'], '100'); cancel.assert_called_once_with('101')


if __name__ == '__main__':
    unittest.main()
