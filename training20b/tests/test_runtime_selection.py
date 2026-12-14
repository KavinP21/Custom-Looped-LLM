import contextlib
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from training20b.model import TrainingModel
from training20b.reference.config import ModelConfig
from training20b.runtime_select import accepted, options
from training20b.speedcheck import comparison_accumulate
from training20b.parallel import TrainingGroup
from training20b import runtime_select as runtime


class RuntimeTests(unittest.TestCase):
    def test_selector_rejects_bad_candidate_and_keeps_other_phases_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); output = root / 'run'; work = root / 'work'; output.mkdir(); work.mkdir()
            checkpoint = output / 'saved.pt'; checkpoint.write_bytes(b'fixture')
            phase = {'depths': [8, 16, 24], 'depth_weights': [.2, .6, .2]}
            config = {'output_dir': str(output), '_config_path': 'fixture.json', 'phases': [phase]}
            runtime.atomic_json(output / 'latest.json', {'phase_index': 0, 'filename': checkpoint.name,
                'config_id': runtime.config_identity(config), 'sha256': runtime.sha256_file(checkpoint)})
            base = {'micro_batch_size': 8, 'checkpoint_mode': 'core', 'compile_core': False,
                    'loss_backend': 'checkpoint', 'loss_chunk_tokens': 256}
            runtime.atomic_json(work / 'tuning-1.json', {'code_id': runtime.code_identity(),
                'config_id': runtime.config_identity(config), 'recommendations': {'2048': base, '8192': {'old': True}}})
            def popen(command, **kwargs):
                choice = json.loads(command[command.index('--candidate') + 1])
                result_path = Path(command[command.index('--result') + 1])
                bad = choice['micro_batch_size'] == 32
                rows = [{'depth': d, 'positions': 65536, 'seconds': 2 if choice == base else 1,
                         'loss': 4. if bad else 2., 'grad_norm': 1.,
                         'signature': {'norms': [1.], 'samples': [1.]}} for d in (8, 16, 24) * 3]
                runtime.atomic_json(result_path, {'measurements': rows, 'peak_memory_fraction': .6})
                class Process:
                    def wait(self, timeout=None): return 0
                return Process()
            choices = [('good', lambda best: {**best, 'micro_batch_size': 16}),
                       ('bad', lambda best: {**best, 'micro_batch_size': 32})]
            with patch.object(runtime, 'options', return_value=choices), \
                 patch.object(runtime.subprocess, 'Popen', side_effect=popen), \
                 contextlib.redirect_stdout(__import__('io').StringIO()):
                runtime.select(config, work)
            tuning = runtime.read(work / 'tuning-1.json')
            self.assertEqual(tuning['foundation_recommendations']['2048']['micro_batch_size'], 16)
            self.assertEqual(tuning['recommendations'], {'2048': base, '8192': {'old': True}})
            self.assertEqual(checkpoint.read_bytes(), b'fixture')
            self.assertFalse((work / 'probe.pt').exists())
            self.assertFalse(runtime.read(work / 'runtime-report.json')['candidates'][-1]['passes'])

    def test_candidate_scope_and_independent_checkpoint_batch_choices(self):
        base = {'micro_batch_size': 8, 'checkpoint_mode': 'core', 'compile_core': False,
                'loss_backend': 'checkpoint', 'loss_chunk_tokens': 256}
        choices = {name: build(base) for name, build in options(base)}
        self.assertEqual(choices['batch-16']['micro_batch_size'], 16)
        self.assertEqual(choices['batch-32']['micro_batch_size'], 32)
        self.assertEqual(choices['no-recompute-4']['checkpoint_mode'], 'none')
        self.assertEqual(choices['no-recompute-4']['micro_batch_size'], 4)
        self.assertEqual(next(iter(choices)), 'compile-no-recompute-2')
        self.assertEqual(choices['compile-no-recompute-4']['micro_batch_size'], 4)
        self.assertTrue(choices['compile-first']['compile_core'])
        self.assertEqual(choices['no-recompute-2']['micro_batch_size'], 2)
        self.assertEqual(choices['no-recompute-2']['checkpoint_mode'], 'none')
        self.assertTrue(choices['compile-no-recompute-2']['compile_core'])
        self.assertEqual(choices['loss-and-batch-16']['loss_chunk_tokens'], 1024)
        self.assertEqual(base['micro_batch_size'], 8)

    def test_rejects_bad_gradients_nonfinite_and_excess_memory(self):
        rows = [{'depth': r, 'loss': 2., 'grad_norm': 1.,
                 'signature': {'norms': [1., 2.], 'samples': [1., 2.]}} for r in (8, 16, 24)]
        base = {'measurements': rows, 'peak_memory_fraction': .4}
        self.assertTrue(accepted(base, base)[0])
        for field, value in [('peak_memory_fraction', .9), ('peak_memory_fraction', float('nan'))]:
            altered = copy.deepcopy(base); altered[field] = value
            self.assertFalse(accepted(base, altered)[0])
        altered = copy.deepcopy(base); altered['measurements'][1]['signature']['samples'][0] = 3.
        self.assertFalse(accepted(base, altered)[0])
        altered = copy.deepcopy(base); altered['measurements'][2]['loss'] = float('nan')
        self.assertFalse(accepted(base, altered)[0])

    def test_small_gain_must_repeat_in_both_timing_sweeps(self):
        phase = {'depths': [8, 16, 24], 'depth_weights': [.2, .6, .2]}
        def measurements(gains):
            return {'measurements': [{'depth': d, 'positions': 65536, 'seconds': 2 / gain}
                                    for gain in (1, *gains) for d in (8, 16, 24)]}
        reference = measurements((1, 1))
        self.assertTrue(runtime.improvement(reference, measurements((1.03, 1.03)), phase))
        self.assertFalse(runtime.improvement(reference, measurements((1.04, 1.005)), phase))

    def test_optional_errors_fall_back_but_integrity_errors_remain_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp); config = {'fixture': True}
            for error in (ValueError('optional probe'), KeyError('optional field'),
                          json.JSONDecodeError('malformed probe JSON', '', 0)):
                with patch.object(runtime, 'select', side_effect=error), \
                     contextlib.redirect_stdout(__import__('io').StringIO()):
                    self.assertFalse(runtime.optional_selection(config, work))
                self.assertEqual(runtime.read(work / 'runtime-report.json')['status'], 'retry_pending')
            with patch.object(runtime, 'select', side_effect=runtime.SelectionIntegrityError('checksum mismatch')):
                with self.assertRaises(runtime.SelectionIntegrityError): runtime.optional_selection(config, work)
            with self.assertRaises(runtime.SelectionIntegrityError):
                runtime.verify_resume_inputs({'output_dir': str(work)}, work)

    def test_failed_baseline_retries_once_then_stops_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); work = root / 'work'; output = root / 'run'; work.mkdir(); output.mkdir()
            checkpoint = output / 'snapshot.pt'; checkpoint.write_bytes(b'fixture')
            config = {'output_dir': str(output), '_config_path': 'fixture.json',
                      'phases': [{'depths': [8, 16, 24], 'depth_weights': [.2, .6, .2]}]}
            runtime.atomic_json(output / 'latest.json', {'filename': checkpoint.name, 'phase_index': 0,
                'config_id': runtime.config_identity(config), 'sha256': runtime.sha256_file(checkpoint)})
            runtime.atomic_json(work / 'tuning-1.json', {'code_id': runtime.code_identity(),
                'config_id': runtime.config_identity(config), 'recommendations': {'2048': {
                    'micro_batch_size': 8, 'checkpoint_mode': 'core', 'compile_core': False}}})
            class FailedProcess:
                def wait(self, timeout=None): return 1
            with patch.object(runtime.subprocess, 'Popen', return_value=FailedProcess()) as spawn, \
                 contextlib.redirect_stdout(__import__('io').StringIO()):
                runtime.select(config, work)
                self.assertEqual(runtime.read(work / 'runtime-report.json')['status'], 'retry_pending')
                runtime.select(config, work)
                self.assertEqual(runtime.read(work / 'runtime-report.json')['status'], 'budget_exhausted')
                runtime.select(config, work)
                self.assertEqual(spawn.call_count, 2)
            self.assertEqual(runtime.read(work / 'runtime-attempts.json')['attempts'], 2)

    def test_reference_probes_get_longer_timeouts(self):
        plain = {'compile_core': False}; compiled = {'compile_core': True}
        self.assertEqual(runtime.candidate_timeout('baseline', plain), 240)
        self.assertEqual(runtime.candidate_timeout('incumbent', plain), 240)
        self.assertEqual(runtime.candidate_timeout('incumbent', compiled), 400)
        self.assertEqual(runtime.candidate_timeout('compile-first', compiled), 400)
        self.assertEqual(runtime.candidate_timeout('loss-1024', plain), 150)
        with tempfile.TemporaryDirectory() as tmp:
            work, config = self._second_attempt_fixture(Path(tmp), pending=['loss-1024'])
            seen = {}
            def popen(command, **kwargs):
                choice = json.loads(command[command.index('--candidate') + 1])
                name = Path(command[command.index('--result') + 1]).stem.split('-', 2)[2]
                rows = [{'depth': d, 'positions': 65536, 'seconds': 2., 'loss': 2., 'grad_norm': 1.,
                         'signature': {'norms': [1.], 'samples': [1.]}} for d in (8, 16, 24) * 3]
                runtime.atomic_json(Path(command[command.index('--result') + 1]),
                                    {'measurements': rows, 'peak_memory_fraction': .6})
                class Process:
                    def wait(self, timeout=None):
                        seen[name] = timeout; return 0
                return Process()
            with patch.object(runtime.subprocess, 'Popen', side_effect=popen), \
                 contextlib.redirect_stdout(__import__('io').StringIO()):
                runtime.select(config, work)
            self.assertEqual(seen['baseline'], 240)
            self.assertEqual(seen['fp32-reference'], 240)
            self.assertEqual(seen['incumbent'], 400)
            self.assertEqual(seen['loss-1024'], 150)

    def _second_attempt_fixture(self, root, pending=()):
        work = root / 'work'; output = root / 'run'; work.mkdir(); output.mkdir()
        checkpoint = output / 'snapshot.pt'; checkpoint.write_bytes(b'fixture')
        config = {'output_dir': str(output), '_config_path': 'fixture.json',
                  'phases': [{'depths': [8, 16, 24], 'depth_weights': [.2, .6, .2]}]}
        runtime.atomic_json(output / 'latest.json', {'filename': checkpoint.name, 'phase_index': 0,
            'config_id': runtime.config_identity(config), 'sha256': runtime.sha256_file(checkpoint)})
        self.base = {'micro_batch_size': 8, 'checkpoint_mode': 'core', 'compile_core': False,
                     'loss_backend': 'checkpoint', 'loss_chunk_tokens': 256}
        self.winner = {**self.base, 'compile_core': True}
        runtime.atomic_json(work / 'tuning-1.json', {'code_id': runtime.code_identity(),
            'config_id': runtime.config_identity(config), 'recommendations': {'2048': self.base},
            'foundation_recommendations': {'2048': self.winner}})
        runtime.atomic_json(work / 'runtime-attempts.json', {'attempts': 1})
        runtime.atomic_json(work / 'runtime-report.json', {'code_id': runtime.code_identity(),
            'config_id': runtime.config_identity(config), 'status': 'retry_pending',
            'attempt': 1, 'pending': list(pending)})
        return work, config

    def _run_second_attempt(self, incumbent_behaviour):
        with tempfile.TemporaryDirectory() as tmp:
            work, config = self._second_attempt_fixture(Path(tmp))
            def popen(command, **kwargs):
                choice = json.loads(command[command.index('--candidate') + 1])
                is_incumbent = choice == self.winner
                if not (is_incumbent and incumbent_behaviour == 'crash'):
                    wrong = is_incumbent and incumbent_behaviour == 'wrong'
                    rows = [{'depth': d, 'positions': 65536, 'seconds': 1. if is_incumbent else 2.,
                             'loss': 4. if wrong else 2., 'grad_norm': 1.,
                             'signature': {'norms': [1.], 'samples': [1.]}} for d in (8, 16, 24) * 3]
                    runtime.atomic_json(Path(command[command.index('--result') + 1]),
                                        {'measurements': rows, 'peak_memory_fraction': .6})
                class Process:
                    def wait(self, timeout=None):
                        return 1 if is_incumbent and incumbent_behaviour == 'crash' else 0
                return Process()
            with patch.object(runtime.subprocess, 'Popen', side_effect=popen), \
                 contextlib.redirect_stdout(__import__('io').StringIO()):
                runtime.select(config, work)
            return runtime.read(work / 'tuning-1.json'), runtime.read(work / 'runtime-report.json')

    def test_unmeasurable_incumbent_keeps_previous_winner(self):
        tuning, report = self._run_second_attempt('crash')
        self.assertEqual(tuning['foundation_recommendations']['2048'], self.winner)
        self.assertTrue(report['kept_incumbent'])
        self.assertEqual(report['selected'], self.winner)
        self.assertEqual(report['status'], 'budget_exhausted')

    def test_measured_incumbent_disagreement_reverts_to_baseline(self):
        tuning, report = self._run_second_attempt('wrong')
        self.assertEqual(tuning['foundation_recommendations']['2048'], self.base)
        self.assertNotIn('kept_incumbent', report)

    def test_faster_incumbent_is_reconfirmed(self):
        tuning, report = self._run_second_attempt('ok')
        self.assertEqual(tuning['foundation_recommendations']['2048'], self.winner)
        self.assertEqual(report['status'], 'finished')

    def _fp32_fixture(self, root):
        output = root / 'run'; work = root / 'work'; output.mkdir(); work.mkdir()
        checkpoint = output / 'saved.pt'; checkpoint.write_bytes(b'fixture')
        config = {'output_dir': str(output), '_config_path': 'fixture.json',
                  'phases': [{'depths': [8, 16, 24], 'depth_weights': [.2, .6, .2]}]}
        runtime.atomic_json(output / 'latest.json', {'phase_index': 0, 'filename': checkpoint.name,
            'config_id': runtime.config_identity(config), 'sha256': runtime.sha256_file(checkpoint)})
        self.base = {'micro_batch_size': 8, 'checkpoint_mode': 'core', 'compile_core': False,
                     'loss_backend': 'checkpoint', 'loss_chunk_tokens': 256}
        runtime.atomic_json(work / 'tuning-1.json', {'code_id': runtime.code_identity(),
            'config_id': runtime.config_identity(config), 'recommendations': {'2048': self.base}})
        return work, config

    def _run_fp32(self, choices, samples, reference_fails=False):
        """samples maps a probe kind to its first sampled-gradient entry; fp32 is 1.0."""
        with tempfile.TemporaryDirectory() as tmp:
            work, config = self._fp32_fixture(Path(tmp))
            spawned = []
            def popen(command, **kwargs):
                choice = json.loads(command[command.index('--candidate') + 1])
                kind = ('fp32' if choice.get('precision') == 'fp32' else 'base' if choice == self.base
                        else 'compiled' if choice['compile_core'] else 'worse')
                spawned.append(kind)
                failed = kind == 'fp32' and reference_fails
                if not failed:
                    seconds = {'fp32': 4., 'base': 2., 'compiled': 1., 'worse': .5}[kind]
                    rows = [{'depth': d, 'positions': 65536, 'seconds': seconds, 'loss': 2., 'grad_norm': 1.,
                             'signature': {'norms': [1., 1.], 'samples': [samples[kind], 1.]}}
                            for d in (8, 16, 24) * (1 if kind == 'fp32' else 3)]
                    runtime.atomic_json(Path(command[command.index('--result') + 1]),
                                        {'measurements': rows, 'peak_memory_fraction': .6})
                class Process:
                    def wait(self, timeout=None): return 1 if failed else 0
                return Process()
            with patch.object(runtime, 'options', return_value=choices), \
                 patch.object(runtime.subprocess, 'Popen', side_effect=popen), \
                 contextlib.redirect_stdout(__import__('io').StringIO()):
                runtime.select(config, work)
            return runtime.read(work / 'tuning-1.json'), runtime.read(work / 'runtime-report.json'), spawned

    SAMPLES = {'fp32': 1., 'base': 1.03, 'compiled': .97, 'worse': 1.10}

    def test_fp32_reference_qualifies_candidate_no_less_accurate_than_baseline(self):
        choices = [('compiled', lambda best: {**self.base, 'compile_core': True}),
                   ('worse', lambda best: {**self.base, 'micro_batch_size': 16})]
        tuning, report, spawned = self._run_fp32(choices, self.SAMPLES)
        self.assertEqual(spawned, ['base', 'fp32', 'compiled', 'worse'])
        entries = {e['name']: e for e in report['candidates']}
        # Both miss the bf16-vs-baseline sampled-gradient limit (4.2% and 4.9%).
        self.assertGreater(entries['compiled']['parity'][0]['sampled_grad_relative'], .035)
        self.assertEqual(entries['compiled']['rule'], 'fp32_reference')
        self.assertTrue(entries['compiled']['passes'])
        # The faster candidate is further from fp32 than the baseline allows.
        self.assertFalse(entries['worse']['passes'])
        self.assertEqual(report['fp32_reference']['status'], 'measured')
        self.assertTrue(tuning['foundation_recommendations']['2048']['compile_core'])
        self.assertEqual(report['status'], 'finished')
        self.assertAlmostEqual(report['selected_speedup'], 2.0)

    def test_missing_fp32_reference_defers_near_miss_candidates_to_retry(self):
        choices = [('compiled', lambda best: {**self.base, 'compile_core': True})]
        tuning, report, _ = self._run_fp32(choices, self.SAMPLES, reference_fails=True)
        self.assertEqual(report['fp32_reference']['status'], 'unavailable')
        self.assertTrue(report['candidates'][-1]['awaiting_reference'])
        self.assertEqual(report['pending'], ['compiled'])
        self.assertEqual(report['status'], 'retry_pending')
        self.assertEqual(tuning['foundation_recommendations']['2048'], self.base)

    def test_duplicate_runtime_is_not_measured_twice(self):
        choices = [('same-as-baseline', lambda best: dict(self.base)),
                   ('compiled', lambda best: {**self.base, 'compile_core': True})]
        _, report, spawned = self._run_fp32(choices, {**self.SAMPLES, 'compiled': 1.03})
        self.assertEqual(spawned, ['base', 'fp32', 'compiled'])
        self.assertEqual(report['duplicates'], [{'name': 'same-as-baseline', 'same_as': 'baseline'}])
        self.assertEqual(report['pending'], [])
        self.assertEqual(report['status'], 'finished')

    def test_reference_rule_scales_with_baseline_distance(self):
        def result(first, loss=2.):
            return {'measurements': [{'depth': d, 'loss': loss, 'grad_norm': 1.,
                    'signature': {'norms': [1., 1.], 'samples': [first, 1.]}} for d in (8, 16, 24)]}
        fp32, base = result(1.), result(1.03)
        self.assertTrue(runtime.reference_agreement(fp32, base, result(.97))[0])
        self.assertTrue(runtime.reference_agreement(fp32, base, result(1.035))[0])
        self.assertFalse(runtime.reference_agreement(fp32, base, result(1.06))[0])
        self.assertFalse(runtime.reference_agreement(fp32, base, result(1.03, loss=2.01))[0])
        self.assertFalse(runtime.gross_agreement(runtime.agreement(base, result(1.03, loss=2.02))[1]))

    def test_fp32_precision_context_disables_autocast(self):
        from training20b.speedcheck import precision_context
        with precision_context({'precision': 'fp32'}, torch.device('cpu')):
            self.assertFalse(torch.is_autocast_enabled('cpu'))
        torch.set_num_threads(1); torch.manual_seed(3)
        cfg = ModelConfig(vocab_size=64, d_model=16, d_ff=32, n_heads=4, n_kv_heads=2,
            block_size=8, core_layers=1, prelude_layers=1, coda_layers=1, tbptt_steps=2)
        model = TrainingModel(cfg).train(); model.configure_runtime('core', False)
        x = torch.randint(3, 64, (2, 8)); y = x.roll(-1, 1)
        loss = comparison_accumulate(model, [{'input_ids': x, 'labels': y}], 16, 3,
                                     {'loss_chunk_tokens': 8, 'precision': 'fp32'},
                                     TrainingGroup(torch.device('cpu')), 5)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and p.grad.dtype == torch.float32 for p in model.parameters()))

    def test_grouping_recompute_and_loss_chunk_changes_preserve_gradients(self):
        torch.set_num_threads(1); torch.manual_seed(7)
        cfg = ModelConfig(vocab_size=64, d_model=16, d_ff=32, n_heads=4, n_kv_heads=2,
            block_size=8, core_layers=1, prelude_layers=1, coda_layers=1, tbptt_steps=2)
        original = TrainingModel(cfg).train()
        x = torch.randint(3, 64, (4, 8)); y = x.roll(-1, 1)
        reference = None
        for batch, mode, chunk in [(1, 'core', 3), (2, 'none', 16), (4, 'block', 32)]:
            model = copy.deepcopy(original); model.configure_runtime(mode, False)
            batches = [{'input_ids': x[i:i+batch], 'labels': y[i:i+batch]} for i in range(0, 4, batch)]
            choice = {'loss_chunk_tokens': chunk}
            loss = comparison_accumulate(model, batches, 32, 3, choice, TrainingGroup(torch.device('cpu')), 123)
            gradients = [p.grad.clone() for p in model.parameters()]
            if reference is None: reference = (loss, gradients)
            else:
                torch.testing.assert_close(loss, reference[0], atol=1e-5, rtol=1e-5)
                for actual, expected in zip(gradients, reference[1]):
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
