"""Unit tests for the ICE post-training dataset builder and Slurm launcher."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ice_posttrain
import prepare_posttrain_data as ppd
from training20b.posttrain import score_rollout


class IcePosttrainTests(unittest.TestCase):
    def test_decontaminator_detects_13gram_overlap(self):
        dec = ppd.Decontaminator(n=13)
        dec.add_suite('gsm8k_test', [
            'Janet ducks lay sixteen eggs per day and she eats three for breakfast every morning.'
        ])
        self.assertTrue(dec.is_contaminated(
            'Extra prefix: Janet ducks lay sixteen eggs per day and she eats three for breakfast every morning!'
        ))
        self.assertFalse(dec.is_contaminated(
            'Compute the sum of the first ten prime numbers and box the result.'
        ))

    def test_constraint_prompts_work_with_verifier(self):
        rows = ppd.synthesize_constraint_prompts(10, seed=7)
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertEqual(row['kind'], 'constraint')
            self.assertIn('constraints', row)
            # Smoke-check score_rollout runs cleanly without error
            score = score_rollout('dummy text', row)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_build_all_datasets_disjoint_and_decontaminated(self):
        contaminated_problem = (
            'This exact test question has more than thirteen normalized words in sequence for checking decontamination.'
        )

        def fake_load(*args, **kwargs):
            ds_name = args[0]
            split = kwargs.get('split')
            if ds_name == 'openai/gsm8k' and split == 'test':
                return [{'question': contaminated_problem}]
            if ds_name == 'AI-MO/NuminaMath-CoT':
                return [
                    {'problem': contaminated_problem, 'solution': 'Answer is \\boxed{42}.'},
                    {'problem': 'What is 6 * 7?', 'solution': '6 times 7 is \\boxed{42}.'},
                    {'problem': 'What is 8 + 9?', 'solution': '8 plus 9 is \\boxed{17}.'},
                ]
            if ds_name == 'google-research-datasets/mbpp':
                if split == 'train':
                    return [{
                        'text': 'Write a function add(a, b) that returns a + b.',
                        'code': 'def add(a, b):\n    return a + b',
                        'test_list': ['assert add(1, 2) == 3'],
                    }]
                if split == 'validation':
                    return [{
                        'text': 'Write a function mul(a, b) that returns a * b.',
                        'code': 'def mul(a, b):\n    return a * b',
                        'test_list': ['assert mul(2, 3) == 6'],
                    }]
                return []
            if ds_name == 'iamtarun/python_code_instructions_18k_alpaca':
                return [{'instruction': 'Write a hello function', 'input': '', 'output': 'def hello():\n    return "hi"'}]
            if ds_name == 'HuggingFaceH4/ultrachat_200k':
                return [{'messages': [
                    {'role': 'user', 'content': 'Explain gravity simply.'},
                    {'role': 'assistant', 'content': 'Gravity pulls objects with mass toward each other.'},
                ]}]
            if ds_name == 'argilla/ultrafeedback-binarized-preferences-cleaned':
                return [{
                    'chosen': [{'role': 'user', 'content': 'Say hi'}, {'role': 'assistant', 'content': 'Hello!'}],
                    'rejected': [{'role': 'user', 'content': 'Say hi'}, {'role': 'assistant', 'content': 'go away'}],
                    'chosen-rating': 5,
                    'rejected-rating': 1,
                }]
            return []

        with tempfile.TemporaryDirectory() as tmp:
            stats = ppd.build_all_datasets(
                Path(tmp),
                sft_math=1, sft_code=2, sft_chat=1,
                dpo_pairs=1, grpo_math=1, grpo_code=1, grpo_constraint=2,
                load_dataset_fn=fake_load,
            )
            self.assertEqual(stats['contaminated_dropped'], 1)
            self.assertEqual(stats['counts']['distilled_sft'], 4)
            self.assertEqual(stats['counts']['dpo_pairs'], 1)
            self.assertEqual(stats['counts']['verifiable_prompts'], 4)

            sft_lines = [json.loads(l) for l in (Path(tmp) / 'distilled_sft.jsonl').read_text().splitlines()]
            grpo_lines = [json.loads(l) for l in (Path(tmp) / 'verifiable_prompts.jsonl').read_text().splitlines()]
            sft_math_ans = {r['answer'] for r in sft_lines if r.get('kind') == 'math'}
            grpo_math_ans = {r['answer'] for r in grpo_lines if r.get('kind') == 'math'}
            self.assertEqual(sft_math_ans, {'42'})
            self.assertEqual(grpo_math_ans, {'17'})

    def test_sbatch_command_generation_and_stage_skip(self):
        cluster = {
            'cpu_partition': 'ice-cpu',
            'gpu_partition': 'ice-gpu',
            'gpu_gres': 'gpu:h100:1',
            'cpus': 12,
            'memory': '128G',
            'walltime': '07:55:00',
            'segment_seconds': 27000,
        }
        cmd_cpu = ice_posttrain.build_sbatch_command(
            mode='data', cluster=cluster, workspace=Path('/work'), kit_dir=Path('/work/ice-posttrain-kit'),
        )
        self.assertIn('--partition', cmd_cpu)
        self.assertIn('ice-cpu', cmd_cpu)
        self.assertNotIn('--gres', cmd_cpu)

        cmd_gpu = ice_posttrain.build_sbatch_command(
            mode='train', cluster=cluster, workspace=Path('/work'), kit_dir=Path('/work/ice-posttrain-kit'),
            after='7696840', grpo_steps=400,
        )
        self.assertIn('ice-gpu', cmd_gpu)
        self.assertIn('gpu:h100:1', cmd_gpu)
        self.assertIn('afterok:7696840', cmd_gpu)

        # Verify run_all_stages skips already completed stages
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            for rel in (
                'data/posttrain/distilled_sft.jsonl',
                'data/posttrain/dpo_pairs.jsonl',
                'data/posttrain/verifiable_prompts.jsonl',
                'runs/20b/exports/instruction_8k.pt',
                'runs/posttrain/sft_plus/sft_plus_final.pt',
                'runs/posttrain/dpo/dpo_final.pt',
            ):
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('ok')

            called = []
            args = type('Args', (), {
                'workspace': str(ws), 'data_dir': 'data/posttrain',
                'output_dir': 'runs/posttrain', 'checkpoint': None, 'grpo_steps': 50,
            })()
            with patch('ice_posttrain.subprocess.run', side_effect=lambda cmd, **kw: called.append(cmd)):
                ice_posttrain.run_all_stages(args)
            self.assertEqual(len(called), 1)
            self.assertIn('grpo', called[0])

    def test_load_jsonl_handles_unicode_line_separators_and_prompt_dpo(self):
        from transformers import AutoTokenizer
        from training20b.posttrain import _load_jsonl, _encode_dpo_record

        tok = AutoTokenizer.from_pretrained('assets/tokenizer', local_files_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'unicode_sep.jsonl'
            # Write raw U+2028 (as ensure_ascii=False does) inside a valid JSON line
            p.write_text('{"prompt": "line1\u2028line2", "chosen": "yes", "rejected": "no"}\n', encoding='utf-8')
            rows = _load_jsonl(p)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['prompt'], 'line1\u2028line2')
            encoded = _encode_dpo_record(rows[0], tok, max_length=256)
            self.assertIsNotNone(encoded)


if __name__ == '__main__':
    unittest.main()
