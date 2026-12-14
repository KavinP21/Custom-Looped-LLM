import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from training20b import evaluate
from training20b.pace import submit
from training20b.audit import audit,require_audit
from training20b.utils import atomic_json
from test_training import corpus

class OperationalTests(unittest.TestCase):
    def test_ifeval_official_json_score(self):
        row={'key':0,'prompt':'Return valid JSON','instruction_id_list':['detectable_format:json_format'],'kwargs':[{}]}
        self.assertTrue(evaluate.score_ifeval(row,'{"answer":4}')['strict_prompt'])
        self.assertFalse(evaluate.score_ifeval(row,'The answer is four.')['strict_prompt'])

    def test_numeric_answers(self):
        self.assertEqual(evaluate.numeric('work 11,000 + 1 = 11,001.\n#### 11,001'),'11001')
        self.assertEqual(evaluate.numeric('#### -2.50'),'-2.5')
        self.assertIsNone(evaluate.numeric('No answer'))

    def test_slurm_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);local=root/'cluster.json'
            config=json.loads((submit.ROOT/'training20b/pace/cluster.example.json').read_text())
            config.update(cpu_partition='observed-cpu',gpu_partition='observed-gpu')
            atomic_json(local,config)
            with patch.object(submit,'LOCAL',local),patch.object(submit,'ROOT',root):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    jobs=submit.submit('campaign','training20b/configs/campaign.json',count=2,dry_run=True)
                text=output.getvalue()
                self.assertEqual([j['stage'] for j in jobs],['audit','qualify','train','train'])
                self.assertIn('--dependency afterok:DRY_RUN_1',text)
                self.assertIn('--gres gpu:h100:1',text)
                self.assertFalse((root/'logs').exists())
            config['segment_seconds']=28500
            with self.assertRaises(ValueError):submit.resource_args(config,True)

    def test_data_audit_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);corpus(root/'data');(root/'tok').mkdir()
            atomic_json(root/'tok/contract.json',{'tokenizer_sha256':'fixture'})
            cfg={'data_root':str(root/'data'),'output_dir':str(root/'run'),'tokenizer_path':str(root/'tok'),
                 'phases':[{'name':'tiny','sources':{'fixture':1},'tokens':100,'mode':'pretrain',
                            'sequence_length':16,'max_source_epochs':2}]}
            with contextlib.redirect_stdout(io.StringIO()):audit(cfg)
            self.assertTrue(require_audit(cfg))
            manifest=json.loads((root/'data/fixture.train.json').read_text())
            shard=root/'data'/manifest['shards'][0]['path']
            with shard.open('ab') as stream:stream.write(b'xx')
            with self.assertRaises(ValueError):require_audit(cfg)

if __name__=='__main__':unittest.main()
