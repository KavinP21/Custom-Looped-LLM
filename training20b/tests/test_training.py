import contextlib,copy,io,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from training20b.audit import audit,require_audit
from training20b.checkpoint import load_latest
from training20b.config import load_config,config_identity
from training20b.data import Corpus,Sampler,Mixture,DataExhausted
from training20b.formatting import encode_chat,tokenizer_identity
from training20b.inference import Generator
from training20b.model import TrainingModel,yarn_frequencies
from training20b.prepare import Journal
from training20b.profile import parity
from training20b.reference.config import ModelConfig
from training20b.reference.model import KVCache
from training20b.train import train
from training20b.utils import code_identity,atomic_json,sha256_file

torch.set_num_threads(1)


def corpus(root,*,sft=False):
    journal=Journal(root,{'fixture':True})
    for split in ('train','validation'):
        for i in range(30):
            ids=list(range(3+i,3+i+23))
            labels=[-100]*4+ids[4:] if sft else None
            journal.add('fixture',split,ids,labels,{'group_sha256':str(i),'source':'fixture'})
    journal.flush();journal.publish('fixture','fixture','sft' if sft else 'pretrain','fixture');journal.db.close()


class TrainingTests(unittest.TestCase):
    def test_original_gradient_parity(self):
        self.assertEqual(set(parity('cpu')),{'none','core','block'})

    def test_rope_preserves_short_context(self):
        inv,scale=yarn_frequencies(64,50000,2048,1)
        self.assertEqual(scale,1)
        torch.testing.assert_close(inv,1/(50000**(torch.arange(0,64,2)/64)))
        cfg=ModelConfig(vocab_size=128,d_model=32,n_heads=4,n_kv_heads=2,d_ff=64,block_size=32)
        model=TrainingModel(cfg);before=model.rope_cos.clone();model.set_rope(32)
        torch.testing.assert_close(before,model.rope_cos)
        for factor in (4,8,16):
            inv,scale=yarn_frequencies(64,50000,2048,factor)
            self.assertTrue(torch.isfinite(inv).all());self.assertGreater(scale,1)
        with self.assertRaises(ValueError):model.set_rope(32768,1)

    def test_cache_chunk_and_full_prefix_parity(self):
        torch.manual_seed(3)
        cfg=ModelConfig(vocab_size=128,d_model=32,n_heads=4,n_kv_heads=2,d_ff=64,block_size=32)
        model=TrainingModel(cfg).eval();ids=torch.randint(3,128,(1,13))
        states=model.initialize_state(torch.empty(1,13,32))
        generator=object.__new__(Generator);generator.model=model
        with torch.no_grad():
            expected=model.logits(ids,depth=8,initial_state=states)[:,-1]
            cache=KVCache()
            for start,end in ((0,4),(4,10),(10,11),(11,13)):
                actual=generator.cached_logits(ids[:,start:end],cache,states,8)
        torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
        self.assertEqual(cache.position,13)

    def test_real_chat_template_and_labels(self):
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained('assets/tokenizer',local_files_only=True)
        messages=[{'role':'system','content':'Be concise.'},{'role':'user','content':'2 + 2?'},{'role':'assistant','content':'4.'}]
        ids,labels=encode_chat(messages,tok)
        target=tok.decode([x for x in labels if x!=-100],skip_special_tokens=False)
        self.assertEqual(target,'4.<|im_end|>\n')
        prompt,_=encode_chat(messages[:-1],tok,generation=True)
        self.assertTrue(tok.decode(prompt).endswith('<|im_start|>assistant\n'))
        self.assertEqual(tok.decode(ids[:len(prompt)]),tok.decode(prompt))
        contract=json.loads(Path('assets/tokenizer/contract.json').read_text())
        self.assertEqual(tokenizer_identity(tok),contract['tokenizer_sha256'])

    def test_sampler_resume_and_budget_carries_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp,sft=True)
            phase={'mode':'sft','sources':{'fixture':1},'sequence_length':32,'max_source_epochs':2}
            a=Mixture(tmp,phase,'fixture',99)
            first=a.batch(1,32,8);state=copy.deepcopy(a.state_dict())
            b=Mixture(tmp,phase,'fixture',99);b.load_state_dict(state)
            second=a.batch(1,32,40);resumed=b.batch(1,32,40)
            torch.testing.assert_close(second['labels'],resumed['labels'])
            torch.testing.assert_close(first['input_ids'],second['input_ids'])
            self.assertEqual(first['positions']+second['positions'],22)
            self.assertEqual(first['supervised']+second['supervised'],19)
            self.assertTrue(torch.all(second['labels'][:,:8]==-100))
            a.close();b.close()

    def test_sampler_exhaustion_returns_last_complete_conversation(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp,sft=True);c=Corpus(Path(tmp)/'fixture.train.json','fixture')
            s=Sampler(c,64,'sft',3,max_epochs=1);positions=0
            while True:
                try:_,_,n=s.next();positions+=n
                except DataExhausted:break
            # Two complete conversations per row, 46 IDs -> 45 input positions.
            self.assertEqual(positions,15*45)
            c.close()

    def test_preparation_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal=Journal(tmp,{'fixture':1});journal.accept('one')
            journal.add('a','train',[3,4,5],None,{})
            journal.put('cursor:a',1);journal.flush()
            journal.accept('uncommitted');journal.put('cursor:a',2);journal.db.close()
            journal=Journal(tmp,{'fixture':1})
            self.assertFalse(journal.accept('one'));self.assertTrue(journal.accept('uncommitted'))
            self.assertEqual(journal.get('cursor:a'),1);journal.db.close()
            with self.assertRaises(ValueError):Journal(tmp,{'fixture':2})

    def test_cpu_training_resume_is_exact_and_budget_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);corpus(root/'data');(root/'tok').mkdir()
            atomic_json(root/'tok/contract.json',{'tokenizer_sha256':'fixture'})
            torch.manual_seed(17)
            cfg=ModelConfig(vocab_size=49152,d_model=16,n_heads=4,n_kv_heads=2,d_ff=32,
                            block_size=16,prelude_layers=1,core_layers=1,coda_layers=1,tbptt_steps=2)
            model=TrainingModel(cfg)
            torch.save({'model':model.state_dict(),'config':{'model':cfg.to_dict()},'tokens_seen':100},root/'base.pt')
            phase={'name':'tiny','tokens':93,'sequence_length':16,'mode':'pretrain','sources':{'fixture':1},
                   'tokens_per_update':32,'depths':[2,3],'depth_weights':[.5,.5],'backprop_depth':2,
                   'start_lr':1e-4,'peak_lr':1e-4,'min_lr':1e-5,'warmup_tokens':0,'max_source_epochs':2}
            spec={'initial_checkpoint':'base.pt','initial_checkpoint_sha256':sha256_file(root/'base.pt'),
                  'data_root':'data','tokenizer_path':'tok','output_dir':'continuous','additional_tokens':93,
                  'seed':23,'loss_chunk_tokens':8,'validation_batches':1,'phases':[phase]}
            atomic_json(root/'a.json',spec);a=load_config(root/'a.json')
            spec['output_dir']='resumed';atomic_json(root/'b.json',spec);b=load_config(root/'b.json')
            with contextlib.redirect_stdout(io.StringIO()):
                train(a,cpu_smoke=True)
                train(b,cpu_smoke=True,max_steps=1)
                train(b,cpu_smoke=True)
            aa=load_latest(a['output_dir'],config_identity(a),code_identity())
            bb=load_latest(b['output_dir'],config_identity(b),code_identity())
            self.assertEqual(aa['additional_tokens'],93);self.assertEqual(bb['additional_tokens'],93)
            for key in aa['model']:torch.testing.assert_close(aa['model'][key],bb['model'][key],atol=0,rtol=0)
            for key,value in aa['optimizer']['state'].items():
                for field,tensor in value.items():
                    torch.testing.assert_close(tensor,bb['optimizer']['state'][key][field],atol=0,rtol=0)
            self.assertEqual(json.loads((root/'resumed/complete.json').read_text())['total_tokens'],193)
            # A changed/corrupt checkpoint cannot be silently accepted.
            receipt=json.loads((root/'resumed/latest.json').read_text())
            with (root/'resumed'/receipt['filename']).open('ab') as stream:stream.write(b'corruption')
            with self.assertRaises(ValueError):load_latest(b['output_dir'],config_identity(b),code_identity())

    def test_campaign_budget(self):
        cfg=load_config('training20b/configs/campaign.json')
        self.assertEqual(sum(p['tokens'] for p in cfg['phases']),20_000_000_000)
        self.assertEqual([p['sequence_length'] for p in cfg['phases'][:4]],[2048,8192,16384,32768])

if __name__=='__main__':unittest.main()
