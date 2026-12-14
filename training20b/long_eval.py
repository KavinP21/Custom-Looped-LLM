"""Fresh-key retrieval at several context lengths; a smoke test, not RULER."""
import argparse,json,random
from pathlib import Path
from .inference import Generator
from .utils import atomic_json,sha256_file


def evaluate(checkpoint,output,tokenizer='assets/tokenizer',lengths=(2048,8192,16384,32768),depth=16,device='cuda'):
    results=[];rng=random.Random(20261113);checkpoint_hash=sha256_file(checkpoint)
    for length in lengths:
        gen=Generator(checkpoint,tokenizer,device,context=length)
        for fraction in (.1,.5,.9):
            key='vault_'+''.join(rng.choice('abcdefghjkmnpqrstuvwxyz') for _ in range(10))
            value=''.join(rng.choice('0123456789') for _ in range(8))
            lines=[]
            # Realistic distractor records with unrelated random values.
            target=length-192;used=0
            while used<target:
                line=f'Record {len(lines)}: archive_{rng.randrange(1_000_000)} has code {rng.randrange(100_000_000):08d}.\n'
                n=len(gen.tokenizer.encode(line,add_special_tokens=False))
                if used+n>target:break
                lines.append(line);used+=n
            lines.insert(int(len(lines)*fraction),f'The exact code for {key} is {value}.\n')
            prompt='Read the records and remember their codes.\n'+''.join(lines)+f'\nWhat is the exact code for {key}? Reply with only its eight digits.'
            result=gen.generate([{'role':'user','content':prompt}],depth=depth,max_new_tokens=32,temperature=0)
            results.append({'context':length,'position_fraction':fraction,'expected':value,'result':result,
                            'correct':result['text'].strip()==value})
            atomic_json(output,{'checkpoint_sha256':checkpoint_hash,'scope':'Synthetic single-key smoke only; not proof of broad 32K capability',
                                'results':results,'accuracy':sum(r['correct'] for r in results)/len(results)})
        del gen
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--tokenizer',default='assets/tokenizer');p.add_argument('--depth',type=int,default=16)
    p.add_argument('--lengths',type=int,nargs='+',default=[2048,8192,16384,32768]);p.add_argument('--device',default='cuda')
    a=p.parse_args();evaluate(a.checkpoint,a.output,a.tokenizer,a.lengths,a.depth,a.device)
