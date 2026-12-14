"""Resumable held-out behavioral evaluations; generated code is never executed."""
from __future__ import annotations
import argparse,json,random,re,sys,time
from pathlib import Path
from .inference import Generator
from .utils import atomic_json,code_identity,identity,sha256_file

SANITY=[
 {'id':'add','prompt':'What is 2 plus 2? Reply with only the number.','expected':'4'},
 {'id':'typo','prompt':'What is 2 pus 2? I mean addition. Reply with only the number.','expected':'4'},
 {'id':'multiply','prompt':'What is 7 times 8? Reply with only the number.','expected':'56'},
 {'id':'echo','prompt':'Reply with exactly this word and nothing else: lantern','expected':'lantern'},
 {'id':'json','prompt':'Return only valid JSON with one key, "answer", whose numeric value is 4.','json_expected':{'answer':4}},
 {'id':'instruction','messages':[{'role':'user','content':'Reply with exactly the word apple.'},
                              {'role':'assistant','content':'apple'},
                              {'role':'user','content':'Now reply with exactly the word orange.'}],'expected':'orange'},
 {'id':'correction','messages':[{'role':'user','content':'What is 2 pus 2?'},
                             {'role':'assistant','content':'It is a kind of pus.'},
                             {'role':'user','content':'That is incorrect. I mean the math problem 2 plus 2. Reply with only the number.'}],'expected':'4'},
 {'id':'arithmetic','prompt':'Compute 13 + 29. Reply with only the number.','expected':'42'}]
WRITING=[
 'Write a 350-word scene in which a lighthouse keeper realizes the arriving ship is empty. Use restrained prose and end on a concrete image.',
 'Write a short comic dialogue between two rival bakers. Give each a distinct voice and resolve their disagreement without a narrator.',
 'Write a sonnet about a city after rain. Use fourteen lines and avoid the words beautiful, shimmering, and tapestry.',
 'Continue this story in 300 words, preserving first person and the narrator’s uncertainty: I found my own handwriting in a letter dated tomorrow.',
 'Write a convincing 250-word argument for preserving a small public library. Include one concession and a practical proposal.',
 'Write the same 100-word scene twice: first as a tense mystery, then as gentle comedy. Both versions must include a missing key and a sleeping cat.'
]


def numeric(text):
    # GSM8K convention: requested final marker; otherwise last numeric answer.
    tail=text.rsplit('####',1)[-1] if '####' in text else text
    numbers=re.findall(r'-?\d[\d,]*(?:\.\d+)?',tail)
    if not numbers:return None
    from decimal import Decimal,InvalidOperation
    try:return str(Decimal(numbers[-1].replace(',','')).normalize())
    except InvalidOperation:return None


def score_ifeval(row,text):
    sys.path.insert(0,str(Path(__file__).parent/'vendor'))
    from instruction_following_eval import evaluation_lib as lib
    from langdetect import DetectorFactory
    DetectorFactory.seed=0;random.seed(0)
    inp=lib.InputExample(key=row['key'],instruction_id_list=row['instruction_id_list'],prompt=row['prompt'],
                        kwargs=[{k:v for k,v in spec.items() if v is not None} for spec in row['kwargs']])
    strict=lib.test_instruction_following_strict(inp,{row['prompt']:text})
    loose=lib.test_instruction_following_loose(inp,{row['prompt']:text})
    return {'strict_prompt':strict.follow_all_instructions,'strict_instructions':strict.follow_instruction_list,
            'loose_prompt':loose.follow_all_instructions,'loose_instructions':loose.follow_instruction_list}


def examples(suite,assets,limit):
    if suite=='sanity':return SANITY
    if suite=='writing':return [{'id':str(i),'prompt':p} for i,p in enumerate(WRITING)]
    rows=json.loads((Path(assets)/(suite+'.json')).read_text())['records']
    indices=list(range(len(rows)));random.Random(713).shuffle(indices)
    if limit:indices=indices[:limit]
    return [dict(rows[i],id=str(i)) for i in indices]


def evaluate(checkpoint,output,*,suites,tokenizer='assets/tokenizer',assets='assets/evaluation',limit=50,
             depth=8,device='cuda',context=2048):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    contract={'checkpoint':sha256_file(checkpoint),'code_id':code_identity(),'limit':limit,'depth':depth,
              'context':context,'suites':suites,'seed':42,'temperature':0.,'tokenizer_files':sha256_file(Path(tokenizer)/'tokenizer.json'),
              'datasets':{s:sha256_file(Path(assets)/(s+'.json')) for s in suites if s not in ('sanity','writing')}}
    old=output/'contract.json'
    if old.exists() and json.loads(old.read_text())!=contract:raise ValueError('Evaluation identity changed; use a new output directory')
    atomic_json(old,contract)
    generator=Generator(checkpoint,tokenizer,device,context=context)
    summaries={}
    for suite in suites:
        path=output/(suite+'.jsonl')
        records=[json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
        done={r['id'] for r in records}
        for row in examples(suite,assets,limit):
            if row['id'] in done:continue
            raw=None;max_new=768 if suite in ('writing','ifeval','gsm8k') else 512 if suite=='humaneval' else 128
            if suite=='humaneval':raw=row['prompt'];messages=None
            else:
                prompt=row.get('prompt') or row.get('question','')
                if suite=='gsm8k':prompt+='\nExplain your reasoning briefly, then write the final numeric answer after ####.'
                messages=row.get('messages') or [{'role':'user','content':prompt}]
            tick=time.monotonic()
            try:
                result=generator.generate(messages,raw_prompt=raw,depth=depth,max_new_tokens=max_new,
                                          temperature=.8 if suite=='writing' else 0.,seed=42)
                record={'id':row['id'],'example':row,'result':result,'seconds':time.monotonic()-tick}
                text=result['text']
                if suite=='gsm8k':record['correct']=numeric(text)==numeric(row['answer']) and numeric(text) is not None
                elif suite=='sanity':
                    if 'json_expected' in row:
                        try:record['correct']=json.loads(text)==row['json_expected']
                        except json.JSONDecodeError:record['correct']=False
                    else:record['correct']=text.strip()==row['expected']
                elif suite=='ifeval':record['score']=score_ifeval(row,text)
                elif suite=='humaneval':record.update(task_id=row['task_id'],completion=text)
            except ValueError as exc:
                # Report coverage failures; never drop them from the denominator.
                record={'id':row['id'],'example':row,'error':str(exc),'correct':False}
            with path.open('a') as stream:
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
            records.append(record);print(json.dumps({'suite':suite,'completed':len(records),'id':row['id']}),flush=True)
        summary={'examples':len(records),'errors':sum('error' in r for r in records)}
        if suite in ('sanity','gsm8k'):summary['accuracy']=sum(r.get('correct',False) for r in records)/max(1,len(records))
        elif suite=='ifeval':
            for kind in ('strict','loose'):
                summary[kind+'_prompt_accuracy']=sum(r.get('score',{}).get(kind+'_prompt',False) for r in records)/max(1,len(records))
                denominator=sum(len(r['example']['instruction_id_list']) for r in records)
                summary[kind+'_instruction_accuracy']=sum(sum(r.get('score',{}).get(kind+'_instructions',[])) for r in records)/max(1,denominator)
        elif suite=='humaneval':summary['status']='Generated only; use isolated score_code to measure pass@1'
        else:summary['status']='Blind human review required; no automatic creativity score'
        summaries[suite]=summary;atomic_json(output/'summary.json',summaries)
    print(json.dumps(summaries,indent=2));return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--suites',nargs='+',default=['sanity','gsm8k','ifeval','humaneval','writing'])
    p.add_argument('--tokenizer',default='assets/tokenizer');p.add_argument('--assets',default='assets/evaluation')
    p.add_argument('--limit',type=int,default=50,help='0 = full benchmark; default is a pilot subset')
    p.add_argument('--depth',type=int,default=8);p.add_argument('--context',type=int,default=2048);p.add_argument('--device',default='cuda')
    a=p.parse_args();evaluate(a.checkpoint,a.output,suites=a.suites,tokenizer=a.tokenizer,assets=a.assets,
                             limit=a.limit,depth=a.depth,context=a.context,device=a.device)

if __name__=='__main__':main()
