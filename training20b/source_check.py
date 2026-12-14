"""Small real-source schema/network checks before bulk corpus preparation."""
import argparse,gzip,json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from .formatting import encode_chat
from .prepare import get_stack_text
from .utils import atomic_json


def check(recipe='training20b/configs/data_recipe.json',output='environment/source-check.json'):
    tok=AutoTokenizer.from_pretrained('assets/tokenizer',local_files_only=True)
    result=[]
    for source in json.loads(Path(recipe).read_text())['sources']:
        row=next(iter(load_dataset(source['dataset'],source.get('subset'),split='train',streaming=True,revision=source['revision'])))
        if source.get('stack_s3'):
            import boto3
            from botocore import UNSIGNED
            from botocore.config import Config
            client=boto3.client('s3',config=Config(signature_version=UNSIGNED))
            text=get_stack_text(client,row)
            if not text:raise ValueError('First blob is missing; inspect this source explicitly')
            ids=tok.encode(text,add_special_tokens=False)
        elif source['mode']=='sft':ids,_=encode_chat(row['messages'],tok)
        else:ids=tok.encode(row[source.get('text_field','text')],add_special_tokens=False)
        record={'source':source['name'],'dataset':source['dataset'],'revision':source['revision'],
                'columns':sorted(row),'first_record_tokens':len(ids),'ok':bool(ids)}
        result.append(record);atomic_json(output,result);print(json.dumps(record),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recipe',default='training20b/configs/data_recipe.json')
    p.add_argument('--output',default='environment/source-check.json');a=p.parse_args();check(a.recipe,a.output)
