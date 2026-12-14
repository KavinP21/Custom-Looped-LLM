"""Create a small SFT branch from a completed snapshot without changing the parent."""
import argparse,json,os,tempfile,shutil
from pathlib import Path
import torch
from .checkpoint import compact_state,load_latest
from .config import load_config,config_identity
from .utils import atomic_json,code_identity,sha256_file


def fork(parent_config,output_config,output_dir,tokens=20_000_000):
    if tokens < 1:
        raise ValueError('Branch token budget must be positive')
    parent=load_config(parent_config)
    parent_output=Path(parent['output_dir'])
    # Exporting weights can cross source revisions. Pin the file before loading
    # so the active parent's snapshot rotation cannot remove it during the read.
    with tempfile.TemporaryDirectory(prefix='.fork-',dir=parent_output) as tmp:
        pinned=Path(tmp)
        for attempt in range(8):
            receipt=json.loads((parent_output/'latest.json').read_text())
            name=receipt['filename']
            if Path(name).name != name:
                raise ValueError('Invalid snapshot filename')
            source=parent_output/name
            target=pinned/name
            try:
                try:
                    os.link(source,target)
                except FileNotFoundError:
                    raise
                except OSError:
                    shutil.copyfile(source,target)
            except FileNotFoundError:
                target.unlink(missing_ok=True)
                continue
            atomic_json(pinned/'latest.json',receipt)
            saved=load_latest(pinned,config_identity(parent),receipt['code_id'])
            break
        else:
            raise RuntimeError('Snapshot rotated during export; retry the branch command')
    if saved['config_id'] != config_identity(parent):
        raise ValueError('Snapshot configuration does not match parent')
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'initial.pt').exists():raise ValueError('Choose a new branch output directory')
    maximum=max([2048]+[p['sequence_length'] for p in parent['phases'][:saved['phase_index']]])
    checkpoint=output/'initial.pt'
    torch.save({'model':compact_state(saved['model']),
                'model_config':saved['model_config'],'tokens_seen':saved['base_tokens']+saved['additional_tokens'],
                'tokenizer_sha256':saved['tokenizer_sha256'],'supported_context':maximum,
                'parent_checkpoint_sha256':receipt['sha256'],'parent_code_id':receipt['code_id'],
                'context_quality_validated':False},checkpoint)
    cfg=load_config(Path(__file__).parent/'configs/instruction_pilot.json')
    cfg={k:v for k,v in cfg.items() if not k.startswith('_')}
    cfg.update(initial_checkpoint=str(checkpoint),initial_checkpoint_sha256=sha256_file(checkpoint),
               data_root=parent['data_root'],tokenizer_path=parent['tokenizer_path'],output_dir=str(output),
               additional_tokens=tokens,initial_supported_context=maximum)
    cfg['phases'][0]['tokens']=tokens;cfg['phases'][0]['warmup_tokens']=min(1_000_000,tokens//20)
    atomic_json(output_config,cfg)
    print(f'Branch ready: {output_config}. Submit the pilot with --config pointing to this file.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent-config',default='training20b/configs/campaign.json')
    p.add_argument('--output-config',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--tokens',type=int,default=20_000_000)
    a=p.parse_args();fork(a.parent_config,a.output_config,a.output_dir,a.tokens)
