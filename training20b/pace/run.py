"""Node-side job stages. Failures remain nonzero and stop afterok chains."""
import argparse,json,subprocess,sys
from pathlib import Path
from training20b.config import load_config


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task');p.add_argument('--config',required=True)
    a=p.parse_args();cfg=load_config(a.config)
    cluster=json.loads(Path('training20b/pace/cluster.local.json').read_text())
    seconds=cluster.get('segment_seconds',27000)
    if a.task=='prepare':
        from training20b.prepare import build,finish_committed_worker
        done=build('training20b/configs/data_recipe.json',cfg['data_root'],cfg['tokenizer_path'],
                   'assets/evaluation/exclusions.json',seconds=seconds)
        print(json.dumps({'preparation_complete':done}),flush=True)
        finish_committed_worker()
    if a.task=='sources':
        from training20b.source_check import check
        check();return
    if a.task=='audit':
        from training20b.audit import audit
        audit(cfg);return
    if a.task=='qualify':
        from training20b.profile import qualify
        from training20b.estimate import estimate
        qualify(cfg);estimate(cfg);return
    if a.task=='train':
        from training20b.train import train
        train(cfg,segment_seconds=seconds);return
    if a.task=='evaluate':
        from training20b.evaluate import evaluate
        exports=Path(cfg['output_dir'])/'exports'
        checkpoint=exports/(cfg['phases'][-1]['name']+'.pt')
        if not checkpoint.exists():raise ValueError('Final phase export not available yet')
        evaluate(checkpoint,Path(cfg['output_dir'])/'evaluation',suites=['sanity','gsm8k','ifeval','humaneval','writing'],
                 tokenizer=cfg['tokenizer_path'],limit=50)
        return
    raise ValueError('Unknown node task: '+a.task)

if __name__=='__main__':main()
