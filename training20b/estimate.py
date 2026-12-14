"""Estimate campaign compute from measured H100 throughput, not parameter count."""
import argparse,json,math
from pathlib import Path
from .config import load_config

def estimate(config,queue_hours=0):
    root=Path(config['output_dir']);path=root/'qualification/tuning.json'
    tuning=json.loads(path.read_text());rates={int(k):v['tokens_per_second'] for k,v in tuning['recommendations'].items()}
    rows=[];hours=0
    for p in config['phases']:
        short=p.get('short_replay_fraction',0)
        seconds=p['tokens']*(short/rates[2048]+(1-short)/rates[p['sequence_length']])
        hours+=seconds/3600
        rows.append({'phase':p['name'],'tokens':p['tokens'],'synthetic_compute_hours':round(seconds/3600,2)})
    jobs=math.ceil(hours*1.20/7.5)
    out={'phases':rows,'synthetic_compute_hours':round(hours,2),
         'planning_hours_with_20_percent_overhead':round(hours*1.2,2),'estimated_7_5_hour_jobs':jobs,
         'calendar_days_with_assumed_queue':round((hours*1.2+jobs*queue_hours)/24,2),
         'assumed_queue_hours_per_job':queue_hours,
         'caveats':'Synthetic R16 rates; actual depth mix, SFT padding, evaluation, saving, data prep and queue vary. Recompute with training logs.'}
    metrics=root/'metrics.jsonl'
    if metrics.exists():
        records=[json.loads(s) for s in metrics.read_text().splitlines() if s.strip()][-100:]
        if records:
            rate=sum(r['positions'] for r in records)/sum(r['seconds'] for r in records)
            out['recent_actual_tokens_per_second']=rate
            out['remaining_hours_at_recent_rate']=(config['additional_tokens']-records[-1]['additional_tokens'])/rate/3600
    print(json.dumps(out,indent=2));return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--queue-hours',type=float,default=0)
    a=p.parse_args();estimate(load_config(a.config),a.queue_hours)
