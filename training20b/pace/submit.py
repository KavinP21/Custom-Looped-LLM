"""Submit bounded resumable chains from an ICE Open OnDemand terminal."""
from __future__ import annotations
import argparse,datetime,getpass,json,os,re,shlex,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'training20b/pace/cluster.local.json'


def discover():
    results={}
    for name,command in {
        'gpu_nodes':['sinfo','-N','-h','-o','%P|%N|%G|%m|%l|%t'],
        'partitions':['scontrol','show','partition'],
        'account_associations':['sacctmgr','-nP','show','assoc',f'user={getpass.getuser()}',
                                'format=Cluster,Account,Partition,QOS,DefaultQOS'],
        'limits':['sacctmgr','-nP','show','qos','format=Name,MaxWall,MaxSubmitJobsPU,MaxJobsPU']}.items():
        try:
            r=subprocess.run(command,text=True,capture_output=True,timeout=30)
            results[name]={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
        except (OSError,subprocess.TimeoutExpired) as exc:results[name]={'error':str(exc)}
    path=ROOT/'environment/discovery.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    if not LOCAL.exists():
        LOCAL.write_text((ROOT/'training20b/pace/cluster.example.json').read_text())
    print('\nEdit training20b/pace/cluster.local.json with an accessible CPU partition, H100 GPU partition/GRES, and any required account/QOS. Do not guess from an old example.')


def resource_args(cluster,gpu):
    part=cluster['gpu_partition' if gpu else 'cpu_partition']
    if not part or 'SET_' in part:raise ValueError('Run discovery and fill cluster.local.json first')
    args=['--partition',part,'--nodes','1','--ntasks','1','--cpus-per-task',str(cluster['cpus']),
          '--mem',cluster['memory'],'--time',cluster['walltime'],'--signal','B:USR1@600']
    if gpu:
        gres=cluster['gpu_gres']
        if not re.fullmatch(r'gpu:[A-Za-z0-9_-]*[hH]100[A-Za-z0-9_-]*:1',gres):
            raise ValueError('Set the observed single-H100 GRES, for example gpu:h100:1')
        args+=['--gres',gres]
    for field in ('account','qos'):
        if cluster.get(field):args+=['--'+field,cluster[field]]
    hours,minutes,seconds=map(int,cluster['walltime'].split(':'))
    duration=hours*3600+minutes*60+seconds
    if duration>8*3600 or cluster['segment_seconds']>duration-900:
        raise ValueError('Use at most 8 hours with at least 15 minutes for checkpoint/shutdown')
    return args


def queue_count():
    r=subprocess.run(['squeue','-h','-u',getpass.getuser(),'-o','%A'],text=True,capture_output=True,check=True)
    return len(r.stdout.splitlines())


def submit(task,config,*,count=1,after=None,dry_run=False):
    cluster=json.loads(LOCAL.read_text())
    if not 1<=count<=40:raise ValueError('Request 1–40 segments per chain')
    plan=([('audit',False),('qualify',True)]+[('train',True)]*count if task in ('campaign','pilot') else
          [(task,task in ('qualify','train','evaluate'))]*count)
    if task not in ('setup','sources','prepare','audit','qualify','train','evaluate','campaign','pilot'):
        raise ValueError('Unknown task')
    if not dry_run and queue_count()+len(plan)>min(cluster.get('queue_cap',50),50):
        raise ValueError('Submission would exceed the configured queue cap; submit fewer segments')
    lines=['#!/usr/bin/env bash','export TRAIN20B_PYTHON='+shlex.quote(cluster.get('python','python3'))]
    for module in cluster.get('modules',[]):lines.append('module load '+shlex.quote(module))
    if not dry_run:
        (ROOT/'training20b/pace/modules.local.sh').write_text('\n'.join(lines)+'\n')
        (ROOT/'logs').mkdir(exist_ok=True)
    jobs=[];dependency=after
    for index,(stage,gpu) in enumerate(plan):
        command=['sbatch','--parsable','--chdir',str(ROOT),'--job-name',f'rd20b-{stage}',
                 '--output',str(ROOT/'logs/%x-%j.log'),*resource_args(cluster,gpu)]
        if dependency:command+=['--dependency','afterok:'+str(dependency),'--kill-on-invalid-dep','yes']
        command+=[str(ROOT/'training20b/pace/job.sh'),stage,str(Path(config).resolve()),str(ROOT)]
        print(shlex.join(command),flush=True)
        if dry_run:job=f'DRY_RUN_{index+1}'
        else:
            result=subprocess.run(command,text=True,capture_output=True,check=True)
            job=result.stdout.strip().split(';')[0]
            if not job.isdigit():raise ValueError('Unexpected sbatch job ID: '+result.stdout)
        jobs.append({'job_id':job,'stage':stage});dependency=job
        if not dry_run:
            ledger=ROOT/'logs/submissions.jsonl'
            with ledger.open('a') as stream:stream.write(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'job':job,'stage':stage,'config':str(config)})+'\n')
    print(json.dumps({'jobs':jobs,'last_job_id':dependency,'dry_run':dry_run},indent=2))
    return jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['discover','setup','sources','prepare','audit','qualify','train','campaign','pilot','evaluate'])
    p.add_argument('--config');p.add_argument('--count',type=int,default=1)
    p.add_argument('--after',help='Existing Slurm job ID that must finish successfully')
    p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.task=='discover':discover();return
    if a.after and not a.after.isdigit():p.error('--after must be a numeric Slurm job ID')
    config=a.config or str(ROOT/'training20b/configs'/('instruction_pilot.json' if a.task=='pilot' else 'campaign.json'))
    submit(a.task,config,count=a.count,after=a.after,dry_run=a.dry_run)

if __name__=='__main__':main()
