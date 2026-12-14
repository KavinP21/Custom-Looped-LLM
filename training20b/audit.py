"""CPU integrity/coverage audit before allocating production H100 time."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
from .config import load_config,config_identity
from .data import Corpus
from .utils import atomic_json,sha256_file,identity


def audit(config, *, hashes=True):
    contract=json.loads((Path(config['tokenizer_path'])/'contract.json').read_text())
    sources=sorted({s for p in config['phases'] for s in p['sources']})
    records={};manifests={};files={}
    for name in sources:
        for split in ('train','validation'):
            path=Path(config['data_root'])/f'{name}.{split}.json'
            corpus=Corpus(path,contract['tokenizer_sha256'])
            try:
                lengths=[]
                for index,shard in enumerate(corpus.shards):
                    for key in ('path','labels','documents','provenance'):
                        if key in shard:
                            item=path.parent/shard[key];stat=item.stat()
                            files[str(item)]={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
                        if key in shard and hashes:
                            if sha256_file(path.parent/shard[key])!=shard[key+'_sha256']:
                                raise ValueError(f'Checksum mismatch: {shard[key]}')
                    ids=corpus.mapping(index)
                    if ids.max(initial=0)>=49152:
                        raise ValueError('Out-of-vocabulary token')
                    if 'labels' in shard:
                        labels=corpus.mapping(index,'labels')
                        if np.any((labels!=-100)&((labels<0)|(labels>=49152))):
                            raise ValueError('Invalid label')
                    docs=np.asarray(corpus.mapping(index,'documents')).reshape(-1,2)
                    if len(docs)!=shard['document_count'] or np.any(docs[:,0]+docs[:,1]>shard['tokens']):
                        raise ValueError('Invalid document offsets')
                    lengths.extend(docs[:,1].tolist())
                lengths=np.asarray(lengths,dtype=np.int64)
                records[f'{name}.{split}']={'tokens':int(corpus.ends[-1]),'documents':len(lengths),
                    'complete_sft_tokens_by_length':{str(n):int(lengths[(lengths>=2)&(lengths<=n+1)].sum())
                        for n in (2048,8192,16384,32768)},
                    'long_windows_by_length':{str(n):int((lengths>=n+1).sum()) for n in (8192,16384,32768)}}
                manifests[f'{name}.{split}']=corpus.fingerprint
            finally:corpus.close()
    issues = coverage_issues(config, records)
    result={'ok':not issues,'config_id':config_identity(config),'tokenizer_sha256':contract['tokenizer_sha256'],
            'manifests':manifests,'data_id':identity(manifests),'files':files,'records':records,'issues':issues,'full_checksums':hashes,
            'limitations':['Normalized exact text dedup only; semantic duplicates may remain',
                          'Benchmark exclusion covers supplied prompt shingles, not every possible benchmark']}
    atomic_json(Path(config['output_dir'])/'data_audit.json',result)
    print(json.dumps(result,indent=2))
    if issues:raise RuntimeError('Data audit failed; inspect source capacity before training')
    return result


def coverage_issues(config, records):
    issues = []
    for phase in config['phases']:
        total_weight=sum(phase['sources'].values())
        long_validation_sources = phase.get('long_validation_sources', phase['sources'])
        for name,weight in phase['sources'].items():
            spec=records[f'{name}.train'];desired=phase['tokens']*weight/total_weight
            mode,length=phase['mode'],phase['sequence_length']
            if mode=='sft':capacity=spec['complete_sft_tokens_by_length'][str(length)]
            elif mode=='long':
                capacity=spec['long_windows_by_length'][str(length)]*length
                desired*=1-phase.get('short_replay_fraction',0)
            else:capacity=spec['tokens']
            # Leave 25% stochastic mixture headroom before hitting the reuse cap.
            if capacity*phase.get('max_source_epochs',2)<desired*1.25:
                issues.append(f'{phase["name"]}/{name}: usable capacity {capacity} is too small for planned exposure {desired:.0f}')
            val=records[f'{name}.validation']
            if mode=='pretrain' and val['tokens']<length+1:
                issues.append(f'{name}: insufficient held-out tokens for length {length}')
            if mode == 'long':
                if val['tokens'] < 2049:
                    issues.append(f'{name}: insufficient held-out tokens for short-context replay')
                if name in long_validation_sources and not val['long_windows_by_length'][str(length)]:
                    issues.append(f'{name}: no held-out document supports length {length}')
            if mode=='sft' and not val['complete_sft_tokens_by_length'][str(length)]:
                issues.append(f'{name}: no complete held-out conversation fits length {length}')
    return issues


def revalidate_audit(config, source_audit_path, output_audit_path, *, expected_from_config=None):
    """Re-verify an existing full audit for an updated phase mixture without re-reading shards."""
    source_audit = json.loads(Path(source_audit_path).read_text())
    if not source_audit.get('ok') or not source_audit.get('full_checksums'):
        raise ValueError('A passing full checksum audit is required before revalidation')
    if expected_from_config is not None and source_audit.get('config_id') != expected_from_config:
        raise ValueError('Source audit configuration identity mismatch')
    contract = json.loads((Path(config['tokenizer_path']) / 'contract.json').read_text())
    if source_audit.get('tokenizer_sha256') != contract['tokenizer_sha256']:
        raise ValueError('Source audit tokenizer mismatch')
    for name, fingerprint in source_audit['manifests'].items():
        if sha256_file(Path(config['data_root']) / (name + '.json')) != fingerprint:
            raise ValueError(f'Data manifest changed after audit: {name}')
    for filename, spec in source_audit['files'].items():
        stat = Path(filename).stat()
        if stat.st_size != spec['size'] or stat.st_mtime_ns != spec['mtime_ns']:
            raise ValueError(f'Data file changed after audit: {filename}')
    records = source_audit['records']
    for phase in config['phases']:
        for name in phase['sources']:
            for split in ('train', 'validation'):
                if f'{name}.{split}' not in records:
                    raise ValueError(f'Missing audited source record: {name}.{split}')
    issues = coverage_issues(config, records)
    if issues:
        raise ValueError('Revalidated data coverage failed:\n' + '\n'.join(issues))
    revised = {
        'ok': True,
        'config_id': config_identity(config),
        'revalidated_from_config': source_audit['config_id'],
        'tokenizer_sha256': contract['tokenizer_sha256'],
        'manifests': source_audit['manifests'],
        'data_id': source_audit['data_id'],
        'files': source_audit['files'],
        'records': records,
        'issues': [],
        'full_checksums': True,
        'limitations': source_audit.get('limitations', []),
    }
    atomic_json(output_audit_path, revised)
    return revised


def require_audit(config):
    path=Path(os.environ['RD20B_AUDIT_PATH']) if os.environ.get('RD20B_AUDIT_PATH') else Path(config['output_dir'])/'data_audit.json'
    result=json.loads(path.read_text())
    if not result['ok'] or not result['full_checksums'] or result['config_id']!=config_identity(config):
        raise ValueError('A successful full CPU data audit is required for this campaign')
    for name,fingerprint in result['manifests'].items():
        if sha256_file(Path(config['data_root'])/(name+'.json'))!=fingerprint:
            raise ValueError('Data manifest changed after audit')
    for filename,spec in result['files'].items():
        stat=Path(filename).stat()
        if stat.st_size!=spec['size'] or stat.st_mtime_ns!=spec['mtime_ns']:
            raise ValueError('Data file changed after audit; rerun full audit')
    return result['data_id']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    p.add_argument('--skip-checksums',action='store_true');a=p.parse_args()
    audit(load_config(a.config),hashes=not a.skip_checksums)
