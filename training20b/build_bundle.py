"""Build the full Open OnDemand ZIP and a small code/asset update ZIP."""
import json,zipfile
from pathlib import Path
from .utils import atomic_json,sha256_file

def main():
    root=Path(__file__).resolve().parent.parent
    package=root/'training20b';dist=root/'dist';dist.mkdir(exist_ok=True)
    files=[p for p in package.rglob('*') if p.is_file() and '__pycache__' not in p.parts
           and p.suffix not in ('.pyc','.zip') and p.name not in ('cluster.local.json','modules.local.sh')]
    files += [p for p in (root/'assets').rglob('*') if p.is_file() and '.cache' not in p.parts]
    files += [root/'step-00014500.pt',root/'START_TRAINING.md',root/'ice-chain.py']
    files=sorted(set(files))
    manifest={'format_version':1,'base_checkpoint':'step-00014500.pt',
              'files':{str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':sha256_file(p)} for p in files}}
    atomic_json(root/'BUNDLE_MANIFEST.json',manifest);files.append(root/'BUNDLE_MANIFEST.json')
    for code_only in (False,True):
        name='recurrent850m-ice20b'+('-code' if code_only else '')+'.zip'
        path=dist/name
        with zipfile.ZipFile(path,'w',allowZip64=True) as archive:
            for p in files:
                if code_only and p.name=='step-00014500.pt':continue
                archive.write(p,arcname='recurrent850m-ice20b/'+str(p.relative_to(root)),
                              compress_type=zipfile.ZIP_STORED if p.suffix=='.pt' else zipfile.ZIP_DEFLATED,
                              compresslevel=None if p.suffix=='.pt' else 6)
        with zipfile.ZipFile(path) as archive:
            bad=archive.testzip()
            if bad:raise RuntimeError('ZIP integrity failed: '+bad)
        checksum=sha256_file(path)
        path.with_suffix('.zip.sha256').write_text(checksum+'  '+name+'\n')
        print(json.dumps({'file':str(path),'bytes':path.stat().st_size,'sha256':checksum}),flush=True)

if __name__=='__main__':main()
