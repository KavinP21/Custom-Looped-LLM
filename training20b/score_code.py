"""Score generated HumanEval code ONLY inside a restricted Docker container."""
import argparse,json,subprocess,tempfile
from pathlib import Path
from .utils import atomic_json,sha256_file


def score(path,output,image):
    # Requires an already-pulled image, records immutable local image identity.
    inspected=json.loads(subprocess.check_output(['docker','image','inspect',image],text=True))[0]
    image_id=inspected['Id'];results=[]
    for line in Path(path).read_text().splitlines():
        row=json.loads(line)
        if 'completion' not in row:
            results.append({'task_id':row['example']['task_id'],'passed':False,'reason':'generation error'});continue
        problem=row['example']
        code=problem['prompt']+row['completion']+'\n'+problem['test']+'\ncheck('+problem['entry_point']+')\n'
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'test.py';target.write_text(code);target.chmod(0o444)
            command=['docker','run','--rm','--network','none','--read-only','--cap-drop','ALL',
                     '--security-opt','no-new-privileges','--pids-limit','64','--memory','512m','--cpus','1',
                     '--user','65534:65534','--tmpfs','/tmp:rw,noexec,nosuid,size=64m',
                     '--mount',f'type=bind,src={target.resolve()},dst=/test.py,readonly',
                     image_id,'python','-I','/test.py']
            name='rd20b-eval-'+__import__('uuid').uuid4().hex
            command[3:3]=['--name',name]
            try:
                result=subprocess.run(command,capture_output=True,timeout=10)
                passed=result.returncode==0;reason='passed' if passed else 'nonzero exit'
            except subprocess.TimeoutExpired:
                subprocess.run(['docker','rm','-f',name],capture_output=True,check=False)
                passed=False;reason='timeout'
            results.append({'task_id':row['task_id'],'passed':passed,'reason':reason})
        atomic_json(output,{'image_id':image_id,'input_sha256':sha256_file(path),'results':results,
                            'pass_at_1':sum(r['passed'] for r in results)/len(results),'protocol':'greedy raw-completion, 10s container wall timeout'})
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--image',required=True,help='An already-pulled Python Docker image; resolved to its immutable ID')
    a=p.parse_args();score(a.input,a.output,a.image)
