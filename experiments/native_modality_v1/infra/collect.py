"""Collect this run's training measurements and checkpoint digests before teardown."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    (a.out/'training').mkdir(parents=True,exist_ok=True)
    checkpoints=[]
    for run in sorted(a.runs.iterdir()):
        if not run.is_dir():
            continue
        if run.name=='preference':
            dest=a.out/'preference'
            dest.mkdir(exist_ok=True)
            for path in run.iterdir():
                if path.suffix in ('.json','.jsonl'):
                    shutil.copyfile(path,dest/path.name)
        elif (run/'training.json').is_file():
            shutil.copyfile(run/'training.json',a.out/'training'/(run.name+'.json'))
        for path in sorted(run.rglob('adapter.pt')):
            checkpoints.append(dict(path=str(path.relative_to(a.runs)),bytes=path.stat().st_size,sha256=sha(path)))
    (a.out/'checkpoints.json').write_text(json.dumps(checkpoints,indent=2)+'\n')
    print(len(checkpoints),'training checkpoints indexed')
if __name__=='__main__':
    main()
