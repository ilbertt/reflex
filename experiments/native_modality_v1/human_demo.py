"""Independently request, install and resume the post-training input-counter application."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
def main():
    from audit_challenge import stress
    from native_path import link,wire
    p=argparse.ArgumentParser()
    p.add_argument('--backbone',required=True)
    p.add_argument('--adapter',default='adapters/native-views.safetensors')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    row=next(r for r in map(json.loads,(ROOT/'dataset/challenge.jsonl').read_text().splitlines()) if r['id']=='challenge.right_edge')
    trained={r['code_sha256'] for name in ('verified','expansion')
             for r in map(json.loads,(ROOT/f'dataset/{name}.jsonl').read_text().splitlines()) if r['split']=='train'}
    with tempfile.TemporaryDirectory() as work:
        work=Path(work)
        cmd=[sys.executable,str(ROOT/'terminal.py'),'--db',str(work/'app.sqlite')]
        try:
            subprocess.run([*cmd,'--backbone',args.backbone,'--adapter',args.adapter,'--prompt',row['prompt'],
                '--keys','0,2,2,0,2','--artifact-dir',str(work/'new')],check=True)
            subprocess.run([*cmd,'--resume',str(work/'new/app.ticket'),'--keys','2,0,2',
                '--artifact-dir',str(work/'resume')],check=True)
        finally:
            for stage in ('new','resume'):
                if (work/stage).exists():
                    shutil.copytree(work/stage,args.out/stage,ignore=shutil.ignore_patterns('*.ticket'))
    actual=[r['pixel_0_0'] for stage in ('new','resume')
            for r in map(json.loads,(args.out/stage/'frames.jsonl').read_text().splitlines())]
    raw=json.loads((args.out/'new/attempt.json').read_text())['generation']['ids']
    code=link(raw)
    digest=hashlib.sha256(code).hexdigest()
    result=dict(id=row['id'],selection='chosen from successful natural requests after the matched study',
        expected=[0,1,1,1,2,2,2,3],observed=actual,code_sha256=digest,training_image=digest in trained,
        reference_image=digest==row['code_sha256'],extra_inputs=stress(row,code))
    (args.out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    if actual!=result['expected'] or not result['extra_inputs']['passed'] or result['training_image']:
        raise ValueError(f'counter failed independent checks: {result}')
if __name__=='__main__':
    main()
