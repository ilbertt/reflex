"""Build the strict ELF from a source overlay without touching the canonical source or images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def build(root,weights,out):
    root=root.resolve();out=out.resolve();weights=weights.resolve(strict=True)
    source=root/'experiments/native_modality_v13'
    assert weights.name=='weights.h' and digest(weights)!=digest(source/'guidance/weights.h')
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('select an empty supplemental build directory')
    with tempfile.TemporaryDirectory() as work:
        ex=Path(work)/'experiments';ex.mkdir()
        for v in range(8,13):
            name=f'native_modality_v{v}'
            (ex/name).symlink_to(root/'experiments'/name,target_is_directory=True)
        v13=ex/'native_modality_v13';v13.mkdir()
        (v13/'__init__.py').write_text('')
        shutil.copy2(source/'build.sh',v13/'build.sh')
        shutil.copytree(source/'machine',v13/'machine',ignore=shutil.ignore_patterns('__pycache__'))
        guide=v13/'guidance';guide.mkdir()
        for name in ('policy.c','policy.h','actions.c'):
            shutil.copy2(source/'guidance'/name,guide/name)
        shutil.copy2(weights,guide/'weights.h')
        env=os.environ.copy()
        env.setdefault('REFLEX_V13_DATA',str(root/'experiments/native_modality_v10/.runs/evidence'))
        env.setdefault('REFLEX_V13_QUANT',str(root/'experiments/native_modality_v10/.runs/q8'))
        subprocess.run(['bash',v13/'build.sh',out,'standalone'],cwd=work,env=env,check=True)
    files=['build.sh']+['guidance/'+n for n in ('actions.c','policy.c','policy.h')]
    files+=['machine/'+p.name for p in (source/'machine').iterdir() if p.suffix in ('.h','.c','.inc') or p.name=='build.py']
    receipt=dict(direct_sha256=digest(out/'reflex-v13.elf'),primary_header=digest(source/'guidance/weights.h'),
                 supplemental_header=digest(weights),source_files={n:digest(source/n) for n in sorted(files)})
    (out/'strict-image.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_files'}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.root,a.weights,a.out)
