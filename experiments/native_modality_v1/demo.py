"""Fresh, measured terminal generation, model-driven edit and model-free resumption."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    from corpus import verify,expected,put
    from native_path import link,wire
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',required=True)
    p.add_argument('--adapter',default='adapters/native.safetensors')
    p.add_argument('--edit-adapter',default='adapters/edit.safetensors')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    corpus=[json.loads(l) for l in (ROOT/'dataset/verified.jsonl').read_text().splitlines()]
    row=next(r for r in corpus if r['id']=='math_tile.diagonal.threshold.A')
    report={'id':row['id'],'split':row['split'],'selection':'systematic test case selected after primary evaluation for a visual demonstration',
            'program_prompt':row['prompt'],'edit_request':'Set A to 7.'}
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)
        def run(*cmd):
            subprocess.run([sys.executable,str(ROOT/'terminal.py'),'--db',str(path/'program.sqlite'),*map(str,cmd)],check=True)
        try:
            run('--backbone',args.backbone,'--adapter',args.adapter,'--prompt',row['prompt'],'--a',1,'--b',3,
                '--writable-offset',0,'--writable-bytes',4,'--steps',2,'--keys','0,0','--artifact-dir',path/'new')
            stream=(path/'new/program.rabi').read_bytes()
            code=link(wire.symbols(stream))
            report['hidden_verification']=verify(row,code)
            report['absent_from_train']=not any(r['code_sha256']==hashlib.sha256(code).hexdigest() for r in corpus if r['split']=='train')
            run('--resume',path/'new/app.ticket','--backbone',args.backbone,'--edit-adapter',args.edit_adapter,
                '--edit-request',report['edit_request'],'--expect-version',3,'--steps',1,'--keys','0','--artifact-dir',path/'edit')
            run('--resume',path/'new/app.ticket','--steps',2,'--keys','0,0','--artifact-dir',path/'resume')
        finally:
            # Publish measurements, program and images; leave ephemeral credentials in the temp store.
            for stage in ('new','edit','resume'):
                if (path/stage).exists():
                    shutil.copytree(path/stage,args.out/stage,ignore=shutil.ignore_patterns('*.ticket'))
            (args.out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
        edits=[json.loads(l) for l in (path/'edit/edits.jsonl').read_text().splitlines()]
        report['edit_result']=edits[-1]['result']
        # Check actual image bytes independently of the model's declared action.
        for stage,a in [('new',1),('edit',7),('resume',7)]:
            state=bytearray(65536)
            put(state,0,a);put(state,4,3)
            for rec in map(json.loads,(path/stage/'frames.jsonl').read_text().splitlines()):
                pixels=bytearray(76800)
                expected(row['oracle'],state,pixels,rec['frame']*1000//60,rec['keys'])
                if rec['pixel_sha256']!=hashlib.sha256(pixels).hexdigest():
                    raise ValueError(f'{stage} frame differs from oracle')
        report['after_edit_and_resume_pixels_match']=True
        if not report['hidden_verification']['functional_pass'] or not report['absent_from_train']:
            raise ValueError('demo failed verification')
    (args.out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    main()
