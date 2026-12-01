"""Check ordinary-language challenge successes on richer input distributions after the study."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from corpus import expected,put
from frame import run_frame
from native_path import link
from reference import assemble

ROOT=Path(__file__).resolve().parent
def stress(row,code):
    rng=random.Random(652170)
    spec=row['oracle']
    checked=0
    for trial in range(32):
        initial=bytearray(65536)
        for offset in range(0,96,4):
            put(initial,offset,rng.getrandbits(32))
        if spec['family']=='rail_simulation':
            put(initial,16,rng.randrange(32));put(initial,20,rng.randrange(-5,6))
        if spec['family']=='event_counter':
            put(initial,20,0)
        # Nonzero pixels detect programs that clear unrelated output.
        canvas=bytearray(rng.randbytes(160*120*4))
        actual_state=bytes(initial)
        actual_pixels=bytes(canvas)
        stack=None
        last=0
        for n in range(6):
            keys=last if n==2 else rng.randrange(32)
            tick=rng.getrandbits(32)
            f=run_frame(code,actual_state,tick,keys,actual_pixels,stack=stack,fuel=100000,timeout_us=150000)
            expected(spec,initial,canvas,tick,keys)
            checked+=1
            if f.status or f.state[:96]!=initial[:96] or f.pixels!=canvas:
                return dict(passed=False,frames=checked,first_mismatch=[trial,n])
            actual_state,actual_pixels,stack=f.state,f.pixels,f.stack
            last=keys
    return dict(passed=True,frames=checked)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=ROOT/'results')
    a=p.parse_args()
    challenge={r['id']:r for r in map(json.loads,(ROOT/'dataset/challenge.jsonl').read_text().splitlines())}
    training={r['code_sha256'] for name in ['verified','expansion'] for r in map(json.loads,(ROOT/f'dataset/{name}.jsonl').read_text().splitlines()) if r['split']=='train'}
    audit=[]
    for f in sorted(a.results.glob('*challenge*.jsonl')):
        for rec in map(json.loads,f.read_text().splitlines()):
            if not rec.get('functional_pass'):continue
            code=link(rec['ids']) if rec['arm']=='native' else assemble(rec['source'])
            try:
                obs=stress(challenge[rec['id']],code)
            except ValueError as exc:
                obs=dict(passed=False,error=str(exc))
            digest=hashlib.sha256(code if rec['arm']=='native' else code+bytes.fromhex('0f0b')).hexdigest()
            audit.append(dict(cohort=f.stem,id=rec['id'],training_image=digest in training,**obs))
    (a.results/'challenge-stress.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(len(audit),'successful challenge traces audited,',sum(r['passed'] for r in audit),'passed additional inputs')
if __name__=='__main__':
    main()
