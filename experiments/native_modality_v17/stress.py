"""Additional challenge for accepted numerical candidates. This is post hoc.
Neither this stream nor its outputs participate in selection or training.
"""
import json
from pathlib import Path
import random
import sys
import tempfile
from .evaluate import machine, old, read, write, blocks

def audit(root):
    cases={r['id']:r for r in read(root/'data/pairs.json')}
    details=read(root/'scores/details.json')
    training={tuple(map(tuple,p['rows'])) for p in cases.values() if p['split']=='train'}
    decisions=[]
    with tempfile.TemporaryDirectory() as work:
        so=Path(work)/'bridge.so'
        old.build(so)
        run=machine(so)
        for directory in sorted((root/'models').glob('*/predictions.json')):
            arm=directory.parent.name
            if arm not in details:continue
            outputs={row['id']:row for row in read(directory)}
            for rec in details[arm]:
                verdict=rec['choices']['feedback']
                if rec['split']!='test' or verdict['status']!='ok' or 'free' not in outputs[rec['id']]:continue
                idx=verdict['index']
                row=outputs[rec['id']]
                candidate=row['free'][idx]
                example=cases[rec['id']]
                assert row['stopped'][idx]
                independent=tuple(map(tuple,candidate)) not in training
                ref=example['rows']
                rng=random.Random(17791)
                checked=0
                for _ in range(4096):
                    xs=[rng.randint(-10000,10000) for _ in range(rng.randint(0,64))]
                    state=rng.randint(-100000,100000)
                    x=run(candidate,xs,state)
                    y=run(ref,xs,state)
                    checked+=int(x[:4]==y[:4])
                bounds=[]
                for xs,state in [([-2147483648],0),([2147483647],0),([0],2147483647),([],2147483647)]:
                    a=run(candidate,xs,state)
                    b=run(ref,xs,state)
                    bounds.append(dict(xs=xs,state=state,predicted=a,reference=b,matches=a[:4]==b[:4]))
                decisions.append(dict(arm=arm,id=rec['id'],candidate_index=idx,rows=candidate,
                    blocks=blocks(candidate),unseen_rows=independent,exact=candidate==ref,
                    extra_matches=checked,extra_total=4096,boundaries=bounds))
    if not decisions:raise ValueError("no accepted numerical predictions to stress")
    return dict(post_hoc=True,scored=False,candidates=decisions)

if __name__=='__main__':
    root=Path(sys.argv[1])
    write(root/'stress.json',audit(root))
