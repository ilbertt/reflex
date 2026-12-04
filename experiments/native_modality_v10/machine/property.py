"""Numerical cross-check of fixture-generated graphs on actual CPL3 execution."""
import argparse
import json
from pathlib import Path
import random

from .transport import Terminal
from .verify import values


def interpret(rows,x,y,prior):
    values_=[]
    for op,a,b,c in rows:
        if op==1:r=x
        elif op==2:r=y
        elif op==3:r=0
        elif op==4:r=prior
        elif op==5:r=a
        elif op==6:r=values_[a]+values_[b]
        elif op==7:r=values_[a]-values_[b]
        elif op==8:r=values_[a]*values_[b]
        elif op==9:r=int(values_[a]<values_[b])
        elif op==10:r=int(values_[a]==values_[b])
        elif op==11:r=values_[b if values_[a] else c]
        else:raise ValueError(op)
        if not -2147483648<=r<=2147483647:
            return 6,prior
        values_.append(r)
    return 0,values_[-1]


def verify(image):
    rng=random.Random(137)
    cases=[]
    seen=set()
    with Terminal(image) as device:
        device.request("/mode 1")
        prior=0
        for seed in range(1,33):
            lines=device.request(f"fixture-property-{seed}")
            rows=[list(map(int,l.split()[1:])) for l in lines if l.startswith("ROW ")]
            assert values(lines,"INSTALL")[0]==0
            seen.update(row[0] for row in rows)
            inputs=[(-2147483648,-1),(2147483647,2147483647),(0,0)]
            inputs.extend((rng.randint(-50,50),rng.randint(-50,50)) for _ in range(13))
            records=[]
            for x,y in inputs:
                expect,answer=interpret(rows,x,y,prior)
                response=device.request(f"/run {x} {y}")
                result=values(response,"RESULT");state=values(response,"STATE")
                assert expect==result[0] and answer==state[2],(rows,x,y,prior,expect,answer,result,state)
                if expect==0:assert answer==result[3]
                records.append([x,y,prior,result[0],state[2]])
                prior=state[2]
            cases.append(dict(seed=seed,rows=rows,records=records))
        assert set(range(1,12))<=seen
    return dict(graphs=len(cases),actual_probes=sum(len(c["records"]) for c in cases),
                observed_overflows=sum(r[3]==6 for c in cases for r in c["records"]),
                observed_opcodes=sorted(seen),cases=cases,source="fixed-seed, conformance-only generator",
                real_cpl3=True,neural_outputs=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();d=verify(a.image)
    a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    print(d["graphs"],"graphs;",d["actual_probes"],"CPL3 matched;",d["observed_overflows"],"checked overflow rollbacks")
