"""Check fresh neural predicate generations, their installed code, and failed attempts."""
import argparse
import gzip
import json
from pathlib import Path
from .study import panel,valid,execute,truth,probes
from ..demo import numbers,write_cast
from ..guest.transport import Terminal


def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    support=panel("train");held=panel("held")
    samples=[(name,next(r for r in source if r["law"][-1]==form)) for name,source in (("support",support),("held",held))
             for form in ("single","not","and","or")]
    records=[]
    last=None
    with Terminal(image) as term:
        for split,r in samples:
            lines=term.request("/predicate "+r["prompt"])
            emitted=numbers(lines,"PREDROW")
            status,version,n=numbers(lines,"PREDCOMMIT")[0]
            assert bool(status==0)==valid(emitted),(status,emitted)
            if not status:last=emitted
            pts=list(probes(r["law"]))
            checks=[]
            if last:
                # Cover the truth surface on both sides of each discontinuity, plus the first mismatch.
                take=pts[::max(1,len(pts)//19)]
                first=next((f for f in pts if execute(last,f)!=truth(r["law"],f)),None)
                if first:take.append(first)
                for f in take:
                    reply=term.request("/check "+" ".join(map(str,f)))
                    got=numbers(reply,"PREDICATE")[0][0]
                    assert got==execute(last,f)
                    checks.append([f,got,int(truth(r["law"],f))])
            exact=bool(not status and all(execute(emitted,f)==truth(r["law"],f) for f in pts))
            records.append(dict(split=split,**r,rows=emitted,status=status,version=version,exact=exact,probes=checks,
                                timing=numbers(lines,"TIMING"),cycles_per_ms=term.cycles_per_ms))
            print(split,r["id"],status,exact,flush=True)
        write_cast(out/"predicate.cast",term.transcript)
    (out/"guest-predicates.json").write_text(json.dumps(records,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.image,a.out)
