"""Calibrate only on development behavior and compare routing on frozen held pairs."""
import argparse
import gzip
import json
from pathlib import Path
import struct
import numpy as np


def read(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix==".gz" else data)


def load_records(data,arm,split):
    seed=read(data/"selection.json")[arm]
    return read(data/f"{arm}-{seed}"/f"{split}.json.gz")


def choose(data):
    candidates={a:load_records(data,a,"dev") for a in ("compact","distilled")}
    name=max(("distilled","compact"),key=lambda k:sum(r["exact"] for r in candidates[k]))
    cheap=candidates[name];slow=load_records(data,"foundation","dev")
    assert [r["id"] for r in cheap]==[r["id"] for r in slow]
    levels=sorted({float(r["confidence"]) for r in cheap if r["valid"] and r["confidence"]>=0})
    candidates=[-1e-8,*[(a+b)/2 for a,b in zip(levels,levels[1:])],1e30]
    chosen=None
    for level in candidates:
        use=[r["valid"] and r["confidence"]>=level for r in cheap]
        n=sum(use);hits=sum(r["exact"] and on for r,on in zip(cheap,use))
        full=sum((a if on else b)["exact"] for a,b,on in zip(cheap,slow,use))
        if (n and 10*hits<9*n) or full<sum(r["exact"] for r in slow):continue
        point=(n,level,hits,full)
        if chosen is None or point[:2]>chosen[:2]:chosen=point
    n,level,hits,full=chosen
    return dict(compact_arm=name,arm_id=2 if name=="distilled" else 1,cutoff=float(np.float32(level)),
                validation=len(cheap),fast=n,fast_exact=hits,hierarchy_exact=full,foundation_exact=sum(r["exact"] for r in slow))


def compare(data,policy):
    cheap=load_records(data,policy["compact_arm"],"held");slow=load_records(data,"foundation","held")
    rows=[]
    for a,b in zip(cheap,slow,strict=True):
        assert a["id"]==b["id"]
        fast=a["valid"] and a["confidence"]>=policy["cutoff"]
        chosen=a if fast else b
        rows.append(dict(id=a["id"],group=a["group"],text=a["prompt"],fast=fast,confidence=a["confidence"],
                         compact=a["exact"],foundation=b["exact"],hierarchy=chosen["exact"],oracle=a["exact"] or b["exact"],
                         chosen_rows=chosen["rows"],compact_valid=a["valid"],foundation_valid=b["valid"]))
    report={k:dict(exact=sum(r[k] for r in rows),n=len(rows),
                   both_phrasings=sum(all(r[k] for r in rows if r["group"]==g) for g in {r["group"] for r in rows}))
            for k in ("compact","foundation","hierarchy","oracle")}
    report["routing"]=dict(fast=sum(r["fast"] for r in rows),fast_errors=sum(r["fast"] and not r["compact"] for r in rows),
                           fallbacks=sum(not r["fast"] for r in rows),missed_oracle=sum(r["oracle"] and not r["hierarchy"] for r in rows))
    return dict(policy=policy,report=report,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    policy=choose(a.data);report=compare(a.data,policy)
    packed=struct.pack("<If",policy["arm_id"],policy["cutoff"])
    if a.check:
        assert report==read(a.out/"calibration.json") and packed==(a.out/"router.bin").read_bytes()
    else:
        (a.out/"calibration.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
        (a.out/"router.bin").write_bytes(packed)
    print(policy,report["report"])
