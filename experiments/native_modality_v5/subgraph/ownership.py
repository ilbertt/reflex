"""Audit whether successful installed handlers truly call recovered graphs, and what is novel."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
from .. import suite
from ..event_abi import A,Op
from .library import descriptor,world_for
from .study import read,write


def run(folder):
    lib=read(folder/"library.json.gz")
    sources=defaultdict(list)
    subscriptions=set();bodies=set()
    for rec in lib["records"]:
        if not rec["admitted"]:continue
        regs=tuple(sorted((int(k),v) for k,v in rec["registered"].items()))
        subscriptions.add(tuple(k for k,_ in regs))
        bodies.add(tuple(sorted(v for _,v in regs)))
        for _,v in regs:sources[v].append(rec["case"])
    result={}
    for arm in ("flat","typed"):
        path=folder/(arm+".records.json.gz")
        if not path.exists():continue
        data=read(path);rows=[]
        for c,r in zip(suite.cases("test"),data["rows"],strict=True):
            assert c.key==r["case"]
            w,loc=world_for(c,lib["objects"])
            g=r["generation"]
            assert [list(w.step(p)) for p in g["packets"]]==g["receipts"]
            assert hashlib.sha256(w.dump()).hexdigest()==g["after"]
            by_slot={v:k for k,v in loc.items()}
            desc={x[0]:descriptor(x) for x in w.catalog()}
            handlers=w.snapshot()["handlers"]
            targets={}
            for event,(slot,revision) in sorted(handlers.items()):
                b=desc[slot]
                if (b["revision"]!=revision or len(b["nodes"])!=1 or
                    len(b["nodes"][0])!=3 or b["nodes"][0][0]!=Op.CALL or b["nodes"][0][2]!=0):continue
                target=b["nodes"][0][1]
                if target not in by_slot or b["pins"].get(target)!=desc[target]["revision"]:continue
                ident=by_slot[target]
                if ident in sources:targets[event]=ident
            actual=suite.verify(c,w)
            assert actual==r["execution"]
            strict=bool(g["stopped"] and actual["success"] and all(rc[0]==0 for rc in g["receipts"])
                        and len(targets)==len(handlers)==2)
            events=tuple(sorted(targets));members=tuple(sorted(targets.values()))
            rows.append(dict(case=c.key,cohort=c.cohort,success=actual["success"],strict_wrapper_success=strict,
                             called_graphs=targets,distinct_graphs=len(set(members)),
                             association_absent_in_harvest=bool(strict and events not in subscriptions),
                             body_pair_absent_in_harvest=bool(strict and members not in bodies)))
        grouped={}
        for cohort in sorted({r["cohort"] for r in rows}):
            group=[r for r in rows if r["cohort"]==cohort]
            grouped[cohort]=dict(cases=len(group),behavioral=sum(r["success"] for r in group),
                strict=sum(r["strict_wrapper_success"] for r in group),
                two_distinct=sum(r["strict_wrapper_success"] and r["distinct_graphs"]==2 for r in group),
                previously_unseen_event_pair=sum(r["association_absent_in_harvest"] for r in group),
                previously_unseen_body_pair=sum(r["body_pair_absent_in_harvest"] for r in group))
        result[arm]=dict(cohorts=grouped,cross_rows=[r for r in rows if r["cohort"]=="cross_capability"])
    return dict(training_event_pairs=sorted(subscriptions),distinct_training_body_pairs=len(bodies),arms=result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--metrics",type=Path,required=True)
    a=p.parse_args();d={str(i):run(a.out/str(i)) for i in (42,91,137)}
    write(a.metrics,d);print("verified installed wrapper dependencies and training provenance")
