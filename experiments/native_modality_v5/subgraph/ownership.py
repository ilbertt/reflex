"""Audit whether successful installed handlers truly call recovered graphs, and what is novel."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
from .. import suite
from ..event_abi import A,Op
from .library import descriptor,world_for
from .study import read,write


def substitutions(case, emitted, memory, object_pair, *, events=False, graphs=False):
    """Replace fields in emitted packets only. Never supply a missing wrapper or registration."""
    from ..discriminate import boundary_fixture
    from ..suite_oracle import verify
    w,addr=world_for(case,memory)
    event_index=call_index=0
    for p in emitted:
        p=list(p)
        if p[0]==A.REGISTER and len(p)==4:
            if events and event_index<2:p[1]=(case.spec.source,case.spec.wake)[event_index]
            event_index+=1
        if p[:2]==[A.ADD,Op.CALL] and len(p)==4:
            if graphs and call_index<2:p[2]=addr[object_pair[call_index]]
            call_index+=1
        w.step(p)
    return dict(nominal=suite.verify(case,w)["success"],
                boundary=verify(case,w,fixture=boundary_fixture(case))["success"])


def validated_capacity(case,objects):
    """Post hoc diagnostic oracle: bounded exhaustive search on one hidden layout per law."""
    from ..device import World
    from ..discriminate import boundary_fixture
    from ..suite_oracle import verify
    origin,addresses=world_for(case,objects)
    reverse={v:k for k,v in addresses.items()}
    choices=sorted(row[0] for row in origin.catalog() if row[0] in reverse and tuple(row[2:4])==(5,0))
    image=origin.dump();checked=nominal=0;found=None
    for a in choices:
        for b in choices:
            w=World.load(image)
            suite.apply(w,[(A.REGISTER,case.spec.source,a,1),(A.REGISTER,case.spec.wake,b,1)])
            checked+=1
            if suite.verify(case,w)["success"]:
                nominal+=1
                if verify(case,w,fixture=boundary_fixture(case))["success"]:
                    found=[reverse[a],reverse[b]]
            if found or checked>=400:break
        if found or checked>=400:break
    return dict(case=case.key,checked=checked,max_possible=len(choices)**2,passing_nominal=nominal,boundary_pair=found)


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
    # Choose the already preregistered first success on one layout only, and independently
    # challenge its transferable body identities on the other layouts and decision boundaries.
    capacity=read(folder/"summary.json")["oracle_capacity"]
    pair={}
    for law,receipt in capacity.items():
        valid=next((x for x in receipt["trials"] if x[-1]),None)
        if valid is not None:
            c=next(c for c in suite.cases("test") if c.key==receipt["case"])
            _,mapping=world_for(c,lib["objects"])
            reverse={v:k for k,v in mapping.items()}
            pair[law]=[reverse[valid[0]],reverse[valid[1]]]
    boundary_capacity={}
    for c in suite.cases("test"):
        if c.cohort=="cross_capability" and c.law not in boundary_capacity:
            boundary_capacity[c.law]=validated_capacity(c,lib["objects"])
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
        analysis={}
        held=[(c,r) for c,r in zip(suite.cases("test"),data["rows"],strict=True) if c.cohort=="cross_capability"]
        for condition,evt,obj in (("unchanged",False,False),("event_ids",True,False),("graph_targets",False,True),("both",True,True)):
            outcomes={}
            for c,r in held:
                if obj and c.law not in pair:continue
                outcomes[c.key]=substitutions(c,r["generation"]["packets"],lib["objects"],pair.get(c.law),events=evt,graphs=obj)
            analysis[condition]=dict(n=len(outcomes),nominal=sum(v["nominal"] for v in outcomes.values()),
                                     boundary=sum(v["boundary"] for v in outcomes.values()),rows=outcomes)
        validated={}
        for c,r in held:
            robust=boundary_capacity[c.law]["boundary_pair"]
            if robust is not None:
                validated[c.key]=substitutions(c,r["generation"]["packets"],lib["objects"],robust,events=True,graphs=True)
        analysis["boundary_validated_both"]=dict(n=len(validated),nominal=sum(v["nominal"] for v in validated.values()),
            boundary=sum(v["boundary"] for v in validated.values()),rows=validated)
        result[arm]=dict(cohorts=grouped,field_interventions=analysis,cross_rows=[r for r in rows if r["cohort"]=="cross_capability"])
    return dict(training_event_pairs=sorted(subscriptions),distinct_training_body_pairs=len(bodies),boundary_capacity=boundary_capacity,arms=result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--metrics",type=Path,required=True)
    a=p.parse_args();d={str(i):run(a.out/str(i)) for i in (42,91,137)}
    write(a.metrics,d);print("verified installed wrapper dependencies and training provenance")
