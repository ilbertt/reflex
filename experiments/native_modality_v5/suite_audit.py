"""Rebuild all synthetic teachers, audit group separation and challenge the event-by-event oracle."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

from . import suite
from .suite_cases import HELD, scenario
from .event_abi import E, Op, A


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), default=lambda v:{"bytes_hex":v.hex()}).encode()


def fingerprint(value):return sha256(packed(value)).hexdigest()


def summary(case,score):
    return {k:v for k,v in score.items() if k not in ("trace","handler_kinds")}


def reference(c,arm):
    w=suite.setup(c,suite.reference_library() if arm=="memory" else None)
    packets=suite.teacher(c,arm=arm,world=w)
    receipts=[list(w.step(p)) for p in packets]
    if any(r[0] for r in receipts):raise ValueError((c.key,arm,"teacher refused"))
    score=suite.verify(c,w)
    if not score["success"]:raise ValueError((c.key,arm,"reference behavior disagreed"))
    return dict(packets=packets,receipts=receipts,score=score)


def negative(c):
    w=suite.setup(replace(c,prior=None))
    blank=suite.verify(c,w)
    if blank["success"]:raise ValueError(("blank passed",c.key))
    prior_ok=None
    if c.prior:
        prior_ok=suite.verify(c,suite.setup(c))["success"]
        if prior_ok:raise ValueError(("unchanged prior succeeded",c.key))
    # Alter parameter-level semantics, preserve dependencies, types and installation.
    rows=suite.teacher(c,world=w)
    if c.spec.family=="image": gold,wrong=c.spec.stride,3 if c.spec.stride==2 else 2
    elif c.spec.family=="archive": gold,wrong=2,3
    elif c.spec.family=="duplicate": gold,wrong=3,2
    else: gold,wrong=c.spec.preferred,1-c.spec.preferred
    bad=[(int(A.ADD),int(Op.CONST),wrong) if tuple(p)==(int(A.ADD),int(Op.CONST),gold) else p for p in rows]
    if bad==rows:raise ValueError((c.key,"mutation inert"))
    suite.apply(w,bad)
    wrong_score=suite.verify(c,w)
    if wrong_score["success"]:raise ValueError(("wrong valid handler passed",c.key))
    return dict(empty_rejected=True,unchanged_prior_rejected=False if prior_ok is None else not prior_ok,
                wrong_valid_program_rejected=True,wrong_valid_program_resources_safe=wrong_score["resource_limits"])


def audit(records_path=None):
    splits={s:suite.cases(s) for s in ("train","validation","test","demo")}
    train=splits["train"]; test=splits["test"]
    ids=[c.key for rows in splits.values() for c in rows]
    assert len(set(ids))==len(ids)
    assert not {c.seed for c in train}&{c.seed for c in test}
    assert not {(c.spec.source,c.spec.wake) for c in train if c.spec.family=="image"} & {(l.source,l.wake) for l in HELD}
    assert not {c.prompt for c in train} & {c.prompt for c in test if c.cohort=="wording"}
    assert not {c.spec.family for c in train} & {"duplicate"}
    records=[]; result={}; payload_sets={}
    for s,rows in splits.items():
        stats=Counter();layouts=set();streams=set();all_bytes=set()
        negative_counts=Counter()
        for c in rows:
            init,tape=scenario(c); layouts.add(fingerprint(init));streams.add(fingerprint(tape))
            all_bytes.update(sha256(f["data"]).hexdigest() for f in init["files"])
            measured={}
            for arm in ("inline","memory"):
                item=reference(c,arm);measured[arm]=item
                if arm=="inline":
                    for field in ("correct_events","events","offered","deadlines","deadlines_met","jobs_completed","file_bindings_correct"):
                        stats[field]+=item["score"][field]
            if s=="test":negative_counts.update(negative(c))
            records.append(dict(id=c.key,law=c.law,prompt=c.prompt,split=c.split,cohort=c.cohort,layout=init,tape=tape,programs=measured))
        payload_sets[s]=all_bytes
        result[s]=dict(cases=len(rows),laws=len(set(c.law for c in rows)),unique_prompts=len(set(c.prompt for c in rows)),
            unique_layouts=len(layouts),unique_event_tapes=len(streams),reference_trajectories=2*len(rows),
            counts=dict(stats),negative_controls=dict(negative_counts),cohorts=dict(Counter(c.cohort for c in rows)))
    assert not payload_sets["train"] & payload_sets["test"]
    result["support_ablation"]={"slots":len(suite.coverage_cases()),"replaced":sum(a.spec!=b.spec for a,b in zip(train,suite.coverage_cases(),strict=True))}
    result["held_source_wake_pairs"]=sorted([l.source,l.wake] for l in HELD)
    result["train_test_identical_initial_payloads"]=len(payload_sets["train"]&payload_sets["test"])
    result["train_test_exact_prompt_overlap"]=len({c.prompt for c in train}&{c.prompt for c in test})
    result["canonical_corpus_sha256"]=fingerprint(records)
    if records_path:
        with records_path.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as gz:gz.write(packed(records))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--records",type=Path)
    a=p.parse_args();d=audit(a.records)
    s=json.dumps(d,sort_keys=True,indent=2)+"\n"
    if a.out:a.out.write_text(s)
    print(s,end="")
