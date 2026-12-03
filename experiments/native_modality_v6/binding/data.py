"""Frozen synthetic event selections and independently worded held-out requests."""
from dataclasses import dataclass, replace
from pathlib import Path
import random

from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.suite_cases import TRAIN, HELD, Case, stable, wording

@dataclass(frozen=True)
class Row:
    case: Case
    role: int = 0  # Offline teacher only: both subscriptions, collect only, service only.

def support():
    rows=[Row(c) for c in suite.cases("train")]
    sources={1:("a new image arrives","an image is delivered","a new picture appears"),
             2:("an existing image changes","a picture is edited","someone modifies a saved image")}
    wakes={3:("the next timer tick","a clock notification","the periodic timer"),
           4:("a user input","a key press","the next button click"),
           6:("a capacity change","a resource notification","a change in available resources")}
    # Full examples use only known source/wake pairs. Single-component requests contain
    # one binding only, against the same executable bodies, to isolate supervision of roles.
    for i in range(168):
        law=TRAIN[i%8]
        key=f"v6.binding.support.{i:03d}"
        src=sources[law.source][(i//8)%3]
        wake=wakes[law.wake][(i//24)%3]
        role=(i//8)%3
        condition=f"CPU utilization of at most {law.gate} percent"
        scale=("second" if law.stride==2 else "third")
        if role==1:
            prompt=f"Listen only when {src}: queue a sibling preview using every {scale} row and column."
            prompt+=f" Try immediately at {condition}." if law.eager else " Do not start it during this event."
            # No wake subscription here. The threshold still belongs to the stored service object.
            prompt+=f" The stored service worker has a ceiling of {law.gate} percent."
        elif role==2:
            prompt=f"Subscribe only to {wake} to serve existing previews at {condition}. "
            prompt+=f"Use one pixel every {scale} row and column. Do not subscribe to image changes or arrivals."
        else:
            wait="attempt immediately as well as on" if law.eager else "start only on"
            prompt=f"When {src}, queue a preview by sampling every {scale} row and column. Under {condition}, {wait} {wake}."
        c=Case(key,"train","language_support",law.key,law,stable(key),prompt)
        rows.append(Row(c,role))
    return rows

def fresh():
    lines=[x.split(". ",1)[1] for x in Path(__file__).with_name("wording.txt").read_text().splitlines() if x.strip()]
    assert len(lines)==8
    rows=[]
    for i,template in enumerate(lines):
        for gate in (35,40):
            for layout in range(3):
                law=replace(HELD[i//4],gate=gate)
                key=f"v6.binding.test.{i}.{gate}.{layout}"
                rows.append(Row(Case(key,"test","fresh_binding",law.key,law,stable(key),template.replace("LIMIT",str(gate)))))
    return rows

def teacher(row,world):
    from experiments.native_modality_v5.event_abi import A
    packets=suite.teacher(row.case,world=world)
    regs=[p for p in packets if p[0]==A.REGISTER]
    if row.role:
        assert len(regs)==2
        packets=[p for p in packets if p[0]!=A.REGISTER or p==regs[row.role-1]]
    return list(map(tuple,packets))

def audit():
    train=support(); val=list(map(Row,suite.cases("validation"))); test=list(map(Row,suite.cases("test"))); probes=fresh()
    held={(c.source,c.wake) for c in HELD}
    assert not held&{(r.case.spec.source,r.case.spec.wake) for r in train if r.case.spec.family=="image"}
    assert not {r.case.prompt for r in train}&{r.case.prompt for r in probes}
    assert len({r.case.seed for r in probes})==len(probes)
    return dict(train=len(train),single_subscription=sum(r.role!=0 for r in train),validation=len(val),original_test=len(test),
        fresh=len(probes),fresh_laws=4,fresh_base_wordings=8,fresh_distinct_prompts=len({r.case.prompt for r in probes}),
        fresh_layouts=len({r.case.seed for r in probes}),held_pairs=sorted(map(list,held)),seed_order=[42,91,137])
