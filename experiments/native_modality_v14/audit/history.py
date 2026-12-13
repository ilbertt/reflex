"""Offline extended-ABI overlap screen. No target, verifier, or hidden probe is on the live path."""
import argparse
from collections import defaultdict
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.experiment import read, write
from experiments.native_modality_v12.verification.archive import probes
from experiments.native_modality_v12.study.splits import tree
from experiments.native_modality_v13.audit.history import historical, expand
from experiments.native_modality_v13.audit.holdout import inventory, fingerprint
from experiments.native_modality_v13.study.panel import cases as previous
from ..study.panel import answer, SEQUENCES

# Independent mathematical reference compilation, never linked or given to a synthesizer.
SPECS={
    "surplus":("X Y + A -",37), "units":("X A - Y *",43),
    "backup":("Y A < X Y ?",29), "redirect":("X A = Y X ?",53),
    "tally":("ACC X A - +",41), "reserve":("LAST Y A + -",31),
    "floor":("X X * A -",47), "area":("Y Y * A +",59),
    "parcel":("X Y + A *",23), "parcel-transfer":("ACC X Y + A - +",23),
    "mileage":("X Y - A +",67), "mileage-transfer":("LAST X Y - A * +",67),
    "stock":("X Y * A -",73), "stock-transfer":("ACC X Y * A + +",73),
    "quotas":("A X Y + -",79), "quotas-transfer":("LAST A X Y + * -",79),
    "energy":("A X Y - *",83), "energy-transfer":("ACC A X Y - - -",83),
    "supply":("A X Y * +",89), "supply-transfer":("LAST A X Y * - -",89),
}

def catalogue(root):
    def evidence(n):return root/f"native_modality_v{n}"/".runs/evidence"
    earlier=[evidence(n) for n in (10,11,12)]
    tables=historical(*earlier)
    cases={c["id"]:c for c in previous()}
    for c in cases.values():
        if c["rows"]:
            callee=c.get("prior_slot0")
            tables["v13_references"].setdefault(expand(c["rows"],{0:(callee,0)} if callee else {}),c["id"])
    for name in ("study","strict/study","timing/attempt-1"):
        for path in sorted((evidence(13)/name).glob("*-*/*.json.gz")):
            record=read(path);c=cases[record["id"]];tx=record.get("tx",{})
            callee=(record.get("setup") or {}).get("selected")
            ctx={0:(callee["rows"],0)} if callee else {}
            for i,program in tx.get("candidates",{}).items():
                expanded=expand(program["rows"],ctx)
                tables["v13_proposals"].setdefault(expanded,f"{name}/{path.parent.name}/{c['id']}/{i}")
            if selected:=tx.get("selected"):
                tables["v13_installed"].setdefault(expand(selected["rows"],ctx),path.stem)
    for path in sorted((evidence(13)/"machine/lifetime").glob("*.json.gz")):
        record=read(path);ctx={}
        for i,stage in enumerate(record["stages"]):
            if selected:=stage.get("selected"):
                graph=expand(selected["rows"],ctx)
                tables["v13_installed"].setdefault(graph,f"{path.stem}/{i}")
                ctx[stage["slot"]]=(selected["rows"],0)
    return tables,inventory(*earlier)

def run(root):
    targets={k:make_program(expr,literal,0) for k,(expr,literal) in SPECS.items()}
    points=probes()+[(v,31,9,-3) for _,n in SPECS.values() for v in (n-1,n,n+1)]
    points+=[(-11,v,-2,7) for _,n in SPECS.values() for v in (n-1,n,n+1)]
    def signature(r):return tuple(value(r,*q) for q in points)
    golden={k:tuple(answer(k,*q) for q in points) for k in targets}
    for k,g in targets.items():assert signature(g)==golden[k],k
    tables,raw=catalogue(root)
    report={}
    for name,pool in tables.items():
        by_shape=defaultdict(list);by_signature=defaultdict(list)
        for r,origin in pool.items():
            by_signature[signature(r)].append(origin);by_shape[tree(r)].append(origin)
        report[name]=dict(graphs=len(pool),matches={k:by_signature[golden[k]] for k in targets},
                          skeleton_counts={k:len(by_shape[tree(g)]) for k,g in targets.items()})
    blocked=set();shapes={tree(g) for g in targets.values()};sigs=set(golden.values())
    for r,dep in raw:
        expanded=expand(r,{0:(dep,0)} if dep else {})
        if tree(expanded) in shapes or signature(expanded) in sigs:blocked.add(fingerprint(r))
    return dict(scopes=report,points=len(points),goal_count=len(targets),
                later_targets=[n+s for n in SEQUENCES for s in ("","-transfer")]),sorted(blocked)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("historical","out","blocked"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--check",action="store_true");a=p.parse_args()
    res,blocked=run(a.historical)
    for dest,obj in ((a.out,res),(a.blocked,blocked)):
        if a.check:assert read(dest)==obj
        else:write(dest,obj)
    print("Blocked numerical graph hashes",len(blocked))
    for k,entry in res["scopes"].items():
        print(k,entry["graphs"],{n:len(v) for n,v in entry["matches"].items() if v})
