"""Post-hoc separation of handler registration, object bodies, and transaction errors on held-out laws."""
from collections import Counter
import argparse
import gzip
import json
from pathlib import Path
from . import suite
from .event_abi import A

def parts(packets):
    last=max((i for i,p in enumerate(packets) if p and p[0]==A.TX_BEGIN),default=0)
    candidate=packets[last:]
    definitions=[p for p in candidate if p and p[0] in (A.BEGIN,A.ADD,A.SAVE)]
    subscriptions=[p for p in candidate if p and p[0] in (A.REGISTER,A.UNREGISTER)]
    return definitions,subscriptions

def measure(data):
    cases={c.key:c for c in suite.cases("test")}
    out={}
    for folder in sorted((data/"models").iterdir()):
        with gzip.open(folder/"records.json.gz","rt") as f:raw=json.load(f)
        is_memory=raw["arm"] in ("typed","progressive","flat")
        bank=raw["bank"] if is_memory else {}
        results={}
        for cohort in ("cross_capability","duplicate"):
            counts=Counter()
            for row in raw["panels"]["test/primary"]:
                if row["cohort"]!=cohort:continue
                c=cases[row["id"]]
                counts["n"]+=1;counts["as_generated"]+=row["execution"]["success"]
                current=parts(row["generation"]["packets"])
                expected=parts(suite.teacher(c,"memory" if is_memory else "inline",world=suite.setup(c,bank)))
                for label,bodies,regs in (("canonical_envelope",current[0],current[1]),
                        ("oracle_registrations_only",current[0],expected[1]),
                        ("oracle_bodies_only",expected[0],current[1]),("both",*expected)):
                    w=suite.setup(c,bank)
                    for p in [(A.TX_BEGIN,),*bodies,*regs,(A.TX_COMMIT,)]:w.step(p)
                    counts[label]+=suite.verify(c,w)["success"]
            results[cohort]=dict(counts)
        out[folder.name]=results
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(measure(a.data),indent=2,sort_keys=True)+"\n")
