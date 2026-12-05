"""Summarize lifetime outcomes by stage, cost and retained functionality."""
import argparse
import gzip
import json
from pathlib import Path
from .lifetime import CASES

def summarize(folder):
    arms={}
    for mode,name in enumerate(("empty","exact","verified","compositional","guided_compositional","guided_empty_supplement")):
        recs=[json.load(gzip.open(folder/f"{k}.{mode}.json.gz","rt")) for k in CASES]
        def stat(indices):
            rows=[(r["cycles_per_ms"],r["stages"][i]) for r in recs for i in indices]
            vals=[s for _,s in rows]
            return dict(requests=len(rows),correct=sum(s["checks"]==42 for s in vals),
                installed=sum(s["selected"] is not None for s in vals),
                wrong_installs=sum(s["selected"] is not None and s["checks"]<42 for s in vals),
                reused=sum(s["reused"] for s in vals),questions=sum(s["questions"] for s in vals),
                candidate_executions=sum(s["budgets"][-1][0] for s in vals),abstained=sum(not s["selected"] and not s["reused"] for s in vals),
                compact_inferences=sum(s["compact_forwards"] for s in vals),foundation_inferences=sum(s["forwards"] for s in vals),
                policy_scores=sum(s["actions"][-1][0] for s in vals),active_ms=round(sum(s["active_ticks"][-1][0]/clock for clock,s in rows),3),
                host_seconds=round(sum(s["seconds"] for s in vals),3))
        arms[name]=dict(stages={label:stat(idx) for label,idx in (("leaves",[0,1]),("later",[2]),("repeat",[3]),("unrelated",[4]),("whole_sequence",range(5)))},
            final_detail={r["sequence"]:dict(passed=r["stages"][2]["checks"],source=(r["stages"][2]["selected"] or {}).get("source"),
                graph=(r["stages"][2]["selected"] or {}).get("rows"),earlier_objects_rechecks=r["rechecks"]) for r in recs})
    return dict(arms=arms,points_per_acquisition=42,limits={"answers":3,"primitive_executions":8192,"active_ms":60000},
        scope="Fresh emulator per mode and sequence. Empty modes delete all executable memory before every task; omitted old-object retests are unavailable. Same-arm live neural caches may reuse prefix activations.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--folder",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(summarize(a.folder),indent=2)+"\n")
