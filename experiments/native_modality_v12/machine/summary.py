"""Aggregate verified notebook outcomes and signed machine measurements."""
import argparse
import gzip
import json
from pathlib import Path
from .cohort import CASES,points

def summarize(w):
    def load(name):return json.loads((w/(name+".json")).read_text())
    arm={}
    for mode,name in enumerate(["no_memory","ordinary_cache","verified_memory","compositional"]):
        records=[json.load(gzip.open(w/"cohort"/f"{ident}.{mode}.json.gz","rt")) for ident,*_ in CASES]
        def metrics(rows):
            committed=[r for r in rows if r["eligible"] and r["stages"][-1].get("selected")]
            return {"requests":len(rows),"prerequisites_acquired":sum(r["eligible"] for r in rows),"installed":len(committed),
                    "exact_tasks":sum(r["correct"] for r in rows),"incorrect_installs":sum(not r["correct"] for r in committed),
                    "abstained_or_unavailable":len(rows)-len(committed),"reused":sum(r.get("reuse",False) for r in rows),
                    "contains_native_calls":sum(r.get("contains_call",False) for r in rows),
                    "correct_numeric_calls":sum(r.get("correct_calls",0) for r in rows),"executed":len(committed)*len(points()),
                    "questions":sum(len(r["stages"][-1]["questions"]) for r in rows if r["eligible"])}
        arm[name]={"all":metrics(records),"absent_after_model_parent_audit":metrics([r for r in records if r["case"]=="C"]),
                   "absent_from_training_development_and_previous_installs":metrics([r for r in records if r["case"] in ("A","C","D","E")]),
                   "tasks":[{"id":r["case"],"correct":r["correct"],"installed":r["stages"][-1].get("selected") is not None,
                             "selected_source":(r["stages"][-1].get("selected") or {}).get("source")} for r in records]}
    demos={}
    for name in ["sealed-notebook","sealed-composition","sealed-firmware"]:
        a=load(name)
        demos[name]={"completed":a["completed"],"steps":a["steps"],"boot_ms":a["boot_ns"]/1e6,
                     "through_last_receipt_s":a["transcript"][-1]["ns"]/1e9,"image_sha256":a["image_sha256"],
                     "script_sha256":a["script_sha256"],"neural_requests":sum(e["line"].startswith("GENERATE ") for e in a["transcript"])}
    state=load("checkpoint")
    return {"arms":arm,"functional_checks_per_committed_object":len(points()),"demos":demos,
            "fixture_checks":len(load("fixture")["checks"]),"fixture_checks_passed":all(load("fixture")["checks"].values()),
            "production_checks_passed":all(load("protection")["checks"].values()),"checkpoint":
            {k:state[k] for k in ["completed","fresh_process","checkpoint_bytes","checkpoint_sha256","resumed_event"]},
            "physical_hardware_tested":False,"support":load("cohort/support"),"layouts":load("layouts")}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--folder",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(summarize(a.folder),indent=2,sort_keys=True)+"\n")
