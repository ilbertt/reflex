"""Recheck successful fresh programs on extra tapes and characterize unsuccessful native plans."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
V3=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V3))
from study import construct, rows, write
sys.path.insert(0,str(V3.parent/"native_modality_v2/diagnosis"))
from fields import field, first_difference

def ops(words):
    return tuple(word for word in words if 1<=word<=44)

def run(corpus):
    ref={r["id"]:r for r in rows(corpus)}
    trains=[r for r in ref.values() if r["split"]=="train"]
    shapes={ops(r["native"]) for r in trains}
    images={r["code_sha256"] for r in trains}
    checks={}
    cohorts={}
    for source in sorted((V3/"results/final").glob("*.jsonl")):
        audit=Counter()
        failures={}
        for rec in rows(source):
            row=ref[rec["id"]]
            if rec["passed"]:
                from native_modality_v3.workbench.bench import verify as workbench
                from native_modality_v3.corpus.bench import verify as algorithm
                key=rec["id"]+"/"+rec["code_sha256"]
                if key not in checks:
                    image,_,_=construct(rec,rec["arm"])
                    if hashlib.sha256(image).hexdigest()!=rec["code_sha256"]:raise ValueError("linked image differs")
                    oracle=workbench if rec["id"].startswith("wb.") else algorithm
                    outputs=[]
                    for index in range(3):
                        seed=int(hashlib.sha256(f"reflex-v3-stress/{index}/{rec['id']}".encode()).hexdigest()[:8],16)
                        r=oracle(row,image,hidden=True,seed=seed)
                        outputs.append(dict(seed=seed,passed=r["functional_pass"],frames=r["frames"]))
                    checks[key]=outputs
                audit["original_successes"]+=1
                audit["passed_all_extra_tapes"]+=int(all(x["passed"] for x in checks[key]))
            elif rec["cohort"] in ("unfamiliar","composition","long") and rec["arm"]=="native":
                entry=failures.setdefault(rec["cohort"],dict(n=0,linked=0,training_opcode_shape=0,training_image=0,first_fields=Counter(),first_index=[]))
                entry["n"]+=1;entry["linked"]+=int(rec["linked"])
                entry["training_opcode_shape"]+=int(ops(rec["ids"]) in shapes)
                entry["training_image"]+=int(rec.get("code_sha256") in images)
                ix=first_difference(row["native"],rec["ids"])
                if ix is not None:
                    entry["first_fields"][field(row["native"],ix)]+=1
                    entry["first_index"].append(ix)
        cohorts[source.stem]=dict(audit=dict(audit),native_failed_plans=failures)
    return dict(training_images=len(images),unique_positive_task_images=len(checks),checks=checks,by_model=cohorts)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--corpus",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    out=V3/"results/generalization-audit.json";data=run(a.corpus)
    if a.check:
        if data!=json.loads(out.read_text()):raise ValueError("generalization stress evidence changed")
    else:write(out,data)
    print("Extra tapes checked on",data["unique_positive_task_images"],"distinct successful task/image pairs")
