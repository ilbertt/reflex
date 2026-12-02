"""Recheck successful fresh programs on extra tapes and characterize unsuccessful native plans."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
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
    training_encoders=images|{hashlib.sha256(bytes.fromhex(r["upstream_code_hex"])).hexdigest() for r in trains}
    checks={}
    cohorts={}
    failure_examples={}
    for source in sorted((V3/"results/final").glob("*.jsonl")):
        audit=Counter()
        failures={}
        attempts=rows(source)
        for rec in attempts:
            row=ref[rec["id"]]
            if source.stem.endswith("-42") and not rec["passed"]:
                # Preserve one observed failure per cohort in Git; complete attempts live in the public archive.
                example_key=source.stem+"/"+rec["cohort"]
                if example_key not in failure_examples:
                    failure_examples[example_key]={k:rec[k] for k in ("id","prompt","arm","ids","stop_reason","passed","linked","category","error")}
                    if rec["arm"]=="assembly":failure_examples[example_key]["source"]=rec.get("source","")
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
                audit["outside_training_images"]+=int(rec["code_sha256"] not in training_encoders)
                audit["matches_either_reference_encoder"]+=int(rec["code_sha256"] in
                    (row["code_sha256"],hashlib.sha256(bytes.fromhex(row["upstream_code_hex"])).hexdigest()))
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
        comparisons=Counter()
        for a,b in combinations(attempts,2):
            if a["family"]!=b["family"]:continue
            same_reference=ref[a["id"]]["code_sha256"]==ref[b["id"]]["code_sha256"]
            group="same_reference" if same_reference else "different_reference"
            comparisons[group+"_pairs"]+=1
            if a.get("linked") and b.get("linked"):
                comparisons[group+"_both_linked"]+=1
                comparisons[group+"_identical_linked_images"]+=int(a["code_sha256"]==b["code_sha256"])
            comparisons[group+"_same_functional_outcome"]+=int(a["passed"]==b["passed"])
        cohorts[source.stem]=dict(audit=dict(audit),native_failed_plans=failures,
                                  same_family_prompt_pairs=dict(comparisons))
    return dict(training_images=len(images),unique_positive_task_images=len(checks),checks=checks,by_model=cohorts,representative_failures=failure_examples)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--corpus",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    out=V3/"results/generalization-audit.json";data=run(a.corpus)
    if a.check:
        if data!=json.loads(out.read_text()):raise ValueError("generalization stress evidence changed")
    else:write(out,data)
    print("Extra tapes checked on",data["unique_positive_task_images"],"distinct successful task/image pairs")
