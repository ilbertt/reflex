"""One real workload tape per original full-support scheduler; no model selection from outcomes."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import platform

from . import suite
from .pool_audit import inspect
from .pool_benchmark import encode,execute,measured_probe


def scenarios():
    a,b,c,d=suite.cases("live")
    ca=replace(a,id="live.canonical.background",prompt=suite.wording(a.law))
    cb=replace(b,id="live.canonical.revision",prompt="Change the installed rule. "+suite.wording(b.law))
    return [(a,b,False),(c,None,False),(d,None,True),(ca,cb,False),
            (replace(c,id="live.canonical.unseen",prompt=suite.wording(c.law)),None,False),
            (replace(d,id="live.canonical.recovery",prompt=suite.wording(d.law)),None,True)]


def score(c,other,fault,row):
    checks=inspect(row,c,row["packets"])
    success=(row["semantics"]["success"] and checks["jobs"]==checks["outputs"] and row["invalid_unchanged"] and
             not row["invalid_edit"]["ok"] and row["expected_inputs_intact"] and
             row["before_edit_actions"]["correct_choices"]==row["before_edit_actions"]["observed_rounds"])
    if other is not None:
        change=row["edit"]
        changed=bool(change and change["preserved"] and change["receipt"]["ok"] and change["semantic"]["success"]
                     and change["pending_at_change"]>0 and
                     row["old_policy_after_edit"]["correct_choices"]<row["after_edit_actions"]["correct_choices"] and
                     row["after_edit_actions"]["correct_choices"]==row["after_edit_actions"]["observed_rounds"])
        success=success and changed
    else:changed=None
    hot=row.get("measured_probe",{})
    if hot:success=success and hot.get("success",False)
    retries=sum(j["retries"] for j in row["jobs"])
    if fault:success=success and retries==1 and row["counts"]["limit_refusals"]==1
    return dict(success=success,policy_semantics=row["semantics"]["success"],verified_outputs=checks["outputs"],
                offered=checks["jobs"],changed_behavior=changed,retries=retries,hot_deferred_cold_started=hot.get("success"),
                reached_measured_threshold=hot.get("reached"),decision_rounds=checks["checks"])


def run(models,output,device,v5=None):
    from .scheduler import load_emitter
    from .worker import prepare
    from .legacy_image import image_factory
    prepare();image,origin=image_factory(v5) if v5 else (None,{"source":"bounded SAMPLE"})
    output.mkdir(parents=True,exist_ok=True)
    for folder in sorted(models.iterdir()):
        if not (folder/"adapter.safetensors").is_file() or folder.name.endswith("-reduced"):continue
        emit=load_emitter(folder,device=device)
        raw=dict(model=folder.name,platform=platform.platform(),image=origin,runs=[])
        for c,other,fault in scenarios():
            packets,meta,ns=encode(emit,c,suite.catalog(c),0)
            result=execute(c,543,None,packets,emit=emit,new_case=other,fault=fault,image_factory=image)
            result.update(packets=packets,generation=meta,encoding_ns=ns)
            if c.law.measure==suite.Field.CPU_MS:result["measured_probe"]=measured_probe(c,packets)
            raw["runs"].append(result)
        with gzip.GzipFile(filename=str(output/(folder.name+".json.gz")),mode="wb",mtime=0) as f:
            f.write(json.dumps(raw,separators=(",",":"),allow_nan=False).encode())
        print(folder.name,[score(c,o,f,r)["success"] for (c,o,f),r in zip(scenarios(),raw["runs"],strict=True)],flush=True)


def audit(output):
    result={}
    for path in sorted(output.glob("*.json.gz")):
        with gzip.open(path,"rt") as f:raw=json.load(f)
        result[raw["model"]]={}
        for (c,o,fault),r in zip(scenarios(),raw["runs"],strict=True):
            assert c.id==r["case"] and r["seed"]==543
            result[raw["model"]][c.id]=score(c,o,fault,r)
    expected={f"{mode}-{s}" for mode in ("typed","separate","joint","assembly") for s in (42,91,137)}
    assert set(result)==expected
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--models",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v5-evidence",type=Path);p.add_argument("--device",default="cpu");p.add_argument("--replay",action="store_true")
    p.add_argument("--metrics",type=Path);a=p.parse_args()
    if not a.replay:run(a.models,a.out,a.device,a.v5_evidence)
    d=audit(a.out)
    if a.metrics:a.metrics.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    print("verified secondary real workload trials:",sum(len(cases) for cases in d.values()))
