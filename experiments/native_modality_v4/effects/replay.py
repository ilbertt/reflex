"""Recompute composition and artifact integrity from externally stored numerical actions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from . import fixtures as fx
from .controls import installed_calls
from .. import storage as vm


def execute(t,library,generation):
    session = fx.device(t,library)
    replies = [list(session.step(packet)) for packet in generation["packets"]]
    if replies!=generation["receipts"]:
        raise ValueError(f"{t.id}: numeric reply mismatch")
    if hashlib.sha256(session.dump()).hexdigest()!=generation["image_sha256"]:
        raise ValueError(f"{t.id}: binary persisted state mismatch")
    return session


def replay(blob):
    checks = blob["helpers"]
    library = {}
    for k,(t,rec) in enumerate(zip(fx.helper_trials(),checks,strict=True)):
        g = rec["generation"]
        env = execute(t,{},g)
        outcome = fx.verify(t,env)
        assert outcome==rec["verification"] and rec["trial"]==t.id
        packets = list(map(tuple,g["packets"]))
        structural = (len(packets)>=4 and packets[0]==(vm.BEGIN,vm.FILE,vm.VOID)
                      and packets[-2:]==[(vm.SAVE,16,0),(vm.ACTIVATE,16,1)]
                      and all(p[0]==vm.APPEND and len(p)>1 and p[1] not in (vm.CALL,vm.ANY,vm.EACH_FILE)
                              for p in packets[1:-2]))
        accepted = outcome["success"] and structural and g["completed"] and all(r[0]==0 for r in g["receipts"])
        assert accepted==rec["accepted"]
        if accepted:
            library[k] = packets[:-1]
    result = {"helpers":sorted(library),"conditions":{}}
    assert set(blob["conditions"])=={"inline","memory","oracle"}
    for mode,rows in blob["conditions"].items():
        metrics = dict(cases=0,passed=0,behavioral_passed=0,selection_exact=0,fully_emitted=0,
                       refusals=0,files=0,locations_correct=0,names_correct=0,payloads_and_metadata_intact=0,
                       events=0,future_events_correct=0,passes=0,packets=0,generation_seconds=0,cells={})
        for t,r in zip(fx.evaluation(),rows,strict=True):
            assert (r["id"],r["seed"],r["prompt"])==(t.id,t.seed,t.prompt)
            assert tuple(r["effects"])==t.effects
            g = r["generation"]
            used_bank = {} if mode=="inline" else library
            env = execute(t,used_bank,g)
            score = fx.verify(t,env)
            assert score==r["verification"]
            slots = [fx.slots(t)[k] for k in t.effects]
            assert slots==r["expected_slots"]
            actual_calls = [p[2] for p in g["packets"] if tuple(p[:2])==(vm.APPEND,vm.CALL) and len(p)==3]
            learned_selection = g["calls"]==[[i,slot] for i,slot in enumerate(slots)]
            if mode=="oracle":
                recorded = [[n[0],n[1]] for n in g["corrections"]]
                assert recorded==g["calls"]
                selection = actual_calls==slots and len(g["calls"])==2
            else:
                selection = learned_selection
            assert selection==r["selection_exact"]
            body = installed_calls(env) if mode!="inline" else None
            assert body==r["stored_calls"]
            passed = score["success"] and g["completed"] and (mode=="inline" or
                      (selection and body==slots and all(k in library for k in t.effects)))
            assert passed==r["composed"]
            cell = metrics["cells"].setdefault(f"{fx.EFFECTS[t.effects[0]]}+{fx.EFFECTS[t.effects[1]]}/{t.cohort}",
                                               {"passed":0,"n":0})
            cell["n"] += 1
            cell["passed"] += int(passed)
            metrics["cases"] += 1
            metrics["passed"] += int(passed)
            metrics["behavioral_passed"] += int(score["success"])
            metrics["selection_exact"] += int(selection)
            metrics["fully_emitted"] += int(g["completed"])
            metrics["refusals"] += sum(x[0]!=0 for x in g["receipts"])
            metrics["events"] += score["events"]
            metrics["future_events_correct"] += sum(s["correct"] for s in score["states"][1:])
            metrics["passes"] += g["passes"]
            metrics["packets"] += len(g["packets"])
            metrics["generation_seconds"] += g["seconds"]
            # Final-state file-level counts avoid counting the same file at each earlier observation.
            final = score["states"][-1]
            for metric,field in (("files","count"),("locations_correct","locations"),("names_correct","names"),
                                 ("payloads_and_metadata_intact","preserved")):
                metrics[metric] += final[field]
        if mode=="inline":
            metrics["selection_exact"] = None
        result["conditions"][mode] = metrics
    return result


def summarize(root,seeds):
    out = {}
    for seed in seeds:
        folder = root/str(seed)
        with gzip.open(folder/"records.json.gz","rt") as source:
            blob = json.load(source)
        assert blob["seed"]==seed
        out[seed] = replay(blob)
        metrics = json.loads((folder/"summary.json").read_text())
        assert metrics["helpers"]==out[seed]["helpers"]
        out[seed]["training"] = {}
        for arm,x in zip(("inline","memory"),blob["training"],strict=True):
            assert hashlib.sha256((folder/(arm+".safetensors")).read_bytes()).hexdigest()==x["sha256"]
            out[seed]["training"][arm] = x
        for arm,cond in out[seed]["conditions"].items():
            for field in ("passed","behavioral_passed","passes","packets","selection_exact"):
                assert cond[field]==metrics["results"][arm][field]
        out[seed]["records_sha256"] = hashlib.sha256((folder/"records.json.gz").read_bytes()).hexdigest()
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True,help="external directory containing seed subdirectories")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,91,137])
    p.add_argument("--metrics",type=Path)
    args = p.parse_args()
    measured = summarize(args.out,args.seeds)
    if args.metrics:
        args.metrics.write_text(json.dumps(measured,indent=2,sort_keys=True)+"\n")
    for seed,values in measured.items():
        print(seed,len(values["helpers"]),[(m,d["passed"],d["cases"]) for m,d in values["conditions"].items()])
