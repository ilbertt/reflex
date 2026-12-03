"""Intervene on frozen v4 effects and whole-request controllers. All oracle rows are diagnostic."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from experiments.native_modality_v4 import corpus, storage as vm
from experiments.native_modality_v4.controller_model import Controller
from experiments.native_modality_v4.controller_run import generate, learned_library
from experiments.native_modality_v4.effects import fixtures as fx, study as effects
from experiments.native_modality_v4.effects.controls import installed_calls

SUBGOALS = {
    "nested_project_date":"Start with each document's project folder under the root. Inside that folder create a folder for the document's date. Move the document into the dated child.",
    "group_rename":"Group incoming and existing files by file type. Then prefix the original filename with the project and a hyphen, keeping files in place.",
    "duplicates":"Compare file bytes with every earlier arrival. If an earlier equal copy exists, use /duplicates. Otherwise use /originals. Move every file to its chosen directory without erasing any copy.",
}

def signature(packet):
    return tuple(packet[:2]) if packet[0]==vm.APPEND else (packet[0],)

def order_only(packets, reference):
    """Align only the relative order of instructions the decoder actually supplied."""
    waiting=defaultdict(list)
    for i,p in enumerate(packets):
        waiting[signature(p)].append(i)
    order=[]
    for p in reference:
        hits=waiting[signature(p)]
        if hits:
            order.append(hits.pop(0))
    rest=sorted(i for group in waiting.values() for i in group)
    # Preserve real observations/probes outside code; move surplus packets to the tail.
    return [packets[i] for i in order+rest]

def exercise(case, bank, packets):
    world=corpus.build(case,memory=True,learned_library=bank)
    receipts=[world.step(p) for p in packets]
    score=corpus.verify(case,world)
    return dict(passed=score["success"],initial=score["initial"],future=score["future"],
                preserved=score["preservation"],statuses=[r[0] for r in receipts])

def broad(folder,seed):
    model,config=Controller.load(folder/"storage"/f"interactive_memory-{seed}"/"adapter.safetensors","cpu")
    bank,_=learned_library(model,config)
    rows=[]
    for case in corpus.cases("test"):
        if case.law not in SUBGOALS:continue
        ref=corpus.teacher(case,memory=True)
        handles=[p[2] for p in ref if tuple(p[:2])==(vm.APPEND,vm.CALL)]
        for wording,prompt in (("ordinary",case.prompt),("explicit",SUBGOALS[case.law])):
            for selection in (False,True):
                env=corpus.build(case,memory=True,learned_library=bank)
                g=generate(model,prompt,env,feedback=True,oracle_calls=handles if selection else ())
                actions=g["packets"]
                for order in (False,True):
                    used=order_only(actions,ref) if order else actions
                    missing=Counter(map(signature,ref))-Counter(map(signature,actions))
                    rows.append(dict(seed=seed,id=case.key,law=case.law,group=f"{wording}-select{int(selection)}-order{int(order)}",
                                     prompt=prompt,packets=used,missing_instruction_occurrences=sum(missing.values()),
                                     emitted_calls=sum(tuple(p[:2])==(vm.APPEND,vm.CALL) for p in actions),
                                     required_calls=len(handles),**exercise(case,bank,used)))
        rows.append(dict(seed=seed,id=case.key,law=case.law,group="full-reference",packets=ref,**exercise(case,bank,ref)))
    return rows

def effect(folder,seed):
    def load(arm):
        m=effects.Decoder()
        m.load_state_dict(load_file(str(folder/"effects"/str(seed)/(arm+".safetensors"))))
        return m.eval()
    model=load("memory")
    bank,_=effects.learned_bank(load("inline"))
    rows=[]
    for t in fx.evaluation():
        gold=[fx.slots(t)[k] for k in t.effects]
        for wording,prompt in (("ordinary",t.prompt.replace("; then "," and ")),("decomposed",t.prompt)):
            for selection in (False,True):
                env=fx.device(t,bank)
                g=effects.emit(model,prompt,env,True,gold if selection else ())
                rows.append(dict(seed=seed,id=t.id,group=f"{wording}-select{int(selection)}",prompt=prompt,
                                 packets=g["packets"],installed=installed_calls(env),expected=gold,
                                 exact_calls=installed_calls(env)==gold,passed=fx.verify(t,env)["success"]))
    return rows

def summarize(rows):
    out={}
    for group in sorted({r["group"] for r in rows}):
        matches=[r for r in rows if r["group"]==group]
        out[group]=dict(n=len(matches),passed=sum(r["passed"] for r in matches))
        if "missing_instruction_occurrences" in matches[0]:
            out[group]["missing_at_least_one"]=sum(r["missing_instruction_occurrences"]>0 for r in matches)
        if "exact_calls" in matches[0]:out[group]["exact_calls"]=sum(r["exact_calls"] for r in matches)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--v4",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    summary={}
    for name,run in (("effects",effect),("broad",broad)):
        rows=[]
        for seed in (42,91,137):rows.extend(run(a.v4,seed))
        summary[name]=summarize(rows)
        if name=="broad":
            summary["duplicate_by_condition"]=summarize([r for r in rows if r["law"]=="duplicates"])
        with (a.out/(name+".jsonl")).open("w") as f:
            for r in rows:print(json.dumps(r,separators=(",",":")),file=f)
        print(name,summary[name],flush=True)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
