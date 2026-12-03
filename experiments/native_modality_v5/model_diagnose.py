"""Attribute complete-policy failures after inference using the frozen suite's numeric references."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from . import suite
from .event_abi import A, Op
from .model_codec import EDGE, SLOT, MEMORY, plan


def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as f:return json.load(f)
    return json.loads(path.read_text())


def fields(source,allowed):
    seen=Counter()
    helper={}; edge={}; action={}; blocks=[]
    for p in source:
        if not p:continue
        if p[0]==A.BEGIN:
            blocks.append(list(p[1:]))
        if len(p)<2 or p[0]!=A.ADD:continue
        op=p[1];occurrence=seen[op];seen[op]+=1
        key=(op,occurrence)
        action[key]=list(p[2:])
        if op in SLOT and len(p)>2+SLOT[op] and p[2+SLOT[op]] in allowed:
            helper[key]=p[2+SLOT[op]]
        for j in EDGE.get(op,()):
            if len(p)>2+j:edge[(*key,j)]=p[2+j]
    return helper,edge,action,blocks


def compare(gold,predicted):
    aligned=set(gold)&set(predicted)
    return dict(expected=len(gold), emitted=len(predicted), comparable=len(aligned),
                exact=sum(gold[k]==predicted[k] for k in aligned), full_agreement=gold==predicted)


def inspect_run(folder):
    raw=read(folder/"records.json.gz");arm=raw["arm"];memory=arm in MEMORY
    casebook={c.key:c for c in suite.cases("test")}
    results={}
    for key,rows in raw["panels"].items():
        if not key.startswith("test/"):continue
        counter=Counter();hd=Counter();ed=Counter();causes=Counter();missing=Counter();times=[]
        for row in rows:
            c=casebook[row["id"]];g=row["generation"];times.append(g["seconds"])
            world=suite.setup(c,raw["bank"] if memory else None)
            target=suite.teacher(c,"memory" if memory else "inline",world=world)
            slots=set(suite.library_slots(c).values())
            gh,ge,ga,gb=fields(target,slots)
            ah,ae,aa,ab=fields(g["packets"],slots)
            hd.update(compare(gh,ah));ed.update(compare(ge,ae))
            expected_plan=plan(target);actual_plan=plan(g["packets"]);predicted=g["predicted_plan"]
            counter["tasks"]+=1
            counter["predicted_saves_correct"]+=int(expected_plan[0]==predicted[0])
            counter["predicted_event_set_correct"]+=int(expected_plan[1:]==predicted[1:])
            counter["complete_plan_prediction"]+=int(expected_plan==predicted)
            counter["emitted_event_set_correct"]+=int(expected_plan[1:]==actual_plan[1:])
            counter["block_signature_order_correct"]+=int(ab==gb)
            counter["complete_numerical_action_structure"]+=int(list(ga.keys())==list(aa.keys()))
            counter["complete_program_operands"]+=int(ga==aa)
            counter["succeeded"]+=int(row["execution"]["success"])
            counter["native_numerical_forwards"]+=len(g.get("native_decisions",[]))
            counter["all_decoder_forwards"]+=g["forward_passes"]
            counter["neural_context_encodings"]+=1
            counter["nonzero_receipts"]+=sum(r[0]!=0 for r in g["receipts"])
            counter["fully_stopped"]+=int(g["stopped"])
            if not row["execution"]["success"]:
                if expected_plan!=predicted:causes["plan_prediction_mismatch"]+=1
                if gb!=ab:causes["generated_block_signature_order_mismatch"]+=1
                if gh!=ah:causes["generated_helper_selection_or_presence_mismatch"]+=1
                if ge!=ae:causes["generated_node_binding_or_presence_mismatch"]+=1
                if expected_plan[1:]!=actual_plan[1:]:causes["generated_event_set_mismatch"]+=1
            if key=="test/missing_object" and suite.library_slots(c)[3] in gh.values():
                missing["needs_removed_buffer_read_helper"]+=1
                missing["functionally_solved"]+=int(row["execution"]["success"])
                missing["emitted_buffer_read_instruction"]+=int(any(p[:2]==[A.ADD,Op.READ] for p in g["packets"]))
                missing["wrote_removed_slot"]+=int(any(len(p)>=2 and p[:2]==[A.SAVE,suite.library_slots(c)[3]] and not rc[0]
                    for p,rc in zip(g["packets"],g["receipts"],strict=True)))
        results[key]=dict(counts=dict(counter),helper_slot_ordinal=dict(hd),prior_node_ordinal=dict(ed),
                          overlapping_failure_signatures=dict(causes),missing_helper=dict(missing),
                          median_construction_ms=round(1000*median(times),6))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folders",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();d={folder.name:inspect_run(folder) for folder in a.folders}
    a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    print("Diagnosed",len(d),"saved fits")
