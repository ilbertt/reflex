"""Greedy learned packet and lexical inference, model-generated helper admission and scoring."""
from collections import Counter
import hashlib
import time
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import torch

from . import suite
from .device import World
from .event_abi import A
from .model_codec import (PAD, STOP, WIDTH, MAX_PACKETS, MAX_PASSES, SLOT, EDGE,
                          FEEDBACK, MEMORY, TYPED, Observed, Assembly, encode, decode,
                          align_oracle, request_features)


def sync(device):
    if device.type=="cuda":torch.cuda.synchronize(device)


def guard(arm):
    stack=ExitStack()
    if arm!="assembly":
        for name in ("line","parse"):
            stack.enter_context(patch.object(Assembly,name,side_effect=AssertionError("textual program on native path")))
    return stack


@torch.inference_mode()
def generate(model,prompt,world,arm,*,condition="primary",reference=(),max_packets=MAX_PACKETS,max_passes=MAX_PASSES):
    """The ordinary entry point receives only the natural request and capability-limited world."""
    device=next(model.parameters()).device
    lexical=arm=="assembly"
    obs=Observed(arm,masked=condition in ("masked","fault_masked"))
    initial=world.dump()
    history=Counter(); line=[]; corrupt=condition in ("fault","fault_masked")
    rec=dict(packets=[],receipts=[],at_pass=[],oracle_edits=[],forward_passes=0,
             parsed_lines=0,stopped=False,error=None)
    if lexical:rec["tokens"]=[]
    else:rec["native_decisions"]=[]
    prev=torch.zeros((1,1,WIDTH),dtype=torch.long,device=device)
    hidden=None
    sync(device)
    start=time.perf_counter()
    ctx,plan=model.context(torch.from_numpy(request_features(prompt)).to(device)[None])
    rec["predicted_plan"]=[int(plan[0,:9].argmax()),*(plan[0,9:]>0).int().tolist()]
    for i in range(max_passes):
        response=torch.from_numpy(obs.response).to(device)[None,None]
        state,hidden=model.recurrent(ctx,prev,response,hidden,lexical)
        rec["forward_passes"]+=1
        if lexical:
            token=int(model.spell(state)[0,0].argmax().item());rec["tokens"].append(token)
            if token==STOP:
                rec["stopped"]=not line
                if line:rec["error"]="incomplete assembly line"
                break
            prev[0,0,0]=token
            if token!=Assembly.index["\n"]:
                line.append(token)
                if len(line)>WIDTH:rec["error"]="long assembly line";break
                continue
            try:packet=Assembly.parse(line)
            except (ValueError,KeyError,IndexError):
                rec["error"]="invalid assembly line";break
            rec["parsed_lines"]+=1;line=[]
        else:
            bank=torch.from_numpy(obs.bank).to(device)[None,None] if arm in MEMORY else None
            nodes=torch.from_numpy(obs.nodes).to(device)[None,None] if arm in TYPED else None
            ids=model.output(state,bank,nodes,arm)[0,0].argmax(-1).tolist()
            rec["native_decisions"].append(ids)
            packet=decode(ids)
            if packet is None:rec["stopped"]=True;break
            if not packet:rec["error"]="invalid numerical field";break
        if len(rec["packets"])>=max_packets:rec["error"]="packet cap";break
        proposed=packet
        if condition.startswith("oracle_"):
            packet=align_oracle(packet,reference,history,condition)
        if corrupt and len(packet)==3 and packet[0]==A.SAVE:
            packet=(*packet[:2],packet[2]+1);corrupt=False
        if packet!=proposed:
            rec["oracle_edits"].append([len(rec["packets"]),list(proposed),list(packet)])
        rc=world.step(packet)
        rec["packets"].append(list(packet));rec["receipts"].append(list(rc));rec["at_pass"].append(i+1)
        obs.update(packet,rc)
        if not lexical:prev=torch.tensor(encode(packet),device=device)[None,None]
    if not rec["stopped"] and not rec["error"]:rec["error"]="decoder cap"
    sync(device)
    rec["seconds"]=time.perf_counter()-start
    rec["before_sha256"]=hashlib.sha256(initial).hexdigest()
    rec["after_sha256"]=hashlib.sha256(world.dump()).hexdigest()
    return rec


def learned_bank(model,arm):
    bank={};records=[]
    for idx,prompt,packets in suite.helpers():
        world=World({})
        with guard(arm):r=generate(model,prompt,world,arm)
        gold=World({});suite.apply(gold,packets)
        # Exports are admitted only when a completed model stream yields precisely
        # the accepted typed descriptor and numerical body on a new world.
        accepted=r["stopped"] and world.catalog()==gold.catalog() and all(rc[0]==0 for rc in r["receipts"])
        if accepted:bank[idx]=[tuple(p) for p in r["packets"] if p[0] not in (A.STATUS,A.DISCOVER)]
        records.append(dict(index=idx,prompt=prompt,accepted=accepted,generation=r))
    return bank,records


def operands(packets):
    slots=[];edges=[];structure=[]
    for p in packets:
        if len(p)<2 or p[0]!=A.ADD:continue
        op=p[1];structure.append(op)
        pos=SLOT.get(op)
        if pos is not None and len(p)>2+pos:slots.append([op,p[2+pos]])
        for i in EDGE.get(op,()):
            if len(p)>2+i:edges.append([op,i,p[2+i]])
    return slots,edges,structure


def metrics(trials):
    keys=("success","installed","events","offered","correct_events","data_preserved","pending_trajectory_exact",
          "resource_limits","jobs_completed","jobs_expected","deadlines_met","deadlines","file_bindings_correct","file_bindings_total")
    out={k:sum(r["execution"][k] for r in trials) for k in keys}
    out.update(n=len(trials),forward_passes=sum(r["generation"]["forward_passes"] for r in trials),
               construction_seconds=sum(r["generation"]["seconds"] for r in trials),complete=sum(r["generation"]["stopped"] for r in trials),
               slot_exact=sum(r["slot_exact"] for r in trials if r["slot_applicable"]),
               slot_applicable=sum(r["slot_applicable"] for r in trials),
               edge_exact=sum(r["edge_exact"] for r in trials),structure_exact=sum(r["structure_exact"] for r in trials))
    return out


def evaluate(model,arm,seed,coverage):
    bank,checks=learned_bank(model,arm)
    groups={};summaries={}
    for split in ("validation","test"):
        conditions=["primary"]
        if split=="test" and seed==42 and coverage=="full":
            if arm in FEEDBACK:conditions+=["masked","fault","fault_masked"]
            if arm in MEMORY:conditions+=["teacher_library","oracle_slot","oracle_edge","oracle_both","missing_object"]
        for condition in conditions:
            trials=[]
            for case in suite.cases(split):
                lib=bank if arm in MEMORY else None
                if condition=="teacher_library":lib=suite.reference_library()
                if condition=="missing_object":
                    # Always remove the same general image-read lesson, never a case-selected target.
                    lib={k:v for k,v in bank.items() if k!=3}
                world=suite.setup(case,lib);start=World.load(world.dump())
                ref=()
                if condition.startswith("oracle_"):
                    ref=tuple(map(tuple,suite.teacher(case,"memory",world=start)))
                with guard(arm):
                    gen=generate(model,case.prompt,world,arm,condition=condition,reference=ref)
                score=suite.verify(case,world)
                expected=suite.teacher(case,"memory" if arm in MEMORY else "inline",world=start)
                slots,edges,ops=operands(gen["packets"]);gs,ge,go=operands(expected)
                trials.append(dict(id=case.key,law=case.law,cohort=case.cohort,prompt=case.prompt,generation=gen,
                                   execution=score,slot_exact=slots==gs,slot_applicable=bool(gs),edge_exact=edges==ge,structure_exact=ops==go))
            key=split+"/"+condition; groups[key]=trials; summaries[key]=metrics(trials)
            print(key,summaries[key]["success"],"/",len(trials),flush=True)
    lib=bank if arm in MEMORY else None
    with guard(arm):
        demos=[suite.live(c,lambda p,w:generate(model,p,w,arm),lib) for c in suite.cases("demo")]
    return dict(arm=arm,seed=seed,coverage=coverage,bank=bank,helpers=checks,panels=groups,demos=demos),summaries
