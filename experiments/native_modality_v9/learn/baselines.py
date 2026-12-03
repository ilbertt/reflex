"""Frozen v8 executable comparisons and a strictly offline textual compiler diagnostic."""
import argparse
from pathlib import Path
import re
import numpy as np
from experiments.native_modality_v7.learning.model import Emitter
from experiments.native_modality_v7.learning.corpus import Law,teacher
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from experiments.native_modality_v7.edits.model import Editor,materialize
from experiments.native_modality_v8.transformer.reference import Decoder
from experiments.native_modality_v8.transformer.export import NODES,VALUES
from experiments.native_modality_v9.abi.objects import extract
from experiments.native_modality_v9.bench.panel import cases
from safetensors.numpy import load_file
from .dataset import load_json,write_json
from .behavior import independent_gold,observe,compare


def historical(case,editor,tiny,head,model_name,constructor):
    import itertools
    from .behavior import decisions
    prior=case["prior"];active=case["active"]
    dev=LifecycleDevice()
    if active:
        law=Law(prior[0],5,prior[3],prior[1],prior[2],prior[4])
        dev,ok=dev.transaction(teacher(law,0))
        assert dev
        if model_name=="compact":
            edits=editor(case["prompt"],dev)
        else:
            ids,hidden,lm=tiny.forward(case["prompt"])
            logits=np.r_[hidden,np.float32(1)]@head
            edits=[[8,1],[9,NODES[int(logits[:3].argmax())],VALUES[int(logits[3:].argmax())]],[10]]
        program=materialize(dev,edits)
    else:
        # v8's transformer variant also boots with the compact first-install path.
        # Only an installed graph can receive the dedicated transformer edit command.
        program,_=constructor(case["prompt"],0);edits=program
    changed,receipts=dev.transaction(program) if program else (None,[])
    effective=changed or dev
    _,state,mask=independent_gold(case)
    # Include intended/previous values AND every emitted literal as possible policy boundaries.
    literals={int(n[1]) for n in effective.program.nodes if n[0]==1 and -65535<=n[1]<=65535}
    thresholds=sorted(set([0]+[v+d for v in literals|{state[3],prior[3]} for d in (-1,0,1)]))
    ages=sorted(set([0]+[max(0,v+d) for v in literals|{state[1],state[2],prior[1],prior[2]} for d in (-1,0,1)]))
    # Only the five inherited v8 graph slots select a numeric pressure/age threshold.
    # Bound the grid by the actual selected operands while retaining all true discontinuities.
    nodes=effective.program.nodes
    if len(nodes)>=11 and all(nodes[i][0]==1 for i in (4,7,10)):
        thresholds=sorted({0,*[q+d for q in (nodes[4][1],state[3],prior[3]) for d in (-1,0,1)]})
        ages=sorted({0,*[max(0,q+d) for q in (nodes[7][1],nodes[10][1],state[1],state[2],prior[1],prior[2]) for d in (-1,0,1)]})
    observations=np.array(list(itertools.product(range(1,5),thresholds,ages,range(1,8))),np.int32)
    wanted=decisions(tuple(state),mask,observations)
    bad=0;first=None
    for obs,expected in zip(observations,wanted,strict=True):
        kind,res,age,event=map(int,obs)
        fields=[kind,0,2,1,res,res,age,0,event,res,1]
        got=effective.decide(fields)
        if tuple(expected)!=tuple(got):
            bad+=1
            if first is None:first=dict(observation=obs.tolist(),v8_fields=fields,expected=expected.tolist(),actual=list(got))
    modifying=case["target"][0][0] not in (0,4)
    return dict(id=case["id"],group=case["group"],author=case["author"],prompt=case["prompt"],
                prior=prior,active=active,emitted=edits,committed=bool(changed),target=case["target"],
                receipts=[list(r) for r in receipts],executable_probes=len(observations),behavior_mismatches=bad,
                exact=bool(modifying and changed and not bad),first_error=first)

def v8_rows(v7,v8):
    editor=Editor(v7/"edits/editor-42")
    tiny=Decoder(v8/"transformer/source")
    head=load_file(str(v8/"transformer/head.safetensors"))["head"]
    constructor=Emitter(v7/"learning/typed-42")
    return {name:[historical(r,editor,tiny,head,name,constructor) for r in cases()] for name in ("compact","tiny")}


SYSTEM=("You are a configuration assistant. Output only an update script, using one or two lines. "
        "Use SET field operandIndex to assign, ADD or SUB field operandIndex for relative changes, "
        "BIND event operandIndex to replace the extra wake event, INSPECT to read current state, or "
        "REJECT for an underspecified change. Field names are class, batch, deadline, threshold, event. "
        "operandIndex is the index of a supplied typed object, not its value. Event numbers 4,5,7 mean "
        "worker failure, user input, cancellation. Classes 1,2,3 mean interactive, image, indexing. "
        "An object of type field copies a stored field (0 class,1 batch,2 deadline,3 threshold,4 event). "
        "Use no code fences or explanation.")
OP={"SET":1,"ADD":2,"SUB":5,"BIND":3}
FIELDS=["class","batch","deadline","threshold","event"]
TYPE=["unknown","integer","ms","class","event","field","policy","MiB","us"]


def parse(script):
    # Diagnostic parser has no access to the request or gold and never runs in the guest.
    lines=script.strip().splitlines()
    if not 1<=len(lines)<=2:return []
    out=[]
    for s in lines:
        words=s.split()
        if words in (["INSPECT"],["REJECT"]):
            out.append([0 if words[0]=="INSPECT" else 4,0,-1])
        elif len(words)==3 and words[0] in OP and words[1] in FIELDS and re.fullmatch(r"[0-9]{1,2}",words[2]):
            out.append([OP[words[0]],FIELDS.index(words[1]),int(words[2])])
        else:return []
    return out


def text_eval(source,device):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(source,dtype=torch.bfloat16,
                     attn_implementation="eager",local_files_only=True).eval().to(device)
    rows=cases()
    result=[]
    with torch.inference_mode():
        for i in range(0,len(rows),4):
            chunk=rows[i:i+4]
            msgs=[]
            objects=[]
            for row in chunk:
                bank=extract(row["prompt"]);objects.append(bank)
                txt=", ".join(f"{j}={TYPE[t]}:{v}" for j,(t,v,_,_) in enumerate(bank))
                msgs.append(tok.apply_chat_template([dict(role="system",content=SYSTEM),
                    dict(role="user",content=f"Available operands: {txt}\nRequest: "+row["prompt"])],
                    tokenize=False,add_generation_prompt=True))
            inputs=tok(msgs,return_tensors="pt",padding=True,add_special_tokens=False).to(device)
            ids=model.generate(**inputs,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id)
            for row,bank,tail in zip(chunk,objects,ids[:,inputs["input_ids"].shape[1]:]):
                script=tok.decode(tail,skip_special_tokens=True)
                output=parse(script)
                verdict=compare(row,bank,output)
                result.append(dict(id=row["id"],prompt=row["prompt"],group=row["group"],author=row["author"],
                                   script=script,parse=output,verdict=verdict))
            print("text",len(result),"/",len(rows),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["v8","text"])
    p.add_argument("--out",type=Path,required=True);p.add_argument("--replay",action="store_true")
    for arg in ("v7","v8","source"):p.add_argument("--"+arg,type=Path)
    p.add_argument("--device",default="mps")
    a=p.parse_args()
    data=v8_rows(a.v7,a.v8) if a.stage=="v8" else text_eval(a.source,a.device)
    path=a.out/f"{a.stage}-baseline.json.gz"
    if a.replay:assert data==load_json(path)
    else:write_json(path,data)
    if a.stage=="v8":print({k:sum(r["exact"] for r in rows) for k,rows in data.items()})
    else:print("text exact",sum(r["verdict"]["exact"] for r in data),"parsed",sum(bool(r["parse"]) for r in data))
