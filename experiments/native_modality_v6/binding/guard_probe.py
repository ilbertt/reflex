"""Zero-shot use of a trained explicit-reference role head to select a third condition object."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from safetensors.torch import load_file
from experiments.native_modality_v3.binding.runtime import Field,expose
from experiments.native_modality_v4.controller_codec import hash_index
from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.device import World
from experiments.native_modality_v5.event_abi import A,Op,T,OK
from .device import BIND,BindingDevice
from .exact import Selector
from .study import SEEDS

def mk():
    w=World(dict(files=[dict(id=10,kind=1,group=1,version=1,parent=1,name="inbox",data=b"z",width=1,height=1)]))
    for slot,priority in ((20,0),(21,1)):
        suite.apply(w,[(A.BEGIN,T.EVENT,T.VOID),(A.ADD,Op.EVENT_FIELD,3),(A.ADD,Op.CONST,priority),
                     (A.ADD,Op.ENQUEUE,1,0,2),(A.SAVE,slot,0)])
    for slot,maximum in ((30,25),(31,75)):
        suite.apply(w,[(A.BEGIN,T.EVENT,T.BOOL),(A.ADD,Op.RESOURCE,1),(A.ADD,Op.CONST,maximum),
                     (A.ADD,Op.LE,1,2),(A.SAVE,slot,0)])
    return w

def run(root):
    templates=(
        "Use event E rather than event X, handler H rather than handler Y, and condition C rather than condition Z.",
        "Ignore condition Z, event X and handler Y. Register handler H for event E under condition C.",
        "Event E is the one I want, not X. Use condition C, not Z. Choose handler H, not Y.",
        "Leave handler Y, condition Z and event X alone. Bind event E to handler H if condition C holds.",
    )
    out={}
    for seed in SEEDS:
        model=Selector().eval();model.load_state_dict(load_file(str(root/str(seed)/"adapter.safetensors")))
        rows=[]
        for i in range(32):
            rng=random.Random(i+9017);w=mk();base=90000000+i*2048
            empty=BindingDevice(w,"Observe.",i,handle_base=base)
            event,other=rng.sample(range(1,8),2);target,other_h=rng.sample((20,21),2);guard,other_g=rng.sample((30,31),2)
            value=dict(E=empty.event_ids[event-1],X=empty.event_ids[other-1],H=empty.handler_ids[target],Y=empty.handler_ids[other_h],
                       C=empty.handler_ids[guard],Z=empty.handler_ids[other_g])
            import re
            prompt=re.sub(r"\b[EXHYCZ]\b",lambda m:str(value[m[0]]),templates[i%4])
            parsed=expose(prompt,[Field("worker",0)])
            numbers=[n.value for n in parsed.values];pos=torch.tensor([[n.token for n in parsed.values]])
            words=torch.zeros((1,72),dtype=torch.long)
            words[0,:len(parsed.words)]=torch.tensor([hash_index(t)%2047+1 for t in parsed.words])
            event_rows,object_rows,_=empty.catalog()
            groups=({r[0] for r in event_rows if r[4]},
                    {r[0] for r in object_rows if (r[3],r[4])==(T.EVENT,T.VOID)},
                    {r[0] for r in object_rows if (r[3],r[4])==(T.EVENT,T.BOOL)})
            masks=[torch.tensor([n in vals for n in numbers]) for vals in groups]
            with torch.inference_mode():
                # Role choice is learned, including which of two compatible predicates to use.
                # Reuse the handler occurrence head once with the live predicate signature mask.
                picks=model(words,pos,torch.stack(masks[:2])[None]).argmax(-1)[0].tolist()
                pred=int(model(words,pos,torch.stack((masks[0],masks[2]))[None]).argmax(-1)[0,1])
            action=[BIND,numbers[picks[0]],numbers[picks[1]],1,numbers[pred],1,90,0]
            dev=BindingDevice(w,prompt,i,handle_base=base)
            rc=[list(dev.step(p)) for p in ([int(A.TX_BEGIN)],action,[int(A.TX_COMMIT)])]
            observed=[]
            for j,load in enumerate((0,50,100)):
                observed.append(list(w.deliver((event,j+1,10,0,load,4,0))))
            jobs=w.snapshot()["jobs"]
            wanted=1 if guard==30 else 2
            qualified=len(jobs)==wanted and all(j["priority"]==target-20 for j in jobs)
            rows.append(dict(case=i,prompt=prompt,packet=action,receipts=rc,events=observed,expected=[value[t] for t in "EHC"],
                             selected=[action[k] for k in (1,2,4)],functional=qualified,expected_jobs=wanted,observed_jobs=len(jobs)))
        out[str(seed)]=dict(n=len(rows),functional=sum(x["functional"] for x in rows),exact=sum(x["selected"]==x["expected"] for x in rows),rows=rows)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--metrics",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);a.metrics.write_text(json.dumps(run(a.out),sort_keys=True,indent=2)+"\n")
