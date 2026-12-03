"""Role selection over new, explicitly named event and executable references."""
import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from experiments.native_modality_v3.binding.runtime import Field,expose
from experiments.native_modality_v4.controller_codec import hash_index
from experiments.native_modality_v5.device import World
from experiments.native_modality_v5.event_abi import A,Op,T
from .device import BindingDevice,BIND
from .study import save,read,sync

KNOWN=(
    "For event ACTIVE invoke handler TARGET, leaving event OTHER and handler SPARE alone.",
    "Use handler TARGET on event ACTIVE. Ignore handler SPARE and event OTHER.",
    "Instead of event OTHER and handler SPARE, connect event ACTIVE to handler TARGET.",
    "Ignore handler SPARE. Event ACTIVE should call handler TARGET, not event OTHER.",
    "The event I mean is ACTIVE, not OTHER; the handler I want is TARGET, not SPARE.",
    "Event OTHER is just a distraction. Use event ACTIVE and handler TARGET; disregard handler SPARE.",
    "Handler SPARE and event OTHER are alternatives. Register handler TARGET for event ACTIVE.",
    "Prefer event ACTIVE over event OTHER, and handler TARGET over handler SPARE.",
    "Skip event OTHER and take event ACTIVE. Skip handler SPARE and take handler TARGET.",
    "For handler TARGET use event ACTIVE rather than event OTHER or handler SPARE.",
    "Event ACTIVE needs handler TARGET. Leave handler SPARE unused, along with event OTHER.",
    "Choose handler TARGET, not handler SPARE. It should receive event ACTIVE instead of event OTHER.",
)
def fixture():
    w=World({})
    for slot,field in ((20,1),(21,2)):
        for p in ((A.BEGIN,T.EVENT,T.VOID),(A.ADD,Op.EVENT_FIELD,field),(A.SAVE,slot,0)):assert not w.step(p)[0]
    return w

@dataclass
class Sample:
    prompt:str
    seed:int
    base:int
    token:np.ndarray
    positions:np.ndarray
    mask:np.ndarray
    labels:np.ndarray
    refs:list
    gold:list
    expected:list

def sample(j,phrase):
    rng=random.Random(30131+j);base=j*2048
    # Observe all handles before choosing a benchmark target. Target selection belongs only to fixture generation.
    w=fixture();scope=BindingDevice(w,"List available references.",j,handle_base=base)
    e,other=rng.sample(range(1,8),2);want,spare=rng.sample((20,21),2)
    chosen=[scope.event_ids[e-1],scope.handler_ids[want]]
    prompt=phrase
    for placeholder,value in zip(("ACTIVE","TARGET","OTHER","SPARE"),(*chosen,scope.event_ids[other-1],scope.handler_ids[spare])):
        if prompt.count(placeholder)!=1:raise ValueError((phrase,placeholder))
        prompt=prompt.replace(placeholder,str(value))
    refs=expose(prompt,[Field("worker",0)])
    if len(refs.values)!=4 or len(refs.words)>72:raise ValueError(prompt)
    token=np.zeros(72,dtype=np.int64)
    token[:len(refs.words)]=[hash_index(t)%2047+1 for t in refs.words]
    numbers=[r.value for r in refs.values]
    mask=np.array([[n in scope.event_ids for n in numbers],[n in scope.handler_ids for n in numbers]])
    return Sample(prompt,j,base,token,np.array([n.token for n in refs.values]),mask,
                np.array([numbers.index(v) for v in chosen]),numbers,chosen,[e,want,1])

def cases():
    unseen=[x.split(". ",1)[1] for x in Path(__file__).with_name("exact_wording.txt").read_text().splitlines() if x.strip()]
    assert len(unseen)==6
    return dict(train=[sample(i,KNOWN[i%12]) for i in range(768)],new_values=[sample(10000+i,KNOWN[i%12]) for i in range(132)],
                independent=[sample(20000+i,unseen[i%6]) for i in range(24)])

class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Embedding(2048,24,padding_idx=0)
        self.context=nn.GRU(24,32,batch_first=True,bidirectional=True)
        self.roles=nn.Linear(64,2)
    def forward(self,tokens,pos,mask):
        h,_=self.context(self.words(tokens))
        scores=self.roles(h.gather(1,pos[:,:,None].expand(-1,-1,h.shape[-1]))).transpose(1,2)
        return scores.masked_fill(~mask,-1.e4)

def batch(ex,device):
    return [torch.as_tensor(np.stack([getattr(s,n) for s in ex]),device=device) for n in ("token","positions","mask","labels")]

def run(out,device,replay):
    corpus=cases();out.mkdir(parents=True,exist_ok=True)
    for seed in (42,91,137):
        folder=out/str(seed);folder.mkdir(exist_ok=True)
        torch.manual_seed(seed);m=Selector().to(device)
        if replay:
            m.load_state_dict(load_file(str(folder/"adapter.safetensors")))
        else:
            x,pos,mask,y=batch(corpus["train"],device);opt=torch.optim.AdamW(m.parameters(),lr=.004)
            rng=np.random.default_rng(seed);sync(device);before=time.perf_counter()
            for step in range(400):
                ids=rng.integers(len(x),size=32)
                score=m(x[ids],pos[ids],mask[ids])
                loss=F.cross_entropy(score.reshape(-1,4),y[ids].flatten())
                opt.zero_grad();loss.backward();opt.step()
            sync(device)
            save(folder/"fit.json",dict(seed=seed,steps=400,batch=32,parameters=sum(p.numel() for p in m.parameters()),
                                       seconds=time.perf_counter()-before))
            save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(folder/"adapter.safetensors"))
        m.eval();records=[];summary={}
        with torch.inference_mode():
            for split,rows in corpus.items():
                if split=="train":continue
                x,pos,mask,_=batch(rows,device)
                selection=m(x,pos,mask).argmax(-1).tolist();correct=0
                for r,indices in zip(rows,selection,strict=True):
                    picked=[r.refs[k] for k in indices]
                    w=fixture();scope=BindingDevice(w,r.prompt,r.seed,handle_base=r.base)
                    packet=[BIND,*picked,1];reply=scope.step(packet)
                    tape=[list(w.deliver((kind,kind,0,0,10,64,0))) for kind in range(1,8)]
                    event,slot,revision=r.expected
                    functional=reply[0]==0 and all(rc[0]==0 and rc[2]==(slot if k==event else 0) for k,rc in enumerate(tape,1))
                    correct+=functional
                    records.append(dict(split=split,seed=r.seed,prompt=r.prompt,mentions=r.refs,selection=indices,packet=packet,
                                expected_packet=[BIND,*r.gold,1],receipt=list(reply),events=tape,passed=functional))
                summary[split]=dict(n=len(rows),passed=correct)
        if replay:
            assert records==read(folder/"records.json.gz") and summary==read(folder/"summary.json")
        else:save(folder/"records.json.gz",records);save(folder/"summary.json",summary)
        print(seed,summary,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cuda")
    p.add_argument("--replay",action="store_true");a=p.parse_args();torch.set_num_threads(1);run(a.out,a.device,a.replay)
