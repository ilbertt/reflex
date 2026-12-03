"""A learned numerical wrapper constructor with a pointer over discovered executable objects."""
import hashlib
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from .. import suite
from ..event_abi import A,Op,T
from ..model_codec import request_features,parse_catalog
from .library import features,world_for,FEATURES

STEPS,WIDTH,VOCAB=14,4,260
PAD,STOP,EMPTY=0,1,2


class Constructor(nn.Module):
    def __init__(self):
        super().__init__()
        self.language=nn.Linear(1024,96)
        self.position=nn.Embedding(STEPS,96)
        self.revision=nn.Linear(2,96,bias=False)
        self.hidden=nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Linear(128,96),nn.GELU())
        self.fields=nn.Linear(96,WIDTH*VOCAB)
        self.key=nn.Sequential(nn.Linear(FEATURES,96),nn.GELU(),nn.Linear(96,64))
        self.query=nn.Linear(96,64)
    def forward(self,prompt,revision,bank):
        h=self.language(prompt)+self.revision(revision)
        h=self.hidden(h[:,None,:]+self.position.weight[None,:,:])
        fields=self.fields(h).reshape(-1,STEPS,WIDTH,VOCAB)
        pointers=torch.einsum("bpd,bnd->bpn",self.query(h),self.key(bank))
        return fields,pointers.masked_fill(~bank.any(-1)[:,None,:],-1e4)


def wrapper(events,loc,versions):
    packets=[(A.DISCOVER,),(A.TX_BEGIN,)]
    for i,(event,key) in enumerate(sorted((int(k),v) for k,v in events.items())):
        slot=231+i;rev=versions.get(slot,0)
        packets.extend([(A.BEGIN,T.EVENT,T.VOID),(A.ADD,Op.CALL,loc[key],0),
                        (A.SAVE,slot,rev),(A.REGISTER,event,slot,rev+1)])
    return packets+[(A.TX_COMMIT,)]


def training(bank,typed):
    rows=[]
    for c in suite.cases("train"):
        donor=bank["donors"].get(c.law)
        if not donor:continue
        w,slots=world_for(c,bank["objects"])
        # Train revision 0 on fresh requests and revision 1 on preference-change requests.
        # Prior wrappers are constructed only when a verified training donor exists for that earlier law.
        if c.prior:
            prior=bank["donors"].get(c.prior.key)
            if not prior:continue
            suite.apply(w,wrapper(prior["registered"],slots,w.snapshot()["revisions"]))
        versions=w.snapshot()["revisions"]
        packets=wrapper(donor["registered"],slots,versions)
        choices,matrix=features(w.catalog(),typed)
        target=np.zeros((STEPS,WIDTH),np.int64);ptr=np.full(STEPS,-100,np.int64)
        for i,p in enumerate(packets):
            target[i,:]=[int(x)+3 for x in p]+[EMPTY]*(WIDTH-len(p))
            if p[:2]==(A.ADD,Op.CALL):
                ptr[i]=choices.index(p[2]);target[i,2]=PAD
        target[len(packets)]=[STOP,EMPTY,EMPTY,EMPTY]
        suite.apply(w,packets)
        if not suite.verify(c,w)["success"]:continue  # reject a donor failing this distinct training layout
        rows.append((request_features(c.prompt),np.array([versions.get(i,0) for i in (231,232)],np.float32),
                     matrix,target,ptr))
    if not rows:return None
    return tuple(np.stack(column) for column in zip(*rows,strict=True))


def sync(device):
    if torch.device(device).type=="cuda":torch.cuda.synchronize(device)


def fit(memory,typed,seed,device,path):
    torch.manual_seed(seed)
    data=training(memory,typed)
    if data is None:return None,dict(train_cases=0,reason="no verified donor supervision")
    vals=[torch.as_tensor(x,device=device) for x in data]
    model=Constructor().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    rng=np.random.default_rng(seed)
    if torch.device(device).type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    sync(device);start=time.perf_counter();trace=[]
    for i in range(600):
        idx=rng.integers(len(vals[0]),size=24)
        prompt,revision,bank,target,ptr=[x[idx] for x in vals]
        hs,ps=model(prompt,revision,bank)
        loss=F.cross_entropy(hs.flatten(0,2),target.flatten(),ignore_index=PAD)+F.cross_entropy(ps.flatten(0,1),ptr.flatten(),ignore_index=-100)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if i in (0,199,399,599):trace.append([i+1,loss.item()])
    sync(device);secs=time.perf_counter()-start
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(path))
    measured=dict(train_cases=len(vals[0]),steps=600,seconds=secs,curves=trace,targets_per_second=600*24*12/secs,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.device(device).type=="cuda" else None,
                  parameters=sum(p.numel() for p in model.parameters()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return model.eval(),measured


@torch.inference_mode()
def emit(model,prompt,w,typed):
    device=next(model.parameters()).device
    words=torch.as_tensor(request_features(prompt)[None],device=device)
    slots=[];mat=np.zeros((1,FEATURES),np.float32);revs=[0,0]
    calls=0
    def predict():
        nonlocal calls
        hs,ps=model(words,torch.tensor([revs],device=device,dtype=torch.float32),torch.tensor(mat[None],device=device))
        calls+=1
        return hs[0].argmax(-1).cpu().tolist(),ps[0].argmax(-1).cpu().tolist()
    sync(device);start=time.perf_counter()
    fs,idx=predict()
    rec=dict(packets=[],receipts=[],selected=[],stopped=False,before=hashlib.sha256(w.dump()).hexdigest())
    for i,ids in enumerate(fs):
        # A discovery response may refresh the indexed logits between successive packets.
        ids=fs[i]
        if ids[0]==STOP:rec["stopped"]=True;break
        if ids[:2]==[int(A.ADD)+3,int(Op.CALL)+3] and slots:
            actual=slots[idx[i]];rec["selected"].append(actual);ids[2]=actual+3
        row=[]
        for x in ids:
            if x==EMPTY:break
            if x<3:row=[];break
            row.append(int(x)-3)
        if not row:break
        reply=list(w.step(row));rec["packets"].append(row);rec["receipts"].append(reply)
        if row==[A.DISCOVER] and reply[0]==0:
            exposed=parse_catalog(reply)
            slots,mat=features(exposed,typed)
            if not len(slots):mat=np.zeros((1,FEATURES),np.float32)
            versions={r[0]:r[1] for r in exposed}
            revs=[versions.get(x,0) for x in (231,232)]
            fs,idx=predict()
    sync(device)
    rec.update(passes=calls,seconds=time.perf_counter()-start,after=hashlib.sha256(w.dump()).hexdigest())
    return rec
