"""G21 direct numerical inference. No search, teacher, text projection or VM call."""
import math
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from reflex.graph import _ROLES
from ..native_modality_v19 import learn as g19
from ..native_modality_v19.live import Scope
from ..native_modality_v18.learn import choose,shift,ARITY,LIMIT
from ..native_modality_v17.train.run import synchronize,digest,save

CHANNELS=64


class Controller(g19.Live):
    """Same pointer architecture across all arms, including the unused auxiliaries."""
    def __init__(self,width,alphabet):
        super().__init__(width,alphabet,'pointer',d=160)
        self.transition=nn.Linear(160,32)
        self.teacher=nn.Linear(160,64)
        self.feedback=nn.Sequential(nn.Linear(CHANNELS,160),nn.Tanh(),nn.Linear(160,160))
        self.register_buffer('active',torch.tensor([[j<len(roles) and roles[j]!='D'
                                for j in range(3)] for roles in _ROLES]))

    def condition(self,x,valid,obs):
        keys,mask,last=self.context(x,valid)
        if obs is not None:
            last=last+self.feedback(obs)
        return keys,mask,last

    def objective(self,features,tapes,mode,teacher=None,obs=None):
        rows,live,at,kind,effects=tapes
        logits,z,_=self.predict(self.condition(*features,obs),shift(rows))
        op=rows[...,0]
        loss=F.cross_entropy(logits[live],op[live])
        fields=self.fields_live(z,op,self.objects(z,rows),at,kind)
        ids=torch.searchsorted(self.alphabet,rows[...,1:4].contiguous())
        mask=self.active[op]&live.unsqueeze(-1)
        loss=loss+2*F.cross_entropy(fields[mask],ids[mask])
        if mode=='effect':
            loss=loss+0.25*F.cross_entropy(self.transition(z).flatten(0,1),effects.flatten(),ignore_index=-1)
        if mode=='align':
            mean=(z*live[...,None]).sum(1)/live.sum(1,keepdim=True)
            loss=loss+0.25*(1-F.cosine_similarity(self.teacher(mean),teacher)).mean()
        return loss


def allowed(previous):
    # Only local syntax. No traversal, helper or exit predicate is supplied.
    n=len(previous)
    table=torch.ones(n,29,dtype=torch.bool,device=previous.device)
    prev=previous[:,0,0]
    table[:,26:]=False
    for op in (0,22,23):
        table[:,op]=(prev==13)|(prev==14)|(prev==15)
    table[:,24]=(prev==23)|(prev==24)
    table[(prev==22)|(prev==29)|(prev==25)]=False
    table[prev==29,22]=True
    table[prev==22,23]=True
    for op in (25,14,15):
        table[prev==25,op]=True
    closed=(prev==13)|(prev==14)|(prev==15)
    table[closed]=False
    for op in (0,22,23):
        table[closed,op]=True
    return table


@torch.no_grad()
def emit(net,x,valid,sample=False,obs=None):
    start=synchronize()
    ctx=net.condition(x,valid,obs)
    n=len(x)
    scopes=[Scope() for _ in range(n)]
    out=[dict(actions=[],stopped=False,passes=0) for _ in range(n)]
    active=set(range(n))
    prev=torch.tensor([[[29,0,0,0,0,0]]]*n,device=x.device)
    bank=x.new_zeros(n,LIMIT+1,32)
    state=None
    for step in range(LIMIT+1):
        logits,z,state=net.predict(ctx,prev,step,state)
        op=choose(logits.masked_fill(~allowed(prev)[:,None,:],-1e9),sample)
        at=torch.tensor([[s.at] for s in scopes],device=x.device)
        kinds=torch.tensor([[s.kind] for s in scopes],device=x.device)
        rows=g19.materialize(net,z,op,bank,at,kinds,sample)[:,0].tolist()
        encoded=[]
        for i,raw in enumerate(rows):
            r=g19.trim(raw)
            encoded.append([r])
            if i not in active:
                continue
            item=out[i]
            item['passes']+=1
            code=r[0]
            if not code or step==LIMIT:
                item['stopped']=code==0
                active.remove(i)
                continue
            if _ROLES[code].startswith('D'):
                r[1]=scopes[i].size
            item['actions'].append(r)
            if any(not 0<=r[j]<32 for j,role in enumerate(_ROLES[code],1) if role in 'DSRVFL'):
                active.remove(i)
                continue
            scopes[i].append(r,step)
        if not active:
            break
        prev=torch.tensor(encoded,device=x.device)
        bank[:,step:step+1]=net.objects(z,prev)
    duration=(synchronize()-start)/n
    for rec in out:
        rec['seconds']=duration
    return out


def load(path,width,device):
    state=load_file(str(path))
    net=Controller(width,state['alphabet'].tolist())
    net.load_state_dict(state,strict=True)
    return net.to(device).eval()


def tensors(rows,device):
    return g19.tapes(rows,True,{r['id']:r['labels'] for r in rows},device)


def fit(rows,features,mode,steps,seed,path,teacher=None,obs=None,warm=None):
    x,mask=features
    torch.manual_seed(seed)
    vocab=sorted(set(range(-8,33))|{v for r in rows for a in r['actions'] for v in a[1:4]})
    net=Controller(x.size(-1),vocab).to(x.device) if warm is None else load(warm,x.size(-1),x.device)
    net.train()
    bank=tensors(rows,x.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0004)
    rng=torch.Generator(device=x.device).manual_seed(seed)
    losses=[]
    torch.cuda.reset_peak_memory_stats()
    start=synchronize()
    seen=set()
    path.parent.mkdir(parents=True,exist_ok=True)
    for step in range(1,steps+1):
        idx=torch.randint(len(rows),(24,),device=x.device,generator=rng)
        data=tuple(t[idx] for t in bank)
        opt.zero_grad(set_to_none=True)
        loss=net.objective((x[idx],mask[idx]),data,mode,teacher[idx] if teacher is not None else None,
                           obs[idx] if obs is not None else None)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step%100==0 or step==steps:
            losses.append([step,loss.item()])
        if step%250==0 or step==steps:
            tmp=path.with_suffix('.partial')
            save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(tmp))
            tmp.replace(path)
            print(path.name,step,losses[-1] if losses else [],flush=True)
    elapsed=synchronize()-start
    restored=load(path,x.size(-1),x.device)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in net.state_dict().items())
    return restored,dict(examples=len(rows),batch=24,steps=steps,seed=seed,mode=mode,loss=losses,
       parameters=sum(p.numel() for p in net.parameters()),seconds=elapsed,
       peak_bytes=torch.cuda.max_memory_allocated(),sha256=digest(path))
