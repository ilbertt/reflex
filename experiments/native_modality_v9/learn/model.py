"""Small action/pointer heads over actual causal LM activations and optional last-FFN update."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

P=96
S=64
R=4
C=48
H=96
Q=48
OP=7
FIELDS=5
META=22
STATE=11
ROWS=2


def idx(width,count):
    return ((2*np.arange(count)+1)*width//(2*count)).astype(np.int64)


def candidate_features(objects,ends):
    ends=np.asarray(ends)
    rows=[]
    for typ,val,start,end in objects:
        explicit=int(start>=0 and end>start)
        token=int(np.searchsorted(ends,end,side="left")) if explicit else 0
        token=min(token,len(ends)-1)
        next_token=min(token+2,len(ends)-1)
        feats=np.zeros(META,np.float32)
        if 1<=typ<=8:feats[typ-1]=1
        if typ in (3,4,5,6) and 0<=val<=7:feats[8+val]=1
        feats[16:]=[explicit,token/max(1,len(ends)-1) if explicit else 0,
                    int(val<0),int(val==0),int(typ in (1,2,7,8)),1]
        rows.append((token,next_token,feats))
    return rows


def state_features(prior,feedback):
    x=np.zeros(STATE,np.float32)
    if feedback:
        for i,v in enumerate(prior): x[i]=v/(abs(v)+[1,30,100,20,3][i])
        if 1<=prior[0]<=3:x[4+prior[0]]=1
    x[8]=int(feedback==1);x[9]=int(feedback<0);x[10]=1
    return x


def collapse(data,gain,eps):
    hidden=np.asarray(data["hidden"],np.float32)
    pre=np.asarray(data["prenorm"],np.float32)
    ffn=np.asarray(data["ffn"],np.float32)
    dim=hidden.shape[-1]
    inds=idx(dim,P)
    return dict(raw=hidden[:,inds],pre=pre[:,inds],ffn=ffn[:,idx(ffn.shape[-1],S)],
                energy=(pre**2).mean(-1)+eps,ends=data["ends"],
                gain=np.asarray(gain)[inds],dim=dim)


class Head(nn.Module):
    def __init__(self,literal_count,mode,dim,gain):
        super().__init__()
        self.mode=mode;self.dim=dim
        self.register_buffer("gain",torch.as_tensor(gain).float())
        self.wa=nn.Parameter(torch.randn(S,R)*.02)
        self.wb=nn.Parameter(torch.zeros(R,P))
        self.context=nn.Linear(3*P+STATE,H)
        self.operation=nn.Linear(H,ROWS*OP)
        self.field=nn.Linear(H,ROWS*FIELDS)
        self.key=nn.Linear(2*P+META,Q)
        self.query=nn.Linear(H,ROWS*Q)
        self.literal=nn.Linear(H,ROWS*literal_count)
        self.literal_count=literal_count

    def forward(self,b):
        x=b["raw"]
        if self.mode=="lora":
            delta=(b["ffn"]@self.wa)@self.wb
            mean=b["energy"]+(delta*(2*b["pre"]+delta)).sum(-1)/self.dim
            x=(b["pre"]+delta)*self.gain*torch.rsqrt(mean.clamp_min(1.e-10))[...,None]
        # Bound each observed coordinate independently; no vocabulary or intent rules.
        x=x/(1+x.abs())
        mask=b["live"]
        final=x[torch.arange(len(x),device=x.device),mask.sum(1)-1]
        mean=(x*mask[...,None]).sum(1)/mask.sum(1)[:,None]
        mx=x.masked_fill(~mask[...,None],-2).amax(1)
        h=F.relu(self.context(torch.cat([final,mean,mx,b["state"]],1)))
        op=self.operation(h).reshape(-1,ROWS,OP)
        field=self.field(h).reshape(-1,ROWS,FIELDS)
        gather=lambda col:x.gather(1,b[col][...,None].expand(-1,-1,P))
        e=b["meta"][:,:,16:17]
        k=F.relu(self.key(torch.cat([e*gather("at"),e*gather("after"),b["meta"]],-1)))
        q=self.query(h).reshape(-1,ROWS,Q)
        ptr=(q@k.transpose(1,2))/(Q**.5)
        ptr=ptr.masked_fill(~b["available"][:,None,:],-10000)
        literal=self.literal(h).reshape(-1,ROWS,self.literal_count)
        return op,field,ptr,literal


def train_loss(model,b):
    op,field,ptr,lit=model(b)
    loss=F.cross_entropy(op.flatten(0,1),b["op"].flatten())
    used=b["field"]>=0
    if used.any():
        loss+=F.cross_entropy(field[used],b["field"][used])
    if model.mode=="closed":
        valid=b["label"]>=0
        if valid.any():loss+=F.cross_entropy(lit[valid],b["label"][valid])
    else:
        valid=b["positive"].any(-1)
        if valid.any():
            scores=ptr[valid];good=b["positive"][valid]
            loss+=(torch.logsumexp(scores,-1)-torch.logsumexp(scores.masked_fill(~good,-10000),-1)).mean()
    return loss
