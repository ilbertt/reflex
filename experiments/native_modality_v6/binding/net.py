"""Matched v5 backbone. Independent role attention and numeric candidate keys are optional channels."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.native_modality_v5 import graph_study as g
from experiments.native_modality_v5.event_abi import A, Op
from experiments.native_modality_v4.controller_codec import numeric_features
from .device import MAX_EVENTS,MAX_HANDLERS,MAX_LITERALS

D=48
POS=144
ROLES=3
REF=g.VOCAB-1
MODES=("joint","separate","typed")

def arrays(catalog):
    events,handlers,literals=catalog
    def alloc(n):return np.zeros((n,D),np.float32)
    e,h,v=alloc(MAX_EVENTS),alloc(MAX_HANDLERS),alloc(MAX_LITERALS)
    for i,(_,kind,source,payload,allowed) in enumerate(events):
        e[i,kind]=1;e[i,9+source]=1;e[i,15+payload]=1;e[i,24+allowed]=1
    for i,(_,slot,revision,inp,out,*rest) in enumerate(handlers):
        h[i,inp]=1;h[i,8+out]=1;h[i,16]=revision/8
        h[i,17:]=numeric_features(tuple(rest),D-17)
    for i,(_,value,pos,*context) in enumerate(literals):
        v[i,0]=1;v[i,1]=min(2,max(-2,value/100));v[i,2]=pos/128
        v[i,3:]=numeric_features(tuple(context),D-3)
    return e,h,v

def target(program,layout,catalog,typed):
    regs=[p for p in program if p[0]==A.REGISTER]
    body=[p for p in program if p[0]!=A.REGISTER]
    y=g.labels(body,layout,False)
    # No registration loss on old output slots. Every comparison uses the same new 3-slot tail.
    offset=0
    for group,n in layout:
        if group[0]==2:y[offset:offset+n]=-100
        offset+=n
    result=np.full((160,g.WIDTH),-100,np.int64);result[:len(y)]=y
    ep=np.full(ROLES,-100,np.int64);hp=ep.copy();vp=np.full(160,-100,np.int64)
    events,handlers,literals=catalog
    for j,p in enumerate(regs):
        result[POS+j]=[*(int(x)+2 for x in p),0]
        if typed:
            ep[j]=next(i for i,row in enumerate(events) if row[1]==p[1] and row[4])
            hp[j]=next(i for i,row in enumerate(handlers) if row[1]==p[2])
    result[POS+len(regs)]=[g.STOP,0,0,0,0]
    if typed:
        for i,row in enumerate(result[:POS]):
            if tuple(row[:2])!=(A.ADD+2,Op.CONST+2):continue
            val=row[2]-2
            matches=[j for j,r in enumerate(literals) if r[1]==val]
            if len(matches)==1:
                vp[i]=matches[0]
                row[2]=REF
    return result,ep,hp,vp

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=g.GraphModel(160)
        dim=g.HIDDEN
        self.role=nn.Parameter(torch.randn(ROLES,2,dim)*.1)
        self.position=nn.Embedding(72,dim)
        self.roles=nn.Sequential(nn.Linear(dim*2,dim),nn.GELU(),nn.Linear(dim,dim))
        self.verb=nn.Linear(dim,g.VOCAB)
        self.event=nn.Linear(dim,g.VOCAB)
        self.handler=nn.Linear(dim,g.VOCAB)
        self.revision=nn.Linear(dim,g.VOCAB)
        self.keys=nn.ModuleList(nn.Sequential(nn.Linear(D,dim),nn.GELU(),nn.Linear(dim,dim)) for _ in range(3))
    def forward(self,summary,terms,e,h,v,mode):
        base=self.base
        token=base.term(terms)
        t=token+base.window(token.transpose(1,2)).transpose(1,2)
        q=base.query.weight[None]+base.sent(summary)[:,None]
        def attend(query,values):
            weights=torch.einsum("bpd,btd->bpt",query,values)/8
            return weights.masked_fill(~terms.any(-1)[:,None],-1.e4).softmax(-1)@values
        hidden=base.mix(torch.cat((q,attend(q,t)),dim=-1))
        logits=base.fields(hidden).reshape(*hidden.shape[:2],g.WIDTH,g.VOCAB)
        qr=self.role.flatten(0,1)[None]+base.sent(summary)[:,None]
        terms2=t+self.position.weight[None]*.1
        role=self.roles(torch.cat((qr,attend(qr,terms2)),dim=-1)).reshape(-1,ROLES,2,g.HIDDEN)
        if mode!="joint":
            # Event and handler streams are separately supervised, with one full-prompt encoder.
            b=logits[:,POS:POS+ROLES].clone()
            b[:,:,0]=self.verb(role[:,:,0]);b[:,:,1]=self.event(role[:,:,0])
            b[:,:,2]=self.handler(role[:,:,1]);b[:,:,3]=self.revision(role[:,:,1])
            logits=torch.cat((logits[:,:POS],b,logits[:,POS+ROLES:]),1)
        def pointers(query,table,net):
            return torch.einsum("bpd,bsd->bps",query,net(table)).masked_fill(~table.any(-1)[:,None],-1.e4)
        return logits,pointers(role[:,:,0],e,self.keys[0]),pointers(role[:,:,1],h,self.keys[1]),pointers(hidden,v,self.keys[2])

def loss(out,labels,mode):
    logits,*ptr=out
    y,ep,hp,vp=labels
    if mode=="typed":
        y=y.clone()
        y[:,POS:POS+ROLES,1].masked_fill_(ep>=0,-100)
        y[:,POS:POS+ROLES,2].masked_fill_(hp>=0,-100)
    main=F.cross_entropy(logits.reshape(-1,g.VOCAB),y.reshape(-1),ignore_index=-100)
    # Equal weight for the registration decision per arm; body length does not dilute event loss.
    bind=F.cross_entropy(logits[:,POS:POS+ROLES,:4].reshape(-1,g.VOCAB),y[:,POS:POS+ROLES,:4].reshape(-1),ignore_index=-100)
    if mode=="typed":
        for prediction,gold in zip(ptr,(ep,hp,vp)):
            valid=gold>=0
            if valid.any():bind=bind+F.cross_entropy(prediction[valid],gold[valid])
    return main+bind
