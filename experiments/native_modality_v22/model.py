"""Trainable numerical modality in the final two Qwen transformer blocks."""
from math import sqrt
import torch
from torch import nn
from torch.nn import functional as F
from reflex.graph import _ROLES
from ..native_modality_v17.train.decoder import Delta
from ..native_modality_v21.controller import allowed
from .representation import LIMIT,VOCAB,Builder,active,encode

NAMES=('stop','input','length','state','save','constant','add','subtract','multiply',
       'less than','equal','copy','call','return','jump','if zero','allocate','free',
       'load','store','divide','remainder','function','block','parameter','argument','begin')
START=26
OFFSET=-min(VOCAB)
DEPTH=2
CONTROL=(0,13,14,15,22,23,24,25)


def attach(base,rank=8):
    for layer in base.model.layers[-DEPTH:]:
        for parent,fields in ((layer.self_attn,['q_proj','v_proj','o_proj']),(layer.mlp,['down_proj'])):
            for field in fields:
                old=getattr(parent,field)
                if isinstance(old,Delta):
                    raise ValueError('already adapted')
                setattr(parent,field,Delta(old,rank).to(old.weight.device))


def detach(base):
    for layer in base.model.layers[-DEPTH:]:
        for mod in (layer.self_attn,layer.mlp):
            for name,child in list(mod.named_children()):
                if isinstance(child,Delta):
                    setattr(mod,name,child.base)


def finish(base,x,mask):
    pos=(mask.long().cumsum(1)-1).clamp_min(0)
    rotary=base.model.rotary_emb(x,pos)
    width=x.size(1)
    ok=torch.ones((width,width),device=x.device,dtype=torch.bool).tril()[None,None]&mask[:,None,None,:]
    bias=torch.zeros(ok.shape,device=x.device,dtype=x.dtype).masked_fill(~ok,torch.finfo(x.dtype).min)
    for layer in base.model.layers[-DEPTH:]:
        x=layer(x,position_ids=pos,attention_mask=bias,position_embeddings=rotary,
                use_cache=False,output_attentions=False)[0]
    return base.model.norm(x)


@torch.no_grad()
def prefix(base,tok,texts,batch=12):
    """Cache only pre-adaptation states. No numerical action uses the tokenizer."""
    from ..native_modality_v17.train.run import tensors
    result=[]
    captured=[]
    hook=base.model.layers[-DEPTH].register_forward_pre_hook(lambda m,a:captured.append(a[0]))
    try:
        for j in range(0,len(texts),batch):
            seqs=[t if isinstance(t,list) else tok.encode(t,add_special_tokens=False) for t in texts[j:j+batch]]
            ids,m=tensors(seqs,tok)
            base.model(input_ids=ids,attention_mask=m.long(),use_cache=False)
            h=captured.pop()
            result.extend(h[i,:len(t)].detach().clone() for i,t in enumerate(seqs))
    finally:
        hook.remove()
    return result


def pad(states):
    x=nn.utils.rnn.pad_sequence(states,batch_first=True)
    n=torch.tensor([len(t) for t in states],device=x.device)
    return x,torch.arange(x.size(1),device=x.device)[None,:]<n[:,None]


def tapes(records,rep,device):
    rows,indices,kinds=[],[],[]
    for t in records:
        code=encode(t['actions'],rep)
        b=Builder(rep)
        pos,types=[],[]
        for raw in code+[[0]*6]:
            a,k=b.slots()
            pos.append(a)
            types.append(k)
            if raw[0]:
                b.append(raw)
        rows.append(torch.tensor(code+[[0]*6]))
        indices.append(torch.tensor(pos))
        kinds.append(torch.tensor(types))
    def pack(t,fill):
        return nn.utils.rnn.pad_sequence(t,batch_first=True,padding_value=fill).to(device)
    return pack(rows,0),pack(rows,-1)[:,:,0]>=0,pack(indices,0),pack(kinds,-1)


class Modality(nn.Module):
    def __init__(self,base,rep):
        super().__init__()
        self.rep=rep
        self.base=base
        width=base.config.hidden_size
        self.operation=nn.Embedding(27,width)
        self.fields=nn.ModuleList(nn.Embedding(len(VOCAB),width) for _ in range(3))
        self.pos=nn.Embedding(LIMIT+1,width)
        self.hidden=nn.Sequential(nn.Linear(width,256),nn.LayerNorm(256),nn.GELU())
        self.op=nn.Linear(256,26)
        self.role=nn.Embedding(26,64)
        self.operands=nn.Sequential(nn.Linear(320,256),nn.GELU(),nn.Linear(256,3*len(VOCAB)))
        self.q=nn.Linear(320,3*48)
        self.k=nn.Linear(256,48)
        self.tag=nn.Embedding(3,48)
        self.distance=nn.Embedding(32,48)
        self.spec=nn.Linear(256,16*34)
        self.spec_embedding=nn.Embedding(16*34,width)
        self.register_buffer('used',torch.tensor([[active(o,i,rep) for i in (1,2,3)]
                                                for o in range(26)]))
        self.register_buffer('port',torch.tensor([[{'S':1,'R':2,'V':3}.get(k,0)
                                                for k in roles.ljust(3)] for roles in _ROLES]))

    @torch.no_grad()
    def semantic(self,tok):
        states=prefix(self.base,tok,list(NAMES))
        self.operation.weight.copy_(F.layer_norm(torch.stack([x[-1] for x in states]).float(),
                                                 (states[0].size(-1),)))

    def embed(self,rows):
        op=rows[:,:,0]
        h=self.operation(op)
        for j,field in enumerate(self.fields):
            h=h+field(rows[:,:,j+1]+OFFSET)*self.used[op.clamp_max(25),j,None]
        return h+.4*self.pos(torch.arange(rows.size(1),device=rows.device))

    def run(self,x,valid,prev,spec=None):
        # At position j the input is j-1, including in teacher forcing.
        scale=((x.float().square().mean(-1)*valid).sum(1)/valid.sum(1)).sqrt().clamp_min(1e-5)
        if spec is not None:
            ids=spec+34*torch.arange(16,device=x.device)
            x=(F.layer_norm(self.spec_embedding(ids),(x.size(-1),))*scale[:,None,None]).to(x.dtype)
            valid=torch.ones_like(ids,dtype=torch.bool)
        h=F.layer_norm(self.embed(prev),(x.size(-1),))*scale[:,None,None]
        y=finish(self.base,torch.cat([x,h.to(x.dtype)],1),F.pad(valid,(0,h.size(1)),value=True))
        z=self.hidden(F.layer_norm(y[:,x.size(1):].float(),(x.size(-1),)))
        return z

    def bind(self,z,op,bank,at,kind):
        u=torch.cat([z,self.role(op)],-1)
        baseline=self.operands(u).unflatten(-1,(3,len(VOCAB)))
        roles=self.port[op].unsqueeze(-1)
        kinds=kind.unsqueeze(-2)
        visible=((roles==3)&(kinds>=0))|((roles==2)&(kinds>0))|((roles==1)&(kinds==0))
        batch=torch.arange(len(at),device=at.device)[:,None,None]
        keys=bank[batch,at]+self.tag(kind.clamp_min(0))+self.distance.weight
        scores=(self.q(u).unflatten(-1,(3,48))@keys.transpose(-2,-1))/sqrt(48)
        ptr=F.pad(scores.masked_fill(~visible,-1e8),(OFFSET,len(VOCAB)-32-OFFSET),value=-1e8)
        return torch.where(roles>0,ptr,baseline)

    def forced(self,inputs,tape,spec=None):
        rows,live,at,kind=tape
        prev=torch.zeros_like(rows)
        prev[:,0,0]=START
        prev[:,1:]=rows[:,:-1]
        z=self.run(*inputs,prev,spec)
        op=rows[:,:,0]
        # key for producer j becomes visible only after consuming j
        bank=self.k(torch.cat([z[:,1:],z[:,-1:]],1))
        values=self.bind(z,op,bank,at,kind)
        return self.op(z),values,self.spec(z[:,0]).view(-1,16,34)

    def loss(self,inputs,tape,spec,from_spec=False):
        rows,live,_,_=tape
        logits,values,pred=self.forced(inputs,tape,spec if from_spec else None)
        op=rows[:,:,0]
        mask=self.used[op]&live[:,:,None]
        loss=F.cross_entropy(logits[live],op[live])
        loss+=2*F.cross_entropy(values[mask],(rows[:,:,1:4]+OFFSET)[mask])
        if not from_spec:
            loss+=.1*F.cross_entropy(pred.flatten(0,1),spec.flatten())
        return loss

    def text_loss(self,inputs,labels):
        # Uniform subsample of answer positions to bound the full vocabulary projection.
        h=finish(self.base,*inputs)
        positions=(labels>=0).nonzero()
        if not len(positions):
            raise ValueError('no text labels')
        take=positions[torch.randperm(len(positions),device=h.device)[:128]]
        y=self.base.lm_head(h[take[:,0],take[:,1]])
        return F.cross_entropy(y.float(),labels[take[:,0],take[:,1]])


@torch.no_grad()
def emit(net,inputs,spec=None,guide=None,mode='free',sample=False):
    # Rerun a bounded prefix. At no point is text generated or parsed.
    x,m=inputs
    n=len(x)
    prev=torch.zeros((n,1,6),device=x.device,dtype=torch.long)
    prev[:,0,0]=START
    states=[Builder(net.rep) for _ in range(n)]
    active_ids=set(range(n))
    records=[dict(stopped=False,steps=0,tape=[],actions=b.rows) for b in states]
    if mode not in ('free','plan','bindings') or (mode=='free')!=(guide is None):
        raise ValueError('guide not permitted')
    for j in range(LIMIT+1):
        z=net.run(x,m,prev,spec)
        top=z[:,-1:]
        logits=net.op(top)
        if not j:
            for item,guess in zip(records,net.spec(top[:,0]).view(n,16,34).argmax(-1).tolist()):
                item['intent']=guess
        legal=prev[:,-1:].clone()
        if j==0:
            legal[:,:,0]=29
        logits.masked_fill_(~allowed(legal)[:,None,:26],-1e9)
        if guide is not None:
            gold=[t[j] if j<len(t) else [0]*6 for t in guide]
            if mode=='plan':
                logits[:,:,list(CONTROL)]=-1e9
        def choose(scores):
            if not sample:
                return scores.argmax(-1)
            vals,indices=scores.topk(4,dim=-1)
            which=torch.multinomial((vals.reshape(-1,4)/.8).softmax(-1),1)
            return indices.reshape(-1,4).gather(1,which).reshape(scores.shape[:-1])
        op=choose(logits)
        if guide is not None:
            op=torch.tensor([[a[0] if mode=='bindings' or a[0] in CONTROL else int(v)]
                            for a,v in zip(gold,op.flatten().tolist())],device=x.device)
        # A key is evaluated on the state immediately after each prior token.
        bank=net.k(z[:,1:] if j else top)
        pos,kinds=zip(*(b.slots() for b in states))
        field=net.bind(top,op,bank,torch.tensor(pos,device=x.device)[:,None],
                       torch.tensor(kinds,device=x.device)[:,None])
        selected=(choose(field)-OFFSET).masked_fill(~net.used[op],0)
        no_source=((field.amax(-1)<-1e7)&net.used[op]).any(-1)
        packed=torch.cat([op[...,None],selected,no_source[...,None].long()],dim=-1)
        nxt=[]
        for i,(code,a,b,c,empty) in enumerate(packed[:,0].tolist()):
            row=[code,a,b,c,0,0]
            nxt.append(row)
            if i not in active_ids:
                continue
            item=records[i]
            item['steps']+=1
            if not code or j==LIMIT:
                item['stopped']=code==0
                active_ids.remove(i)
                continue
            if guide is not None and (mode=='bindings' or code in CONTROL):
                for k,role in enumerate(_ROLES[code],1):
                    if role not in 'VSR':
                        row[k]=gold[i][k]
            item['tape'].append(row)
            try:
                if empty:
                    raise ValueError('no producer')
                states[i].append(row)
            except ValueError as e:
                item['error']=str(e)
                active_ids.remove(i)
        if not active_ids:
            break
        prev=torch.cat([prev,torch.tensor(nxt,device=x.device)[:,None]],1)
    return records
