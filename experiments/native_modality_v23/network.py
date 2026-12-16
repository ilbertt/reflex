"""R4 autoregressive decoder. No textual target vocabulary or graph decoder."""
import random
import torch
from torch import nn
from torch.nn import functional as F
from ..native_modality_v22.model import finish, prefix, pad, attach
from ..native_modality_v22.gpu import trainable
from .machine import NAMES, ALLOWED
from .fields import group

BOS=48
FRACTIONS=(0,10,25,50,75,100)
ORDER=random.Random(231).sample(ALLOWED,len(ALLOWED))
HINTS=['end','s','len','a','b','c','i','j','[','abs','+','-','*','<','==','>','!=',
       'not','and','or',' a',' b',' c','if','\n','for','range','break','return',
       '?','?','?']+list(map(str,range(16)))+['begin']


def active(percent):
    return [0,BOS]+ORDER[:round(percent*len(ORDER)/100)]


class Stack(nn.Module):
    def __init__(self,base,tok,arm,seed):
        super().__init__()
        self.base=base
        self.arm=arm
        width=base.config.hidden_size
        device=next(base.parameters()).device
        torch.manual_seed(seed)
        if arm not in ('B','index'):
            attach(base)
        # Input at the interface to the two upper layers. Semantic output weights
        # are the corresponding rows of the actual unadapted output projection.
        with torch.no_grad():
            states=prefix(base,tok,HINTS)
            x=torch.stack([s[-1].float() for s in states])
            x=F.layer_norm(x,(width,))
            rows=[tok.encode(v,add_special_tokens=False)[-1] for v in HINTS]
            y=base.lm_head.weight[rows].detach().float()
            y=F.normalize(y,dim=-1)
            if arm=='F':
                x=F.layer_norm(torch.randn_like(x),(width,))
                y=F.normalize(torch.randn_like(y),dim=-1)
        self.register_buffer('x0',x)
        self.register_buffer('y0',y)
        self.x=nn.Parameter(x.clone())
        self.y=nn.Parameter(y.clone())
        self.register_buffer('keep',torch.tensor([i==0 or i in ALLOWED for i in range(BOS)],device=device))
        self.migrate(0 if arm in ('C','index') else 100)

    def migrate(self,percent):
        self.percent=percent
        selected=active(percent) if self.arm!='index' else []
        self.new=torch.tensor([[i in selected] for i in range(BOS+1)],device=self.x.device)

    def forward(self,inputs,prev,context=None):
        h,mask=inputs
        table=torch.where(self.new,self.x,self.x0)
        head=torch.where(self.new,self.y,self.y0)[:BOS]
        scale=((h.float().square().mean(-1)*mask).sum(1)/mask.sum(1)).sqrt().clamp_min(1e-5)
        z=table[prev]
        if context is not None:
            present=context>=0
            c=table[context.clamp_min(0)]
            h=torch.cat([h,(c*scale[:,None,None]).to(h.dtype)],1)
            mask=torch.cat([mask,present],1)
        z=(z*scale[:,None,None]).to(h.dtype)
        y=finish(self.base,torch.cat([h,z],1),F.pad(mask,(0,z.size(1)),value=True))
        y=F.layer_norm(y[:,h.size(1):].float(),(table.size(1),))
        return F.linear(y,head).masked_fill(~self.keep,-1e8)


def sequence(rows,device,stop=True):
    return nn.utils.rnn.pad_sequence([torch.tensor(r+([0] if stop else []),device=device)
                                      for r in rows],batch_first=True,padding_value=-1)


def teacher(net,inputs,rows,context=None):
    labels=sequence(rows,inputs[0].device)
    prev=F.pad(labels[:,:-1].clamp_min(0),(1,0),value=BOS)
    logits=net(inputs,prev,context)
    loss=F.cross_entropy(logits.transpose(1,2),labels,ignore_index=-1,reduction='none')
    return loss,labels,logits


@torch.no_grad()
def decode(net,inputs,context=None,guide=None,mode='free'):
    """Only intervention paths see a target. Always predict on the accepted prefix."""
    if (mode=='free')!=(guide is None):
        raise ValueError('guide mismatch')
    b=len(inputs[0])
    device=inputs[0].device
    prev=torch.full((b,1),BOS,device=device)
    done=[False]*b
    repaired=[False]*b
    records=[dict(tape=[],stopped=False) for _ in range(b)]
    for j in range(97):
        pick=net(inputs,prev,context)[:,-1].argmax(-1).tolist()
        for i,t in enumerate(pick):
            if done[i]:
                continue
            if guide is not None:
                g=guide[i][j] if j<len(guide[i]) else 0
                control=g in (0,23,24,25,26,27,28)
                operand=g in (1,2,3,4,5,6,7,20,21,22) or g>=32
                if mode=='first' and not repaired[i] and g!=t:
                    repaired[i]=True
                    t=g
                elif mode=='ops' and not operand or mode=='args' and (operand or control) or mode=='control' and control:
                    t=g
                pick[i]=t
            if t==0 or j==96:
                records[i]['stopped']=t==0
                done[i]=True
            else:
                records[i]['tape'].append(t)
        if all(done):
            break
        prev=torch.cat([prev,torch.tensor(pick,device=device)[:,None]],1)
    return records


@torch.no_grad()
def alias_test(base,tok,texts,steps=24):
    """External disjoint numeric IDs. Logical projection row i+V shares row i.
    Use separate greedy decoding paths and require bitwise equality at every step.
    """
    vocab=base.config.vocab_size
    ids=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
    m=ids.attention_mask.to('cuda')
    a=ids.input_ids.to('cuda')
    b=a+vocab
    trace=[]
    for j in range(steps):
        pos=(m.cumsum(1)-1).clamp_min(0)
        left=base.model(input_ids=a,attention_mask=m,position_ids=pos,use_cache=False).last_hidden_state
        right=base.model(inputs_embeds=F.embedding(b-vocab,base.model.embed_tokens.weight),
                         attention_mask=m,position_ids=pos,use_cache=False).last_hidden_state
        assert torch.equal(left,right)
        original=base.lm_head(left[:,-1])
        numerical=F.linear(right[:,-1],base.lm_head.weight,base.lm_head.bias)
        assert torch.equal(original,numerical)
        assert torch.equal(original.float().softmax(-1),numerical.float().softmax(-1))
        a=torch.cat([a,original.argmax(-1,keepdim=True)],1)
        b=torch.cat([b,numerical.argmax(-1,keepdim=True)+vocab],1)
        assert torch.equal(a,b-vocab)
        trace.append(a[:,-1].tolist())
        m=F.pad(m,(0,1),value=1)
    return dict(vocabulary=vocab,offset=vocab,steps=steps,rows=len(texts),max_delta=0,trace=trace)
