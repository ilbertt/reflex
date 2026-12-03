"""Small whole-request recurrent model with native field heads and optional dataflow pointers."""
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from safetensors import safe_open
from .event_abi import A
from .model_codec import (PAD, EMPTY, WIDTH, VOCAB, OBS, KEY, NODE, SLOTS, NODES,
                          EDGE, SLOT, Assembly, word, MEMORY, TYPED)


class Policy(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.language=nn.Sequential(nn.Linear(1024,hidden),nn.Tanh())
        self.plan=nn.Linear(hidden,16)
        self.plan_context=nn.Linear(16,hidden,bias=False)
        self.embed=nn.Embedding(VOCAB,10)
        self.lexical_embed=nn.Embedding(len(Assembly.names),WIDTH*10)
        self.receipt=nn.Linear(OBS,16,bias=False)
        self.gru=nn.GRU(hidden+WIDTH*10+16,hidden,batch_first=True)
        self.tag=nn.Linear(hidden,VOCAB)
        self.op=nn.Linear(hidden+10,VOCAB)
        self.args=nn.Linear(hidden+20,(WIDTH-2)*VOCAB)
        self.spell=nn.Linear(hidden,len(Assembly.names))
        self.objects=nn.Sequential(nn.Linear(KEY,48,bias=False),nn.Tanh(),nn.Linear(48,24,bias=False))
        self.nodes=nn.Sequential(nn.Linear(NODE,32,bias=False),nn.Tanh(),nn.Linear(32,24,bias=False))
        self.object_query=nn.Linear(hidden,24)
        self.edge_query=nn.Linear(hidden,(WIDTH-2)*24)
        slot_pos=torch.full((VOCAB,),-1,dtype=torch.long)
        edge_pos=torch.zeros((VOCAB,WIDTH-2),dtype=torch.bool)
        for op,field in SLOT.items():slot_pos[word(op)]=field
        for op,fields in EDGE.items():
            for field in fields:edge_pos[word(op),field]=True
        self.register_buffer("slot_pos",slot_pos,persistent=False)
        self.register_buffer("edge_pos",edge_pos,persistent=False)

    def context(self, words):
        h=self.language(words)
        latent=self.plan(h)
        summary=torch.cat((latent[:,:9].softmax(-1),latent[:,9:].sigmoid()),-1)
        return h+self.plan_context(summary),latent

    def recurrent(self,ctx,prev,obs,state,lexical):
        emb=self.lexical_embed(prev[...,0]) if lexical else self.embed(prev).flatten(-2)
        x=torch.cat((ctx[:,None,:].expand(-1,prev.shape[1],-1),emb,self.receipt(obs)),-1)
        return self.gru(x,state)

    def output(self,h,bank,nodes,arm,gold=None):
        tag=self.tag(h)
        g1=gold[...,0] if gold is not None else tag.argmax(-1)
        first=self.embed(g1)
        op=self.op(torch.cat((h,first),-1))
        g2=gold[...,1] if gold is not None else op.argmax(-1)
        args=self.args(torch.cat((h,first,self.embed(g2)),-1)).unflatten(-1,(WIDTH-2,VOCAB))
        if arm in MEMORY:
            keys=self.objects(bank)
            score=(self.object_query(h).unsqueeze(-2)*keys).sum(-1)
            live=bank.any(-1)
            # Known library entries compete by learned contents. Locally made
            # block handles absent from the last discovery still use ordinary logits.
            lo=word(1)
            candidates=args[...,lo:lo+SLOTS]
            match=(self.slot_pos[g2].unsqueeze(-1)==torch.arange(WIDTH-2,device=h.device)) & (g1==word(A.ADD)).unsqueeze(-1)
            pointer=torch.where(live.unsqueeze(-2),score.unsqueeze(-2),candidates)
            middle=torch.where(match.unsqueeze(-1),pointer,candidates)
            args=torch.cat((args[...,:lo],middle,args[...,lo+SLOTS:]),-1)
        if arm in TYPED:
            keys=self.nodes(nodes)
            q=self.edge_query(h).unflatten(-1,(WIDTH-2,24))
            raw=torch.einsum("btfd,btnd->btfn",q,keys)
            live=nodes.any(-1)
            raw=raw.masked_fill(~live.unsqueeze(-2),-1e4)
            match=self.edge_pos[g2] & (g1==word(A.ADD)).unsqueeze(-1) & live.any(-1).unsqueeze(-1)
            lo=word(0)
            ptr=torch.cat((torch.full_like(args[...,:lo],-1e4),raw,
                           torch.full_like(args[...,lo+NODES:],-1e4)),-1)
            args=torch.where(match.unsqueeze(-1),ptr,args)
        return torch.cat((tag.unsqueeze(-2),op.unsqueeze(-2),args),-2)

    def loss(self,batch,arm,lexical):
        words,prev,obs,bank,nodes,target,plan=batch
        ctx,latent=self.context(words)
        h,_=self.recurrent(ctx,prev,obs,None,lexical)
        plan_loss=F.cross_entropy(latent[:,:9],plan[:,0])+F.binary_cross_entropy_with_logits(latent[:,9:],plan[:,1:].float())
        if lexical:
            primary=F.cross_entropy(self.spell(h).flatten(0,1),target[...,0].flatten(),ignore_index=PAD)
        else:
            logits=self.output(h,bank,nodes,arm,target)
            error=F.cross_entropy(logits.reshape(-1,VOCAB),target.flatten(),reduction="none",ignore_index=PAD).view_as(target)
            weight=torch.where(target==EMPTY,.15,1.)*(target!=PAD)
            primary=(error*weight).sum()/weight.sum()
        return primary+.15*plan_loss

    def save(self,path,config):
        save_file({k:v.detach().cpu().contiguous() for k,v in self.state_dict().items()},str(path),
                  metadata={"format":"reflex-v5-seq1","config":json.dumps(config,sort_keys=True)})

    @classmethod
    def load(cls,path,device="cpu"):
        with safe_open(str(path),framework="pt") as f:info=f.metadata()
        if info["format"]!="reflex-v5-seq1":raise ValueError("unexpected controller format")
        cfg=json.loads(info["config"]);p=cls(cfg["hidden"])
        p.load_state_dict(load_file(str(path)))
        return p.to(device).eval(),cfg
