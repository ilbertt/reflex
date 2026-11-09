"""Frozen programmed bases, standard-GRU residuals, and extended field heads."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from wsp2.model import construct_programmed

from .extended import FIELD_OPS, N_OBS

N_LOGITS=117


def extended_from_base(base_out):
    op=base_out[0];pad=torch.full((*op.shape[:-1],5),-8.0,device=op.device)
    return (torch.cat((op,pad),-1),*base_out[1:])


class Policy3(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.base=construct_programmed()
        if mode in ("residual","gated","gru"):
            self.gru=nn.GRUCell(N_OBS,64);self.learned=nn.Linear(64,N_LOGITS)
            if mode in ("residual","gated"):nn.init.zeros_(self.learned.weight);nn.init.zeros_(self.learned.bias)
            if mode=="gated":self.gate=nn.Linear(64,1);nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
        if mode in ("full","output_only"):
            self.extended=nn.Linear(128,N_LOGITS);nn.init.zeros_(self.extended.weight);nn.init.zeros_(self.extended.bias)
            with torch.no_grad():
                self.extended.weight[:4]=self.base.op.weight;self.extended.bias[:4]=self.base.op.bias;self.extended.bias[4:9]=-8
                off=9
                for head in self.base.regs:
                    self.extended.weight[off:off+32]=head.weight;self.extended.bias[off:off+32]=head.bias;off+=32
                self.extended.weight[off:off+12]=self.base.bits.weight;self.extended.bias[off:off+12]=self.base.bits.bias
        if mode in ("original","residual","gated","gru"):
            for p in self.base.parameters():p.requires_grad_(False)
        if mode=="output_only":
            for p in self.base.parameters():p.requires_grad_(False)
        if mode=="original":
            for p in self.parameters():p.requires_grad_(False)

    def initial(self,batch,device):
        return self.base.initial_state(batch,device),torch.zeros(batch,64,device=device)

    def step(self,x,h):
        hb,hr=h;hb,bo=self.base.step(x[...,:60],hb)
        if mode_is(self.mode,"original"):return (hb,hr),extended_from_base(bo)
        if self.mode in ("full","output_only"):
            z=self.extended(hb);out=(z[...,:9],z[...,9:41],z[...,41:73],z[...,73:105],z[...,105:117])
            return (hb,hr),out
        hr=self.gru(x,hr);z=self.learned(hr);learned=(z[...,:9],z[...,9:41],z[...,41:73],z[...,73:105],z[...,105:117])
        if self.mode=="gru":return (hb,hr),learned
        base=extended_from_base(bo)
        if self.mode=="residual":out=tuple(b+r for b,r in zip(base,learned))
        else:
            g=torch.sigmoid(self.gate(hr));out=tuple(b+g*r for b,r in zip(base,learned))
        return (hb,hr),out

    def forward(self,xs):
        h=self.initial(xs.shape[0],xs.device);seq=[]
        for t in range(xs.shape[1]):h,out=self.step(xs[:,t],h);seq.append(out)
        return [torch.stack([s[j] for s in seq],1) for j in range(5)],h


def mode_is(mode,target):return mode==target


def save_policy(model,path,**meta):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"mode":model.mode,"state_dict":{k:v.cpu() for k,v in model.state_dict().items()},"metadata":meta},path)


def load_policy(path,device="cpu"):
    c=torch.load(path,map_location="cpu",weights_only=False);m=Policy3(c["mode"]);m.load_state_dict(c["state_dict"]);m.to(device).eval();return m,c
