"""Fully trained small capacity control on Boat. No pretrained vocabulary."""
import random
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from ..native_modality_v19.judge import read,save


class Tiny(nn.Module):
    def __init__(self,width=96):
        super().__init__()
        self.source=nn.Embedding(257,width)
        self.target=nn.Embedding(49,width)
        self.pos=nn.Embedding(512,width)
        self.layers=nn.TransformerEncoder(nn.TransformerEncoderLayer(
            width,4,192,dropout=0.,batch_first=True,norm_first=True),3,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,48))

    def forward(self,src,y):
        x=torch.cat([self.source(src),self.target(y)],1)
        pad=F.pad(src.eq(256),(0,y.shape[1]))
        pos=(~pad).long().cumsum(1).sub(1).clamp_min(0)
        x=x+self.pos(pos)
        mask=torch.ones((x.shape[1],x.shape[1]),dtype=torch.bool).triu(1)
        return self.out(self.layers(x,mask=mask,src_key_padding_mask=pad)[:,src.shape[1]:])


def pack(values,pad):
    return nn.utils.rnn.pad_sequence([torch.tensor(v) for v in values],batch_first=True,padding_value=pad)


def fit(rows,folder):
    torch.manual_seed(23)
    rng=random.Random(23)
    net=Tiny()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    src=pack([list(r['source'].encode()) for r in rows],256)
    targets=pack([r['tape']+[0] for r in rows],-1)
    inp=F.pad(targets[:,:-1].clamp_min(0),(1,0),value=48)
    loss_log=[]
    for step in range(480):
        idx=rng.sample(range(len(rows)),min(len(rows),16))
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(src[idx],inp[idx]).transpose(1,2),targets[idx],ignore_index=-1)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%40==0 or step==479:
            loss_log.append([step+1,loss.item(),norm.item()])
    folder.mkdir()
    save_file(net.state_dict(),str(folder/'adapter.safetensors'))
    save(folder/'metadata.json',dict(parameters=sum(p.numel() for p in net.parameters()),loss=loss_log))
    with torch.no_grad():
        net.eval()
        out={}
        for i in range(0,len(rows),16):
            x=src[i:i+16]
            y=torch.full((len(x),1),48)
            for _ in range(97):
                y=torch.cat([y,net(x,y)[:,-1].argmax(-1,keepdim=True)],1)
                if (y==0).any(1).all():
                    break
            for r,t in zip(rows[i:i+16],y[:,1:].tolist(),strict=True):
                out[r['id']]=dict(tape=t[:t.index(0)] if 0 in t else t[:96],stopped=0 in t)
        save(folder/'recall.json',out)


if __name__=='__main__':
    torch.set_num_threads(2)
    rows=read(Path(sys.argv[1])/'records.json')
    for n in (1,16,128):
        fit(rows[:n],Path(sys.argv[2])/f'tiny-{n}')
