"""Trainable contextual field/operation pointer for each exposed integer mention."""
import json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from .runtime import Action, COMMIT, DECLINE, FIELD, INTEGER, Packet

OPS=tuple(int(x) for x in Action)
WIDTH=48
PAD,UNKNOWN="<pad>","<unknown>"

def vocabulary(inputs):
    words=sorted({w for row in inputs for w in row.words})
    return {word:i for i,word in enumerate([PAD,UNKNOWN,*words])}

def batch(inputs,vocab,device):
    n=len(inputs)
    length=max(len(row.words) for row in inputs)
    nv=max(1,max(len(row.values) for row in inputs))
    nm=max(1,max(len(row.mentions) for row in inputs))
    tokens=torch.zeros(n,length,dtype=torch.long)
    values=torch.zeros(n,nv,dtype=torch.long)
    mentions=torch.zeros(n,nm,dtype=torch.long)
    slots=torch.full((n,nm),-1,dtype=torch.long)
    for i,row in enumerate(inputs):
        tokens[i,:len(row.words)]=torch.tensor([vocab.get(w,vocab[UNKNOWN]) for w in row.words])
        if row.values:
            values[i,:len(row.values)]=torch.tensor([v.token for v in row.values])
        if row.mentions:
            loc,slot=zip(*row.mentions)
            mentions[i,:len(loc)]=torch.tensor(loc)
            slots[i,:len(loc)]=torch.tensor(slot)
    return tuple(x.to(device) for x in (tokens,values,mentions,slots))

class Selector(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.vocab=vocab
        self.embedding=nn.Embedding(len(vocab),WIDTH,padding_idx=0)
        self.encoder=nn.GRU(WIDTH,WIDTH,batch_first=True,bidirectional=True)
        self.relative=nn.Embedding(33,16)
        self.pair=nn.Sequential(nn.Linear(4*WIDTH+16,64),nn.GELU(),nn.Linear(64,len(OPS)))
        self.skip=nn.Linear(2*WIDTH,1)

    def forward(self,tokens,values,mentions,slots):
        # Pack sequences so a prediction is invariant to unrelated requests in its batch.
        lengths=(tokens!=0).sum(1).cpu()
        seq=nn.utils.rnn.pack_padded_sequence(self.embedding(tokens),lengths,batch_first=True,enforce_sorted=False)
        out,_=self.encoder(seq)
        h,_=nn.utils.rnn.pad_packed_sequence(out,batch_first=True,total_length=tokens.shape[1])
        idx=torch.arange(len(h),device=h.device)[:,None]
        v,m=h[idx,values],h[idx,mentions]
        n,vn,mn=len(h),values.shape[1],mentions.shape[1]
        r=self.relative((mentions[:,None,:]-values[:,:,None]).clamp(-16,16)+16)
        pair=self.pair(torch.cat((v[:,:,None,:].expand(n,vn,mn,-1),m[:,None,:,:].expand(n,vn,mn,-1),r),dim=-1))
        pair=pair.masked_fill((slots<0)[:,None,:,None],-1e4)
        return torch.cat((self.skip(v),pair.flatten(2)),dim=-1)

    @torch.inference_mode()
    def infer(self,inputs):
        tensors=batch(inputs,self.vocab,next(self.parameters()).device)
        predictions=self(*tensors).argmax(-1).cpu().tolist()
        emitted=[]
        for row,guesses in zip(inputs,predictions):
            words=[]
            for j,choice in enumerate(guesses[:len(row.values)]):
                if choice:
                    mention,op=divmod(choice-1,len(OPS))
                    words.extend((OPS[op],FIELD+row.mentions[mention][1],INTEGER+j))
            emitted.append(tuple((words or [DECLINE])+[COMMIT]))
        return emitted

    def generate(self,scope):
        return Packet(scope.nonce,self.infer([scope.input])[0])

def save(model,path):
    from safetensors.torch import save_file
    save_file({k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()},str(path),
              metadata={"format":"reflex-value-selector-v1","vocab":json.dumps(model.vocab,sort_keys=True)})

def load(path,device="cpu"):
    from safetensors import safe_open
    with safe_open(str(path),framework="pt") as f: meta=f.metadata()
    if meta["format"]!="reflex-value-selector-v1":
        raise ValueError("unrecognized selector checkpoint")
    model=Selector(json.loads(meta["vocab"]))
    model.load_state_dict(load_file(str(path)))
    return model.to(device).eval()
