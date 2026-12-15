"""RunPod only. Factorized region scores and an independent replacement head."""
from pathlib import Path
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from reflex.regions import ARITIES
from .diagnostic import load,read,validate,run,text,get_features


class Rank(nn.Module):
    def __init__(self,width,extra=0):
        super().__init__()
        self.keys=nn.Linear(width,8)
        self.values=nn.Linear(width,128)
        self.norm=nn.LayerNorm(128)
        self.effect=nn.Linear(extra,8*128) if extra else None
        self.weight=nn.Parameter(torch.randn(8,128,5)*0.02)
        self.register_buffer('mask',torch.arange(5)[None,:]>=torch.tensor(ARITIES)[:,None])

    def forward(self,x,valid,extra=None):
        weights=self.keys(x).masked_fill(~valid.unsqueeze(-1),-1e8).softmax(1)
        h=weights.transpose(1,2)@self.values(x)
        if self.effect is not None:
            h=h+self.effect(extra).view(-1,8,128)
        return torch.einsum('bkd,kdm->bkm',F.gelu(self.norm(h)),self.weight).masked_fill(self.mask,-1e8)


def features(model,tok,rows):
    def forbidden(*args):
        raise AssertionError('unexpected language projection')
    hook=model.lm_head.register_forward_pre_hook(forbidden)
    start=run.synchronize()
    try:
        x,valid=get_features(model,tok,[r['request'] for r in rows])
    finally:
        hook.remove()
    return x,valid,(run.synchronize()-start)/len(rows)


def fit(x,valid,labels,out,seed,extra=None,steps=400):
    torch.manual_seed(seed)
    y=torch.tensor(labels,device=x.device)
    net=Rank(x.size(-1),0 if extra is None else extra.shape[1]).to(x.device)
    opt=torch.optim.AdamW(net.parameters(),lr=0.003)
    start=run.synchronize()
    for step in range(steps):
        ids=torch.randint(len(y),(32,),device=x.device)
        pred=net(x[ids],valid[ids],None if extra is None else extra[ids])
        loss=F.cross_entropy(pred.flatten(0,1),y[ids].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    elapsed=run.synchronize()-start
    net.eval()
    with torch.no_grad():
        guess=net(x,valid,extra).argmax(-1)
    save_file(net.state_dict(),str(out))
    state=load_file(str(out))
    assert all(torch.equal(v.cpu(),state[k]) for k,v in net.state_dict().items())
    stats=dict(seconds=elapsed,steps=steps,seed=seed,examples=len(y),loss=loss.item(),
               exact=int((guess==y).all(1).sum()),parameters=sum(p.numel() for p in net.parameters()),
               sha256=run.digest(out))
    print(out.name,stats,flush=True)
    return net,stats


@torch.no_grad()
def predict(net,data,rows,path,extra=None):
    x,valid,prefill=data
    start=run.synchronize()
    scores=net(x,valid,extra).log_softmax(-1).cpu().tolist()
    elapsed=(run.synchronize()-start)/len(rows)
    records={r['id']:dict(seconds=elapsed+prefill,prefill=prefill,
             logits=[s[:n] for s,n in zip(logits,ARITIES,strict=True)])
             for r,logits in zip(rows,scores,strict=True)}
    run.save(path,records)
    return records


def observations(items,rows):
    def compress(x):
        return math.copysign(math.log1p(abs(x))/10,x)
    result=[]
    for r in rows:
        rec=items[r['id']]
        obs=rec['obs']
        assert obs['valid'] and obs['calls']==6
        features=[int(value==i) for value,n in zip(rec['start'],ARITIES) for i in range(n)]
        features.extend([obs['passcount']/6,obs['steps']/1000,obs['blocks']/10])
        for j,(_,s,y,t) in enumerate(r['public']):
            rc,a,b=obs['signature'][3*j:3*j+3]
            features.extend(map(compress,[s,y,t,rc,a,b,a-y,b-t]))
        features.extend(sum(n for k,d,n in obs['branches'] if k==block and d==bit)/32
                        for block in (1,2,3,5) for bit in (0,1))
        result.append(features)
    return torch.tensor(result,device='cuda',dtype=torch.float32)


def main(root,out,mode,aux=None):
    validate(root)
    out.mkdir(exist_ok=True,parents=True)
    model,tok=load('small')
    high=read(root/'high.json')
    dev=read(root/'dev.json')
    public=read(root/'public.json')
    if mode=='pilot':
        x,m,_=features(model,tok,high[:4])
        net,stats=fit(x,m,[r['v'] for r in high[:4]],out/'pilot.safetensors',20,steps=120)
        run.save(out/'pilot.json',stats)
        assert stats['exact']==4
        return
    if mode=='repair':
        supervision=read(aux/'training.json')
        assert len(supervision)>=32
        records={r['id']:r for r in supervision}
        train=[r for r in read(aux/'paraphrases.json') if r['id'] in records]
        x,m,_=features(model,tok,train)
        net,stats=fit(x,m,[records[r['id']]['target'] for r in train],out/'repair.safetensors',
                      20,observations(records,train))
        run.save(out/'repair-fit.json',stats)
        extra=observations(read(aux/'observations.json'),public)
        predict(net,features(model,tok,public),public,out/'repair.json',extra)
        return
    if mode=='fresh':
        data=features(model,tok,public)
        x,m,_=features(model,tok,high)
        net=Rank(x.shape[-1]).cuda()
        net.load_state_dict(load_file(str(aux/'high256-20.safetensors')))
        predict(net,data,public,out/'reload.json')
        net,stats=fit(x,m,[r['v'] for r in high],out/'repeat.safetensors',20)
        predict(net,data,public,out/'repeat.json')
        run.save(out/'repeat-fit.json',stats)
        return
    assert mode=='full'
    test=features(model,tok,public)
    stats={}
    for name in ('high','low','scratch'):
        rows=high if name!='low' else read(root/'low.json')
        if name=='scratch':
            torch.manual_seed(20)
            with torch.device('cuda'):
                other=type(model)._from_config(model.config,torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa').eval().requires_grad_(False)
            test=features(other,tok,public)
        x,m,_=features(other if name=='scratch' else model,tok,rows)
        for size in ([256] if name=='scratch' else [256,64]):
            for seed in [20,30,40]:
                label=f'{name}{size}-{seed}'
                net,stats[label]=fit(x[:size],m[:size],[r['v'] for r in rows[:size]],
                                    out/(label+'.safetensors'),seed)
                predict(net,test,public,out/(label+'.json'))
                if label=='high256-20':
                    predict(net,features(model,tok,dev),dev,out/'development.json')
                run.save(out/'fits.json',stats)
    stock,_=text(model,tok,public)
    run.save(out/'after.json',stock)


if __name__=='__main__':
    args=sys.argv
    main(Path(args[1]),Path(args[2]),args[3],Path(args[4]) if len(args)>4 else None)
