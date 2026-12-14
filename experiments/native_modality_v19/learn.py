"""Frozen-feature numerical ablations. Use Boat for tests, RunPod for GPU runs."""
import argparse
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from reflex.graph import _ROLES
from .live import Scope, number, original_ids, observations
from ..native_modality_v18.learn import (Decoder, shift, STOP, panel, text, MODELS,
    cache, pad, save, digest, synchronize, choose, ARITY, LIMIT)

ARMS=('v18','categorical','pointer','layout','effect','combined','scratch','reduced')
LAYOUT=('layout','combined','scratch','reduced')
EFFECT=('effect','combined','scratch','reduced')


class Live(Decoder):
    def __init__(self,width,alphabet,arm,d=128):
        super().__init__(width,alphabet,False,d)
        self.arm=arm
        self.live=arm!='v18'
        self.point=self.live and arm!='categorical'
        # Source eligibility is derived solely from the ABI. Types are scalar,
        # i32 array or byte array. Forward signatures are checked at finalize.
        roles=[r.ljust(3) for r in _ROLES]
        self.register_buffer('port',torch.tensor([[{'S':1,'R':2,'V':3}.get(k,0) for k in r]
                                                   for r in roles]))
        self.register_buffer('dest',torch.tensor([r.startswith('D') for r in roles]))
        if self.point:
            self.keys=nn.Linear(d,32)
            self.kind_key=nn.Embedding(3,32)
            self.queries=nn.Linear(2*d,3*32)
        if arm in EFFECT:
            self.effect=nn.Linear(d,32)

    def objects(self,z,rows):
        # Address names have been resolved before recurrent conditioning.
        # The producer's prefix, opcode and inputs identify its object.
        return self.keys(z+self.embed(rows))

    def fields_live(self,z,op,bank,at,kind):
        # at maps external handles to row positions, kind -1 means unavailable.
        scores=self.bindings(z,op)
        if not self.live:
            return scores
        roles=self.port[op].unsqueeze(-1)
        types=kind.unsqueeze(-2)
        visible=((roles==3)&(types>=0))|((roles==2)&(types>0))|((roles==1)&(types==0))
        slot=torch.arange(32,device=at.device)
        # Use the known contiguous handle vocabulary without assuming literals
        # are all positive or inside the handle range.
        if self.point:
            batch=torch.arange(len(at),device=at.device)[:,None,None]
            keys=bank[batch,at]+self.kind_key(kind.clamp_min(0))
            q=self.queries(torch.cat([z,self.operation(op)],-1)).unflatten(-1,(3,32))
            logits=(q @ keys.transpose(-2,-1))/(32**0.5)
        else:
            logits=scores.index_select(-1,torch.searchsorted(self.alphabet,slot))
        masked=logits.masked_fill(~visible,-1e9)
        pointers=torch.full_like(scores,-1e9)
        pointers.index_copy_(-1,torch.searchsorted(self.alphabet,slot),masked)
        return torch.where(roles>0,pointers,scores)

    def loss19(self,x,valid,rows,live,at,kind,effects):
        logits,z,_=self.predict(self.context(x,valid),shift(rows))
        op=rows[...,0]
        loss=F.cross_entropy(logits[live],op[live])
        bank=self.objects(z,rows) if self.point else None
        values=self.fields_live(z,op,bank,at,kind)
        target=torch.searchsorted(self.alphabet,rows[...,1:4].contiguous())
        active=live.unsqueeze(-1).expand_as(target).clone()
        if self.live:
            active[:,:,0]&=~self.dest[op]
        loss+=2*F.cross_entropy(values[active],target[active])
        if self.arm in EFFECT:
            aux=F.cross_entropy(self.effect(z).flatten(0,1),effects.flatten(),
                                ignore_index=-1,reduction='sum')
            loss+=0.25*aux/(effects!=-1).sum().clamp_min(1)
        return loss


def tapes(data,live,effects,device):
    rows,indices,kinds,labels=[],[],[],[]
    for task in data:
        graph=task['actions']
        graph=number(graph)[0] if live else graph
        assert len(graph)<=LIMIT
        scope=Scope()
        at,types=[],[]
        for pc,r in enumerate(graph+[STOP]):
            at.append(scope.at.copy())
            types.append(scope.kind.copy())
            scope.append(r,pc)
        rows.append(torch.tensor(graph+[STOP]))
        indices.append(torch.tensor(at))
        kinds.append(torch.tensor(types))
        tag=effects.get(task['id'],[-1]*len(graph))
        assert len(tag)==len(graph)
        labels.append(torch.tensor(tag+[-1]))
    def pack(seq,fill):
        return nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=fill).to(device)
    return pack(rows,0),pack(rows,-1)[...,0]>=0,pack(indices,0),pack(kinds,-1),pack(labels,-1)


def fit(arm,train,x,valid,effects,layouts,args,folder):
    torch.manual_seed(args.seed)
    rng=random.Random(args.seed)
    table=sorted(set(range(32))|{v for t in train for row in t['actions'] for v in row[1:4]})
    model=Live(x.size(-1),table,arm).to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0004)
    examples=list(train)
    n=len(train)
    if arm in LAYOUT:
        examples.extend(dict(id='variant/'+t['id'],actions=layouts[t['id']]) for t in train)
    data=tapes(examples,model.live,effects,x.device)
    trace=[]
    torch.cuda.reset_peak_memory_stats()
    start=synchronize()
    for step in range(args.steps):
        ids=rng.sample(range(n),min(16,n))
        idx=torch.tensor(ids,device=x.device)
        # Alternate halves of each batch without changing the request draws.
        targets=idx+n*(torch.arange(len(ids),device=x.device)+step).remainder(2) if arm in LAYOUT else idx
        opt.zero_grad(set_to_none=True)
        loss=model.loss19(x[idx],valid[idx],*(t[targets] for t in data))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step%100==0 or step+1==args.steps:
            trace.append([step+1,loss.item()])
            print(arm,trace[-1],flush=True)
    seconds=synchronize()-start
    path=folder/'adapter.safetensors'
    save_file({k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()},str(path))
    restored=restore(path,arm,x.size(-1),x.device)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
    return restored,dict(steps=args.steps,loss=trace,train_seconds=seconds,
         train_ids=[t['id'] for t in train],parameters=sum(p.numel() for p in model.parameters()),
         peak_bytes=torch.cuda.max_memory_allocated(),adapter_sha256=digest(path))


def restore(path,arm,width,device):
    state=load_file(str(path))
    model=Live(width,state['alphabet'].tolist(),arm)
    model.load_state_dict(state,strict=True)
    return model.eval().to(device)


def materialize(model,z,op,bank,at,kind,sample):
    fields=model.fields_live(z,op,bank,at,kind)
    vals=model.alphabet[choose(fields,sample)]
    # No compatible producer is a failure, never an invented reference.
    vals=vals.masked_fill(fields.amax(-1)<-1e8,-1)
    return torch.cat([op[...,None],vals,torch.zeros_like(vals[...,:2])],-1)


def trim(row):
    op=row[0]
    return row[:1+ARITY[op]]+[0]*(5-ARITY[op])

def permutation():
    rng=random.Random(1937)
    values=list(range(32))
    labels=values[1:]
    rng.shuffle(values)
    rng.shuffle(labels)
    return values,[0,*labels]


@torch.no_grad()
def generate(model,x,valid,permuted=False,sample=False):
    """One batched proposal, consuming only a request and the emitted prefix."""
    start=synchronize()
    ctx=model.context(x,valid)
    n=len(x)
    scopes=[Scope() for _ in range(n)]
    outputs=[[] for _ in range(n)]
    stopped=[False]*n
    active=[True]*n
    passes=[0]*n
    device=x.device
    state=None
    order,labels=permutation() if permuted else (list(range(32)),list(range(32)))
    inverse=[order.index(i) for i in range(32)]
    prev=torch.tensor([[[29,0,0,0,0,0]]]*n,device=device)
    bank=torch.zeros(n,LIMIT+1,32,device=device)
    for step in range(LIMIT+1):
        logits,z,state=model.predict(ctx,prev,step,state)
        op=choose(logits,sample)
        at=torch.tensor([[s.at] for s in scopes],device=device)
        kind=torch.tensor([[s.kind] for s in scopes],device=device)
        rows=materialize(model,z,op,bank,at,kind,sample)[:,0].tolist()
        encoded=[]
        for i,row in enumerate(rows):
            inside=trim(row)
            external=inside.copy()
            encoded.append([inside])
            if not active[i]:
                continue
            passes[i]+=1
            if row[0]==0 or step==LIMIT:
                stopped[i]=row[0]==0
                active[i]=False
                continue
            if model.live:
                for j,role in enumerate(_ROLES[row[0]],1):
                    if role=='D':
                        rank=scopes[i].size
                        external[j]=order[rank] if rank<32 else -1
                        inside[j]=rank
                    elif role in 'VSR' and model.point and row[j]>=0:
                        inside[j]=inverse[row[j]]
                    elif role in 'FL' and 0<=row[j]<32:
                        external[j]=labels[row[j]]
                if not model.point:
                    inside[:]=external
                scopes[i].append(external,step)
            outputs[i].append(external)
            if any(w==-1 for j,w in enumerate(external) if j and _ROLES[row[0]][j-1:j] in ('V','S','R','D')):
                active[i]=False
        if not any(active):
            break
        prev=torch.tensor(encoded,device=device)
        if model.point:
            bank[:,step:step+1]=model.objects(z,prev)
    duration=synchronize()-start
    return [dict(actions=a,stopped=b,passes=p,seconds=duration/n)
            for a,b,p in zip(outputs,stopped,passes,strict=True)]


@torch.no_grad()
def rollout(model,x,valid,ids,seed,rename=True):
    torch.manual_seed(seed+1)
    records=[dict(id=i,candidates=[]) for i in ids]
    for k in range(4):
        for rec,candidate in zip(records,generate(model,x,valid,sample=k>0),strict=True):
            rec['candidates'].append(candidate)
    if rename and model.live:
        for rec,candidate in zip(records,generate(model,x,valid,permuted=True),strict=True):
            rec['permuted']=candidate
    return records


@torch.no_grad()
def diagnose(model,x,valid,items,records,effects):
    rows,_,at,kinds,labels=tapes(items,model.live,effects,x.device)
    logits,z,_=model.predict(model.context(x,valid),shift(rows))
    bank=model.objects(z,rows) if model.point else None
    if model.arm in EFFECT:
        pred=model.effect(z).argmax(-1)
        for rec,guess,truth in zip(records,pred.tolist(),labels.tolist(),strict=True):
            rec['effect']=[sum(p==t for p,t in zip(guess,truth) if t>=0),sum(t>=0 for t in truth)]
    for key,op in [('teacher',logits.argmax(-1)),('teacher_op',rows[...,0])]:
        predicted=materialize(model,z,op,bank,at,kinds,False).tolist()
        for rec,item,tape in zip(records,items,predicted,strict=True):
            source=item['actions']
            tables=number(source)[1] if model.live else None
            answer=[]
            assigned=0
            for j,r in enumerate(tape[:len(source)+1]):
                r=trim(r)
                if tables and j<len(source):
                    if source[j][0] in (22,23):
                        assigned=0
                    if _ROLES[r[0]].startswith('D'):
                        # Name the next definition by the number already present.
                        r[1]=assigned
                    r=original_ids(r,tables[j])
                    assigned+=int(_ROLES[source[j][0]].startswith('D'))
                answer.append(r)
            rec[key]=answer


def get_features(model,tok,requests):
    states,valid=pad([h for _,h in cache(model,tok,[tok.encode(q,add_special_tokens=False)
                                                  for q in requests])])
    return F.layer_norm(states.float(),(states.size(-1),)),valid


def reduced(train):
    from .bench import canonical
    unique={}
    for i,t in sorted(enumerate(train),key=lambda p:p[1]['id']):
        unique.setdefault(canonical(t['actions']),i)
        if len(unique)==32:
            return list(unique.values())
    raise ValueError('fewer than 32 structures')


def main(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('RunPod BF16 CUDA required')
    model_id,revision=MODELS['small']
    path=str(args.local) if args.local else model_id
    opts=dict(local_files_only=True) if args.local else dict(revision=revision)
    tok=AutoTokenizer.from_pretrained(path,trust_remote_code=False,**opts)
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    base=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa',trust_remote_code=False,
        use_safetensors=True,**opts).eval().requires_grad_(False)
    data=json.loads(args.pairs.read_bytes())
    effects=json.loads(args.effects.read_bytes())
    layouts=json.loads(args.layouts.read_bytes())
    train=[r for r in data if r['split']=='train']
    evaluation=[r for r in data if r['split'] in ('dev','test')]
    pilot=args.stage=='pilot'
    if pilot:
        train=list(panel(train))
        assert len(train)==4
        evaluation=train
        args.arms=['pointer']
    if args.reload:
        prior=json.loads((args.reload/'metrics.json').read_bytes())
        assert prior['seed']==args.seed and prior['revision']==revision and prior['arm']!='scratch'
        assert prior['pairs_sha256']==digest(args.pairs)
        args.arms=[prior['arm']]
    args.steps=args.steps or (180 if pilot else 400)
    if args.steps<1 or len(args.arms)!=len(set(args.arms)):
        raise ValueError('invalid training schedule')
    args.out.mkdir(exist_ok=True,parents=True)
    metadata=dict(model=model_id,revision=revision,seed=args.seed,stage=args.stage,
                  torch=torch.__version__,cuda=torch.version.cuda,pairs_sha256=digest(args.pairs),
                  layouts_sha256=digest(args.layouts),effects_sha256=digest(args.effects))
    requests=[r['request'] for r in evaluation]
    keys=[r['id'] for r in evaluation]
    stock=(pilot or args.seed==19) and not args.skip_text and not args.reload
    if stock:
        before,timing=text(base,tok,requests)
    def forbidden(*args):
        raise AssertionError('unexpected text path')
    hook=base.lm_head.register_forward_pre_hook(forbidden)
    try:
        with patch.object(tok,'decode',side_effect=forbidden),patch.object(tok,'batch_decode',side_effect=forbidden), \
             patch.object(base,'generate',side_effect=forbidden):
            questions=[r['request'] for r in train]+requests
            start=synchronize()
            features=get_features(base,tok,questions)
            prefill=synchronize()-start
            count=len(train)
            for arm in args.arms:
                folder=args.out/f'{arm}-{args.seed}'
                folder.mkdir(exist_ok=False)
                metrics=dict(metadata,arm=arm,prefill_seconds=prefill,language_calls=0,
                             text_decodes=0,generate_calls=0,checkpoint='last')
                x,valid=features
                if arm=='scratch':
                    torch.manual_seed(args.seed)
                    with torch.device('cuda'):
                        random_model=AutoModelForCausalLM.from_config(base.config,torch_dtype=torch.bfloat16,
                                                           attn_implementation='sdpa').eval().requires_grad_(False)
                    random_model.lm_head.register_forward_pre_hook(forbidden)
                    start=synchronize()
                    x,valid=get_features(random_model,tok,questions)
                    metrics['prefill_seconds']=synchronize()-start
                    del random_model
                if args.reload:
                    attached=args.reload/'adapter.safetensors'
                    assert digest(attached)==prior['adapter_sha256']
                    decoder=restore(attached,arm,x.size(-1),x.device)
                    metrics.update(adapter_sha256=digest(attached),train_seconds=0,steps=0,reloaded=True)
                else:
                    indices=reduced(train) if arm=='reduced' else list(range(count))
                    decoder,fit_stats=fit(arm,[train[i] for i in indices],x[indices],valid[indices],
                                          effects,layouts,args,folder)
                    metrics.update(fit_stats)
                start=synchronize()
                records=rollout(decoder,x[count:],valid[count:],keys,args.seed)
                metrics['rollout_seconds']=synchronize()-start
                save(folder/'free.json',records)
                if arm=='combined' and args.seed==19 and not args.reload:
                    errors=rollout(decoder,x[:count],valid[:count],[t['id'] for t in train],args.seed+10,False)
                    save(folder/'train_predictions.json',errors)
                diagnose(decoder,x[count:],valid[count:],evaluation,records,effects)
                if pilot:
                    metrics['greedy_exact']=sum(p['candidates'][0]['stopped'] and
                        p['candidates'][0]['actions']==number(t['actions'])[0] for p,t in zip(records,train))
                save(folder/'predictions.json',records)
                save(folder/'metrics.json',metrics)
                (folder/'free.json').unlink()
                print(arm,'seconds',metrics['rollout_seconds'],'pilot',metrics.get('greedy_exact'),flush=True)
                del decoder
    finally:
        hook.remove()
    if stock:
        after,second=text(base,tok,requests)
        folder=args.out/f'stock-{args.seed}'
        folder.mkdir(exist_ok=False)
        save(folder/'predictions.json',[dict(id=i,before=b,after=a,before_seconds=t,after_seconds=s)
            for i,b,a,t,s in zip(keys,before,after,timing,second,strict=True)])
        if before!=after:
            raise RuntimeError('stock output changed')
    if pilot and metrics['greedy_exact']!=4:
        raise RuntimeError('pilot failed')
    print('gate passed',args.stage,args.seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('pairs','layouts','effects','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--seed',type=int,default=19)
    p.add_argument('--stage',choices=('pilot','full'),default='pilot')
    p.add_argument('--arms',choices=ARMS,nargs='+',default=list(ARMS))
    p.add_argument('--steps',type=int)
    p.add_argument('--local',type=Path)
    p.add_argument('--reload',type=Path)
    p.add_argument('--skip-text',action='store_true')
    main(p.parse_args())
