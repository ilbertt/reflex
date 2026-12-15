"""One auditable training cell per invocation. Run exclusively on RunPod."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from ..native_modality_v17.train import run
from ..native_modality_v20.diagnostic import CONTRACT
from ..native_modality_v21.gpu import backbone,random_model
from .model import Modality,attach,emit,pad,prefix,tapes,OFFSET,DEPTH

MODELS={
    'small':('Qwen/Qwen2.5-Coder-0.5B-Instruct','ea3f2471cf1b1f0db85067f1ef93848e38e88c25'),
    'medium':('Qwen/Qwen2.5-Coder-1.5B-Instruct','2e1fd397ee46e1388853d2af2c993145b0f1098a'),
    'large':('Qwen/Qwen2.5-Coder-7B-Instruct','c03e6d358207e414f1eca0bb1891e29f1db0e242')}
MODES=('direct','mixed','progressive','text','translate','spec')
DEVICE='cuda'


def read(path):
    return json.loads(path.read_bytes())


def schedule(kind,step,steps):
    if kind=='mixed':
        return 'text' if step%4==0 else 'direct'
    if kind=='progressive':
        phase=step*4//steps
        return ('text','translate','text' if step%2==0 else 'direct','direct')[phase]
    return kind


def trainable(net):
    return {k:v for k,v in net.named_parameters() if v.requires_grad}


def checkpoint(net,folder):
    file=folder/'adapter.safetensors'
    tmp=file.with_suffix('.partial')
    state={k:p.detach().cpu().contiguous() for k,p in trainable(net).items()}
    save_file(state,str(tmp))
    tmp.replace(file)
    loaded=load_file(str(file))
    assert set(loaded)==set(state) and all(torch.equal(loaded[k],p) for k,p in state.items())
    return run.digest(file)


def restore(base,folder):
    meta=read(folder/'metadata.json')
    attach(base)
    net=Modality(base,meta['representation']).to(DEVICE)
    assert run.digest(folder/'adapter.safetensors')==meta['sha256']
    state=load_file(str(folder/'adapter.safetensors'))
    params=trainable(net)
    assert set(state)==set(params)
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(state[name])
    return net.eval()


def text_batch(base,tok,batch,questions):
    prompts=[run.chat(tok,q) for q in questions]
    answers=[tok.encode(r['source'],add_special_tokens=False)+[tok.eos_token_id] for r in batch]
    combined=[x+y[:-1] for x,y in zip(prompts,answers)]
    # Prefix states include each answer token only when predicting its successor.
    states=prefix(base,tok,combined)
    labels=[torch.tensor([-1]*(len(x)-1)+y,device=DEVICE) for x,y in zip(prompts,answers)]
    return pad(states),torch.nn.utils.rnn.pad_sequence(labels,batch_first=True,padding_value=-1)


@torch.no_grad()
def free(net,base,tok,rows,which='request',samples=False):
    start=run.synchronize()
    states=prefix(base,tok,[r[which] for r in rows])
    elapsed=run.synchronize()-start
    records={}
    for j in range(0,len(rows),16):
        h=pad(states[j:j+16])
        start=run.synchronize()
        batch=emit(net,h,sample=samples)
        dt=(run.synchronize()-start)/len(batch)
        for r,c in zip(rows[j:j+16],batch):
            records[r['id']]=dict(c,prefill=elapsed/len(rows),seconds=dt)
    return records


def training(base,tok,a):
    bank={r['id']:r for r in read(a.root/'records.json')}
    keys=read(a.root/(a.split+'.json'))[:a.size]
    assert a.size==len(keys)==len(set(keys))
    train=[bank[k] for k in keys]
    dev=read(a.root/'dev.json')
    torch.manual_seed(a.seed)
    attach(base)
    net=Modality(base,a.rep).to(DEVICE)
    if a.semantic:
        net.semantic(tok)
    dense=tapes(train,a.rep,DEVICE)
    spec=torch.tensor([t['spec'] for t in train],device=DEVICE)
    params=trainable(net)
    deltas=[p for k,p in params.items() if k.startswith('base.')]
    heads=[p for k,p in params.items() if not k.startswith('base.')]
    assert len(deltas)==DEPTH*8
    opt=torch.optim.AdamW([dict(params=deltas,lr=.00025),dict(params=heads,lr=.0015)],fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.00005)
    meta=dict(mode=a.mode,backbone=MODELS[a.model],random=a.random,seed=a.seed,
              representation=a.rep,semantic=a.semantic,split=a.split,pool=a.size,
              steps=a.steps,batch=a.batch,wordings=a.wordings,parameters=sum(p.numel() for p in params.values()),
              lora=sum(p.numel() for p in deltas),torch=str(torch.__version__),
              device=torch.cuda.get_device_name(),loss=[],updates={},checkpoints=[])
    # Draw identical task IDs in each matched arm, cycling seeded permutations.
    ids=random.Random(a.seed)
    forms=random.Random(10000+a.seed)
    pending=[]
    used=set()
    cache={}
    unique_forms=set()
    start=run.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with patch.object(run,'CONTRACT',CONTRACT):
        for step in range(a.steps):
            if len(pending)<a.batch:
                pending+=ids.sample(range(a.size),a.size)
            selected,pending=pending[:a.batch],pending[a.batch:]
            used.update(selected)
            batch=[train[i] for i in selected]
            variants=[forms.randrange(a.wordings) for i in selected]
            unique_forms.update(zip(selected,variants))
            qs=[row['words'][k] for row,k in zip(batch,variants)]
            mode=schedule(a.mode,step,a.steps)
            meta['updates'][mode]=meta['updates'].get(mode,0)+1
            opt.zero_grad(set_to_none=True)
            if mode=='text':
                loss=net.text_loss(*text_batch(base,tok,batch,qs))
            else:
                if mode=='translate':
                    qs=[r['source'] for r in batch]
                if mode=='spec':
                    qs=['typed relation']*len(batch)
                missing=list(dict.fromkeys(q for q in qs if q not in cache))
                if missing:
                    if len(cache)+len(missing)>5000:
                        cache.clear()
                        missing=list(dict.fromkeys(qs))
                    cache.update(zip(missing,prefix(base,tok,missing),strict=True))
                inputs=pad([cache[q] for q in qs])
                index=torch.tensor(selected,device=DEVICE)
                loss=net.loss(inputs,tuple(t[index] for t in dense),spec[index],mode=='spec')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            if step%20 in (0,1) or step==a.steps-1:
                meta['loss'].append([step+1,mode,loss.item(),norm.item()])
            if (a.mode=='progressive' and (step+1)%(a.steps//4)==0 and step+1<a.steps
                and a.seed==22):
                rng=torch.cuda.get_rng_state()
                run.save(a.out/f'progress-{step+1}.json',free(net,base,tok,dev[:4]))
                partial,_=run.text_predict(base,tok,[dict(id=r['id'],prompt=r['request']) for r in dev[:4]],1)
                run.save(a.out/f'language-{step+1}.json',partial)
                torch.cuda.set_rng_state(rng)
            if (step+1)%128==0 or step==a.steps-1:
                meta.update(seen=len(used),forms=len(unique_forms),sha256=checkpoint(net,a.out),
                            seconds=run.synchronize()-start,peak_bytes=torch.cuda.max_memory_allocated())
                meta['checkpoints'].append([step+1,meta['sha256']])
                run.save(a.out/'metadata.json',meta)
                print(a.out.name,step+1,meta['loss'][-1],meta['seconds'],flush=True)
        if a.mode not in ('text','translate','spec'):
            run.save(a.out/'development.json',free(net,base,tok,dev))
        if a.mode=='text' or a.mode=='mixed' or a.mode=='progressive':
            records,stats=run.text_predict(base,tok,[dict(id=r['id'],prompt=r['request']) for r in dev],1)
            run.save(a.out/'dev_text.json',records)
            run.save(a.out/'dev_timing.json',stats)
    return meta


def teacher(net,data,rows):
    tape=tapes(rows,net.rep,DEVICE)
    gold,valid,_,_=tape
    with torch.no_grad():
        logits,fields,intents=net.forced(data,tape)
        active=valid[:,:,None]&net.used[gold[:,:,0]]
        targets=gold[:,:,1:4]
        right=(fields.argmax(-1)-OFFSET==targets)&active
        return [dict(op=[int(((a.argmax(-1)==y[:,0])&mask).sum()),int(mask.sum())],
                    fields=[int(vals.sum()),int(parts.sum())]) for a,y,mask,vals,parts
                in zip(logits,gold,valid,right,active)]


@torch.no_grad()
def infer(base,tok,a):
    rows=read(a.root)
    net=restore(base,a.head) if a.head else None
    if a.stage=='privileged':
        assert net is not None
        from .representation import encode
        records={}
        for batch in run.chunks(rows,12):
            guide=[encode(t['actions'],net.rep) for t in batch]
            human=pad(prefix(base,tok,[r['words'][2] for r in batch]))
            truth=torch.tensor([r['spec'] for r in batch],device=DEVICE)
            neutral=pad(prefix(base,tok,['typed relation']*len(batch)))
            out={'teacher':teacher(net,human,batch)}
            if a.mode=='spec':
                out['spec']=emit(net,neutral,spec=truth)
            elif a.mode=='translate':
                out['translation']=emit(net,pad(prefix(base,tok,[r['source'] for r in batch])))
            else:
                for mode in ('plan','bindings'):
                    out[mode]=emit(net,human,guide=guide,mode=mode)
            records.update({r['id']:{k:v[i] for k,v in out.items()} for i,r in enumerate(batch)})
        run.save(a.out/'diagnostics.json',records)
        return
    assert all(set(r) in ({'id','words'},{'id','request'}) for r in rows)
    for k in range(4 if 'words' in rows[0] and not a.only_primary else 1):
        word=k if not a.only_primary else 2
        items=[dict(id=r['id'],request=r['words'][word] if 'words' in r else r['request']) for r in rows]
        if a.stage=='text':
            with patch.object(run,'CONTRACT',CONTRACT):
                recs,timing=run.text_predict(base,tok,[dict(id=r['id'],prompt=r['request']) for r in items],1)
            run.save(a.out/f'w{word}.json',{r['id']:dict(text=r['text'][0]) for r in recs})
            run.save(a.out/f'time{word}.json',timing)
        else:
            assert net is not None
            run.save(a.out/f'w{word}.json',free(net,base,tok,items))
            if a.extras and word==2:
                shuffled=[dict(id=r['id'],request=items[i-1]['request']) for i,r in enumerate(items)]
                run.save(a.out/'shuffle.json',free(net,base,tok,shuffled))
                torch.manual_seed(a.seed+1)
                run.save(a.out/'regenerate.json',free(net,base,tok,items,samples=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','direct','text','privileged'])
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--model',choices=MODELS,default='medium')
    parser.add_argument('--mode',choices=MODES,default='direct')
    parser.add_argument('--rep',choices=['R1','R2'],default='R2')
    parser.add_argument('--head',type=Path)
    parser.add_argument('--split',choices=['broad','narrow','left','right'],default='broad')
    for key,value in [('size',4000),('steps',512),('batch',32),('seed',22),('wordings',1)]:
        parser.add_argument('--'+key,type=int,default=value,choices=[1,4] if key=='wordings' else None)
    for key in ('semantic','random','only-primary','extras'):
        parser.add_argument('--'+key,action='store_true')
    args=parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args.out.mkdir(parents=True,exist_ok=False)
    net,tokenizer=backbone(MODELS[args.model])
    if args.head:
        meta=read(args.head/'metadata.json')
        assert tuple(meta['backbone'])==MODELS[args.model]
        args.random=meta['random']
    if args.random:
        net=random_model(net)
    if args.stage=='fit':
        training(net,tokenizer,args)
    else:
        infer(net,tokenizer,args)
