"""RunPod only. Train from a training-only projection and development inputs."""
import argparse
import gc
import random
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from ..native_modality_v17.train import run
from ..native_modality_v20.diagnostic import CONTRACT
from ..native_modality_v22.gpu import (MODELS,backbone,random_model,read,checkpoint,
    trainable,text_batch,training as old_fit,restore as old_restore,free as old_free)
from ..native_modality_v22.model import detach,pad,prefix
from .network import Stack,sequence,group,FRACTIONS,teacher,decode,alias_test

DEVICE='cuda'
SMALL=(1,16,128)


def reset(base,model):
    if base is not None:
        detach(base)
    gc.collect()
    torch.cuda.empty_cache()


def load(base,tok,path):
    meta=read(path/'metadata.json')
    assert run.digest(path/'adapter.safetensors')==meta['sha256']
    if meta['arm']=='A':
        return old_restore(base,path)
    net=Stack(base,tok,meta['arm'],meta['seed'])
    state=load_file(str(path/'adapter.safetensors'))
    p=trainable(net)
    assert set(p)==set(state)
    with torch.no_grad():
        for k,v in p.items():
            v.copy_(state[k])
    net.migrate(meta['migration'][-1][1])
    return net.eval()


def questions(rows,task):
    if task=='T1':
        return ['Copy.']*len(rows),[r['tape'] for r in rows]
    if task in ('T5','T8'):
        return [r[task] for r in rows],[r['before'] for r in rows]
    field={'T3':'source','T7':'prompt','R1':'normal','R2':'prefix','R3':'structured'}[task]
    return [r[field] for r in rows],None


@torch.no_grad()
def predict(net,tok,rows,task,mode='free'):
    if not isinstance(net,Stack):
        assert task=='T3'
        return old_free(net,net.base,tok,rows,'source')
    records={}
    def forbidden(*args):
        raise AssertionError('language head used')
    hook=net.base.lm_head.register_forward_pre_hook(forbidden)
    try:
        for batch in run.chunks(rows,32):
            texts,context=questions(batch,task)
            x=pad(prefix(net.base,tok,texts))
            c=None if context is None else sequence(context,DEVICE,False)
            guide=None if mode=='free' else [r['tape'] for r in batch]
            if mode=='teacher':
                loss,gold,y=teacher(net,x,guide,c)
                parts=[dict(tape=p[:len(t)],stopped=p[len(t)]==0,
                            losses=w[:len(t)+1]) for p,t,w in zip(
                                y.argmax(-1).tolist(),guide,loss.tolist(),strict=True)]
            else:
                parts=decode(net,x,c,guide,mode)
            records.update({r['id']:p for r,p in zip(batch,parts,strict=True)})
    finally:
        hook.remove()
    return records


def fit(base,tok,a):
    rows=read(a.root/'records.json')[:a.size]
    dev=read(a.root/'dev.json')
    assert len(rows)==a.size
    if a.arm=='A':
        # Reuse actual historical trainer, including typed auxiliary loss.
        a.semantic=True
        a.random=False
        a.mode='translate'
        a.rep='R2'
        a.split='broad'
        a.wordings=1
        meta=old_fit(base,tok,a)
        meta.update(arm='A')
        run.save(a.out/'metadata.json',meta)
        detach(base)
        net=old_restore(base,a.out)
    else:
        torch.manual_seed(a.seed)
        net=Stack(base,tok,a.arm,a.seed)
        params=trainable(net)
        opt=torch.optim.AdamW([dict(params=[p for k,p in params.items() if k.startswith('base.')],lr=.00025),
                               dict(params=[net.x,net.y],lr=.002)],fused=True)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.00005)
        rng=random.Random(a.seed)
        pending=[]
        cache={}
        start=run.synchronize()
        torch.cuda.reset_peak_memory_stats()
        meta=dict(arm=a.arm,seed=a.seed,backbone=MODELS[a.model],steps=a.steps,batch=a.batch,
                  size=a.size,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  parameters=sum(p.numel() for p in params.values()),loss=[],migration=[],exposure={})
        for i in range(a.steps):
            percent=FRACTIONS[i*6//a.steps] if a.arm=='C' else 100
            if not meta['migration'] or percent!=net.percent:
                net.migrate(percent)
                meta['migration'].append([i,percent])
            while len(pending)<a.batch:
                pending.extend(rng.sample(range(a.size),a.size))
            batch=[rows[j] for j in pending[:a.batch]]
            del pending[:a.batch]
            task='T3'
            if not a.overfit:
                if i%8==6:
                    task='T1'
                if i%8 in (3,7):
                    task='T7'
                if a.arm=='E' and i%8 in (0,4):
                    task='T6'
                if a.arm=='C' and i%8 in (0,4) and percent<100:
                    task='R1' if percent<25 else 'R2' if percent<50 else 'R3'
            meta['exposure'][task]=meta['exposure'].get(task,0)+a.batch
            opt.zero_grad(set_to_none=True)
            fields={}
            if task=='T6':
                with patch.object(run,'CONTRACT',CONTRACT):
                    from ..native_modality_v22.model import Modality
                    loss=Modality.text_loss(net,*text_batch(base,tok,batch,[r['prompt'] for r in batch]))
            else:
                texts,c=questions(batch,task)
                missing=list(dict.fromkeys(t for t in texts if t not in cache))
                if missing:
                    cache.update(zip(missing,prefix(base,tok,missing),strict=True))
                x=pad([cache[t] for t in texts])
                loss_matrix,labels,_=teacher(net,x,[r['tape'] for r in batch],
                    sequence(c,DEVICE,False) if c else None)
                loss=loss_matrix.sum()/(labels>=0).sum()
                if i%20==0 or i+1==a.steps:
                    for row,vals in zip(labels.tolist(),loss_matrix.detach().tolist()):
                        for t,v in zip(row,vals):
                            if t>=0:
                                f=fields.setdefault(group(t),[0,0])
                                f[0]+=v
                                f[1]+=1
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            if i%20==0 or i+1==a.steps:
                meta['loss'].append([i+1,task,loss.item(),norm.item(),fields])
            if a.arm=='C' and a.seed==23 and (i+1)*6//a.steps!=i*6//a.steps:
                run.save(a.out/f'migration-{percent}.json',predict(net,tok,dev,'T3'))
            if (i+1)%128==0 or i+1==a.steps:
                meta.update(seconds=run.synchronize()-start,peak=torch.cuda.max_memory_allocated(),
                            sha256=checkpoint(net,a.out))
                run.save(a.out/'metadata.json',meta)
                print(a.out.name,i+1,meta['seconds'],meta['loss'][-1][:4],flush=True)
    run.save(a.out/'dev.json',predict(net,tok,dev,'T3'))
    if a.overfit:
        run.save(a.out/'recall.json',predict(net,tok,rows,'T3'))
    detach(base)


@torch.no_grad()
def conventional(base,tok,rows,task='T6'):
    prompts=[]
    for r in rows:
        if task=='T0':
            q='Copy the following function verbatim.\n'+r['source']
        elif task=='T2':
            q='Normalize spacing with four-space indentation and rename arguments to xs and s, locals in order a,b,c, indices i,j.\n'+r['variant']
        elif task=='T4':
            from .machine import ALLOWED,NAMES
            q='Translate this postfix program. A return pops state then result. End closes a branch or loop. Operators use left then right.\n'
            q+=' '.join(f'{i}={NAMES[i]}' for i in ALLOWED)+'\n'+str(r['tape'])
        else:
            q=r['prompt']
        prompts.append(dict(id=r['id'],prompt=q))
    with patch.object(run,'CONTRACT',CONTRACT):
        pred,timing=run.text_predict(base,tok,prompts,1)
    return {r['id']:dict(text=r['text'][0]) for r in pred}


def launch(data,out,plan):
    out.mkdir(exist_ok=True,parents=True)
    base=last=None
    for cell in read(plan):
        opts=dict(model='small',steps=480,batch=24,seed=23,overfit=False,size=1040)
        opts.update(cell)
        a=argparse.Namespace(**opts)
        a.root=data
        a.out=out/a.name
        a.out.mkdir()
        run.save(a.out/'config.json',cell)
        identity=(a.model,a.arm=='random')
        if last!=identity:
            del base
            gc.collect()
            torch.cuda.empty_cache()
            base,tok=backbone(MODELS[a.model])
            if identity[1]:
                base=random_model(base)
            last=identity
        if a.arm=='G':
            dev=read(data/'dev.json')
            run.save(a.out/'dev.json',conventional(base,tok,dev))
            old=tok.padding_side
            tok.padding_side='left'
            run.save(a.out/'alias.json',alias_test(base,tok,[r['source'] for r in dev]))
            tok.padding_side=old
        else:
            fit(base,tok,a)
        reset(base,a.model)
        print('complete',a.name,flush=True)


if __name__=='__main__':
    launch(*map(Path,__import__('sys').argv[1:]))
