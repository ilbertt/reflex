"""Sequential, isolated adapters over a single pinned frozen checkpoint."""
from argparse import Namespace
import gc
import os
from pathlib import Path
import sys
import torch
from .gpu import read,training,backbone,random_model,infer,MODELS,free,restore
from .model import detach
from ..native_modality_v17.train import run
from ..native_modality_v21 import controller
from ..native_modality_v19.learn import get_features


def frozen(base,tok,train,folder,steps,seed):
    index={r['id']:r for r in read(train/'records.json')}
    rows=[index[k] for k in read(train/'broad.json')[:4000]]
    x=get_features(base,tok,[r['request'] for r in rows])
    net,stats=controller.fit(rows,x,'plain',steps,seed,folder/'adapter.safetensors')
    run.save(folder/'metadata.json',stats)
    dev=read(train/'dev.json')
    samples=controller.emit(net,*get_features(base,tok,[r['request'] for r in dev]))
    run.save(folder/'development.json',{r['id']:p for r,p in zip(dev,samples)})


def old_infer(base,tok,public,head,out):
    rows=read(public)
    net=controller.load(head/'adapter.safetensors',base.config.hidden_size,'cuda')
    for j in range(4):
        x=get_features(base,tok,[r['words'][j] for r in rows])
        result=controller.emit(net,*x)
        run.save(out/f'w{j}.json',{r['id']:p for r,p in zip(rows,result,strict=True)})


def run_all(config,inputs,outputs):
    plan=read(config)
    outputs.mkdir(exist_ok=True,parents=True)
    base=tok=last=None
    for cell in plan:
        params=dict(seed=22,batch=32,steps=512,wordings=1,split='broad',size=4000,
                    stage='fit',rep='R2',model='medium',random=False,semantic=False,
                    mode='direct',head=None,only_primary=False,extras=False)
        params.update(cell)
        a=Namespace(**params)
        a.root=inputs/cell.get('input','train')
        a.out=outputs/a.name
        if a.head:
            a.head=outputs/a.head
            if a.stage!='frozen-infer':
                meta=read(a.head/'metadata.json')
                assert tuple(meta['backbone'])==MODELS[a.model]
                a.random=meta['random']
        identity=(a.model,a.random)
        if last!=identity:
            base=None
            gc.collect()
            torch.cuda.empty_cache()
            base,tok=backbone(MODELS[a.model])
            if a.random:
                base=random_model(base)
            last=identity
        a.out.mkdir(parents=True,exist_ok=False)
        run.save(a.out/'config.json',cell)
        print('BEGIN',a.name,flush=True)
        if a.stage=='fit':
            training(base,tok,a)
        elif a.stage=='frozen':
            frozen(base,tok,a.root,a.out,a.steps,a.seed)
        elif a.stage=='frozen-infer':
            old_infer(base,tok,a.root,a.head,a.out)
        elif a.stage=='train-errors':
            rows={r['id']:r for r in read(a.root/'records.json')}
            batch=[rows[k] for k in read(a.root/'broad.json')[:128]]
            net=restore(base,a.head)
            run.save(a.out/'drafts.json',free(net,base,tok,batch))
            del net
        else:
            infer(base,tok,a)
        detach(base)
        gc.collect()
        torch.cuda.empty_cache()
        print('DONE',a.name,flush=True)


if __name__=='__main__':
    run_all(*map(Path,sys.argv[1:]))
