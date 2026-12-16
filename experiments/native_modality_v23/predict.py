"""RunPod. Free human inputs first, privileged controls only after collection."""
import gc
import sys
from pathlib import Path
import torch
from ..native_modality_v17.train import run
from ..native_modality_v22.gpu import read,MODELS,backbone,random_model,restore,teacher
from ..native_modality_v22.model import pad,prefix,emit,detach
from .train import conventional,predict,load
from .network import Stack
from .plans import CENTRAL,SEEDS


def heads(root,model,selected,mode):
    for arm in CENTRAL:
        if arm=='A' and mode=='direct':
            continue
        if mode=='guided' and arm!=selected:
            continue
        for seed in SEEDS if mode=='translation' else (23,):
            path=root/f'{arm}-{seed}'
            meta=read(path/'metadata.json')
            assert tuple(meta['backbone'])==MODELS[model]
            yield arm,path


@torch.no_grad()
def historical(data,folder,output):
    base,tok=backbone(MODELS['medium'])
    net=restore(base,folder)
    rows=read(data/'privileged.json')
    assert len(rows)==64
    report={}
    for batch in run.chunks(rows,12):
        h=pad(prefix(base,tok,[r['source'] for r in batch]))
        stats=teacher(net,h,batch)
        generated=emit(net,h)
        for t,s,p in zip(batch,stats,generated,strict=True):
            report[t['id']]=dict(teacher=s,free=p)
    lengths={}
    for name in ('fit22','privileged'):
        words=[r['source'] for r in read(data/(name+'.json'))]
        ids=tok(words,add_special_tokens=False,truncation=False).input_ids
        assert all(tok.decode(z,clean_up_tokenization_spaces=False)==w for z,w in zip(ids,words,strict=True))
        lengths[name]=list(map(len,ids))
    run.save(output/'translation22.json',dict(records=report,lengths=lengths))


def experiment(data,root,out,model,selected,mode):
    out.mkdir()
    if mode=='historical':
        return historical(data,root,out)
    assert mode in ('direct','translation','guided')
    base,tok=backbone(MODELS[model])
    sets=('test','fresh','history')
    if mode=='direct':
        public={k:read(data/f'public-{k}.json') for k in sets}
        assert all(set(r)=={'id','prompt'} for rows in public.values() for r in rows)
        for k,rows in public.items():
            run.save(out/f'G-{k}.json',conventional(base,tok,rows))
    elif mode=='translation':
        src={k:read(data/f'source-{k}.json') for k in sets}
        assert all(set(r)=={'id','source'} for rows in src.values() for r in rows)
        z=Stack(base,tok,'index',23)
        run.save(out/'index-test.json',predict(z,tok,src['test'],'T3'))
        del z
    else:
        test=read(data/'guided.json')
        for t in ('T0','T2','T4'):
            run.save(out/(t+'.json'),conventional(base,tok,test,t))
        run.save(out/'lengths.json',{r['id']:{k:len(tok.encode(r[k],add_special_tokens=False))
                 for k in ('source','normal','prefix','structured')} for r in test})
    for arm,path in heads(root,model,selected,mode):
        if arm=='random':
            base=random_model(base)
        net=load(base,tok,path)
        print(mode,path.name,flush=True)
        if mode=='direct':
            for k,rows in public.items():
                run.save(out/f'{path.name}-{k}.json',predict(net,tok,rows,'T7'))
                if arm in (selected,'C','D','E'):
                    run.save(out/f'text-{path.name}-{k}.json',conventional(base,tok,rows))
            if arm==selected:
                edits=read(data/'change.json')
                for t in ('T5','T8'):
                    run.save(out/(t+'.json'),predict(net,tok,edits,t))
        elif mode=='translation':
            for k,rows in src.items():
                if k=='test' or (arm in (selected,'A') and path.name.endswith('-23')):
                    run.save(out/f'{path.name}-{k}.json',predict(net,tok,rows,'T3'))
        else:
            for task in ('T1','R1','R2','R3'):
                run.save(out/(task+'.json'),predict(net,tok,test,task))
            for guide in ('teacher','ops','args','control','first'):
                run.save(out/(guide+'.json'),predict(net,tok,test,'T3',guide))
        del net
        detach(base)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    experiment(*map(Path,sys.argv[1:4]),*sys.argv[4:])
