"""Post-lock descriptive controls. Never feed into training or selection."""
from pathlib import Path
import re
import sys
import tempfile
from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines


def pairs(vm,lab):
    from .generate import verify,cases,describe,shape,signature
    fitted=read(lab/'train.json')
    seen={signature(r['tape']) for r in fitted}
    for ref in read(lab/'fresh.json'):
        def substitute(text):
            return re.sub(r'\b1([345])\b',r'\1',text)
        new=dict(id=ref['id'],level=ref['level'],prompt=substitute(ref['prompt']),source=substitute(ref['source']))
        assert new['source']!=ref['source'] and new['prompt']!=ref['prompt']
        verify(vm,new,cases())
        assert shape(new['tape'])==shape(ref['tape'])
        for r in (ref,new):
            r['controlled']=describe(r['normal'])
            r['seen']=signature(r['tape']) in seen
        yield ref,new


def prepare(vm,lab,out):
    inputs=[]
    for a,b in pairs(vm,lab):
        inputs.append(dict(id=b['id'],prompt=b['prompt'],source=b['source'],
                           original=a['controlled'],changed=b['controlled']))
    save(out,inputs)


def infer(inputs,gen,out):
    from .train import backbone,load,MODELS,predict
    base,tok=backbone(MODELS['small'])
    net=load(base,tok,gen/'D-23')
    rows=read(inputs)
    out.mkdir()
    for key in ('prompt','original','changed','source'):
        items=[dict(id=r['id'],prompt=r[key],source=r[key]) for r in rows]
        save(out/(key+'.json'),predict(net,tok,items,'T3' if key=='source' else 'T7'))


def score(vm,lab,gen,out):
    from .score import judge,summary
    a,b=map(list,zip(*pairs(vm,lab)))
    results={}
    for k,rows,file in [('natural',a,'direct/D-23-fresh'),('controlled',a,'factor/original'),
                        ('source',a,'translation/D-23-fresh'),('seen_natural',b,'factor/prompt'),
                        ('seen_controlled',b,'factor/changed'),('seen_source',b,'factor/source')]:
        pred=read(gen/(file+'.json'))
        table=judge(vm,rows,pred)
        results[k]=dict(summary(rows,table),wins=[i for i,v in table.items() if v['ok']],
                        training_signature=[r['id'] for r in rows if r['seen']],
                        changed=sum(pred[r['id']]!=read(gen/'direct/D-23-fresh.json')[r['id']] for r in rows))
    save(out,results)


if __name__=='__main__':
    mode=sys.argv[1]
    args=list(map(Path,sys.argv[2:]))
    if mode=='infer':
        infer(*args)
    else:
        with tempfile.TemporaryDirectory() as work:
            {'score':score,'prepare':prepare}[mode](engines(Path(work))[0],*args)
