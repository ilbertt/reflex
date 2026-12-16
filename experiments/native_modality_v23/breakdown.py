"""Conditional execution rates and paired diagnostic contrasts, run on Boat."""
from collections import Counter
import hashlib
from pathlib import Path
import random
import sys
import tempfile
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.corpus import identify
from .score import judge,summary
from .plans import SEEDS,CENTRAL
from .machine import graph
from .ladder import encode
from .generate import shape


def interval(differences):
    rnd=random.Random(23)
    n=len(differences)
    boot=sorted(sum(rnd.choices(differences,k=n))/n for _ in range(5000))
    return dict(mean=sum(differences)/n,interval95=[boot[125],boot[4874]],tasks=n)


def diagnostic(vm,lab,gen,study):
    data=read(study/'decisions.json')
    primary=read(study/'metrics.json')['selected']
    selected=primary.split('-')[0]
    profile=read(study/'profile.json')['records']
    train=read(lab/'train.json')
    test=read(lab/'test.json')
    def ok(key,i):
        return int(data[key][i]['ok'])
    def by_seeds(a,b):
        return interval([sum(ok(f'{a}-{s}',i)-ok(f'{b}-{s}',i) for s in SEEDS)/len(SEEDS)
                         for i in data[primary]])
    contrasts={b:by_seeds(selected,b) for b in CENTRAL}
    contrasts.update(migration=by_seeds('C','D'),initialization=by_seeds('D','F'),
                     frozen=by_seeds('D','B'),pretraining=by_seeds('D','random'))
    by={}
    keys=('T0','T1','T2',primary,'A-23','T4','R1','R2','R3','control','ops','args','first')
    def subgroup(field,cut):
        chunk=[r for r in test if cut(r)]
        by[field]=dict(n=len(chunk),**{k:sum(ok(k,r['id']) for r in chunk) for k in keys})
    for key in ('familiar_stack','familiar_dependencies'):
        for val in (True,False):
            subgroup(f'{key}-{val}',lambda r:profile[r['id']][key]==val)
    for name,getter in [('distance',lambda r:profile[r['id']]['max_back']),
                        ('length',lambda r:len(r['tape'])),
                        ('tree',lambda r:profile[r['id']]['tree_nodes'])]:
        median=sorted(map(getter,test))[len(test)//2]
        subgroup(f'{name}<={median}',lambda r:getter(r)<=median)
        subgroup(f'{name}>{median}',lambda r:getter(r)>median)
    literals={t for r in train for t in r['tape'] if t>=32}
    unseen=lambda r:any(t>=32 and t not in literals for t in r['tape'])
    subgroup('new_literal',unseen)
    subgroup('seen_literals_only',lambda r:not unseen(r))
    subgroup('one_binary_L1',lambda r:r['level']==1)
    groups={}
    for k in ('T5','T8'):
        groups[k]={}
        for j,name in enumerate(('operation','constant','binding','inversion','conditional','loop_body')):
            subset=[i for i in data[k] if i.startswith(f'edit-{j}-')]
            assert len(subset)==4
            groups[k][name]=[sum(ok(k,i) for i in subset),len(subset)]
    exact={identify(r['actions'])['exact'] for r in train}
    dependencies={identify(r['actions'])['dependency'] for r in train}
    transforms={}
    for split in ('test','fresh','history'):
        rows=read(lab/f'{split}.json')
        native=read(gen/f'direct/{primary}-{split}.json')
        via=judge(vm,rows,read(gen/f'offline/via-{split}.json'))
        alias=read(gen/f'offline/alias-{split}.json')
        assert alias==read(gen/f'direct/G-{split}.json')
        assert judge(vm,rows,alias)==data['stock-'+split]
        trans=read(gen/f'translation/{primary}-{split}.json')
        successes=[]
        representable=[]
        stock={i for i,v in data['stock-'+split].items() if v['ok']}
        for r in rows:
            i=r['id']
            try:
                t=encode(r['source'])
                g=graph(t)
                ref=judge(vm,[r],{i:dict(tape=t,stopped=True)})[i]
                assert ref['ok']
                representable.append(i)
            except (ValueError,KeyError,IndexError):
                pass
            if ok(primary+'-'+split,i):
                ids=identify(graph(native[i]['tape']))
                successes.append(dict(id=i,exact_training=ids['exact'] in exact,
                    familiar_dependencies=ids['dependency'] in dependencies,
                    dependency=ids['dependency'],prompt=r['prompt'],tape=native[i]['tape']))
        transforms[split]=dict(covered_reference_sources=len(representable),
            stock=len(stock),via_correct_source=sum(via[i]['ok'] for i in stock),
            via_total=sum(v['ok'] for v in via.values()),
            reference_on_stock=sum(ok(f'T3-{selected}-{split}',i) for i in stock),
            direct_on_stock=sum(ok(primary+'-'+split,i) for i in stock),
            translated_on_supported=sum(ok(f'T3-{selected}-{split}',i) for i in representable),
            successes=successes,novel=len({t['dependency'] for t in successes if not t['familiar_dependencies']}))
    sweep={}
    for name in ('C','D'):
        for percent in (0,10,25,50,75,100):
            output=read(gen/f'offline/{name}-{percent}.json')
            if percent==100:
                assert output==read(gen/f'translation/{name}-23-test.json')
            sweep[f'{name}-{percent}']=summary(test,judge(vm,test,output))
    return dict(contrasts=contrasts,by=by,changes=groups,transfers=transforms,sweep=sweep,
                aliases=read(gen/'offline/alias.json'))


def hashes(gen):
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    results={}
    for arm in CENTRAL:
        for seed in SEEDS:
            folder=gen/f'{arm}-{seed}'
            m=read(folder/'metadata.json')
            assert m['seed']==seed and m['arm']==arm and m['steps']==480 and m['batch']==24
            assert digest(folder/'adapter.safetensors')==m['sha256']
            results[folder.name]=m['sha256']
    return results


if __name__=='__main__':
    lab,gen,study=map(Path,sys.argv[1:])
    with tempfile.TemporaryDirectory() as work:
        result=diagnostic(engines(Path(work))[0],lab,gen,study)
    save(study/'breakdown.json',result)
    save(study/'adapters.json',hashes(gen))
