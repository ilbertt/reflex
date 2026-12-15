"""Public decisions first. Private execution and oracle diagnostics only after lock."""
from collections import Counter
from pathlib import Path
import random
import sys
import tempfile
from ..native_modality_v19.judge import paired,nearest,read,save
from ..native_modality_v19.record import engines
from ..native_modality_v21.corpus import identify,key
from ..native_modality_v21.judge import select,score
from ..native_modality_v21.search import pool
from .interventions import analyze,audit


def score_arm(vm,public,private,predictions,decisions):
    assert {r['id'] for r in private}==set(predictions)
    assert select(vm,public,predictions)==decisions
    return score(vm,private,predictions,decisions)


def banks(root):
    train=read(root/'train/records.json')
    index={t['id']:t for t in train}
    return {name:[index[k] for k in read(root/f'train/{name}.json')[:4000]]
            for name in ('broad','left','right','narrow')}


def controls(public,bank,out):
    out.mkdir()
    for w in range(4):
        search,retrieval={},{}
        for r in public:
            i=r['id']
            trials=[dict(actions=g) for g in pool(r['words'][w],bank)]
            retrieval[i]=trials[:1]
            search[i]=trials
        save(out/f'search-w{w}.json',search)
        save(out/f'retrieval-w{w}.json',retrieval)


def collect(root):
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        for file in sorted(folder.glob('*.json')):
            if not (file.stem in ('w0','w1','w2','w3','shuffle','regenerate') or
                    folder.name in ('control','repair')):
                continue
            name=(folder.name+'-'+file.stem if folder.name in ('control','repair') else
                  folder.name+'-'+file.stem)
            records=read(file)
            yield name,{k:v if isinstance(v,list) else [v] for k,v in records.items()}


def lock(public,root,target):
    if target.exists():
        raise FileExistsError(target)
    rows=read(public)
    assert len(rows)==64 and all(set(t)=={'id','public','words'} for t in rows)
    with tempfile.TemporaryDirectory() as folder:
        vm=engines(Path(folder))[0]
        ledger={}
        for name,data in collect(root):
            assert name not in ledger and len(data)==64
            decisions=select(vm,rows,data)
            ledger[name]=dict(digest=key(data),decisions=decisions)
        if not ledger:
            raise ValueError('empty ledger')
        save(target,dict(public=key(rows),arms=ledger))
        print(len(ledger),'locked',key(ledger))


def grouped(rows,sets):
    return {group:dict(n=len(ids),**{k:sum(rows[i][k] for i in ids)
                for k in ('first','correct','any','abstain','wrong')}) for group,ids in sets.items()}


def retention(direct,control,ids):
    table=Counter((int(control[i]['first']),int(direct[i]['first'])) for i in ids)
    n=table[1,1]+table[1,0]
    return dict(both=table[1,1],only_direct=table[0,1],only_control=table[1,0],
                neither=table[0,0],denominator=n,retention=table[1,1]/n if n else None)


def cluster_delta(by_task):
    # Supply a mean contrast per goal, never per paraphrase.
    rng=random.Random(22)
    n=len(by_task)
    if not n:
        return dict(n=0)
    values=list(by_task.values())
    samples=sorted(sum(rng.choices(values,k=n))/n for _ in range(5000))
    return dict(n=n,mean=sum(values)/n,interval=[samples[125],samples[-126]])


def verify(sealed,root,ledger_path,exposure,primary,text,dest):
    rows=read(sealed/'public.json')
    lock_record=read(ledger_path)
    assert key(rows)==lock_record['public']
    ledger=lock_record['arms']
    preds=dict(collect(root))
    assert set(preds)==set(ledger) and all(key(v)==ledger[k]['digest'] for k,v in preds.items())
    private=read(sealed/'private.json')
    assert all({k:t[k] for k in ('id','words','public')}==r for t,r in zip(private,rows,strict=True))
    assert len(private)==64
    ids=[t['id'] for t in rows]
    groups={k:[r['id'] for r in private if r['cohort'] in k] for k in ('A','B','C','D','AB','CD','ABCD')}
    matrix=read(exposure)
    for cell in ('left','right','broad','narrow'):
        for flag in (True,False):
            groups[cell+('_seen' if flag else '_held')]=[i for i in ids if matrix[i][cell]==flag]
    dest.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        results={arm:score_arm(vm,rows,private,data,ledger[arm]['decisions']) for arm,data in preds.items()}
        first=primary+'-w2'
        align=analyze(vm,private,{i:l[0] for i,l in preds[first].items()})
    save(dest/'interventions.json',align)
    save(dest/'outcomes.json',results)
    metrics={arm:grouped(res,groups) for arm,res in results.items()}
    comparisons={}
    for arm,res in results.items():
        comparisons[arm]=paired({i:results[first][i]['first'] for i in ids},
                                {i:res[i]['first'] for i in ids},22,5000)
    pairs=[(r['id'],r['counterpart']) for r in private if r['counterpart'] and r['id']<r['counterpart']]
    assert len(pairs)==32
    def signature(i):
        return preds[first][i][0].get('actions')
    counterfactual=dict(pairs=len(pairs),changed=sum(signature(i)!=signature(j) for i,j in pairs),
                  both=sum(results[first][i]['first'] and results[first][j]['first'] for i,j in pairs))
    save(dest/'metrics.json',dict(arms=metrics,paired=comparisons,counterfactual=counterfactual,
        transfer=retention(results[first],results[text+'-w2'],ids),
        robustness=retention(results[first],results[primary+'-w0'],ids)))
    for name in sorted(metrics):
        print(name,metrics[name]['ABCD'])


if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='controls':
        controls(read(args[0]),banks(Path(args[1]))['broad'],Path(args[2]))
    elif mode=='lock':
        lock(*map(Path,args))
    elif mode=='score':
        verify(*map(Path,args[:4]),*args[4:6],Path(args[6]))
    else:
        raise ValueError(mode)
