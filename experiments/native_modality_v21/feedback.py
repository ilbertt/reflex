"""Boat. Development selection, numerical trace compression and isolated edits."""
from collections import Counter
from itertools import islice
import math
from pathlib import Path
import sys
import tempfile

from reflex.graph import lower, inspect_graph
from reflex.regions import transaction
from ..native_modality_v19.record import engines, coverage, transitions
from ..native_modality_v19.controls import suggestions
from ..native_modality_v19.judge import read, save
from ..native_modality_v19.live import number
from ..native_modality_v20.corpus import topology
from .judge import select,score


def observation(run,tape,public,candidate):
    """Six exact public examples and only machine-observable fields."""
    actions=candidate.get('actions',[])
    diag=inspect_graph(actions)
    valid=candidate.get('stopped',True) and not diag['errors']
    code=diag['rows'] if valid else []
    scope=coverage(actions,code) if valid else None
    counts=Counter()
    bits=[int(valid),int(candidate.get('stopped',True)),len(actions)/96,len(diag['blocks'])/32,
          len(diag['unresolved'])/32,len(diag['open'])/32]
    details=[]
    def scale(x):
        return math.copysign(math.log1p(abs(x))/10,x)
    for xs,s,y,t in public:
        if valid:
            result=run(code,xs,s)
            rc,val,st,after,steps=result
            spans=list(transitions(tape,result,code,scope))
        else:
            rc,val,st,after,steps,spans=-1,0,s,xs,0,[]
        want=6 if y is None else 0
        passed=(rc,val,st,after)==(want,y or 0,t,xs)
        counts['passed']+=int(passed)
        counts['branches']+=sum(e['op']==15 for e in spans)
        counts['zero']+=sum(bool(e['zero']) for e in spans)
        counts['fault']+=int(rc>0)
        counts['writes']+=sum(len(e['writes']) for e in spans)
        counts['fuel']+=steps
        before=spans[-1]['inputs'][:8] if spans else [0]*8
        bits.extend([int(passed),rc/10,want/10,scale(val),scale(st),
                     scale(val-(y or 0)),scale(st-t),scale(before[0]),scale(before[2])])
        details.append(dict(got=[rc,val,st,after,steps],passed=passed,registers=before,
                 branch_path=[[e['block'],e['zero']] for e in spans if e['op']==15][:64]))
    bits.extend([scale(counts['branches']),scale(counts['zero']),counts['fault']/6,
                 min(1.,counts['fuel']/300000)])
    assert len(bits)==64
    return dict(vector=bits,valid=valid,counters=dict(counts),details=details)


def edit_script(base,target):
    """One isolated numerical splice, aligned to block boundaries."""
    if base==target:
        return []
    n=0
    while n<min(len(base),len(target)) and base[n]==target[n]:
        n+=1
    while n and not all(n==len(g) or g[n][0] in (22,23) for g in (base,target)):
        n-=1
    suffix=0
    for k in range(1,min(len(base),len(target))-n+1):
        if base[-k]!=target[-k]:
            break
        if base[-k][0] in (22,23):
            suffix=k
    payload=target[n:len(target)-suffix]
    return [[30,n,len(base)-n-suffix,*[x for r in payload for x in r]]]


def splice(base,target):
    script=edit_script(base,target)
    result=transaction(base,script)
    if not script:
        return result,script,0
    _,start,size,*words=script[0]
    blocks=max(sum(r[0]==23 for r in base[start:start+size]),
               sum(r[0]==23 for r in target[start:start+len(words)//6]))
    return result,script,blocks


def examples(rows):
    return [dict(r,hidden=r['checks']) for r in rows]


def choose_dev(rows,folder,out):
    dev=examples(rows)
    reports={}
    order=['effect','plain','align']
    with tempfile.TemporaryDirectory() as tmp:
        vm,_,_=engines(Path(tmp))
        for arm in order:
            preds=read(folder/arm/'development.json')
            decisions=select(vm,dev,preds)
            verdicts=score(vm,dev,preds,decisions)
            reports[arm]=[sum(s['first'] for s in verdicts.values()),
                sum(c[0]['stopped'] and not inspect_graph(c[0]['actions'])['errors']
                    for c in preds.values())]
    best=max(order,key=lambda arm:reports[arm])
    save(out,dict(primary=best,metrics=reports))
    print(best,reports)


def collect(rows,predictions,out,training):
    out.mkdir()
    signals={}
    pairs=[]
    traces={}
    with tempfile.TemporaryDirectory() as tmp:
        vm,run,tape=engines(Path(tmp))
        for task in rows:
            ident=task['id']
            p=predictions[ident][0]
            record=observation(run,tape,task['public'],p)
            traces[ident]=record
            signals[ident]=record['vector']
            if not training or record['counters']['passed']==6:
                continue
            gold=number(task['actions'])[0]
            # Only a valid previous graph can qualify for multi-block repair.
            base=p['actions'] if record['valid'] else []
            try:
                repaired,script,blocks=splice(base,gold)
            except ValueError:
                # Detached or otherwise nontransactional graph. Record a rebuild.
                base=[]
                repaired,script,blocks=splice([],gold)
            assert repaired==gold
            assert all(vm(lower(gold),x,s)[:4]==(6 if y is None else 0,y or 0,t,x)
                       for x,s,y,t in task['public']+task['checks'])
            record.update(start=p,edit=script,changed_blocks=blocks,
                multi=bool(base and blocks>=2 and topology(base)!=topology(gold)),
                rebuild=not base)
            pairs.append(dict(id=ident,request=task['request'],actions=gold,labels=task['labels'],
                              observation=record['vector']))
    save(out/'observations.json',signals)
    save(out/'traces.json',traces)
    if training:
        save(out/'errors.json',pairs)
        print('errors',len(pairs),'multi',sum(t.get('multi',False) for t in traces.values()))


if __name__=='__main__':
    mode,rows,preds,out=sys.argv[1:]
    if mode=='select':
        choose_dev(read(rows),Path(preds),Path(out))
    else:
        assert mode in ('train','public')
        collect(read(rows),read(preds),Path(out),mode=='train')
