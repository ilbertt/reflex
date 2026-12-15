"""Secondary Boat search and confirmation experiment. Never alters the direct metric."""
from collections import Counter
from itertools import islice
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save,nearest
from ..native_modality_v19.controls import suggestions
from ..native_modality_v19.live import number
from .judge import _one
from .corpus import key


def pool(request,bank):
    # Sixteen unmodified candidates. Explore at most three one-site mutations
    # of each, without using the answer to any question.
    found=nearest(request,bank,16)
    seen=set()
    ordered=[]
    def add(g):
        h=key(g)
        if h not in seen:
            seen.add(h)
            ordered.append(g)
    for g in found:
        add(g)
    for g in found:
        for candidate in islice(suggestions(g),3):
            add(candidate['actions'])
    return ordered


def similarity(graph,draft):
    def tokens(x):
        return Counter(tuple(r[:4]) for r in x)
    a,b=tokens(number(graph)[0]),tokens(draft)
    return 2*sum((a&b).values())/max(1,len(graph)+len(draft))


def order(graphs,draft):
    # One neural forward trajectory determines the ranking. Graphs are never
    # added to the common pool after seeing the trajectory or any verifier call.
    return sorted(range(len(graphs)),key=lambda j:-similarity(graphs[j],draft))


def outcome(vm,graph,xs,s):
    rc,y,t,after,_=vm(lower(graph),xs,s)
    return (rc,y,t,tuple(after))


def expected(case):
    xs,s,y,t=case
    return (6 if y is None else 0,y or 0,t,tuple(xs))


def risk(vm,development,errors,inputs):
    # Empirical probability of catching a genuine development error, with
    # symmetric beta smoothing. No final task outcomes enter this estimate.
    hits=[1]*len(inputs)
    n=0
    for row in development:
        cand=errors[row['id']][0]
        if not cand.get('stopped',False):
            continue
        try:
            lower(cand['actions'])
        except ValueError:
            continue
        if _one(vm,cand,row['public']+row['checks'])[0]:
            continue
        n+=1
        for j,(xs,s) in enumerate(inputs):
            hits[j]+=int(outcome(vm,cand['actions'],xs,s)!=outcome(vm,row['actions'],xs,s))
    return dict(n=n,weights=[h/(2+n) for h in hits])


def confirmation(application,revision,graph,answers):
    return key([application,revision,graph,answers])


def commit(known,application,revision,graph,answers,token):
    # An accepted token scopes one particular draft at one particular
    # revision. A hash commitment does not authenticate a human.
    if not answers or token!=confirmation(application,revision,graph,answers):
        raise ValueError('confirmation')
    if known and known['revision']!=revision:
        raise ValueError('stale')
    code=lower(graph)
    return dict(revision=revision+1,application=application,actions=graph,code=code,
                state=known['state'] if known else 0)


def probe(vm,graphs,probes,policy=None):
    left=list(range(len(graphs)))
    asked=[]
    # Only use the input pair to compute candidate disagreement. Query the
    # reserved oracle only for the selected question.
    predicted=[[outcome(vm,g,*case[:2]) for g in graphs] for case in probes]
    weights=policy['weights'] if policy is not None else [1.]*len(probes)
    def merit(j):
        counts=Counter(predicted[j][i] for i in left)
        ambiguity=1-sum((n/len(left))**2 for n in counts.values())
        return (ambiguity+0.01)*weights[j]
    while left and len(asked)<min(3,len(probes)):
        j=max((i for i in range(len(probes)) if i not in asked),key=merit)
        asked.append(j)
        answer=expected(probes[j])
        left=[i for i in left if predicted[j][i]==answer]
    conflict=any(len({col[i] for i in left})>1 for col in predicted)
    return dict(asked=asked,predictions=len(graphs)*len(probes),survivors=left,
                selected=left[0] if left and not conflict else None,conflict=conflict)


def compare(vm,task,bank,first,policy,prefill):
    t=perf_counter()
    graphs=pool(task['request'],bank)
    common=perf_counter()-t
    t=perf_counter()
    ranked=order(graphs,first['actions'])
    neural=perf_counter()-t+first['seconds']+prefill
    results={'pool':key(graphs),'generation':common,'neural':neural}
    for name,indices,cost in [('free',range(len(graphs)),0.),('guided',ranked,neural)]:
        start=perf_counter()
        attempts=[]
        for i in indices:
            if common+cost+perf_counter()-start>=10:
                break
            ok,status,calls,fuel=_one(vm,dict(actions=graphs[i]),task['public'])
            attempts.append(dict(index=i,ok=ok,status=status,seconds=common+cost+perf_counter()-start,
                                 calls=calls,steps=fuel))
        results[name]=attempts
    # Installation study uses a shared safety pool. Both methods see identical
    # survivors. Confirmations are simulated, never sent to the guest.
    survivors=[a['index'] for a in results['free'] if a['ok']]
    for name,learner in [('disagreement',None),('learned_probe',policy)]:
        record=probe(vm,[graphs[j] for j in survivors],task['probes'],learner)
        record['source']=survivors
        if record['selected'] is not None:
            index=survivors[record['selected']]
            answers=[task['probes'][j] for j in record['asked']]
            token=confirmation(task['id'],0,graphs[index],answers)
            commit(None,task['id'],0,graphs[index],answers,token)
            record.update(confirmed=index,scope=token)
        results[name]=record
    return graphs,results


def main(public,training,errors,preds,out):
    out.mkdir()
    rows=read(public)
    bank=read(training/'wide.json')
    development=read(training/'dev.json')
    first=read(preds)
    q=[r[:2] for r in rows[0]['probes']]
    assert len(q)==12 and all(q==[r[:2] for r in row['probes']] for row in rows)
    arms={k:{} for k in ('free','guided','retrieval','disagreement','learned_probe')}
    logs={}
    with tempfile.TemporaryDirectory() as folder:
        vm=engines(Path(folder))[0]
        policy=risk(vm,development,read(errors),q)
        for row in rows:
            i=row['id']
            graphs,r=compare(vm,row,bank,first[i][0],policy,first[i][0]['prefill'])
            for name in ('free','guided'):
                arms[name][i]=[dict(actions=graphs[a['index']]) for a in r[name]]
            arms['retrieval'][i]=[dict(actions=graphs[0])]
            for name in ('disagreement','learned_probe'):
                j=r[name].get('confirmed')
                arms[name][i]=[] if j is None else [dict(actions=graphs[j])]
            logs[i]=r
    save(out/'log.json',dict(policy=policy,decisions=logs))
    for k,data in arms.items():
        save(out/(k+'.json'),data)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
