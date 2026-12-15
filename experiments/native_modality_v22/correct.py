"""One-edit feedback policy estimated from genuine development errors on Boat."""
from collections import Counter
from itertools import islice
from pathlib import Path
import sys
import tempfile
from reflex.graph import inspect_graph
from ..native_modality_v19.controls import suggestions
from ..native_modality_v19.judge import read,save
from ..native_modality_v19.record import engines
from ..native_modality_v21.feedback import observation
from ..native_modality_v21.judge import _one
from ..native_modality_v20.corpus import topology


def features(record):
    counts=record['counters']
    # Keep the observed error pattern independent of the candidate edit.
    return (record['valid'],counts.get('passed',0),counts.get('fault',0)>0,
            counts.get('zero',0)>0,counts.get('branches',0)>0,
            tuple(int(e['passed']) for e in record['details']))


def edit_key(c,actions):
    op,j,k,*args=c['command']
    old=actions[j][0] if j<len(actions) else 0
    new=c['actions'][j][0] if j<len(c['actions']) else 0
    return c['category'],op,k,old,new


def fit(vm,traced,tape,tasks,predictions):
    totals=Counter()
    correct=Counter()
    traces=[]
    for r in tasks:
        p=predictions[r['id']]
        obs=observation(traced,tape,r['public'],p)
        if not obs['valid'] or obs['counters']['passed']==6:
            continue
        graph=p['actions']
        trace=dict(id=r['id'],draft=p,obs=obs,edits=[],different_flow=topology(graph)!=topology(r['actions']))
        for c in islice(suggestions(graph),64):
            passed=_one(vm,c,r['public']+r['hidden'])[0]
            vector=edit_key(c,graph)
            for k in ((vector,features(obs)),(vector,features(obs)[:3]),(vector,()),(vector[:1],())):
                totals[k]+=1
                correct[k]+=int(passed)
            trace['edits'].append(dict(command=c['command'],passed=passed))
        traces.append(trace)
    def predict(edit,obs):
        # Shrink sparse conditional frequencies toward their simpler parents.
        posterior=0.
        for k in ((edit[:1],()),(edit,()),(edit,obs[:3]),(edit,obs)):
            posterior=(correct[k]+2*posterior)/(totals[k]+2)
        return posterior
    return predict,traces


def evaluate(dev,dev_preds,public,preds,dest):
    dest.mkdir()
    output={m:{} for m in ('learned','deterministic','shuffled')}
    with tempfile.TemporaryDirectory() as tmp:
        vm,traced,tape=engines(Path(tmp))
        model,traces=fit(vm,traced,tape,read(dev),read(dev_preds))
        rows=read(public)
        guesses=read(preds)
        obs=[observation(traced,tape,r['public'],guesses[r['id']]) for r in rows]
        for j,row in enumerate(rows):
            i=row['id']
            p=guesses[i]
            graph=p['actions']
            candidates=list(islice(suggestions(graph),64)) if obs[j]['valid'] else []
            for name in output:
                if not candidates:
                    output[name][i]=[]
                    continue
                signal=features(obs[j-1] if name=='shuffled' else obs[j])
                if name=='deterministic':
                    winner=candidates[0]
                else:
                    winner=max(candidates,key=lambda c:model(edit_key(c,graph),signal))
                output[name][i]=[winner]
    save(dest.parent/'repair_supervision.json',traces)
    save(dest.parent/'observations.json',obs)
    for name,rows in output.items():
        save(dest/(name+'.json'),rows)
    print(len(traces),'wrong valid drafts',sum(any(e['passed'] for e in t['edits']) for t in traces),'repairable')


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
