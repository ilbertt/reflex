"""Audit provenance of every correct numerical draft and diagnose structural reuse."""
from collections import Counter
import statistics
from pathlib import Path
import tempfile
import sys
from reflex.graph import inspect_graph,lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save,paired
from ..native_modality_v21.corpus import identify,key,CASES
from ..native_modality_v21.judge import _one
from .data import ANCHORS


def inspect(d,out):
    base=d/'study'
    tasks=read(d/'pilot/sealed/private.json')
    train=d/'balanced/train'
    records={t['id']:t for t in read(train/'records.json')}
    broad=[records[i] for i in read(train/'broad.json')[:4000]]
    bank=[identify(t['actions']) for t in broad]
    fingerprints={k:{t[k] for t in bank} for k in bank[0]}
    scores=read(base/'outcomes/outcomes.json')
    metrics=read(base/'metrics.json')
    primary=read(base/'predictions/direct22/w2.json')
    interventions=read(base/'outcomes/interventions.json')
    shape={}
    correct=[]
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for name in ('direct22','direct32','direct42','long4','long64','opposite','no_delta','frozen','progressive22'):
            group=read(base/f'predictions/{name}/w2.json')
            valid={i:p['actions'] for i,p in group.items() if p['stopped'] and not inspect_graph(p['actions'])['errors']}
            ids=[identify(g) for g in valid.values()]
            shape[name]=dict(valid=len(valid),distinct=len({key(p['actions']) for p in group.values()}),
                distinct_valid=len({key(g) for g in valid.values()}),lengths=Counter(len(g) for g in valid.values()),
                shapes=Counter(t['flow'] for t in ids),matching={k:sum(t[k] in pool for t in ids) for k,pool in fingerprints.items()})
        for name,arm in scores.items():
            if name.startswith(('text','stock','large','control','repair')) or not any(r['first'] for r in arm.values()):
                continue
            folder,w=name.rsplit('-',1)
            preds=read(base/f'predictions/{folder}/{w}.json')
            for task in tasks:
                i=task['id']
                if not arm[i]['first']:
                    continue
                actions=preds[i]['actions']
                ids=identify(actions)
                correct.append(dict(id=i,arm=name,cohort=task['cohort'],request=task['words'][int(w[1])],
                    text_win=scores['stock-'+w][i]['first'],actions=actions,reference=task['actions'],
                    same_dependency=ids['dependency']==identify(task['actions'])['dependency'],
                    training_overlap={k:v in fingerprints[k] for k,v in ids.items()}))
        inputs=read(d/'gen/predictions/training_errors/drafts.json')
        training=read(base/'repair-training.json')
        train_score=sum(_one(vm,inputs[t['id']],t['public']+t['hidden'])[0] for t in training if t['id'] in inputs)
        eligibility=Counter()
        for name in ('direct','spec','translate'):
            data=read(d/'gen/privileged'/name/'diagnostics.json')
            for t in tasks:
                for k,v in data[t['id']].items():
                    if k=='teacher':
                        continue
                    if v['stopped'] and not inspect_graph(v['actions'])['errors']:
                        eligibility[k+'-valid']+=1
                    if _one(vm,v,t['public']+t['hidden'])[0]:
                        eligibility[k+'-'+t['cohort']]+=1
                        if scores['stock-w2'][t['id']]['first']:
                            eligibility[k+'-stock']+=1
        contracts=read(d/'balanced/privileged.json')
        assert len({key(r['spec']) for r in contracts})==64
        assert not any((x,s) in ANCHORS for r in tasks for x,s,_,_ in r['public']+r['hidden'])
    costs={k:read(d/'gen/predictions'/k/'time2.json') for k in ['stock','large','text_text','text_mixed','text_progressive22','text_direct22']}
    pairs={}
    for arm in ('text_direct22','text_progressive22','text_mixed','text_text'):
        def outcome(k):
            return {i:r['first'] for i,r in scores[k+'-w2'].items()}
        pairs[arm]=paired(outcome(arm),outcome('stock'),22,5000)
    save(out,dict(shapes=shape,numerical_wins=correct,training_check=[train_score,len(inputs)],
        valid_privileged=eligibility,prefix_histogram=Counter(m['divergence']['index'] for m in interventions.values()),
        change_after_adaptation=pairs,text_time=costs))
    print(shape['direct22'],eligibility,len(correct),train_score)


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))
