"""Paired, task-clustered metrics. Only for locked, completed trials."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from reflex.graph import inspect_graph,lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save,paired
from ..native_modality_v19.controls import suggestions
from ..native_modality_v20.corpus import topology
from ..native_modality_v21.feedback import splice
from ..native_modality_v21.judge import _one
from .evaluate import cluster_delta,retention
from .data import key
from itertools import islice


def measure(d,out):
    base=d/'study'
    scores=read(base/'outcomes/outcomes.json')
    summary=read(base/'outcomes/metrics.json')
    ladder=read(base/'outcomes/transfer.json')
    interventions=read(base/'outcomes/interventions.json')
    controls=read(base/'lock.json')['arms']
    fingerprint=read(d/'balanced/exposure.json')
    tasks=read(d/'pilot/sealed/private.json')
    rows={r['id']:r for r in tasks}
    ids=sorted(rows)
    inputs=base/'predictions'
    full=d/'gen/full'
    primary='direct22'
    seeds=[22,32,42]
    def hit(arm,i,w=2):
        return int(scores[f'{arm}-w{w}'][i]['first'])
    def trial(arm,w):
        k=arm+'-w'+str(w)
        return scores[k]
    def wins(arm,w=2):
        return sum(hit(arm,i,w) for i in ids)
    def contrast(a,b,sets):
        return cluster_delta({i:sum(hit(a+str(s),i)-hit(b+str(s),i) for s in seeds)/len(seeds) for i in sets})
    def counterpart(arm,w):
        return {i:hit(arm,i,w) for i in ids}
    effects={}
    for arm in ['direct22','direct32','direct42','progressive22','mixed','opposite','narrow','language','independent','sixteen','long4','long64','left','right','stock','text_text','frozen','random22']:
        if not all(arm+'-w'+str(j) in scores for j in range(4)):
            continue
        effects[arm]=dict(counts=[wins(arm,w) for w in range(4)],
            differences=[paired(counterpart(arm,w),counterpart(arm,0),22,5000) for w in (1,2,3)],
            retention=retention(trial(arm,2),trial(arm,0),ids))
    cluster=dict(direct_vs_random=contrast('direct','random',ids),
                 direct_vs_progressive=contrast('direct','progressive',ids),
                 direct_vs_retrieval=cluster_delta({i:sum(hit('direct'+str(s),i) for s in seeds)/3-
                                                   hit('control-retrieval',i) for i in ids}))
    cluster['language']=cluster_delta({i:sum(hit(primary,i,w)-hit(primary,i,0) for w in (1,2,3))/3 for i in ids})
    exposure={}
    for w in range(4):
        seen,held={},{}
        for i in ids:
            if rows[i]['cohort'] not in 'AB':
                continue
            assert fingerprint[i]['left']!=fingerprint[i]['right']
            l,r=('left','right') if fingerprint[i]['left'] else ('right','left')
            seen[i],held[i]=hit(l,i,w),hit(r,i,w)
        exposure[w]=dict(n=len(seen),seen=sum(seen.values()),withheld=sum(held.values()),
                         paired=paired(seen,held,22,5000))
    totals={}
    for name,pred in scores.items():
        statuses=Counter()
        valid=0
        subset=name.rsplit('-',1)
        if len(subset)!=2 or not (inputs/subset[0]/(subset[1]+'.json')).is_file():
            continue
        p=read(inputs/subset[0]/(subset[1]+'.json'))
        if not all(isinstance(v,dict) for v in p.values()):
            continue
        for i,v in p.items():
            status=controls[name]['decisions'][i]['statuses']
            statuses[status[0] if status else 'none']+=1
            if 'actions' in v and v['stopped'] and not inspect_graph(v['actions'])['errors']:
                valid+=1
        totals[name]=dict(first=sum(v['first'] for v in pred.values()),public=sum(
                r['selected']==0 for r in controls[name]['decisions'].values()),
            valid=valid if 'actions' in next(iter(p.values())) else None,statuses=statuses,
            seconds=sum(v.get('seconds',0) for v in p.values()),prefill=sum(v.get('prefill',0) for v in p.values()),
            passes=sum(v.get('steps',0) for v in p.values()),rows=sum(len(v.get('actions',[])) for v in p.values()))
    interventions_summary={}
    for method in next(iter(interventions.values()))['public']:
        eligible=[i for i in ids if interventions[i]['public'][method]['ok'] and interventions[i]['hidden'][method]['ok']]
        interventions_summary[method]=dict(success=len(eligible),
                gains=sum(not hit(primary,i) for i in eligible),losses=sum(hit(primary,i) and i not in eligible for i in ids))
    aligned={}
    for record in interventions.values():
        for k,r in record['aligned_free_rows'].items():
            aligned.setdefault(k,[0,0])
            aligned[k][0]+=r['match']
            aligned[k][1]+=r['total']
    divergence=Counter(r['divergence']['kind'] for r in interventions.values())
    divergence['valid_behavior_splice']=sum(r['validity'] and r['divergence']['first_behavior'] is not None
                                          for r in interventions.values())
    drafts=read(inputs/'direct22/w2.json')
    shuffled=read(inputs/'direct22/shuffle.json')
    changed=sum(r['actions']!=shuffled[i]['actions'] for i,r in drafts.items())
    strict=[]
    failures=[]
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for i,r in drafts.items():
            if hit(primary,i):
                continue
            t=rows[i]
            details=dict(id=i,cohort=t['cohort'],request=t['words'][2],
                         divergence=interventions[i]['divergence'],actions=r['actions'])
            if interventions[i]['validity']:
                g=r['actions']
                code=lower(g)
                cases=t['public']+t['hidden']
                case=next(c for c in cases if not _one(vm,r,[c])[0])
                details.update(case=case,got=vm(code,*case[:2]))
                try:
                    _,_,blocks=splice(g,t['actions'])
                except ValueError:
                    blocks=0
                structural=blocks>=2 and topology(g)!=topology(t['actions'])
                if structural and not any(_one(vm,c,cases)[0] for c in islice(suggestions(g),64)):
                    strict.append(i)
                details.update(blocks=blocks,structural=structural)
            else:
                details.update(reason=inspect_graph(r['actions'])['errors'],stopped=r['stopped'])
            failures.append(details)
    errors=read(inputs/'repair_supervision.json')
    outcomes={'training_errors':len(errors),'repairable':sum(any(e['passed'] for e in t['edits']) for t in errors),
              'strict':strict,'failed':len(failures)}
    for arm in ('repair-learned','repair-deterministic','repair-shuffled','direct22-regenerate'):
        outcomes[arm]=dict(recovered=sum(scores[arm][r['id']]['first'] for r in failures),
                           structural=sum(scores[arm][i]['first'] for i in strict))
    success=[]
    for i,r in ladder['tasks'].items():
        if r['direct']:
            success.append(dict(r,id=i,actions=drafts[i]['actions']))
    result=dict(arms=summary['arms'],paired=summary['paired'],counterfactual=summary['counterfactual'],
        transfer=summary['transfer'],robustness=summary['robustness'],wording=effects,exposure=exposure,
        clustered=cluster,conditioning_changed=changed,teacher=ladder['teacher'],performance=totals,
        ladder=ladder['counts'],contingency=ladder['contingency'],interventions=interventions_summary,
        aligned=aligned,divergence=divergence,correction=outcomes,successes=success,
        guest=read(d/'guest22/live22/summary.json'),lock=key(controls))
    save(out/'metrics.json',result)
    save(out/'failures.json',failures)
    save(out/'transfer.json',ladder)
    print('ladder',result['ladder'])
    print('wording',{k:v['counts'] for k,v in effects.items()})
    print('valid',totals['direct22-w2'],'transfer',summary['transfer'],'repairs',outcomes)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
