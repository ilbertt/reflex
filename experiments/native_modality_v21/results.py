"""Post-lock task-level summaries. No tuning or feedback path."""
from collections import Counter
from itertools import islice
from pathlib import Path
import random
import sys
import tempfile
from reflex.graph import lower,inspect_graph
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.controls import suggestions
from ..native_modality_v19.judge import read,save,paired
from ..native_modality_v20.corpus import topology
from .judge import _one
from .corpus import key,identify,CASES
from .feedback import splice

PRIMARY='wide-4000-21'
SEEDS=[21,31,41]


def interval(values):
    rng=random.Random(2102)
    n=len(values)
    draws=sorted(sum(rng.choices(values,k=n))/n for _ in range(5000))
    return dict(mean=sum(values)/n,interval95=[draws[125],draws[-126]])


def summarize(root,out):
    rows=read(root/'pilot/sealed/private.json')
    bank=read(root/'bank/wide.json')
    scores=read(root/'scores/scores.json')
    report=read(root/'scores/metrics.json')
    arms=report['arms']
    names=[r['id'] for r in rows]
    fresh=[r['id'] for r in rows if r['cohort'] in 'CD']
    def hit(arm,i,how='first'):
        return int(scores[arm][i][how])
    def paired_flags(left,right,ids,mode='first'):
        return paired({i:hit(left,i,mode) for i in ids},{i:hit(right,i,mode) for i in ids})
    direct=read(root/f'arms/{PRIMARY}.json')
    outcomes=read(root/'lock.json')['choices']
    attempts=read(root/'search/log.json')
    corrections=read(root/'arms/learned.json')
    raw=read(root/'development-errors/traces.json')
    episodes=read(root/'more_errors/index.json')
    transfer=[]
    diversity=[]
    for i in names:
        transfer.append(sum(hit(f'wide-4000-{s}',i)-hit(f'random-{s}',i) for s in SEEDS)/3)
    for i in fresh:
        diversity.append(sum(hit(f'wide-{n}-{s}',i)-hit(f'narrow-{n}-{s}',i)
                             for n in (1000,4000) for s in SEEDS)/6)
    labels=['wide-4000-'+str(s) for s in SEEDS]
    seeds=[sum(hit(k,i) for i in names) for k in labels]
    random_counts=[sum(hit('random-'+str(s),i) for i in names) for s in SEEDS]
    failed=[i for i in names if not hit(PRIMARY,i)]
    repair_arms=['regenerate','edit','learned','blind','wrong_observation']
    strict=[]
    valid=[]
    traces=[]
    train_flow={r['fingerprints']['flow'] for r in bank}
    train_dep={r['fingerprints']['dependency'] for r in bank}
    train_exact={r['fingerprints']['exact'] for r in bank}
    training_memory={r['fingerprints']['behavior'] for r in bank}
    known={'flow':train_flow,'dependency':train_dep,'exact':train_exact}
    evidence=[]
    with tempfile.TemporaryDirectory() as folder:
        vm=engines(Path(folder))[0]
        for r in rows:
            i=r['id']
            first=direct[i][0]
            g=first['actions']
            if not first['stopped'] or inspect_graph(g)['errors']:
                traces.append(dict(id=i,status='invalid' if first['stopped'] else 'unfinished',
                                   errors=inspect_graph(g)['errors'],prefix=g[:6]))
                continue
            valid.append(i)
            if i in failed:
                cases=r['public']+r['hidden']
                failure=next(c for c in cases if not _one(vm,first,[c])[0])
                try:
                    _,_,blocks=splice(g,r['actions'])
                except ValueError:
                    blocks=0
                nonlocal_failure=(blocks>=2 and topology(g)!=topology(r['actions']) and
                    not any(_one(vm,c,cases)[0] for c in islice(suggestions(g),64)))
                if nonlocal_failure:
                    strict.append(i)
                traces.append(dict(id=i,status='wrong',blocks=blocks,strict=nonlocal_failure,
                         case=failure,observed=vm(lower(g),*failure[:2])))
            else:
                fp=identify(g)
                behavior=key([vm(lower(g),x,s)[:4] for x,s in CASES])
                evidence.append(dict(id=i,cohort=r['cohort'],request=r['request'],family=r['family'],
                    behavior_match=behavior in training_memory,
                    matches={k:fp[k] in v for k,v in known.items()},retrieved=bool(hit('retrieval',i)),
                    code_size=len(lower(g)),rows=len(g)))
    repair={arm:dict(total=sum(hit(arm,i) for i in failed),eligible=sum(hit(arm,i) for i in strict))
            for arm in repair_arms}
    cross={}
    for arm in ['small','medium','large','medium_native','shuffled','paraphrase','retrieval']:
        cross[arm]=Counter(('both' if hit(arm,i) else 'direct_only') if hit(PRIMARY,i)
                           else ('comparator_only' if hit(arm,i) else 'neither') for i in names)
    guided={}
    for arm in ('free','guided'):
        guided[arm]=dict(calls=sum(a['calls'] for rec in attempts['decisions'].values() for a in rec[arm]),
            wall=sum(rec[arm][-1]['seconds'] if rec[arm] else 10 for rec in attempts['decisions'].values()),
            curve={k:sum(scores[arm][i]['correct'] and outcomes[arm][i]['selected']<k for i in names)
                   for k in (1,4,16,32,64)})
    probes={k:dict(queries=sum(len(r[k]['asked']) for r in attempts['decisions'].values()),
                   conflict=sum(r[k]['conflict'] for r in attempts['decisions'].values()),
                   extra_vm=sum(r[k]['predictions'] for r in attempts['decisions'].values()))
            for k in ['disagreement','learned_probe']}
    first_matches={}
    for arm in list(arms):
        if arm.startswith(('wide-','random-','narrow-')) or arm in ('effect','align','medium_native','paraphrase','shuffled'):
            file='narrow' if arm.startswith('narrow-') else 'wide'
            group=read(root/f'bank/{file}.json')[:1000 if '-1000-' in arm else 4000]
            pred=read(root/f'arms/{arm}.json')
            matches={}
            for k in known:
                train={t['fingerprints'][k] for t in group}
                matches[k]=[i for i in names if hit(arm,i) and identify(pred[i][0]['actions'])[k] in train]
            first_matches[arm]=matches
    for arm,counts in first_matches.items():
        for cohort in ('A','B','C','D','CD','ABCD'):
            selected=[t['id'] for t in rows if t['cohort'] in cohort and hit(arm,t['id'])]
            for k,matched in counts.items():
                arms[arm][cohort]['known_'+k]=len(set(selected)&set(matched))
            arms[arm][cohort]['novel_flow']=[i for i in selected if i not in counts['flow']]
    summary=dict(first_training_matches=first_matches,primary=PRIMARY,valid=len(valid),seeds=seeds,random=random_counts,
        transfer=interval(transfer),diversity_cd=interval(diversity),failures=len(failed),strict=strict,
        repairs=repair,training_errors=len(episodes),training_multi=sum(r['multi'] for r in episodes),training_multi_tasks=len({r['id'] for r in episodes if r['multi']}),
        training_wrong=sum('start' in r for r in raw.values()),cross=cross,
        feedback=paired({i:hit(PRIMARY,i,'correct') for i in names},{i:hit(PRIMARY,i) for i in names}),
        guided=guided,search_paired=paired_flags('guided','free',fresh,'correct'),probes=probes,
        probe_fit=attempts['policy'],observation_change=sum(
            a[0]['actions']!=corrections[i][0]['actions'] for i,a in read(root/'corrected/wrong_observation.json').items()),
        successes=evidence,training=read(root/'full/fits.json'),timing=read(root/'request/timing.json'),
        guest=read(root/'g21/live21/summary.json'),direct_outcomes=Counter(
            outcomes[PRIMARY][i]['statuses'][0] for i in names))
    save(out/'failures.json',traces)
    save(out/'metrics.json',dict(summary=summary,arms=arms,paired=report['paired'],
                                lock=report['selection_sha256']))
    for k,v in arms.items():
        print(k,[v[g]['first'] for g in 'ABCD'],*[v['ABCD'][q] for q in ('first','correct','wrong','abstain','any')])
    print({k:v for k,v in summary.items() if k in ('valid','seeds','random','transfer','diversity_cd','repairs','training_wrong','training_multi','observation_change')})
    print('strict',len(strict))


if __name__=='__main__':
    summarize(*map(Path,sys.argv[1:]))
