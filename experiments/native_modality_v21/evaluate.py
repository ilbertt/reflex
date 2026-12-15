"""Score only after every method has produced a decision commitment."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import statistics
import sys
import tempfile
from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read, save, paired
from ..native_modality_v19.controls import suggestions
from ..native_modality_v19.live import number
from .corpus import key,identify
from .feedback import splice
from .judge import select,score,audit


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(root):
    data={p.stem:read(p) for p in sorted(root.glob('*.json'))}
    if not data:
        raise ValueError('empty comparison')
    return data


def commit(public,folder,target):
    rows=read(public)
    assert len(rows)==64 and all('hidden' not in r and 'actions' not in r for r in rows)
    if target.exists():
        raise FileExistsError(target)
    arms=candidates(folder)
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        choices={name:select(vm,rows,v) for name,v in arms.items()}
    save(target,dict(panel=sha(public),predictions=key(arms),choices=choices))
    print('decision digest',sha(target),flush=True)


def results(rows,preds,choices,outcomes,known):
    n=len(rows)
    report=Counter()
    ranks=[]
    novel=[]
    traces=[]
    for t in rows:
        i=t['id']
        stats=outcomes[i]
        for flag in ('first','correct','wrong','any','abstain'):
            report[flag]+=int(stats[flag])
        ranks.append(min(stats['passed'],default=64)+1)
        report['calls']+=choices[i]['calls']
        report['steps']+=choices[i]['steps']
        report['candidates']+=len(preds[i])
        report['passes']+=sum(c.get('passes',0) for c in preds[i])
        report['generated_rows']+=sum(len(c.get('actions',[])) for c in preds[i])
        report['seconds']+=sum(c.get('seconds',0) for c in preds[i])
        if stats['first'] and 'actions' in preds[i][0]:
            ids=identify(preds[i][0]['actions'])
            for name,val in ids.items():
                report['known_'+name]+=int(val in known[name])
            if ids['flow'] not in known['flow']:
                novel.append(i)
        if stats['wrong']:
            traces.append(dict(id=i,selected=choices[i]['selected'],failure=stats['failure']))
    return dict(report,n=n,capped_cost=sum(ranks)/n,novel_flow=novel,false_accepts=traces)


def aggregate(public,private,training,folder,lock,primary,out):
    saved=read(lock)
    arms=candidates(folder)
    assert saved['panel']==sha(public) and saved['predictions']==key(arms)
    tasks=read(private)
    assert len(tasks)==64 and Counter(t['cohort'] for t in tasks)==dict.fromkeys('ABCD',16)
    assert [{k:r[k] for k in ('id','request','paraphrase','public','probes')} for r in tasks]==read(public)
    train=read(training/'wide.json')
    known={k:{t['fingerprints'][k] for t in train} for k in ('exact','dependency','flow','coarse')}
    leaks=audit(train,tasks)
    assert not leaks['wording'] and not leaks['exact']
    for t in tasks:
        if t['cohort']!='A':
            assert t['id'] not in leaks['canonical']
        if t['cohort']=='C':
            assert t['id'] not in leaks['topology']
        if t['cohort']=='D':
            assert t['id'] not in leaks['family']
    out.mkdir()
    scores={}
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        for name,preds in arms.items():
            decisions=saved['choices'][name]
            assert decisions==select(vm,read(public),preds)
            scores[name]=score(vm,tasks,preds,decisions)
    save(out/'scores.json',scores)
    groups={k:[r for r in tasks if r['cohort'] in k] for k in ('A','B','C','D','CD','ABCD')}
    reports={name:{k:results(rs,preds,saved['choices'][name],scores[name],known)
             for k,rs in groups.items()} for name,preds in arms.items()}
    paired_stats={}
    for name,entries in scores.items():
        paired_stats[name]={}
        for k,rows in groups.items():
            def flags(n,flag):
                return {r['id']:scores[n][r['id']][flag] for r in rows}
            paired_stats[name][k]={f:paired(flags(primary,f),flags(name,f),seed=21)
                                    for f in ('first','correct')}
    for name,r in reports.items():
        print(name, *[r[c]['first'] for c in 'ABCD'],r['ABCD']['first'],r['ABCD']['correct'])
    save(out/'metrics.json',dict(arms=reports,paired=paired_stats,primary=primary,
                                selection_sha256=sha(lock),overlap=leaks))


def proposals(full,corrected,search,primary,out):
    """Export named arms without accessing any sealed label."""
    out.mkdir()
    def write(name,rows):
        assert len(rows)==64
        save(out/(name+'.json'),rows)
    for path in sorted(full.glob('*.json')):
        if path.stem not in ('timing','provenance'):
            write(path.stem,read(path))
    drafts=read(full/(primary+'.json'))
    write('regenerate',{k:[r[1]] for k,r in drafts.items()})
    edits={}
    for k,cs in drafts.items():
        initial=cs[0]
        base=initial['actions']
        edits[k]=[]
        if not initial['stopped']:
            continue
        try:
            lower(base)
        except ValueError:
            continue
        candidate=next(suggestions(base),None)
        if candidate:
            edits[k]=[candidate]
    write('edit',edits)
    for name in ('free','guided','disagreement','learned_probe','retrieval'):
        write(name,read(search/(name+'.json')))
    for name in ('learned','blind','wrong_observation'):
        rows=read(corrected/(name+'.json'))
        for k,cs in rows.items():
            src=drafts[k][0]
            cand=cs[0]
            if not cand['stopped']:
                continue
            base=src['actions'] if src['stopped'] else []
            try:
                lower(base)
            except ValueError:
                base=[]
            try:
                actions,script,count=splice(base,cand['actions'])
                assert actions==cand['actions']
                cand.update(edit=script,blocks=count,rebuild=not base)
            except ValueError:
                cand.update(stopped=False,edit_rejected=True)
        write(name,rows)


if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='commit':
        commit(*map(Path,args))
    elif mode=='collect':
        proposals(*map(Path,args[:3]),args[3],Path(args[4]))
    elif mode=='score':
        aggregate(*map(Path,args[:5]),args[5],Path(args[6]))
    else:
        raise ValueError(mode)
