"""Replay proposals independently on Boat. No model or training code imports."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
from .judge import read, save, Judge, select, summary, paired
from .controls import search
from ..native_modality_v17.corpus.build import engines


def indexed(rows, test):
    data = {r['id']:r for r in rows}
    assert len(rows)==len(data) and test.keys()<=data.keys()
    return {i:data[i] for i in test}


def arms(base, test):
    for d in sorted((base/'models').glob('*/predictions.json')):
        name = d.parent.name
        if name.startswith('stock-'):
            continue
        rows = indexed(read(d),test)
        yield name, {k:r['candidates'] for k,r in rows.items()}
    for folder in ('controls','repairs'):
        for file in sorted((base/folder).glob('*.json')):
            data = read(file)
            if isinstance(data,list) and data and 'candidates' in data[0]:
                yield file.stem,{i:r['candidates'] for i,r in indexed(data,test).items()}
    for file in sorted((base/'text').glob('*/predictions.json')):
        metrics = read(file.parent/'metrics.json')
        data = read(file)
        seconds = [metrics['initial_seconds']/(3*len(data))]*3+[metrics['feedback_seconds']/len(data)]
        yield file.parent.name,{i:[dict(text=x,seconds=seconds[j]) for j,x in enumerate(r['text'])]
                                for i,r in indexed(data,test).items()}


def recovery(initial, repaired):
    pairs=list(zip(initial,repaired,strict=True))
    assert all(a['id']==b['id'] for a,b in pairs)
    wrong=[(a,b) for a,b in pairs if not a['checks'][0]['correct']]
    missed=[(a,b) for a,b in wrong if not any(c['correct'] for c in a['checks'])]
    return dict(initial_wrong=len(wrong),rescued=sum(select(b)['correct'] for a,b in wrong),
                all_initial_wrong=len(missed),rescued_all_wrong=sum(select(b)['correct'] for a,b in missed))


def compact(report):
    """Stable decisions only. Keep timings and noisy timing thresholds in the raw evidence."""
    if isinstance(report,dict):
        omit={'seconds','two_seconds','half_second','public_seconds','hidden_seconds','cumulative_seconds','verification_seconds'}
        return {k:compact(v) for k,v in report.items() if k not in omit}
    if isinstance(report,list):
        return [compact(v) for v in report]
    return report


def summarize(panel, controls):
    details={}
    for cohort in ('all',*'ABCDE'):
        group=[r for r in panel if cohort=='all' or r['cohort']==cohort]
        assert len(group)==dict(all=48,A=8,B=8,C=16,D=8,E=8)[cohort]
        success={r['id']:select(r)['correct'] for r in group}
        comparisons={}
        for name,control in controls.items():
            baseline={r['id']:select(r)['correct'] for r in control if r['id'] in success}
            comparisons[name]=paired(success,baseline)
        details[cohort]=dict(first=summary(group,1),four=summary(group),half_second=summary(group,seconds=.5),
                              two_seconds=summary(group,seconds=2),paired=comparisons,
                              solved=[k for k,v in success.items() if v],
                              valid_first=sum(bool(r['checks'] and r['checks'][0]['valid']) for r in group),
                              hidden_executions=sum(c['hidden_calls'] for r in group for c in r['checks']),
                              verification_seconds=sum(c['hidden_seconds'] for r in group for c in r['checks']),
                              source=dict(Counter(r['checks'][select(r)['selected']]['source'] for r in group
                                                  if select(r)['correct'])))
    return details


def score(base,out):
    out.mkdir(parents=True,exist_ok=False)
    pairs=read(base/'pairs.json')
    train=[r for r in pairs if r['split']=='train']
    test={r['id']:r for r in pairs if r['split']=='test'}
    populations={}
    for name,population in arms(base,test):
        assert name not in populations, name
        populations[name]=population
    seed=populations['combined-19']
    with tempfile.TemporaryDirectory() as work:
        run,_,_=engines(Path(work))
        assisted={}
        for i,t in test.items():
            start=seed[i][0]
            options=search([start['actions']],t['public'],run) if start['stopped'] else []
            assisted[i]=[start,*options[1:]]
        populations['native_search']=assisted
        save(out/'assisted.json',assisted)
        judge=Judge(run,train)
        records={k:[judge.panel(t,pop[i]) for i,t in test.items()] for k,pop in populations.items()}
        assert len(records['combined-19'])==48
        oracle=[judge.score_one(dict(actions=t['actions']),t) for t in test.values()]
        assert all(r['correct'] for r in oracle)
        save(out/'detail.json',records)
    baselines={name:records[name] for name in ('v18-19','retrieval','deterministic','scratch-19')}
    results={}
    for name,panel in records.items():
        stats=summarize(panel,baselines)
        if name in ('learned','hybrid','feedback','native_search','memory','feedback_regen','blind_regen'):
            assert all(populations[name][i][0]['actions']==seed[i][0]['actions'] for i in test)
            stats['correction']=recovery(records['combined-19'],panel)
        results[name]=stats
        print(name,stats['all']['first']['correct'],stats['all']['four']['correct'],
              stats['C']['four']['correct'],stats['all']['four']['wrong'],stats.get('correction',''))
    save(out/'summary.json',results)
    save(out/'stable.json',compact(results))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
