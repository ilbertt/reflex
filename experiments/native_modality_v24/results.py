"""Recompute the session outcomes and controller comparisons from public records."""
from pathlib import Path
import hashlib
import json
import statistics
import sys
from .evaluate import check,check_rows,write,summarize,projected
from .replay import stable
from .select import select

BASE=Path(__file__).parent
ARMS=('numerical','relabel','repeat24','disabled','tool')
OTHER=('dev7','dev14','adapt7','adapt14','demo','ledger')


def read(path):
    return json.loads(path.read_bytes())


def shape(s):
    lookup={c['id']:i for i,c in enumerate(s['columns'])}
    return (s['modeCode'],tuple((o,lookup[v] if o==1 else 0) for o,v in s['tape']))


def record_key(record):
    return [(t['actions'],t.get('refused'),t.get('visible_rejection'),
             [d['index'] for d in t['decisions']]) for t in record['attempts']]


def audit(task,r,numeric):
    assert task['id']==r['id']
    assert len(r['turns'])<=len(task['turns'])
    rows=[]
    for spec,outcome in zip(task['turns'],r['turns']):
        chosen=r['attempts'][outcome['attempts'][-1]]
        if spec.get('abort'):
            assert 'interrupt_ms' in chosen
            continue
        if outcome['success']:
            assert 'committed' in chosen
            assert not check_rows(chosen['committed'],rows)
            assert stable(chosen['committed'])|{'revision':0}==stable(chosen['preview'])|{'revision':0}
            rows+=spec.get('append',[])
            state=projected(chosen['preview'],rows,spec['expect'])
            assert not check(state,spec['expect'])
    if r['complete']:
        assert len(r['turns'])==len(task['turns']) and all(t['success'] for t in r['turns'])
        assert not check_rows(r['committed'],rows)
        assert r['offline']['ok'] and r['cold']['ok']
        assert stable(r['cold']['observed'])==stable(r['offline']['observed'])
        for hidden in task['hidden']:
            rows=rows+[hidden['row']]
            got=projected(r['committed'],rows,hidden)
            got['rows']=rows
            assert not check(got,hidden)
    for t in r['attempts']:
        assert len(t['decisions'])<=64
        for d in t['decisions']:
            assert 0<=d['index']<len(d['options'])
            if numeric:
                assert d['index']==d['scores'].index(max(d['scores']))
                assert len(set(d['ids']))==len(d['scores'])==len(d['options'])


def analyze(root):
    data={}
    summaries={}
    for arm in OTHER+ARMS:
        path=BASE/('panel/frozen.json' if arm in ARMS else
                   arm+'.json' if arm in ('demo','ledger') else 'development.json')
        panel=read(path)
        records=[read(root/arm/f'case-{i:02}/record.json') for i in range(len(panel))]
        data[arm]=records
        summary=summarize(records)
        summary['panel_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        assert summary==read(root/arm/'metrics.json'),arm
        for task,r in zip(panel,records,strict=True):
            audit(task,r,arm not in ('disabled','tool'))
        summaries[arm]=summary
    primary=data['numerical']
    familiar={shape(r['committed']) for k in ('dev7','dev14','adapt7','adapt14') for r in data[k]}
    novel=set()
    sessions=[]
    for i,r in enumerate(primary):
        s=r['committed']
        held=r['novel'] and r['complete'] and shape(s) not in familiar
        if held:
            novel.add(shape(s))
        sessions.append(dict(id=r['id'],first=r['first'],complete=r['complete'],novel=held,
            relabeled=data['relabel'][i]['complete'],repeat=data['repeat24'][i]['complete'],
            exact_repeat=record_key(r)==record_key(data['repeat24'][i]),
            tool=data['tool'][i]['complete'],steps=s['program'],event=s['event'],
            interruption=[t['interrupt_ms'] for t in r['attempts'] if 'interrupt_ms' in t and not
                          t.get('visible_rejection') and not t.get('timeout')]))
    def times(v):
        x=sorted(v)
        return dict(n=len(x),median=statistics.median(x),p95=x[(95*len(x)-1)//100]) if x else None
    committed={k:times(t['elapsed_ms'] for r in data[k] for t in r['turns']
                       if t['success'] and 'elapsed_ms' in t) for k in ARMS}
    return dict(arms=summaries,sessions=sessions,distinct_unfamiliar=len(novel),
                successful_turn_ms=committed,
                selection=select(root),stable_outcomes=sum(x['complete']==x['repeat'] for x in sessions),
                same_decisions=sum(x['exact_repeat'] for x in sessions),
                stable_relabeled=sum(x['complete']==x['relabeled'] for x in sessions))


if __name__=='__main__':
    result=analyze(Path(sys.argv[1]))
    write(Path(sys.argv[2]),result)
    for k,s in result['arms'].items():
        print(k,s['first'],s['complete'],s['incorrect_installs'],s['timing']['complete_ms'])
    print('Novel',result['distinct_unfamiliar'],'same decisions',result['same_decisions'])
