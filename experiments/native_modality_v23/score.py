"""Boat-only scoring. Never execute submitted code as Python."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import tempfile

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save,paired
from ..native_modality_v21.judge import _one,_expect
from ..native_modality_v21.corpus import identify
from ..native_modality_v22.representation import encode as pack
from .machine import graph
from .oracle import execute
from .generate import shape
from .plans import SEEDS,CENTRAL


def grade(vm,r,p,target='source'):
    cases=r['public']+r['hidden']
    if 'text' in p:
        from .source import check,unframe
        count,why=check(p["text"],cases)
        ok=count==len(cases) and why=="correct"
        return dict(ok=ok,reason=why,exact=p['text']==r[target],
                    unframed_exact=unframe(p['text'])==r[target].strip())
    if 'actions' in p:
        ok,why,*_=_one(vm,p,cases)
        return dict(ok=ok,reason=why,exact=p['stopped'] and p['tape']==pack(r['actions'],'R2'))
    if not p['stopped']:
        return dict(ok=False,reason='missing stop',exact=False)
    tape=p['tape']
    try:
        g=graph(tape)
    except (ValueError,KeyError,IndexError,RecursionError):
        return dict(ok=False,reason='invalid',exact=False)
    code=lower(g)
    for n,c in enumerate(cases):
        xs,s=c[:2]
        result=vm(code,xs,s)
        match,why=_expect(result,c)
        try:
            expected=execute(tape,xs,s)
        except ValueError:
            if match:
                raise AssertionError(('oracle rejection',tape,c,result))
            return dict(ok=False,reason='runtime',case=n,exact=False)
        independent=[xs,s,*(expected if expected is not None else (None,s))]
        assert _expect(result,independent)[0],(r['id'],tape,c,result,expected)
        if not match:
            return dict(ok=False,reason=why,case=n,got=list(result[:3]),exact=False)
    reference=r.get('tape')
    if reference is None:
        from .ladder import encode
        try:
            reference=encode(r['source'])
        except ValueError:
            pass
    return dict(ok=True,reason='ok',exact=tape==reference)


def judge(vm,rows,pred,target='source'):
    assert len(rows)==len(pred) and {r['id'] for r in rows}==set(pred)
    return {r['id']:grade(vm,r,pred[r['id']],target) for r in rows}


def summary(rows,scores):
    def group(levels):
        v=[scores[r['id']] for r in rows if r['level'] in levels]
        return [sum(t['ok'] for t in v),len(v)]
    return dict(total=sum(s['ok'] for s in scores.values()),n=len(scores),
                exact=sum(s['exact'] for s in scores.values()),
                reasons=Counter(s['reason'] for s in scores.values()),
                by_level=[group([j]) for j in range(9)],
                bands=[group(b) for b in ((0,1,2),(3,4),(5,6),(7,))])


def select(vm,lab,root,stage):
    dev=read(lab/'dev.json')
    def assess(name,rows=dev,file='dev.json'):
        return summary(rows,judge(vm,rows,read(root/name/file)))
    if stage=='pilot':
        board={model:assess('stock-'+model) for model in ('small','medium')}
        chosen='small' if board['small']['total']>0 else 'medium'
    elif stage=='recall':
        train=read(lab/'train.json')
        board={f'{a}-{n}':assess(f'{a}-recall-{n}',train[:n],'recall.json')
               for a in ('D','A') for n in (1,16,128)}
        chosen=all(board[f'D-{n}']['total']==n for n in (1,16,128))
    else:
        board={a:assess(a+'-23') for a in ('D','C','B','E')}
        chosen=max(board,key=lambda a:(board[a]['total'],board[a]['exact']))
    return dict(choice=chosen,results=board)


def primitive(rows,pred):
    from .fields import group
    result=defaultdict(Counter)
    first=[]
    for r in rows:
        rec=pred[r['id']]
        gold=r['tape']+[0]
        got=rec['tape']+([0] if rec['stopped'] else [])
        d=next((i for i,t in enumerate(gold) if i>=len(got) or got[i]!=t),None)
        first.append(d)
        for i,t in enumerate(gold):
            c=result[group(t)]
            c['total']+=1
            if i>=len(got):
                c['missing']+=1
            elif got[i]==t:
                c['matches']+=1
            if i==d:
                c['first']+=1
            if d is not None and i>d:
                c['after_first']+=1
                c['propagated']+=i>=len(got) or got[i]!=t
    return dict(fields=result,divergence=first)


def analyze(vm,lab,root,out,selected):
    out.mkdir()
    tables={k:read(lab/f'{k}.json') for k in ('train','test','dev','fresh','history','edits')}
    data={}
    detail={}
    def add(key,split,file):
        rows=tables[split]
        pred=read(root/file)
        scores=judge(vm,rows,pred,'normal' if key=='T2' else 'source')
        data[key]=summary(rows,scores)
        detail[key]=scores
        return pred
    def wins(k):
        return {key:v['ok'] for key,v in detail[k].items()}
    test=tables['test']
    primary=selected+'-23'
    for a in CENTRAL:
        for seed in SEEDS:
            k=f'{a}-{seed}'
            add(k,'test',f'translation/{k}-test.json')
    contrasts={}
    for arm in ('A','random','F','C'):
        contrasts[arm]=[paired(wins(f'{selected}-{seed}'),wins(f'{arm}-{seed}')) for seed in SEEDS]
    add('index','test','translation/index-test.json')
    for f in (root/'C-23').glob('migration-*.json'):
        add(f.stem,'dev',f.relative_to(root))
    for k in ('T0','T2','T4','T1','R1','R2','R3','first','control','ops','args'):
        add(k,'test',f'guided/{k}.json')
    for k in ('T5','T8'):
        add(k,'edits',f'direct/{k}.json')
    transfer={}
    known={identify(r['actions'])['dependency'] for r in tables['train']}
    for split in ('test','fresh','history'):
        add('stock-'+split,split,f'direct/G-{split}.json')
        for f in sorted((root/'direct').glob(f'*-23-{split}.json')):
            add(f.stem,split,f.relative_to(root))
        for a in ('A',selected):
            add(f'T3-{a}-{split}',split,f'translation/{a}-23-{split}.json')
        stock=wins('stock-'+split)
        adapted=wins('text-'+primary+'-'+split)
        direct=wins(primary+'-'+split)
        translated=wins('T3-'+selected+'-'+split)
        successful=read(root/f'direct/{primary}-{split}.json')
        novel={identify(graph(successful[k]['tape']))['dependency'] for k,v in direct.items() if v}-known
        transfer[split]=dict(retained=sum(stock[k] and adapted[k] for k in stock),
            stock=sum(stock.values()),novel=len(novel),
            contingency=Counter(''.join(str(int(q[k])) for q in (stock,translated,direct)) for k in stock))
    pred=read(root/f'translation/{primary}-test.json')
    teacher=read(root/'guided/teacher.json')
    failures=[]
    first=Counter()
    for r in test:
        p=pred[r['id']]
        if detail[primary][r['id']]['ok']:
            continue
        row=dict(id=r['id'],level=r['level'],source=r['source'],gold=r['tape'],draft=p,
                 verdict=detail[primary][r['id']])
        for i in range(1,len(p['tape'])+1):
            t=p['tape'][:i]+r['tape'][i:]
            if t==r['tape']:
                continue
            v=grade(vm,r,dict(tape=t,stopped=True))
            if not v['ok']:
                row['first_failed_splice']=[i,v['reason']]
                first[i]+=1
                break
        failures.append(row)
    save(out/'decisions.json',detail)
    save(out/'failures.json',failures)
    save(out/'metrics.json',dict(selected=primary,summary=data,transfer=transfer,paired=contrasts,
        free=primitive(test,pred),teacher=primitive(test,teacher),first_splice=first))


if __name__=='__main__':
    stage,l,r,o,*args=sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        if stage=='final':
            analyze(vm,Path(l),Path(r),Path(o),*args)
        else:
            report=select(vm,Path(l),Path(r),stage)
            save(o,report)
            print(report)
