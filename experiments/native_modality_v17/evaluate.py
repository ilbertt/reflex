"""Independent Boat scoring. No tokenizer, training or model imports.
Program edits use a fixed reference-prefix diagnostic tape, never live state.
"""
import argparse
from collections import Counter
import ctypes as C
import json
from pathlib import Path
import re
import tempfile
import numpy as np
from experiments.native_modality_v16.study.oracle import machine, Program
from experiments.native_modality_v16.study.score import Machine, parse, Reject
from experiments.native_modality_v16.native import evaluate as old
from experiments.native_modality_v16.native.atoms import EXAMPLES,GROUPS

STOP=[0,0,0,0]
# operand positions, counting op at zero
WIDTH=(0,1,2,1,1,2,3,3,3,3,3,2,3,1,1,2,3,1,3,3,3,3)
MEM={2:2,17:1,18:2,19:1}
TARGET={12:2,14:1,15:2}
FLOW={12,13,14,15}
def read(f):return json.loads(Path(f).read_bytes())
def write(f,obj):
    Path(f).write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n')

def blocks(rows):
    leaders={0,len(rows)}
    for i,r in enumerate(rows):
        if r[0] in FLOW:leaders.add(i+1)
        if r[0] in TARGET:leaders.add(r[TARGET[r[0]]])
    a=sorted(leaders)
    return list(zip(a,a[1:]))

def encode(rows):
    assert 0<len(rows)<=96
    p=Program()
    p.n=len(rows)
    for i,row in enumerate(rows):
        assert len(row)==4 and all(type(x)==int and -2**31<=x<2**31 for x in row)
        p.rows[i][:]=row
    return p

def valid(lib,rows):
    if not isinstance(rows,(list,tuple)) or not 1<=len(rows)<=96:return False
    if not all(isinstance(r,(list,tuple)) and len(r)==4 and
               all(type(v) is int and -2**31<=v<2**31 for v in r) for r in rows):
        return False
    return lib.r16_validate(C.byref(encode(rows)))==0

class Judge:
    def __init__(self,lib,execute,rec,text=False):
        if len(rec['cases'])<=3:raise ValueError('missing hidden cases')
        self.lib=lib; self.run=execute; self.r=rec; self.text=text
        self.cache={}; self.parsed={}

    def check(self,program,index):
        if program is None:return "absent"
        if not self.text and not valid(self.lib,program):return 'invalid'
        key=program if self.text else tuple(map(tuple,program))
        if (key,index) in self.cache:return self.cache[key,index]
        xs,state,y,ns=self.r['cases'][index]
        if self.text:
            try:
                if key not in self.parsed:self.parsed[key]=parse(program)
                m=Machine(xs.copy(),state)
                answer=m.block(self.parsed[key])
                status='ok' if answer==(y,ns) and m.xs==xs else 'wrong'
            except (Reject,ArithmeticError,IndexError,ValueError,TypeError,RecursionError) as err:
                status='text_'+type(err).__name__
        else:
            rc,z,t,v,_=self.run(program,xs,state)
            status=f'trap_{rc}' if rc else 'ok' if (z,t,v)==(y,ns,xs) else 'wrong'
        self.cache[key,index]=status
        return status

    def hidden(self,p):
        for i in range(3,len(self.r['cases'])):
            s=self.check(p,i)
            if s!='ok':return dict(status=s,first_miss=i)
        return dict(status='ok')

    def guard(self,proposals):
        # Answers are supplied only in response to a probe. No hidden case used here.
        active=[i for i,p in enumerate(proposals) if p is not None]
        checks=answers=0
        for case in range(3):
            if not active:break
            answers+=1;checks+=len(active)
            active=[i for i in active if self.check(proposals[i],case)=='ok']
        return dict(index=active[0] if active else None,checks=checks,answers=answers)

def intervention(j,pred):
    gold=j.r['rows']
    tf=pred['teacher']
    oracle=pred['teacher_op']
    assert len(tf)==len(oracle)==len(gold)+1
    assert [r[0] for r in oracle]==[r[0] for r in gold]+[0]
    c=Counter()
    for i,(r,t,g) in enumerate(zip(gold,tf,oracle)):
        op=r[0];c['rows']+=1;c['op']+=int(op==t[0]);c['exact']+=int(r==t)
        for k in range(1,1+WIDTH[op]):
            cat='memory' if k==MEM.get(op) else ('function' if op==12 else 'branch') if k==TARGET.get(op) else 'literal' if (op,k)==(5,2) else 'register'
            for label in ('operand',cat):
                c[label+'_n']+=1;c[label+'_hit']+=int(g[k]==r[k])
    c['eos']=int(tf[-1][0]==0);c['sequences']=1
    c['valid_rows']=sum(valid(j.lib,[r]+[[13,1,0,0]]*(len(gold)-1)) for r in tf[:-1])
    trials={}
    def test(name,program):
        trials[name]=j.hidden(program)['status']
    # Reference length and row positions are privileged in these controlled edits.
    test("prefix_length",tf[:-1])
    test("gold_op",oracle[:-1])
    test("gold_operands",[[t[0],*r[1:]] for r,t in zip(gold,tf)])
    for name,which in [('memory',MEM),('targets',TARGET)]:
        p=[r.copy() for r in oracle[:-1]]
        for k,r in enumerate(gold):
            if r[0] in which:
                b=which[r[0]]
                p[k][b]=r[b]
        test('gold_op_'+name,p)
    test('gold_flow',[r if r[0] in FLOW else t for r,t in zip(gold,tf)])
    test('gold_structure',[[r[0],*(r[1:] if r[0] in FLOW else t[1:])] for r,t in zip(gold,oracle)])
    if 'privileged' in pred and pred['privileged'] is not None:
        priv=pred['privileged']
        test('source_prefix_length',priv[:len(gold)])
        c['source_exact']=sum(a==b for a,b in zip(gold,priv))
    for a,b in blocks(gold):
        c['blocks']+=1
        c['block_exact']+=int(tf[a:b]==gold[a:b])
        # These are conditional substitution tests, including any unexecuted rows.
        c['block_substitutions']+=int(j.hidden(gold[:a]+tf[a:b]+gold[b:])['status']=='ok')
    return dict(counts=dict(c),diagnostic=trials)

def terms(s):
    return set(re.findall('[a-z0-9]+',s.lower()))

def retrieve(item,training):
    query=terms(item['prompt'])
    ranked=[]
    for i,r in enumerate(training):
        t=terms(r['prompt'])
        ranked.append((-len(query&t)/max(1,len(query|t)),i))
    found=[]
    for _,i in sorted(ranked):
        p=training[i]['rows']
        if p not in found:found.append(p)
        if len(found)==4:break
    return found

def baseline(features,tag,items,lib):
    # Same centroid readout as v16, evaluated on fresh tasks.
    prefix=features/(tag+'-means')
    prompts=read(str(prefix)+'.json')
    vectors=np.load(str(prefix)+'.npy',allow_pickle=False).astype('float64')
    assert prompts==[r['prompt'] for r in items]+[x[2] for x in EXAMPLES]
    assert len(prompts)==len(vectors) and np.isfinite(vectors).all()
    requests,atoms=vectors[:len(items)],vectors[len(items):]
    scores=[[] for _ in items]
    for axis,group in enumerate(GROUPS[:4]):
        ids=[i for i,(a,_,_) in enumerate(EXAMPLES) if a==axis]
        mean=atoms[ids].mean(0)
        proto=np.stack([atoms[[i for i in ids if EXAMPLES[i][1]==j]].mean(0)-mean for j in range(len(group))])
        proto/=np.linalg.norm(proto,axis=1)[:,None]
        for s,q in zip(scores,requests):
            x=q-mean
            s.append(np.rint(1e6*(proto@(x/np.linalg.norm(x)))).astype(int).tolist())
    programs=old.compile_all(lib,None)
    return [dict(id=r['id'],free=[programs[d] for d in old.rank(s)[:4]],stopped=[True]*4)
            for r,s in zip(items,scores)]

def evaluate(lib,execute,rec,pred,bank):
    text='text' in pred
    j=Judge(lib,execute,rec,text)
    if text:
        candidates=pred['text']
        if isinstance(candidates,str):candidates=[candidates]
    else:
        candidates=[p if stop else None for p,stop in zip(pred['free'],pred['stopped'],strict=True)]
    assert 1<=len(candidates)<=4
    choices={'guarded':candidates[:1],'feedback':candidates}
    if not text and bank:
        choices['memory']=candidates[:2]+bank[:2]
    selected={k:j.guard(pool) for k,pool in choices.items()}
    for k,data in selected.items():
        a=data['index']
        data.update(j.hidden(choices[k][a]) if a is not None else {'status':'abstain'})
    first=candidates[0]
    row=dict(id=rec['id'],family=rec['family'],split=rec['split'],first=j.hidden(first),
             coverage=sum(j.hidden(p)['status']=='ok' for p in candidates),choices=selected)
    if not text:
        row.update(stopped=first is not None,valid=first is not None and valid(lib,first),
                   exact=first==rec['rows'])
        if 'teacher' in pred:row.update(intervention(j,pred))
    return row

def summarize(rows):
    n=len(rows)
    s=dict(n=n,first=sum(r['first']['status']=='ok' for r in rows),
           any_correct=sum(bool(r['coverage']) for r in rows),
           failures=dict(Counter(r['first']['status'] for r in rows)))
    for k in rows[0]['choices']:
        qs=[r['choices'][k] for r in rows]
        correct=sum(q['status']=='ok' for q in qs)
        refused=sum(q['status']=='abstain' for q in qs)
        s[k]=dict(correct=correct,wrong=n-refused-correct,abstain=refused,
                  answers=sum(q['answers'] for q in qs),checks=sum(q['checks'] for q in qs),
                  rescued=sum(r['first']['status']!='ok' and r['choices'][k]['status']=='ok' for r in rows))
    for key in ('valid','stopped','exact'):
        if key in rows[0]:s[key]=sum(r[key] for r in rows)
    if 'counts' in rows[0]:
        c=Counter()
        for r in rows:c.update(r['counts'])
        s['teacher']=dict(c)
        s['oracle']={k:sum(r['diagnostic'][k]=='ok' for r in rows) for k in rows[0]['diagnostic']}
    return s

def run(pairs,models,out):
    out.mkdir(exist_ok=True,parents=True)
    corpus=read(pairs)
    train=[r for r in corpus if r['split']=='train']
    items=[r for r in corpus if r['split']!='train']
    bank={r['id']:retrieve(r,train) for r in items}
    with tempfile.TemporaryDirectory() as work:
        so=Path(work)/'bridge.so'
        lib=old.build(so)
        execute=machine(so)
        for r in corpus:
            assert Judge(lib,execute,r).hidden(r['rows'])['status']=='ok',r['id']
        arms={'retrieval':[dict(id=r['id'],free=bank[r['id']],stopped=[True]*4) for r in items]}
        for tag in ('small','coder'):
            if (models/(tag+'-means.npy')).exists():arms['v16-'+tag]=baseline(models,tag,items,lib)
        for f in sorted(models.glob('*/predictions.json')):
            name=f.parent.name
            if 'pilot' in name:continue
            entries=read(f)
            if name=='guest':
                entries=[dict(id=r['id'],free=[r['rows']],stopped=[r['stop'] is not None])
                         for r in entries if r['split']!='train']
            arms[name]=entries
        summary={};details={}
        for name,entries in arms.items():
            preds={r['id']:r for r in entries}
            assert len(entries)==len(preds)==len(items) and set(preds)==set(bank),name
            rows=[evaluate(lib,execute,r,preds[r['id']],bank[r['id']] if name!='retrieval' else None) for r in items]
            details[name]=rows
            summary[name]={split:summarize([r for r in rows if r['split']==split]) for split in ('test','dev','wording')}
            print(name,summary[name]['test']['first'],summary[name]['test']['feedback']['correct'],flush=True)
        write(out/'scores.json',summary)
        write(out/'details.json',details)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('pairs','models','out'):p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
