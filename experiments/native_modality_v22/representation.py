"""Typed graph tapes, independent of model, prompts and task labels."""
from collections import Counter
from math import log2
from pathlib import Path
import sys
import tempfile

from reflex.graph import lower,_ROLES
from ..native_modality_v19.live import Scope,number
from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines

LIMIT=96
VOCAB=tuple(range(-32,64))


def active(op,index,rep):
    """index is a one-based port number."""
    roles=_ROLES[op]
    return (1<=index<=len(roles) and roles[index-1]!='D' and
            not (rep=='R2' and op in (22,23) and index==1))


def encode(actions,rep):
    if rep not in ('R1','R2') or len(actions)>LIMIT:
        raise ValueError('unsupported tape')
    lower(actions)
    rows=number(actions)[0]
    funcs=[r[1] for r in rows if r[0]==22]
    labels={}
    for r in rows:
        if r[0]==22:
            owner=r[1]
            labels[owner]=[]
        if r[0]==23:
            labels[owner].append(r[1])
    out=[]
    count=0
    for a in rows:
        row=a.copy()
        op=row[0]
        if op==22:
            owner=row[1]
            fn=funcs.index(owner)
        if op==23:
            block=labels[owner].index(row[1])
            count=0
        for j,role in enumerate(_ROLES[op],1):
            v=row[j]
            if not active(op,j,rep):
                row[j]=0
            elif rep=='R2':
                if role in 'VSR':
                    row[j]=count-1-v
                if role=='F':
                    row[j]=funcs.index(v)-fn
                if role=='L':
                    row[j]=labels[owner].index(v)-block
        count+=int(_ROLES[op].startswith('D'))
        if any(v not in VOCAB for v in row[1:4]):
            raise ValueError('word outside bounded vocabulary')
        out.append(row)
    return out


class Builder:
    """No scratch search. Invalid dependencies terminate the proposal."""
    def __init__(self,rep):
        if rep not in ('R1','R2'):
            raise ValueError(rep)
        self.rep=rep
        self.rows=[]
        self.scope=Scope()
        self.fn=self.block=-1

    def slots(self):
        a,k=self.scope.at,self.scope.kind
        if self.rep=='R2':
            n=self.scope.size
            return a[:n][::-1]+a[n:],k[:n][::-1]+k[n:]
        return a.copy(),k.copy()

    def append(self,raw):
        row=list(raw)
        if (len(row)!=6 or len(self.rows)>=LIMIT or any(type(w)!=int for w in row)
                or not 0<row[0]<len(_ROLES)):
            raise ValueError('shape')
        op=row[0]
        roles=_ROLES[op]
        if any(row[len(roles)+1:]) or any(w not in VOCAB for w in row[1:4]):
            raise ValueError('padding or word')
        if op==22:
            self.fn+=1
            self.block=-1
        elif op==23:
            self.block+=1
        for j,role in enumerate(roles,1):
            if not active(op,j,self.rep) and row[j]!=0:
                raise ValueError('implicit field')
            if role=='D':
                row[j]=self.scope.size
            elif self.rep=='R2':
                if role in 'VSR':
                    row[j]=self.scope.size-1-row[j]
                elif role=='F':
                    row[j]+=self.fn
                elif role=='L':
                    row[j]+=self.block
            if role in 'DSRVFL' and not 0<=row[j]<32:
                raise ValueError('handle bound')
            if role in 'VSR':
                kind=self.scope.kind[row[j]]
                if kind<0 or (role=='S' and kind!=0) or (role=='R' and kind==0):
                    raise ValueError('scope')
        self.scope.append(row,len(self.rows))
        self.rows.append(row)


def decode(tape,rep):
    b=Builder(rep)
    for r in tape:
        b.append(r)
    lower(b.rows)
    return b.rows


def entropy(counts):
    total=sum(counts.values())
    return -sum(c/total*log2(c/total) for c in counts.values()) if total else 0.


def survey(rows,vm):
    result={}
    for rep in ('R1','R2'):
        counts=Counter()
        operations=Counter()
        fields=Counter()
        covered=[]
        failures=[]
        for t in rows:
            try:
                tape=encode(t['actions'],rep)
                recovered=decode(tape,rep)
            except ValueError as exc:
                failures.append([t['id'],str(exc)])
                continue
            covered.append(t['id'])
            assert encode(recovered,rep)==tape
            original,rebuilt=map(lower,(t['actions'],recovered))
            for group in ('public','hidden','checks'):
                for case in t.get(group,[]):
                    xs,s,y,st=case
                    truth=(6,0,s,xs) if y is None else (0,y,st,xs)
                    assert vm(original,xs,s)[:4]==vm(rebuilt,xs,s)[:4]==truth
                    counts['checks']+=1
            for r in tape:
                op=r[0]
                operations[op]+=1
                counts['rows']+=1
                for j,k in enumerate(_ROLES[op],1):
                    if active(op,j,rep):
                        counts['predicted_fields']+=1
                        fields[(k,r[j])]+=1
                        if k in 'VSR':
                            counts['pointer_fields']+=1
                            counts['pointer_index_sum']+=r[j]
                        elif k in 'FL':
                            counts['control_fields']+=1
                            counts['control_index_sum']+=abs(r[j])
        result[rep]=dict(covered=covered,failures=failures,counts=counts,
            operation_entropy=entropy(operations),field_entropy=entropy(fields))
    result['intersection']=sorted(set(result['R1']['covered'])&set(result['R2']['covered']))
    return result


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        report=survey(read(sys.argv[1]),engines(Path(tmp))[0])
        save(Path(sys.argv[2]),report)
        for rep in ('R1','R2'):
            print(rep,len(report[rep]['covered']),report[rep]['counts'])
