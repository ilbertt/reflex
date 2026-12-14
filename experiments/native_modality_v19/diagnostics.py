"""Aligned-prefix accuracy and behavioral invariance, independent of torch."""
from collections import Counter
import sys
import tempfile
from pathlib import Path
from reflex.graph import _ROLES
from .judge import read, save, Judge
from .score import indexed
from ..native_modality_v17.corpus.build import engines


def aligned(reference,pred):
    # Only use this after free generation. Each query saw a gold prefix.
    actual=pred['teacher']
    forced=pred['teacher_op']
    assert min(len(actual),len(forced)) >= len(reference)
    denom,hits=Counter(),Counter()
    def mark(name,good):
        denom[name]+=1
        hits[name]+=int(good)
    for gold,row,given in zip(reference,actual,forced):
        op=gold[0]
        mark('op',row[0]==op)
        mark('action',row==gold)
        if op not in (22,23,24,25):
            mark('computation',row[0]==op)
        linked=True
        for j,role in enumerate(_ROLES[op],1):
            if role in 'VSR':
                mark('producer',given[j]==gold[j])
                mark('joint_producer',row[0]==op and row[j]==gold[j])
                mark('carried_argument' if op==25 else 'ordinary_use',given[j]==gold[j])
                linked &= given[j]==gold[j]
            if role=='D':
                mark('definition',given[j]==gold[j])
            if op in (14,15) and role=='L':
                mark('destination',given[j]==gold[j])
            if op==15 and j==1:
                mark('condition',given[j]==gold[j])
            if op==12 and j==2:
                mark('call_target',given[j]==gold[j])
        if set(_ROLES[op]) & set('VSR'):
            mark('dependencies',linked)
    mark('exact_graph',actual[:len(reference)]==reference and
         len(actual)>len(reference) and actual[len(reference)][0]==0)
    return hits,denom


def measure(root,out):
    pairs=read(root/'pairs.json')
    test={p['id']:p for p in pairs if p['split']=='test'}
    results={}
    with tempfile.TemporaryDirectory() as work:
        judge=Judge(engines(Path(work))[0],[p for p in pairs if p['split']=='train'])
        for path in sorted((root/'models').glob('*/predictions.json')):
            arm=path.parent.name
            if arm.startswith('stock-'):
                continue
            data=indexed(read(path),test)
            hits,total=Counter(),Counter()
            layout=dict(first_solved=0,also_solved=0,changed_handles=0,unchanged_lowerability=0)
            for i,t in test.items():
                record=data[i]
                counts,n=aligned(t['actions'],record)
                hits.update(counts)
                total.update(n)
                first=record['candidates'][0]
                perm=record.get('permuted')
                if perm is not None:
                    original=judge.score_one(first,t)
                    other=judge.score_one(perm,t)
                    layout['changed_handles']+=int(first['actions']!=perm['actions'])
                    layout['unchanged_lowerability']+=int(original['valid']==other['valid'])
                    layout['first_solved']+=int(original['correct'])
                    layout['also_solved']+=int(original['correct'] and other['correct'])
            results[arm]=dict(fields={k:[hits[k],v] for k,v in total.items()},permutation=layout)
            print(arm,results[arm]['fields'].get('producer'),layout)
    save(out,results)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
