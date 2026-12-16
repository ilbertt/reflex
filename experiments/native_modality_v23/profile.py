"""Paired measures on test cases. Distances use one-based backward offsets."""
import ast
import io
import tokenize
from pathlib import Path
import sys
from reflex.graph import lower,_ROLES
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.corpus import identify
from ..native_modality_v21.generator_layout import commute
from .generate import shape
from .oracle import audit


def lexical(text):
    return [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
            if t.type not in (tokenize.NL,tokenize.ENDMARKER)]


def graph_distances(rows):
    defs={}
    for i,row in enumerate(rows):
        if row[0]==23:
            defs.clear()
        for j,role in enumerate(_ROLES[row[0]],1):
            if role in 'VSR':
                yield i-defs[row[j]]
            if role=='D':
                defs[row[j]]=i


def profile(lab,lengths):
    train=read(lab/'train.json')
    known={identify(r['actions'])['dependency'] for r in train}
    shapes={shape(r['tape']) for r in train}
    records={}
    vocab=[set() for _ in range(7)]
    for r in read(lab/'test.json'):
        g=r['actions']
        rows=lower(g)
        parts=[lexical(r['source']),lexical(r['normal']),
               r['prefix'].replace('(',' ( ').replace(')',' ) ').split(),
               [o[0] for o in r['ops']],r['tape'],[o[0] for o in g],[o[0] for o in rows]]
        for v,p in zip(vocab,parts):
            v.update(p)
        refs=[i-j for i,op in enumerate(r['ops']) for j in op[-1]]
        abi=list(graph_distances(g))
        record=dict(lengths=list(map(len,parts)),tokenized=lengths[r['id']],
                    tree_nodes=sum(1 for _ in ast.walk(ast.parse(r['source']))),
                    blocks=sum(o[0]==23 for o in g),nesting=max(o[2] for o in r['ops']),
                    links=len(refs),max_back=max(refs,default=0),
                    abi_links=len(abi),abi_max_back=max(abi,default=0),
                    graph_serializations_lower_bound=1+int(commute(g)!=g),
                    familiar_stack=shape(r['tape']) in shapes,
                    familiar_dependencies=identify(g)['dependency'] in known)
        records[r['id']]=record
    return dict(observed_vocabulary=list(map(len,vocab)),records=records)


if __name__=='__main__':
    save(sys.argv[3],profile(Path(sys.argv[1]),read(sys.argv[2])))
