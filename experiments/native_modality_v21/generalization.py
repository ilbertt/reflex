"""Post-lock diagnostics. Count valid drafts separately from correct ones."""
import tempfile
from collections import Counter
from pathlib import Path
import sys
from reflex.graph import inspect_graph
from .feedback import examples
from .judge import score,select
from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v20.corpus import topology


def generalization(d,out):
    rows=examples(read(d/'bank/dev.json'))
    known={topology(r['actions']) for r in read(d/'bank/wide.json')}
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        for name in read(d/'full/fits.json'):
            original=read(d/'full'/name/'development.json')
            final=read(d/'arms'/(name+'.json'))
            scores=score(vm,rows,original,select(vm,rows,original))
            info=dict(dev_correct=sum(r['first'] for r in scores.values()),dev_valid=0,
                      valid=0,training_shapes=0,unique_graphs=0)
            for r in original.values():
                p=r[0]
                info['dev_valid']+=int(p['stopped'] and not inspect_graph(p['actions'])['errors'])
            unique=set()
            errors=Counter()
            for r in final.values():
                p=r[0]
                graph=p['actions']
                diag=inspect_graph(graph)
                if p['stopped'] and not diag['errors']:
                    info['valid']+=1
                    info['training_shapes']+=int(topology(graph) in known)
                    unique.add(tuple(map(tuple,graph)))
                else:
                    errors['missing_stop' if not p['stopped'] else diag['errors'][0].split(': ')[-1]]+=1
            info.update(unique_graphs=len(unique),errors=errors)
            report[name]=info
            print(name,info['dev_correct'],info['valid'])
    save(out,report)


if __name__=='__main__':
    generalization(*map(Path,sys.argv[1:]))
