"""Separate cost replay of the locked W2 search policies, no hidden feedback."""
from pathlib import Path
import tempfile
from time import perf_counter
import sys
from .evaluate import banks,read,save
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v21.search import order,pool
from ..native_modality_v21.judge import select


def measure(d,dest):
    bank=banks(d/'balanced')['broad']
    results={}
    p=d/'study/predictions'
    baseline=read(p/'control/search-w2.json')
    guided=read(p/'control/guided-w2.json')
    model=read(p/'direct22/w2.json')
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for r in read(d/'pilot/sealed/public.json'):
            k=r['id']
            t=perf_counter()
            graphs=pool(r['words'][2],bank)
            prep=perf_counter()-t
            t=perf_counter()
            ranked=order(graphs,model[k]['actions'])
            extra=perf_counter()-t+model[k]['seconds']+model[k]['prefill']
            row={}
            for name,ids,cost,prior in [('base',list(range(len(graphs))),prep,baseline),
                                         ('guided',ranked,prep+extra,guided)]:
                candidates=[dict(actions=graphs[j]) for j in ids]
                assert candidates==prior[k]
                t=perf_counter()
                rec=select(vm,[r],{k:candidates})[k]
                elapsed=perf_counter()-t+cost
                assert rec['calls']<=384 and elapsed<=10 and len(candidates)<=64
                row[name]=dict(seconds=elapsed,calls=rec['calls'],n=len(candidates))
            results[k]=row
    for name in ('base','guided'):
        vals=[r[name] for r in results.values()]
        print(name,sum(v['seconds'] for v in vals),max(v['seconds'] for v in vals),
              sum(v['calls'] for v in vals),sum(v['n'] for v in vals))
    save(dest,results)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
