"""Paired interventions and exposure traces supplementary to the primary ladder."""
from pathlib import Path
import tempfile
import sys
from collections import Counter
from ..native_modality_v19.judge import read,save,paired
from ..native_modality_v21.judge import _one
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v21.corpus import identify
from reflex.graph import inspect_graph
from .evaluate import cluster_delta


def measure(d,out):
    base=d/'study'
    pub=read(d/'pilot/sealed/private.json')
    diag=d/'gen/privileged'
    arms={k:read(diag/(k+'.json')) for k in ('without-order-mask','predicted-spec')}
    for k in ('direct22-translate','progressive22-translate','opposite-direct','progressive22-direct'):
        records=read(diag/k/'diagnostics.json')
        for field in ('translation',) if k.endswith('-translate') else ('plan','bindings'):
            arms[k+'-'+field]={i:r[field] for i,r in records.items()}
    tasks={}
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for r in pub:
            i=r['id']
            tasks[i]={name:dict(correct=_one(vm,pred[i],r['public']+r['hidden'])[0],
                valid=bool(pred[i]['stopped'] and not inspect_graph(pred[i]['actions'])['errors']))
                for name,pred in arms.items()}
    totals={k:{f:sum(t[k][f] for t in tasks.values()) for f in ('correct','valid')} for k in arms}
    meanings=read(base/'outcomes/transfer.json')['tasks']
    contingency={}
    for arm in ('direct22','progressive22'):
        source=arm+'-translate-translation'
        verdicts=read(base/'outcomes/outcomes.json')
        table=Counter()
        for i,t in tasks.items():
            text=verdicts['text_'+arm+'-w2'][i]['first']
            direct=verdicts[arm+'-w2'][i]['first']
            table[f'{int(text)}{int(t[source]["correct"])}{int(direct)}']+=1
        contingency[arm]=table
    direct=read(base/'predictions/direct22/w2.json')
    marks=Counter()
    for r in pub:
        i=r['id']
        a=direct[i]
        if a['stopped'] and not inspect_graph(a['actions'])['errors']:
            ids=identify(a['actions'])
            for k,v in identify(r['actions']).items():
                marks[k]+=int(ids[k]==v)
    save(out,dict(tasks=tasks,totals=totals,matched_checkpoint_tables=contingency,first_reference_matches=marks))
    print(totals)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
