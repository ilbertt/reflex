"""Supplementary paired development surface-form check after the prediction lock."""
from pathlib import Path
import sys
import tempfile
from reflex.graph import inspect_graph
from .feedback import examples
from .judge import score,select
from .style import wording
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import paired,read,save


def diagnose(d,out):
    development=examples(read(d/'bank/dev.json'))
    panel=read(d/'pilot/sealed/private.json')
    stats={}
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for name in ('wide-4000-21','random-21'):
            original=read(d/'full'/name/'development.json')
            changed=read(d/'style'/(name+'.json'))
            scores=[]
            valid=[]
            for preds in (original,changed):
                responses={k:[v[0]] for k,v in preds.items()}
                record=score(vm,development,responses,select(vm,development,responses))
                scores.append({k:r['first'] for k,r in record.items()})
                valid.append(sum(r[0]['stopped'] and not inspect_graph(r[0]['actions'])['errors']
                                 for r in responses.values()))
            stats[name]=dict(count=len(development),valid=valid,original=sum(scores[0].values()),
                    reworded=sum(scores[1].values()),paired=paired(*scores),
                    changed=sum(original[k][0]['actions']!=changed[k][0]['actions'] for k in original))
        original=read(d/'request/wide-4000-21.json')
        stats['changes']={}
        for name,path in [('shuffled','request/shuffled'),('paraphrase','paraphrase/wide-4000-21')]:
            alt=read(d/(path+'.json'))
            stats['changes'][name]=sum(original[i][0]['actions']!=alt[i][0]['actions'] for i in original)
        for name in ('small','medium','large','medium_native','wide-4000-21'):
            inputs=read(d/'arms'/(name+'.json'))
            status=select(vm,panel,{k:[v[0]] for k,v in inputs.items()})
            from collections import Counter
            stats[name+'-first']=Counter(r['statuses'][0] for r in status.values())
        print(stats)
        save(out,stats)


if __name__=='__main__':
    diagnose(*map(Path,sys.argv[1:]))
