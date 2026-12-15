"""Paired development curves from scheduled checkpoints, never final tasks."""
from collections import Counter
import math
from pathlib import Path
import tempfile
import sys
from .selection import metrics
from .data import key
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.feedback import examples
from ..native_modality_v20.corpus import topology
from reflex.graph import inspect_graph


def language(vm,rows,path):
    return metrics(vm,rows,{r['id']:dict(text=r['text'][0]) for r in read(path)})


def learning(dev,folder,out):
    summary={}
    rows=read(dev)
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for sub in sorted(folder.iterdir()):
            if not (sub/'metadata.json').exists():
                continue
            meta=read(sub/'metadata.json')
            result={'fit':meta}
            if (sub/'development.json').exists():
                data=read(sub/'development.json')
                result.update(dev=metrics(vm,rows,data),distinct=len({key(p['actions']) for p in data.values()}))
            if (sub/'dev_text.json').exists():
                result['language']=language(vm,rows,sub/'dev_text.json')
            result['snapshots']={}
            for snap in sorted(sub.glob('progress-*.json')):
                step=snap.stem.split('-')[-1]
                result['snapshots'][step]=dict(numeric=metrics(vm,rows[:4],read(snap)),
                                text=language(vm,rows[:4],sub/f'language-{step}.json'))
            summary[sub.name]=result
            print(sub.name,result.get('dev'),result.get('language'),meta.get('seconds'),flush=True)
    save(out,summary)


def old(dev,folder,out):
    rows=examples(read(dev))
    result={}
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for seed in ('21','31','41'):
            trace=read(folder/seed/'trace.json')
            checkpoint=read(Path(__file__).parent.parent/'native_modality_v21/results/metrics.json')
            trace['matches_original']=checkpoint['summary']['training']['wide-4000-'+seed]['sha256']==trace['fit']['sha256']
            for snap in trace['snapshots']:
                preds=read(folder/seed/(str(snap['step'])+'.json'))
                shapes=Counter()
                for r in preds.values():
                    if r['stopped'] and not inspect_graph(r['actions'])['errors']:
                        shapes[key(topology(r['actions']))]+=1
                snap['score']=metrics(vm,rows,preds)
                snap['graphs']=len({key(r['actions']) for r in preds.values()})
                snap['shapes']=len(shapes)
                snap['dominant']=max(shapes.values(),default=0)
            result[seed]=trace
            print(seed,trace['matches_original'],[r['score'] for r in trace['snapshots']])
    save(out,result)


if __name__=='__main__':
    {'current':learning,'old':old}[sys.argv[1]](*map(Path,sys.argv[2:]))
