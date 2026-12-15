"""Portable Boat stages for a blinded decision lock and offline re-execution."""
from pathlib import Path
import sys
import shutil
import tempfile
from .evaluate import banks,controls,lock,verify
from .learning import learning,old
from .transfer import report
from .correct import evaluate as repair
from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines
from .data import CASES
from reflex.graph import lower


def train_labels(root):
    bank=banks(root/'balanced')['broad'][:128]
    # The diagnostic inputs are the same v21 generation bank. Only the six
    # initially visible answers enter the observation vector.
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        for r in bank:
            code=lower(r['actions'])
            cases=[]
            for xs,s in CASES:
                rc,y,t,after,steps=vm(code,xs,s)
                assert rc in (0,6) and after==xs
                cases.append([xs,s,y if not rc else None,t])
            r['public']=cases[:6]
            r['hidden']=cases[6:]
    return bank


def blind(root):
    study=root/'study'
    gen=root/'gen'
    sealed=root/'pilot/sealed'
    incoming=gen/'predictions'
    preds=study/'predictions'
    preds.mkdir(parents=True,exist_ok=True)
    for path in incoming.iterdir():
        if path.is_dir() and path.name!='training_errors':
            shutil.copytree(path,preds/path.name)
    dev=read(sealed/'dev.json')
    errors=read(gen/'full/direct22/development.json')
    dev.extend(train_labels(root))
    errors.update(read(incoming/'training_errors/drafts.json'))
    assert len(errors)==len(dev)==144
    save(study/'repair-training.json',dev)
    save(study/'repair-proposals.json',errors)
    repair(study/'repair-training.json',study/'repair-proposals.json',sealed/'public.json',
           preds/'direct22/w2.json',preds/'repair')
    if not (preds/'control').exists():
        controls(read(sealed/'public.json'),banks(root/'balanced')['broad'],preds/'control')
    from ..native_modality_v21.search import order
    memory=read(preds/'control/search-w2.json')
    direct=read(preds/'direct22/w2.json')
    guided={}
    for i,items in memory.items():
        rank=order([c['actions'] for c in items],direct[i]['actions'])
        assert sorted(rank)==list(range(len(items)))
        guided[i]=[items[k] for k in rank]
    save(preds/'control/guided-w2.json',guided)
    lock(sealed/'public.json',preds,study/'lock.json')


def score(root):
    study=root/'study'
    sealed=root/'pilot/sealed'
    dest=study/'outcomes'
    verify(sealed,study/'predictions',study/'lock.json',root/'balanced/exposure.json',
           'direct22','stock',dest)
    for mode in ('direct','translate','spec'):
        shutil.copytree(root/'gen/privileged'/mode,dest/mode)
    shutil.copyfile(study/'predictions/direct22/w2.json',dest/'direct-w2.json')
    shutil.copyfile(root/'balanced/privileged.json',dest/'privileged.json')
    report(dest,sealed/'private.json',root/'balanced/train','direct22','stock')
    learning(sealed/'dev.json',root/'gen/full',study/'learning.json')
    old(root/'v21/bank/dev.json',root/'gen/stability',study/'stability.json')


if __name__=='__main__':
    {'blind':blind,'score':score}[sys.argv[1]](Path(sys.argv[2]))
