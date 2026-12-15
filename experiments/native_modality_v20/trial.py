"""Public probing on Boat. No access to held-out answers."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile
from time import perf_counter

from reflex.regions import ARITIES
from . import search
from .execute import observe, choose, neighbors
from ..native_modality_v19.record import engines
from ..native_modality_v19.judge import read, save


def field_scores(vectors, scores):
    assert tuple(map(len,scores)) == ARITIES
    return [sum(col[i] for col,i in zip(scores,v)) for v in vectors]


def retrieval(request, memory):
    words = lambda text: set(re.findall('[0-9a-z]+',text.lower()))
    query = words(request)
    def score(row):
        terms = words(row['request'])
        return len(query & terms)/max(len(query | terms),1)
    return sorted(((score(r),tuple(r['v'])) for r in memory),reverse=True)


def candidates(arm, problem, vectors, memory, prediction, initial):
    seconds = 0
    if arm == 'random':
        rng = random.Random('r20-'+problem['id'])
        scores = [rng.random() for _ in vectors]
    elif arm in ('simple','feedback','frontier'):
        scores = [search.prior(v) for v in vectors]
    elif arm in ('retrieve','compose'):
        hits = retrieval(problem['request'],memory)
        if arm == 'retrieve':
            scores,vectors = map(list,zip(*hits))
        else:
            votes = [[sum(s for s,v in hits[:16] if v[j]==i) for i in range(n)]
                     for j,n in enumerate(ARITIES)]
            scores = field_scores(vectors,votes)
    elif arm=='local':
        vectors = list(neighbors(initial))
        scores = [search.prior(v) for v in vectors]
    elif arm=='replace_free':
        vectors = [v for v in vectors if v!=initial]
        scores = [-sum(x!=y for x,y in zip(initial,v)) for v in vectors]
    else:
        if arm.startswith('replace'):
            vectors = [v for v in vectors if v!=initial]
        seconds = prediction['seconds']
        scores = field_scores(vectors,prediction['logits'])
    return vectors,scores,seconds


def conduct(arm, problems, vm, tape, memory=(), predictions=None, starts=None):
    results = {}
    adaptive = arm in ('feedback','frontier','neural_feedback','proposal','replace_feedback','replace_free')
    dynamic = arm in ('frontier','proposal')
    for problem in problems:
        assert set(problem)=={'id','request','public'} and len(problem['public'])==6
        name = problem['id']
        t = perf_counter()
        initial = tuple(starts[name]) if starts else None
        vectors,scores,seconds = candidates(arm,problem,search.space(),memory,
                                           predictions and predictions[name],initial)
        overhead = perf_counter()-t + seconds
        probe = lambda v: observe(vm,tape,problem['public'],v)
        record = search.run(vectors,scores,probe,feedback=adaptive,budget=min(64,len(vectors)),
                            dynamic=dynamic,wall=max(0.,10.-overhead))
        attempts = record['attempts']
        assert len(attempts)==len({tuple(a['v']) for a in attempts})<=64
        assert sum(a['obs']['calls'] for a in attempts)<=384
        record.update(selected=choose(attempts),overhead=overhead,inference=seconds,
                      candidates=len(vectors),feedback=adaptive,dynamic=dynamic)
        results[name] = record
    return results


def main(args):
    problems = read(args.public)
    assert len({p['id'] for p in problems})==len(problems)
    memory = read(args.memory) if args.memory else []
    scoring = read(args.predictions) if args.predictions else None
    initial = read(args.starts) if args.starts else None
    args.out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        _,vm,tape = engines(Path(tmp))
        for arm in args.arms:
            result = conduct(arm,problems,vm,tape,memory,scoring,initial)
            path = args.out/(arm+'.json')
            with path.open('x') as f:
                json.dump(result,f,separators=(',',':'),allow_nan=False)
            print(arm,hashlib.sha256(path.read_bytes()).hexdigest(),
                  sum(len(z['attempts']) for z in result.values()),flush=True)
            if arm=='neural':
                save(args.out/'starts.json',{i:r['attempts'][0]['v'] for i,r in result.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('public',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    for option in ('memory','predictions','starts'):
        p.add_argument('--'+option,type=Path)
    main(p.parse_args())
