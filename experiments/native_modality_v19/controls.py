"""Evaluate train-only retrieval and blind public-example repair on Boat.

Every proposal is constructed before seeing its own execution. Only the public
case results can guide subsequent edits. Hidden results enter a separate replay.
"""
from pathlib import Path
from itertools import product
import re
import sys
import tempfile
import time
from reflex.graph import edit, lower
from .judge import read, save, nearest
from .mutations import edits
from ..native_modality_v17.corpus.build import engines


def visible(code, cases, run):
    return [dict(observed=list(result), ok=list(result[:4])==want)
            for x,s,*want in cases for result in [run(code,x,s)]]


def distance(record, cases):
    # Compare outcomes rather than estimated closeness to a privileged graph.
    wrong = 0
    magnitude = 0
    for test, (_,_,rc,y,state,after) in zip(record,cases,strict=True):
        err,value,updated,xs,_=test['observed']
        wrong += int(not test['ok'])
        magnitude += (abs(y-value)+abs(state-updated)+sum(abs(a-b) for a,b in zip(xs,after)))
        if err!=rc:
            magnitude += 1 << 42
    return wrong,magnitude


def suggestions(base):
    seen = set()
    for i,(category,command) in enumerate(edits(base)):
        if i>=384:
            break
        try:
            graph=edit(base,command)
            if graph==base:
                continue
            key=tuple(map(tuple,graph))
            if key not in seen:
                lower(graph)
                seen.add(key)
                yield dict(actions=graph,command=command,category=category)
        except ValueError:
            continue


def search(seeds, cases, run, budget=4, limit=2.):
    """Bounded best-first local edits. No access to task identity or private cases."""
    assert len(cases)<=3 and 0<budget<=4
    start=time.perf_counter()
    traces,seen=[],set()
    queue=[(None,dict(actions=program)) for program in seeds]
    options={}
    while len(traces)<budget and time.perf_counter()-start < limit:
        attempt=time.perf_counter()
        if not queue:
            if not options:
                break
            for index in sorted(list(options),key=lambda i:(traces[i]['error'],i)):
                stream=options[index]
                proposal=next((x for x in stream if tuple(map(tuple,x['actions'])) not in seen),None)
                if proposal:
                    queue.append((index,proposal))
                    break
                del options[index]
            if not queue:
                break
        parent,candidate=queue.pop(0)
        actions=candidate['actions']
        key=tuple(map(tuple,actions))
        if key in seen:
            continue
        seen.add(key)
        try:
            rows=lower(actions)
        except ValueError:
            rows=None
        seconds=time.perf_counter()-attempt
        if time.perf_counter()-start > limit:
            break
        tests=visible(rows,cases,run) if rows else []
        error=distance(tests,cases) if rows else (len(cases)+1,0)
        if rows:
            options[len(traces)]=suggestions(actions)
        traces.append(dict(**candidate,seconds=seconds,public_tests=tests,error=error,parent=parent))
        if error[0]==0:
            break
    return traces


def chain(request, training):
    """Supplementary train-only synthesis. Rank closed unary functions by lexical overlap."""
    bank=[]
    for row in training:
        actions=row['actions']
        entries=[i for i,a in enumerate(actions) if a[0]==22]
        if len(entries)!=2:
            continue
        body=actions[entries[1]:]
        if body[0][2]==0 and not any(a[0] in (1,3,4,12,16,17,18,19) for a in body):
            bank.append((set(re.findall('[a-z0-9]+',row['request'].lower())),body))
    if not bank:
        return []
    query=re.findall('[a-z0-9]+',request.lower())
    common=set.intersection(*(v for v,_ in bank))
    def rank(seq):
        hits=[[j for j,q in enumerate(query) if q in vocab-common] for vocab,_ in seq]
        return (-sum(bool(v) for v in hits), -len(set().union(*hits)),
                [min(v,default=len(query)) for v in hits])
    results=[]
    for seq in sorted(product(bank,repeat=2),key=rank)[:2]:
        for root in (3,2):
            program=[[22,0,1],[23,0],[24,0,1],[root,1,0]]
            functions=[]
            for idx,(_,body) in enumerate(seq,1):
                program.append([12,idx+1,idx,idx])
                functions.extend([[22,idx,0],*body[1:]])
            program.append([13,len(seq)+1])
            graph=[r+[0]*(6-len(r)) for r in program+functions]
            lower(graph)
            results.append(graph)
    return results


def run_controls(pairs, out):
    training=[r for r in pairs if r['split']=='train']
    proposals={'retrieval':[],'deterministic':[],'composition':[]}
    with tempfile.TemporaryDirectory() as work:
        run,_,_=engines(Path(work))
        for t in (p for p in pairs if p['split']=='test'):
            # No execution allowed during retrieval.
            start=time.perf_counter()
            seeds=nearest(t['request'],training)
            lookup=time.perf_counter()-start
            retrieved=[dict(actions=a,seconds=lookup if not j else 0.) for j,a in enumerate(seeds)]
            repaired=search(seeds[:1],t['public'],run)
            if repaired:
                repaired[0]['seconds']+=lookup
            proposals['retrieval'].append(dict(id=t['id'],candidates=retrieved))
            proposals['deterministic'].append(dict(id=t['id'],candidates=repaired))
            start=time.perf_counter()
            programs=chain(t['request'],training)
            elapsed=time.perf_counter()-start
            proposals['composition'].append(dict(id=t['id'],candidates=[
                dict(actions=a,seconds=elapsed if not j else 0.) for j,a in enumerate(programs)]))
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in proposals.items():
        assert len(rows)==48
        save(out/(name+'.json'),rows)


if __name__=='__main__':
    run_controls(read(sys.argv[1]), Path(sys.argv[2]))
