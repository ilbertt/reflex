"""Numerical preference elicitation on a candidate population. No test cases or target labels here."""
from collections import Counter
import math
from .oracle import candidate_answer

NEUTRAL=(2,3,7,5,0,0)


def unique(candidates,callee):
    from experiments.native_modality_v10.learn.oracle import typed
    kept=[];seen=set()
    for c in candidates:
        rows=c["rows"]
        if not rows or not typed(rows,callee):continue
        key=tuple(map(tuple,rows))
        if key in seen:continue
        seen.add(key);kept.append(c)
    return kept


def simulate(initial,callee,answer,ask,expand=None,limit=3,method=2,strict=True,require_example=True):
    """answer consumes only the selected six-field observation, never the candidate pool."""
    pool=unique(initial,callee);alive=list(range(len(pool)))
    questions=[];history=[];searches=[];waves=1
    selected=None;reason="";pending=[]
    while True:
        if not alive:
            if waves!=1 or expand is None:
                reason="no surviving candidate";break
            waves+=1
            added=expand(history)
            old=len(pool);pool=unique(pool+added,callee)
            alive=[i for i in range(old,len(pool)) if all(candidate_answer(pool[i]["rows"],q,callee)==reply for q,reply in history)]
            if not alive:reason="revision exhausted";break
        q=None;stats={}
        if len(alive)>1:
            q,stats=ask(pool,alive,method,32,[r[0] for r in history],callee)
            if q is not None:q=tuple(q)
            searches.append(dict(alive=len(alive),stats=stats,probe=q))
        if q is None and (history or not require_example):
            selected=alive[0];reason="consistent on searched observations";break
        if q is None:q=NEUTRAL
        if len(history)>=limit:
            reason="unresolved at question limit"
            if not strict:selected=alive[0];reason="permissive first survivor"
            break
        partitions=Counter(candidate_answer(pool[i]["rows"],q,callee) for i in alive)
        reply=answer(q)
        if reply is None:
            questions.append(dict(probe=q,answer=None,before=len(alive),outcomes=[[*k,v] for k,v in sorted(partitions.items())]))
            reason="user could not specify outcome";break
        reply=tuple(reply);survivors=[i for i in alive if candidate_answer(pool[i]["rows"],q,callee)==reply]
        entropy=-sum((k/len(alive))*math.log2(k/len(alive)) for k in partitions.values())
        questions.append(dict(probe=q,answer=reply,before=len(alive),after=len(survivors),
                              outcomes=[[*k,v] for k,v in sorted(partitions.items())],entropy_bits=entropy,
                              eliminated=len(alive)-len(survivors)))
        history.append((q,reply));alive=survivors
    return dict(selected=selected,reason=reason,questions=questions,searches=searches,waves=waves,
                surviving=alive,pool=pool)


def compact_trace(result):
    return {k:v for k,v in result.items() if k!="pool"}
