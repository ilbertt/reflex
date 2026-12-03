"""Install predicted numerical edits through v9_apply and compare observable decisions."""
import itertools
from functools import lru_cache
import numpy as np
from experiments.native_modality_v9.abi.objects import apply
from .dataset import matches
from .corpus import INSPECT,REJECT,SET,ADD,SUB,BIND,FIELD


def independent_gold(case):
    prior=case["prior"]
    active=case.get("active",31)
    next_state=list(prior)
    for act in case["target"]:
        op,slot,value=act[:3]
        if op==REJECT:return 6,list(prior),active
        if op==INSPECT:return 0,list(prior),active
        if len(act)>3 and act[3]==FIELD:value=prior[value]
        if op==ADD:value=prior[slot]+value
        if op==SUB:value=prior[slot]-value
        next_state[slot]=value;active|=1<<slot
    return 0,next_state,active


def decisions(state,mask,obs):
    cls,resource,age,event=obs.T
    valid_event=(np.isin(event,[1,2,3,6])|((mask&16!=0)&(event==state[4]))) & (mask!=0)
    preferred=(mask&1!=0)&(cls==state[0])
    gate=(mask&8==0)|(resource<=state[3])
    floor=state[1] if mask&2 else 0
    end=state[2] if mask&4 else -1
    allowed=preferred|(gate&(age>=floor))|((end>=0)&(age>=end))
    wake=np.where(gate,floor,end)
    if end>=0:wake=np.minimum(wake,end)
    return np.stack((valid_event&allowed,valid_event&preferred,np.zeros(len(age),np.int32),
                     np.where(valid_event&~allowed,wake,-1)),1)


@lru_cache(maxsize=1024)
def observe(ref,ref_mask,new,new_mask):
    # Union of actual and intended discontinuities, including observationally redundant fields.
    thresholds=sorted(set([0]+[v[3]+d for v in (ref,new) for d in (-1,0,1)]))
    ages=sorted(set([0]+[max(0,v[i]+d) for v in (ref,new) for i in (1,2) for d in (-1,0,1)]))
    obs=np.array(list(itertools.product(range(1,5),thresholds,ages,range(1,8))),np.int32)
    expected=decisions(ref,ref_mask,obs);actual=decisions(new,new_mask,obs)
    bad=np.flatnonzero((expected!=actual).any(axis=1))
    first=None
    if len(bad):
        j=bad[0];first=dict(observation=obs[j].tolist(),expected=expected[j].tolist(),actual=actual[j].tolist())
    return len(obs),len(bad),first


def compare(case,objects,packets):
    prior=case["prior"];active=case.get("active",31);rev=case.get("revision",1)
    target=case["target"]
    gold_code,ref,ref_mask=independent_gold(case)
    rc,new,mask,new_revision=apply(prior,active,rev,objects,packets)
    n,bad,first=observe(tuple(ref),ref_mask,tuple(new),mask)
    action=target[0][0]
    if action in (INSPECT,REJECT):
        right_disposition=rc==gold_code and len(packets)==1 and packets[0][0]==action and new_revision==rev
    else:right_disposition=rc==0 and new_revision==rev+1
    args=[t for t in target if t[0] not in (INSPECT,REJECT)]
    coverage=all(any(matches(o,t) for o in objects) for t in args)
    selected=all(any(p[1]==t[1] and 0<=p[2]<len(objects) and matches(objects[p[2]],t) for p in packets) for t in args)
    return dict(status=rc,state=new,mask=mask,revision=new_revision,exact=bool(right_disposition and bad==0),
                disposition=right_disposition,abi_valid=rc in (0,6),covered=coverage,operands_selected=selected,
                operand_case=bool(args),field_correct=set(t[1] for t in args)==set(p[1] for p in packets if p[0] not in (INSPECT,REJECT)),
                probes=n,mismatches=bad,first_error=first)
