"""Audit empirical duplicates, solver equivalence, question efficiency and preference reuse."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from .experiment import read,write,make_ask
from .interaction import simulate
from .oracle import Judge,candidate_answer
from .equivalence import compare_z3
from ..bench.panel import cases

# The unchanged common numerical screen is the 12 generic probes at the start of choose.c.
GRID=[(1,2,0,0,0,0),(-2,3,7,5,0,0),(0,-1,1,3,0,0),(3,0,-1,-2,0,0),
      (2,2,0,1,0,0),(1,0,-3,7,0,0),(-1,2,0,-3,1,3),(2,3,0,1,2,-1),
      (2147483647,1,0,0,0,0),(-2147483648,-1,0,0,0,0),(46341,3,0,1,0,0),(-46341,1,2,-3,0,0)]
def coverage(row,case):
    candidates=row["initial"];callee=case.get("prior_slot0")
    sig=[tuple(candidate_answer(c["rows"],q,callee) for q in GRID) for c in candidates]
    pairs={};clashes=0
    for i,j in itertools.combinations(range(len(candidates)),2):
        k="agree" if sig[i]==sig[j] else "differ"
        if k=="agree":clashes+=1
        if k not in pairs:
            pairs[k]=dict(i=i,j=j,**compare_z3(candidates[i]["rows"],candidates[j]["rows"],callee))
    return dict(unique_streams=len(candidates),signatures=len(set(sig)),agreeing_pairs=clashes,
                pairs=len(candidates)*(len(candidates)-1)//2,solver=pairs)

def detection(row,case):
    # Post-hoc diagnostic only. This candidate-vs-reference search never supplies
    # a probe, code or outcome to any generator, selector, or recorded transaction.
    from ..search.native import choose
    if case["ambiguous"]:return None
    judge=Judge(case);reference=case["rows"];callee=case.get("prior_slot0")
    assert judge.assess(reference)["exact"],case["id"]
    wrong=[c for c in row["initial"] if not judge.assess(c["rows"])["exact"]]
    result={}
    for method in (0,1,2):
        found=0;points=0;trials=0;failed=[]
        for i,c in enumerate(wrong):
            witness,stats=choose([c["rows"],reference],[0,1],method,32,(),callee)
            if witness is not None:
                assert candidate_answer(c["rows"],witness,callee)!=candidate_answer(reference,witness,callee)
                found+=1
            else:failed.append(i)
            points+=stats["probes"];trials+=stats["executions"]
        result[str(method)]=dict(wrong=len(wrong),distinguished=found,points=points,trials=trials,undetected=failed)
    return result

def controls(raw):
    counter=Counter();details=[]
    for row in raw:
        for name,arm in [("ordinary","beam_first"),("confirmed","information_with_revision"),("v10_hierarchy_exact_cache","hierarchy")]:
            result=row["arms"][arm]
            p=result["rows"];case=byid[row["id"]];callee=case.get("prior_slot0")
            hit=bool(p) and (name=="confirmed" or candidate_answer(p,(2,3,7,5,0,0),callee)[0]==0)
            if name=="confirmed" and hit:
                assert all(candidate_answer(p,q["probe"],callee)==tuple(q["answer"])
                           for q in row["traces"][arm]["questions"])
            details.append(dict(id=row["id"],cache=name,hit=hit,correct=hit and result["correct_commit"]))
            counter[name+"_hits"]+=hit;counter[name+"_correct"]+=hit and result["correct_commit"]
            counter[name+"_wrong"]+=hit and not result["correct_commit"]
    return dict(summary=dict(counter),records=details)

def two_preferences(raw):
    ask=make_ask()
    for row in raw:
        case=byid[row["id"]]
        if case["ambiguous"]:continue
        callee=case.get("prior_slot0");pool=row["initial"]
        if len(pool)<2:continue
        a=pool[0]["rows"]
        found=next(((c["rows"],q) for c in pool[1:] for q in GRID if q[4]==0 and
                    candidate_answer(a,q,callee)!=candidate_answer(c["rows"],q,callee)),None)
        if found:break
    else:raise ValueError("no distinguishable alternatives in panel")
    b,q=found
    prior=tuple(tuple(r) for r in a);profiles=[]
    for wanted,switched in [(a,b),(b,a)]:
        def interact(target):
            return simulate(pool,callee,lambda v:candidate_answer(target,v,callee),ask)
        def run_for(rec,target):
            chosen=rec["selected"]
            if chosen is None:return None,False
            p=rec["pool"][chosen]["rows"]
            return p,all(candidate_answer(p,v,callee)==candidate_answer(target,v,callee) for v in Judge(case).probes)
        first=interact(wanted);p,match=run_for(first,wanted)
        mismatch=p is not None and candidate_answer(p,q,callee)!=candidate_answer(switched,q,callee)
        surviving=[c for c in pool if candidate_answer(c["rows"],q,callee)==candidate_answer(switched,q,callee)]
        second=simulate(surviving,callee,lambda v:candidate_answer(switched,v,callee),ask,limit=2)
        p2,match2=run_for(second,switched)
        profiles.append(dict(initial_ready=p is not None,initial_exact_to_profile=match,
                             first_questions=first["questions"],explicit_contradiction=q,invalidated=mismatch,
                             replacement_ready=p2 is not None,replacement_exact_to_new_profile=match2,
                             replacement_questions=second["questions"],old_version_disallowed=mismatch,
                             unrelated_sentinel_same=prior==tuple(tuple(r) for r in a)))
    return dict(id=case["id"],scope="conditional representability; offline separate profile workspaces",profiles=profiles)
def run(out,replay=False):
    global byid
    raw=read(out/"comparisons.json.gz");byid={c["id"]:c for c in cases()}
    entries=[];info={}
    for row in raw:
        entries.append(dict(id=row["id"],detection=detection(row,byid[row["id"]]),**coverage(row,byid[row["id"]])))
    for name in raw[0]["traces"]:
        traces=[r["traces"][name] for r in raw]
        q=[q for t in traces for q in t["questions"]];s=[x["stats"] for t in traces for x in t["searches"]]
        ent=[p["entropy_bits"] for p in q if "entropy_bits" in p]
        observed=sum(any(tuple(z["probe"])==tuple(v) for v in Judge(byid[r["id"]]).probes)
                     for r in raw for z in r["traces"][name]["questions"])
        info[name]=dict(questions=len(q),answered=len(ent),mean_entropy_bits=sum(ent)/len(ent) if ent else None,
                        eliminated=sum(p.get("eliminated",0) for p in q),
                        search_calls=len(s),candidate_trials=sum(z["executions"] for z in s),
                        input_points=sum(z["probes"] for z in s),pairs_separated=sum(z["separated_pairs"] for z in s),
                        live_pairs=sum(z["live_pairs"] for z in s),question_points_in_hidden_grid=observed)
    cache=controls(raw)
    solvers=Counter((k,v["status"]) for e in entries for k,v in e["solver"].items())
    result=dict(cache=cache["summary"],profiles=two_preferences(raw),question_cost=info,
                posthoc_detection={m:{k:sum(e["detection"][m][k] for e in entries if e["detection"])
                    for k in ("wrong","distinguished","points","trials")} for m in ("0","1","2")},
                diversity=dict(unique_programs_sum=sum(e["unique_streams"] for e in entries),
                distinct_grid_functions_sum=sum(e["signatures"] for e in entries),pairs=sum(e["pairs"] for e in entries),
                grid_collisions=sum(e["agreeing_pairs"] for e in entries),
                solver={f"{k}.{outcome}":n for (k,outcome),n in sorted(solvers.items())}))
    if replay:
        result=json.loads(json.dumps(result))
        existing=read(out/"diagnostics.json")
        for key in result:
            if key!="diversity":assert existing[key]==result[key],key
        assert {k:v for k,v in existing["diversity"].items() if k!="solver"}=={k:v for k,v in result["diversity"].items() if k!="solver"}
        old=read(out/"diagnostic-traces.json.gz");assert old["cache"]==cache["records"]
        for prior,new,row in zip(old["diversity"],entries,raw,strict=True):
            assert {k:v for k,v in prior.items() if k!="solver"}=={k:v for k,v in new.items() if k!="solver"}
            for k,proof in prior["solver"].items():
                a,b=(row["initial"][proof[key]]["rows"] for key in ("i","j"))
                actual=new["solver"][k]["status"];other=byid[row["id"]].get("prior_slot0")
                if proof["status"]=="different":
                    q=(*proof["witness"],0,0)
                    assert candidate_answer(a,q,other)!=candidate_answer(b,q,other)
                    assert actual!="equivalent"
                elif proof["status"]=="equivalent":
                    if actual=="unknown":actual=compare_z3(a,b,other,ms=2000)["status"]
                    assert actual=="equivalent"
    else:
        write(out/"diagnostics.json",result)
        write(out/"diagnostic-traces.json.gz",dict(diversity=entries,cache=cache["records"]))
    print(result["diversity"],cache["summary"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replay",action="store_true");a=p.parse_args();run(a.out,a.replay)
