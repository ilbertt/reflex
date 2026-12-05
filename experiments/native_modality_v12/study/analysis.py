"""Reconstruct every comparison from immutable UART transactions and scoring-only independent tests."""
import argparse
from collections import Counter,defaultdict
import math
import statistics
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write,make_ask
from experiments.native_modality_v11.study.interaction import simulate
from experiments.native_modality_v11.study.oracle import candidate_answer
from .cohorts import all_cases
from .verifier import Judge,wanted

def wilson(good,n):
    if not n:return None
    z=1.959963984540054;p=good/n;d=1+z*z/n
    midpoint=(p+z*z/(2*n))/d
    width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,midpoint-width),min(1,midpoint+width)]

def record(raw,case,overlap):
    tx=raw["tx"];pool=tx["candidates"];scores=raw["candidate_scores"];chosen=tx["selected"]
    questions=iter(tx["questions"]);live=[];wave=-1;initial=[];cumulative=[];query_stats=[]
    cost=Counter();elapsed=Counter();review=False;prior=case.get("prior_slot0")
    setup=raw.get("setup")
    if setup:
        cost["preparation_compact_forwards"]=sum(v[3] for v in setup["waves"])
        cost["preparation_foundation_forwards"]=sum(v[4] for v in setup["waves"])
        elapsed["preparation_s"]=setup["seconds"]
    for e in raw["serial"]:
        if e["direction"]!="guest":continue
        fields=e["line"].split()
        if not fields:continue
        label=fields[0]
        if label not in ("GENERATE","GEN_WORK","GEN_TICKS","SEARCH","CANDIDATE","SURVIVORS","CUMULATIVE_TRIAL_TICKS","REVIEW_PROBE","QUESTION","DISCOVERY_WORK","DISCOVERY_COST","DISCOVERY_TICKS","CONSTRUCTION","FINAL_WORK","FINAL_TRIAL_TICKS","MODEL_TICKS","HEAD_TICKS"):continue
        v=list(map(int,fields[1:]))
        if label=="GENERATE":
            wave,n,cap,fast,slow,toks=v
            cost["compact_forwards"]+=fast;cost["foundation_forwards"]+=slow;cost["foundation_tokens"]+=toks
        elif label=="CANDIDATE":
            cumulative.append(v[0])
            if wave==0:initial.append(v[0])
        elif label=="GEN_WORK":
            cost["constructor_execution_callbacks"]+=v[0];cost["constructor_attempts"]+=v[1]
        elif label=="GEN_TICKS":elapsed["generation_ms"]+=v[0]/raw["tsc_per_ms"]
        elif label=="CONSTRUCTION":
            policy,wi,attempts,valid,trials,complete,n=v
            assert attempts<=768 and trials<=2304,(case["id"],v)
            cost["active_constructor_attempts"]+=attempts;cost["active_valid"]+=valid;cost["active_constructor_callbacks"]+=trials
            cost["active_consistent"]+=complete
        elif label=="DISCOVERY_WORK":cost["reported_protected_callbacks"]=max(cost["reported_protected_callbacks"],v[2]);assert v[2]<=10000
        elif label=="FINAL_WORK":
            assert v[0]==raw["mode"] and v[1]<=10000
            cost["reported_protected_callbacks"]=max(cost["reported_protected_callbacks"],v[1])
            cost["final_counter_receipts"]+=1
        elif label=="FINAL_TRIAL_TICKS":elapsed["protected_trial_ms"]=v[0]/raw["tsc_per_ms"]
        elif label in ("MODEL_TICKS","HEAD_TICKS"):elapsed["neural_path_ms"]+=v[0]/raw["tsc_per_ms"]
        elif label=="CUMULATIVE_TRIAL_TICKS":elapsed["protected_trial_ms"]=v[0]/raw["tsc_per_ms"]
        elif label=="SEARCH":
            cost["search_count"]+=bool(v[0]);cost["search_inputs"]+=v[0];cost["search_callbacks"]+=v[1]
        elif label=="SURVIVORS":live=v
        elif label=="REVIEW_PROBE":review=True
        elif label=="QUESTION":
            q=next(questions);assert v[1:]==q["probe"]
            outcomes=[candidate_answer(pool[str(i)]["rows"],q["probe"],prior) for i in live]
            result=tuple(q["answer"]) if q["answer"] is not None else None
            query_stats.append(dict(review=review,n=len(live),homogeneous=len(set(outcomes))==1,
                        all_observed_wrong=bool(live) and not any(scores[str(i)]["exact"] for i in live),
                        contradicted=result is not None and result not in outcomes,answerable=result is not None,
                        selected_kind=q["probe"][4]))
            review=False
    assert next(questions,None) is None and len(tx["questions"])<=3
    assert len(initial)<=16 and len(cumulative)<=48 and len(cumulative)==len(pool)
    if raw["mode"]>=2:
        # Legacy head-internal scalar feedback uses the older v10_trial callback;
        # new structural feedback and all dialogue trials are already in draft.calls.
        cost["all_reported_protected_callbacks"]=cost["reported_protected_callbacks"]+cost["constructor_execution_callbacks"]
        assert cost["all_reported_protected_callbacks"]<=10000
        assert cost["search_inputs"]<=4*32
        if raw["mode"]==6:assert cost["compact_forwards"]==cost["foundation_forwards"]==0
    actual=bool(chosen);correct=actual and raw["score"]["exact"]
    if actual:
        assert tx["questions"] and all(q["answer"] is not None and candidate_answer(chosen["rows"],q["probe"],prior)==tuple(q["answer"]) for q in tx["questions"])
    covered=lambda ids:any(scores[str(i)]["exact"] for i in ids)
    return dict(id=case["id"],group=case["group"],cohort=case["cohort"],category=case["category"],mode=raw["mode"],
                exact=correct or case["ambiguous"] and not actual,correct=correct,wrong=actual and not correct,
                committed=actual,abstained=not actual,determinate=not case["ambiguous"],unresolved=not actual and not case["ambiguous"],
                source=chosen["source"] if chosen else None,coverage={str(k):covered(initial[:k]) for k in (1,5,16)},
                after=covered(cumulative),expanded=len(tx["waves"])>1,initial_count=len(initial),final_count=len(cumulative),
                novel_train=overlap["no_train_dev_tree"],novel_archive=overlap["no_historical_tree"],
                novel_behavior=overlap["no_historical_tested_behavior"],queries=query_stats,
                costs=dict(cost),times=dict(elapsed,wall_s=tx["seconds"]),cpu_checks=len(raw["cpu"]),
                failure_categories=list(raw["score"]["errors"]) if actual else [],functional_tests=raw["score"]["test_count"] if actual else 0)

def summary(rows):
    n=len(rows);total=lambda k:sum(r[k] for r in rows)
    committed=total("committed");good=total("correct");questions=[q for r in rows for q in r["queries"]]
    groups={r["group"] for r in rows}
    initial_absent=[r for r in rows if r["determinate"] and not r["coverage"]["16"]]
    wrong_unanimous=[q for q in questions if q["homogeneous"] and q["all_observed_wrong"] and q["answerable"]]
    def subgroup(group):
        return dict(n=len(group),correct=sum(r["correct"] for r in group),wrong=sum(r["wrong"] for r in group),exact=sum(r["exact"] for r in group))
    by_cat={cat:subgroup([r for r in rows if r["category"]==cat]) for cat in sorted({r["category"] for r in rows})}
    cost={k:sum(r["costs"].get(k,0) for r in rows) for k in sorted({k for r in rows for k in r["costs"]})}
    times={k:dict(sum=sum(r["times"].get(k,0) for r in rows),median=statistics.median(r["times"].get(k,0) for r in rows))
           for k in sorted({k for r in rows for k in r["times"]})}
    return dict(n=n,determinate=total("determinate"),complete=total("exact"),correct=good,wrong=total("wrong"),committed=committed,
                abstained=total("abstained"),unresolved=total("unresolved"),precision=good/committed if committed else None,
                precision_wilson95=wilson(good,committed),installation_coverage=committed/n,
                all_wordings=sum(all(r["exact"] for r in rows if r["group"]==g) for g in groups),groups=len(groups),
                coverage={k:sum(r["coverage"][k] for r in rows) for k in ("1","5","16")},coverage_after=total("after"),
                wrong_with_correct_available=sum(r["after"] and r["wrong"] for r in rows),
                abstained_with_correct_available=sum(r["after"] and r["abstained"] for r in rows),
                initially_uncovered=dict(n=len(initial_absent),expanded=sum(r["expanded"] for r in initial_absent),
                      recovered_program=sum(r["after"] for r in initial_absent),correct_install=sum(r["correct"] for r in initial_absent)),
                questions=len(questions),answers=sum(q["answerable"] for q in questions),questions_per_correct=len(questions)/good if good else None,
                unanimous_wrong_questions=len(wrong_unanimous),unanimous_wrong_exposed=sum(q["contradicted"] for q in wrong_unanimous),
                multi_candidate_unanimous_wrong=sum(q["n"]>=2 for q in wrong_unanimous),
                multi_candidate_unanimous_wrong_exposed=sum(q["contradicted"] and q["n"]>=2 for q in wrong_unanimous),
                unconditional_review_issued=sum(q["review"] for q in questions),questions_by_observation=dict(Counter(q["selected_kind"] for q in questions)),
                submitted=total("final_count"),cpu_checks=total("cpu_checks"),post_confirm_zero_forward_reuses=committed,
                correct_reuses=good,wrong_reuses=committed-good,by_category=by_cat,novel_train=subgroup([r for r in rows if r["novel_train"]]),
                novel_archive=subgroup([r for r in rows if r["novel_archive"]]),novel_finite_behavior=subgroup([r for r in rows if r["novel_behavior"]]),
                sources=dict(Counter(str(r["source"]) for r in rows if r["correct"])),
                costs=cost,times=times)

def paired(a,b):
    assert [r["id"] for r in a]==[r["id"] for r in b]
    def pairs(k):
        old=sum(x[k] and not y[k] for x,y in zip(a,b));new=sum(y[k] and not x[k] for x,y in zip(a,b));discord=old+new
        p=min(1.,2*sum(math.comb(discord,j) for j in range(min(old,new)+1))/2**discord) if discord else 1.
        diffs=defaultdict(int)
        for x,y in zip(a,b):diffs[x["group"]]+=int(y[k])-int(x[k])
        pmf=Counter({0:1})
        for d in diffs.values():
            nxt=Counter()
            for v,n in pmf.items():nxt[v+d]+=n;nxt[v-d]+=n
            pmf=nxt
        observed=abs(sum(diffs.values()));cluster=sum(n for v,n in pmf.items() if abs(v)>=observed)/sum(pmf.values())
        return dict(a_only=old,b_only=new,both=sum(x[k] and y[k] for x,y in zip(a,b)),two_sided_exact_sign_p=p,paired_group_randomization_p=cluster)
    return {k:pairs(k) for k in ("correct","wrong","exact")}

def textual(out,records,cases):
    raw=read(out/"text.json.gz");byid={r["id"]:r for r in raw};time_by_id={r["id"]:r["seconds"] for r in read(out/"text-timing.json")}
    obs=[];ask=make_ask()
    for c in cases:
        r=records[c["id"]];t=byid[c["id"]];judge=Judge(c)
        both=(("compact4",[r["tx"]["candidates"][str(i)] for i in range(min(4,len(r["tx"]["candidates"])))]),("text4",t["candidates"]))
        for name,all_candidates in both:
            result=simulate(all_candidates,c["prior_slot0"],lambda q:wanted(c,q),ask)
            chosen=result["pool"][result["selected"]]["rows"] if result["selected"] is not None else None
            ok=bool(chosen) and judge.score(chosen)["exact"]
            obs.append(dict(id=c["id"],cohort=c["cohort"],arm=name,correct=ok,wrong=bool(chosen) and not ok,committed=bool(chosen),
                exact=ok or not chosen and c["ambiguous"],coverage=any(judge.score(p["rows"])["exact"] for p in result["pool"]),
                unique=len(result["pool"]),questions=len(result["questions"]),trials=sum(z["stats"]["executions"] for z in result["searches"]),
                trace=result,tokens=sum(s["generated_tokens"] for s in t["samples"]) if name=="text4" else 0,
                generation_s=time_by_id[c["id"]] if name=="text4" else None))
    groups={}
    for name in ("compact4","text4"):
        for cohort in ("primary","transfer"):
            rs=[r for r in obs if r["arm"]==name and r["cohort"]==cohort]
            groups[cohort+"_"+name]=dict(n=len(rs),**{k:sum(r[k] for r in rs) for k in ("correct","wrong","exact","committed","coverage","unique","questions","trials","tokens")})
    return groups,obs

def run(out,modes,prior=None):
    cases=all_cases();splits={r["id"]:r for r in read(out/"splits.json")["records"]}
    records={};summary_output={};all_records=[]
    for mode in modes:
        rr={c["id"]:read(out/str(mode)/(c["id"]+".json.gz")) for c in cases}
        records[mode]=[record(rr[c["id"]],c,splits[c["id"]]) for c in cases];all_records.extend(records[mode])
        summary_output[str(mode)]={c:summary([r for r in records[mode] if r["cohort"]==c]) for c in ("primary","transfer")}
        if mode==0:text,tx=textual(out,rr,cases);write(out/"text-comparison.json.gz",tx)
    pairs={}
    for m in modes:
        if m==0:continue
        for other in (0,1,6):
            if other==m or other not in records:continue
            pairs[f"{other}_{m}"]=paired([r for r in records[other] if r["cohort"]=="primary"],[r for r in records[m] if r["cohort"]=="primary"])
    result=dict(modes=summary_output,paired=pairs,textual=text if 0 in modes else {})
    if prior:
        from .replay import normalize
        token=",".join(map(str,modes))
        assert normalize(read(prior/("summary-"+token+".json")))==normalize(result)
        assert normalize(read(prior/("rows-"+token+".json.gz")))==normalize(all_records)
        if 0 in modes:assert normalize(read(prior/"text-comparison.json.gz"))==normalize(read(out/"text-comparison.json.gz"))
    write(out/("summary-"+",".join(map(str,modes))+".json"),result)
    write(out/("rows-"+",".join(map(str,modes))+".json.gz"),all_records)
    print({m:(d["primary"]["correct"],d["primary"]["wrong"],d["primary"]["abstained"]) for m,d in summary_output.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--modes",default="0,1,2,3,4,5,6");p.add_argument("--compare",type=Path)
    a=p.parse_args();run(a.out,list(map(int,a.modes.split(","))),a.compare)
