"""Reconstruct paired workload, outcomes and service decisions from released UART records."""
import argparse
from collections import Counter
import statistics
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read, write, make_ask
from experiments.native_modality_v11.study.interaction import simulate
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v12.study.analysis import paired, wilson
from .guest import ARMS, BUDGETS
from .panel import cases
from .verifier import wanted, Judge

def status(c, raw):
    row=dict(id=c["id"],group=c["group"],cohort=c["cohort"],category=c["category"],
             setup_failed=raw["setup_failed"],correct=False,wrong=False,exact=c["ambiguous"],
             qs=0,questions=[],costs={},times={},first_correct=None,initial=False,after=False,
             sources=[],cpu_checks=0,candidate_instances=0,checked_outputs=0,over_wall_ms=None)
    if raw["setup_failed"]:
        row["exact"]=False
        return row
    tx=raw["tx"]; pool=tx["candidates"]; scores=raw["candidate_scores"];st=Counter();times=Counter()
    chosen=tx["selected"]; row["correct"]=bool(chosen and raw["score"]["exact"])
    row["wrong"]=bool(chosen and not row["correct"]);row["exact"]=row["correct"] or (not chosen and c["ambiguous"])
    waves=[];live=[];qs=iter(tx["questions"]);review=False;counter=False
    begin=raw["serial"][0]["ns"]
    for entry in raw["serial"]:
        if entry["direction"]!="guest":continue
        fields=entry["line"].split()
        if not fields:continue
        tag=fields[0]
        if tag in ("DONE","ROW","STATE","LEVEL","DRAFT","SLOT","DEPENDENCY","EXAMPLE"):continue
        try:v=list(map(int,fields[1:]))
        except ValueError:continue
        if tag=="GENERATE":
            waves.append([]);st["compact_forwards"]+=v[3];st["foundation_forwards"]+=v[4];st["tokens"]+=v[5]
        if tag=="CANDIDATE":
            i=v[0];waves[-1].append(i)
            row["candidate_instances"]+=1
            if scores[str(i)]["exact"]:
                row["sources"].append(v[1])
                if row["first_correct"] is None:row["first_correct"]=dict(admission=row["candidate_instances"],wave=len(waves)-1,serial_s=(entry["ns"]-begin)/1e9)
        if tag=="COUNTERFACT":counter=True
        if tag=="REVIEW_PROBE":review=True
        if tag=="SURVIVORS":live=v
        if tag=="QUESTION":
            q=next(qs); assert q["probe"]==v[1:]
            outputs=[candidate_answer(pool[str(i)]["rows"],q["probe"],c["prior_slot0"]) for i in live]
            answer=q["answer"];unanimous=len(set(outputs))==1
            row["questions"].append(dict(review=review,counterfactual=counter,alive=len(live),
                unanimous=unanimous,all_wrong=bool(live) and not any(scores[str(i)]["exact"] for i in live),
                contradicted=bool(answer is not None and outputs and tuple(answer) not in outputs)))
            review=counter=False
        if tag=="GEN_WORK":st["root_constructor_callbacks"]+=v[0];st["root_constructor_attempts"]+=v[1]
        if tag=="CONSTRUCTION":st["expansion_attempts"]+=v[2]
        if tag=="SEARCH":st["search_probes"]+=v[0];st["search_callbacks"]+=v[1]
        if tag=="ACTION_COUNTS":
            for k,n in zip(("policy_scores","policy_decisions","neural_choices","fixed_choices"),v):st[k]=n
        if tag=="BUDGET_WORK":
            st["primitive_executions"],st["exec_limit"],st["ms_limit"],st["expired"]=v[:4]
            assert st["primitive_executions"]<=st["exec_limit"] or not st["exec_limit"],v
        if tag in ("ACTIVE_TICKS","VERIFY_TICKS","POLICY_TICKS","HEAD_TICKS","MODEL_TICKS","GEN_TICKS","DISCOVERY_TICKS"):
            name=tag.lower().replace("ticks","ms")
            if tag in ("ACTIVE_TICKS","VERIFY_TICKS","POLICY_TICKS"):times[name]=v[0]/raw["tsc_per_ms"]
            else:times[name]+=v[0]/raw["tsc_per_ms"]
    assert next(qs,None) is None and len(tx["questions"])<=3
    assert sum(map(len,waves))==len(pool)<=48 and len(waves[0])<=16
    assert "primitive_executions" in st and "active_ms" in times,(raw["id"],raw["arm"])
    row["qs"]=len(tx["questions"]);row["initial"]=any(scores[str(i)]["exact"] for i in waves[0])
    row["initial_count"]=len(waves[0]);row["after"]=bool(row["first_correct"])
    row["verified"]=row["correct"];row["costs"]=dict(st);row["times"]=dict(times,uart_s=tx["seconds"])
    row["over_wall_ms"]=max(0,times["active_ms"]-st["ms_limit"]) if st["ms_limit"] else None
    row["slack_exec"]=st["exec_limit"]-st["primitive_executions"]
    row["cpu_checks"]=len(raw["cpu"]);row["checked_outputs"]=sum(s["test_count"] for s in scores.values())
    return row

def summarize(rs):
    num=lambda k:sum(r[k] for r in rs)
    n=len(rs);ok=num("correct");bad=num("wrong")
    q=[q for r in rs for q in r["questions"]]
    pooled=Counter()
    for r in rs:pooled.update(r["costs"])
    times={k:dict(sum=sum(v),median=statistics.median(v)) for k in sorted({k for r in rs for k in r["times"]}) if (v:=[r["times"].get(k,0) for r in rs])}
    return dict(n=n,correct=ok,wrong=bad,abstained=n-ok-bad,correct_including_refusal=num("exact"),
            precision=ok/(ok+bad) if ok+bad else None,precision_wilson95=wilson(ok,ok+bad),
            coverage=(ok+bad)/n,questions=num("qs"),questions_per_correct=num("qs")/ok if ok else None,
            questions_on_success=sum(r["qs"] for r in rs if r["correct"]),initial_coverage=num("initial"),
            eventual_coverage=num("after"),exposure_oracle_correct=num("after"),
            recovered_after_initial_miss=sum(r["correct"] and not r["initial"] for r in rs),
            unanimous_wrong_review=sum(x["unanimous"] and x["all_wrong"] and x["review"] for x in q),
            contradicted_unanimous_wrong=sum(x["unanimous"] and x["all_wrong"] and x["contradicted"] for x in q),
            setup_failures=num("setup_failed"),costs=dict(pooled),times=times,
            checked_outputs=num("checked_outputs"),cpu_checks=num("cpu_checks"),candidate_instances=num("candidate_instances"),
            deadline_overruns=sum(bool(r["over_wall_ms"]) for r in rs),max_overrun_ms=max((r["over_wall_ms"] or 0 for r in rs),default=0),
            by_category={g:dict(n=len(group),correct=sum(r["correct"] for r in group),wrong=sum(r["wrong"] for r in group))
                         for g in sorted({r["category"] for r in rs}) if (group:=[r for r in rs if r["category"]==g])})

def text_comparison(out, cs, native=None):
    data={r["id"]:r for r in read(out/"text.json.gz")}
    timing={r["id"]:r["seconds"] for r in read(out/"text-timing.json")}
    obs=[];ask=make_ask()
    for c in cs:
        judge=Judge(c);t=data[c["id"]]
        pools=[("stock_text",t["candidates"])]
        if native is not None:
            record=native[c["id"]]
            rootpool=list(sorted(record.get("tx",{}).get("candidates",{}).items(),key=lambda kv:int(kv[0])))
            initial_n=next((v[1] for v in record.get("tx",{}).get("waves",[])),0)
            pools.append(("native", [v for k,v in rootpool[:min(4,initial_n)]]))
        for typ,pool in pools:
            tr=simulate(pool,c["prior_slot0"],lambda q:wanted(c,q),ask)
            choice=tr["pool"][tr["selected"]]["rows"] if tr["selected"] is not None else []
            ok=bool(choice) and judge.score(choice)["exact"]
            obs.append(dict(id=c["id"],cohort=c["cohort"],method=typ,origin=t["samples"] if typ=="stock_text" else [],
                trace=tr,correct=ok,wrong=bool(choice) and not ok,abstained=not choice,coverage=any(judge.score(v["rows"])["exact"] for v in pool),
                questions=len(tr["questions"]),unique=len(tr["pool"]),generation_s=timing[c["id"]] if typ=="stock_text" else None,
                tokens=sum(s["generated_tokens"] for s in t["samples"]) if typ=="stock_text" else None))
    groups={}
    for cohort in ("primary","transfer"):
        for typ in ("stock_text","native"):
            rs=[r for r in obs if r["cohort"]==cohort and r["method"]==typ]
            if rs:groups[cohort+"_"+typ]={k:sum(r[k] for r in rs) for k in ("correct","wrong","abstained","coverage","questions","unique")}
    return groups,obs

def run(out, text_only):
    cs=cases()
    native=None if text_only else {c["id"]:read(out/"exec-B"/(c["id"]+".json.gz")) for c in cs}
    textual,obs=text_comparison(out,cs,native)
    write(out/"text-comparison.json.gz",obs)
    if text_only:print(textual);return
    rows={};agg={}
    for budget in BUDGETS:
        for arm in ARMS:
            key=budget+"-"+arm; d=out/key
            if not d.exists():continue
            entries=[status(c,read(d/(c["id"]+".json.gz"))) for c in cs if c["cohort"]=="primary" or arm not in ("fixed-actions","permuted-prompt","permuted-feedback")]
            rows[key]=entries
            agg[key]={co:summarize(rs) for co in ("primary","transfer") if (rs:=[r for r in entries if r["cohort"]==co])}
    ps={}
    for budget in BUDGETS:
        base=rows[budget+"-A"]
        for arm in ("B","C","D","multistart"):
            rr=rows[budget+"-"+arm]
            ps[budget+"-"+arm]=paired([r for r in base if r["cohort"]=="primary"],[r for r in rr if r["cohort"]=="primary"])
    raw={b:ps[b+"-C"]["correct"]["paired_group_randomization_p"] for b in BUDGETS}
    lo,hi=sorted(raw,key=raw.get)
    adjusted={lo:min(1,2*raw[lo]),hi:min(1,max(2*raw[lo],raw[hi]))}
    write(out/"rows.json.gz",rows);write(out/"summary.json",dict(arms=agg,paired_against_A=ps,primary_holm_p=adjusted,textual=textual))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--text-only",action="store_true")
    a=p.parse_args();run(a.out,a.text_only)
