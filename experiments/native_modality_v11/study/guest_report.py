"""Cross-check every held QEMU interaction and protected invocation against the host evidence."""
import argparse
from collections import Counter
import statistics
from pathlib import Path
from .experiment import read,write
from ..bench.panel import cases
from .guest import select

def aggregate(out,replay=False):
    data=read(out/"comparisons.json.gz");stats=Counter();times={};per=[]
    assert len(data)==len(cases())
    for r in data:
        g=read(out/"guest"/(r["id"]+".json.gz"))
        t=g["transaction"];h=r["traces"]["information_with_revision"];a=r["arms"]["information_with_revision"]
        actual=None if t["selected"] is None else t["selected"]["rows"]
        pairs=dict(program=actual==a["rows"],outcome=g["held_exact"]==a["exact"],
                   ordered_candidates=[t["candidates"][str(i)] for i in range(len(t["candidates"]))]==h["pool"],
                   answers=[(q["probe"],q["answer"]) for q in t["questions"]]==[(q["probe"],q["answer"]) for q in h["questions"]])
        assert all(pairs.values()),(r["id"],pairs)
        stats.update({k:1 for k in pairs});stats["confirmed_reuses"]+=g["cache_reuse"]
        stats["held_complete"]+=g["held_exact"];stats["correct_commits"]+=a["correct_commit"]
        stats["wrong_commits"]+=a["incorrect_commit"];stats["abstentions"]+=a["abstained"]
        stats["individual_results_checked"]+=g["direct_tests"]
        stats["correct_personal_intent_results"]+=sum(x["actual"]==x["expected"] for x in g["checks"])
        stats["full_candidate_streams"]+=len(h["pool"])
        stats["questions"]+=len(t["questions"])
        stats["actual_guest_search_trials"]+=sum(int(z["line"].split()[2]) for z in g["transcript"] if z["line"].startswith("SEARCH "))
        # Exclude support-object setup from the recorded transaction timing and foundation count.
        key="compact_only" if len(t["waves"])==1 else "revision"
        times.setdefault(key,[]).append(t["seconds"])
        per.append(dict(id=r["id"],waves=len(t["waves"]),seconds=t["seconds"],correct=a["correct_commit"],confirmed=bool(actual)))
    prefs=read(out/"guest-preferences.json.gz")
    concise_profiles=[{k:v for k,v in x.items() if k not in ("transcript","first_questions","corrected_questions")} for x in prefs["profiles"]]
    result=dict(n=len(data),totals=dict(stats),timing_seconds={k:dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v))
                     for k,v in times.items()},conditional_user_profiles=dict(id=prefs["id"],profiles=concise_profiles))
    if replay:assert read(out/"guest-summary.json")==result
    else:write(out/"guest-summary.json",result)
    print(result)
    return result

def splits(out,path,replay=False):
    raw=read(out/"comparisons.json.gz");split={r["id"]:r for r in read(path)["rows"]}
    groups={}
    for name in raw[0]["arms"]:
        result={}
        for key,select_case in [("missing_train_graph",lambda s:not s["train"]["parameterized_graph_matches"]),
            ("known_train_graph",lambda s:bool(s["train"]["parameterized_graph_matches"])),
            ("unseen_all_historical_graphs",lambda s:all(not s[k]["parameterized_graph_matches"] for k in ("train","dev","previous_evaluations"))),
            ("registered",lambda s:s["registered_composition"])]:
            found=[r for r in raw if select_case(split[r["id"]])]
            result[key]=dict(n=len(found),completed=sum(r["arms"][name]["exact"] for r in found),
                             correct_commits=sum(r["arms"][name]["correct_commit"] for r in found),
                             wrong_commits=sum(r["arms"][name]["incorrect_commit"] for r in found),
                             abstained=sum(r["arms"][name]["abstained"] for r in found))
        groups[name]=result
    if replay:assert read(out/"structural-summary.json")==groups
    else:write(out/"structural-summary.json",groups)
    print(groups["information_with_revision"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",type=Path)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args();aggregate(a.out,a.replay)
    if a.split:splits(a.out,a.split,a.replay)
