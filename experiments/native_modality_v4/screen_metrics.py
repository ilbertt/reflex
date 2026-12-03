"""Recompute the paired capability gate and success diagnostics from complete saved responses."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

def summarize(directory):
    arms, successes = {}, {}
    for model in ("qwen","qwen7"):
        records=[json.loads(line) for line in (directory/(model+".jsonl")).read_text().splitlines()]
        first={r["id"]:r for r in records if r["attempt"]==1}
        final={r["id"]:r for r in records}
        assert len(first)==19 and first.keys()==final.keys()
        successes[model]={k for k,r in first.items() if r["hidden"]["passed"]}
        groups={}
        for cohort in sorted({r["cohort"] for r in first.values()}):
            ids=[k for k,r in first.items() if r["cohort"]==cohort]
            groups[cohort]=dict(n=len(ids),first=sum(first[k]["hidden"]["passed"] for k in ids),
                                after_feedback=sum(final[k]["hidden"]["passed"] for k in ids))
        errors=Counter()
        for r in first.values():
            h=r["hidden"]
            if not h["passed"]:
                errors["assembly" if not h["linked"] else "runtime_or_wrong_state"]+=1
        arms[model]=dict(n=len(first),first=len(successes[model]),linked=sum(r["hidden"]["linked"] for r in first.values()),
                         after_feedback=sum(r["hidden"]["passed"] for r in final.values()),groups=groups,
                         failures=errors,mean_first_active_tokens=statistics.mean(len(r["ids"]) for r in first.values()),
                         first_batched_forwards=sum(r["batch_forwards"] for r in first.values() if r["batch_first"]),
                         first_batch_time_s=sum(r["batch_seconds"] for r in first.values() if r["batch_first"]),
                         unique_laws=sorted({first[k]["law"] for k in successes[model]}),
                         per_request={k:[r["hidden"]["passed"],final[k]["hidden"]["passed"]] for k,r in first.items()})
    unique={m:sorted(successes[m]-successes[o]) for m,o in (("qwen","qwen7"),("qwen7","qwen"))}
    new_laws=sorted(set(arms["qwen7"]["unique_laws"])-set(arms["qwen"]["unique_laws"]))
    return dict(models=arms,unique_first_requests=unique,uniquely_solved_laws_7b=new_laws,
                transfer_gate=arms["qwen7"]["first"]>arms["qwen"]["first"] and bool(new_laws))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--require-transfer",action="store_true");a=p.parse_args()
    d=summarize(a.directory)
    if a.out:a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print("first",*[v["first"] for v in d["models"].values()],"gate",d["transfer_gate"])
    if a.require_transfer and not d["transfer_gate"]:raise SystemExit("frozen transfer gate closed")
