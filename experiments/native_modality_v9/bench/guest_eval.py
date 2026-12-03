"""Execute the full held panel on actual guest code, with disjoint fixture and model input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import numpy as np
from .panel import cases
from ..abi.objects import extract
from ..guest.transport import Terminal
from ..learn.behavior import compare,decisions


def vals(lines,tag):
    return [[int(x,0) for x in line.split()[1:]] for line in lines if line.startswith(tag+" ")]


def passes(lines):
    chunks=[]
    for line in lines:
        if line.startswith("INFERENCE "):chunks.append([])
        if chunks:chunks[-1].append(line)
    return chunks


def subset(image,items):
    results=[]
    with Terminal(image) as term:
        for case in items:
            fixture=0 if not case["active"] else 3 if case["prior"][-1]==7 else 2 if case["prior"][0]==2 else 1
            reply=term.request(f"/fixture {fixture}")
            assert vals(reply,"STATE")==[[case["revision"],case["active"],*case["prior"]]]
            lines=term.request("/interactive "+case["prompt"])
            obj=extract(case["prompt"])
            runs=[]
            for chunk in passes(lines):
                actual=[v[1:] for v in vals(chunk,"OBJECT")]
                assert obj==actual
                rows=vals(chunk,"ROW")
                score=compare(case,obj,rows)
                assert vals(chunk,"STATE")==[[score["revision"],score["mask"],*score["state"]]]
                assert vals(chunk,"OBS")[0][0]==score["status"]
                runs.append(dict(rows=rows,score=score,profile=vals(chunk,"MODEL_PROFILE")[0],timing=vals(chunk,"TIMING")[0]))
            assert runs
            actual=runs[-1]["score"]
            # Compile/execute in the guest on event types plus the independent first counterexample.
            fields=[[1,0,0,e] for e in range(1,8)]+[[2,11,20,1],[3,12,79,2],[4,-12,5000,3]]
            if actual["first_error"]:
                fields.append(actual["first_error"]["observation"])
            tested=[]
            for f in fields:
                r=term.request("/probe "+" ".join(map(str,f)))
                got=vals(r,"ACTION")[0]
                want=decisions(actual["state"],actual["mask"],np.array([f]))[0].tolist()
                assert got==want and vals(r,"DONE")[0][0]==0
                tested.append([f,got])
            results.append(dict(id=case["id"],group=case["group"],author=case["author"],goal=case["intent"],
                                text=case["prompt"],prior=case["prior"],expected=case["target"],objects=obj,
                                cycles_per_ms=term.cycles_per_ms,lines=lines,passes=runs,guest_probes=tested))
            print(case["id"],len(runs),int(actual["exact"]),flush=True)
    return results


def run(image,out,jobs):
    source=cases()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        groups=pool.map(lambda part:subset(image,part),[source[i::jobs] for i in range(jobs)])
        by_id={r["id"]:r for group in groups for r in group}
    rows=[by_id[r["id"]] for r in source]
    summary=dict(n=len(rows),actual_probes=sum(len(r["guest_probes"]) for r in rows),
                 model_calls=sum(len(r["passes"]) for r in rows))
    for pos,label in ((0,"one_shot"),(-1,"interactive")):
        subset_ok=[r for r in rows if r["passes"][pos]["score"]["exact"]]
        summary[label]=dict(exact=len(subset_ok),groups_both=sum(all(x in subset_ok for x in rows if x["group"]==g)
                               for g in {r["group"] for r in rows}),by_author={s:sum(r["author"]==s for r in subset_ok) for s in ("kimi","lead")},
                            abi_valid=sum(r["passes"][pos]["score"]["abi_valid"] for r in rows))
    out.mkdir(parents=True,exist_ok=True)
    (out/"guest-held.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True).encode(),mtime=0))
    (out/"guest-summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(summary)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--jobs",default=2,type=int,choices=(1,2,3,4))
    a=p.parse_args();run(a.image,a.out,a.jobs)
