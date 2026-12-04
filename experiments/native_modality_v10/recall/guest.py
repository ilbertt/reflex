"""Fresh CPL3 realization of each primed single-slot retrieval and fallback attempt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import statistics
import tempfile
import time

from experiments.native_modality_v10.bench.guest import ask,values
from experiments.native_modality_v10.bench.panel import cases,expected
from experiments.native_modality_v10.learn.oracle import evaluate,value
from experiments.native_modality_v10.learn.study import load,write
from experiments.native_modality_v10.machine.transport import Terminal


def emitted(reply):
    status=values(reply["lines"],"INFERENCE")[-1][2]
    return None if status else values(reply["lines"],"ROW")


def checked_run(dev,text):
    start=time.monotonic_ns()
    lines=dev.request(text)
    return dict(text=text,lines=lines,wall_ms=(time.monotonic_ns()-start)/1e6,
                result=values(lines,"RESULT")[0],exec_ms=values(lines,"EXEC")[0][0]/dev.cycles_per_ms)


def trial(dev,index,ref,case):
    dev.request("/reset")
    prior=None
    setup=None
    if case.get("prior_slot0"):
        dev.request("/mode 2")
        setup=ask(dev,"Add x and y.")
        prior=emitted(setup)
        assert setup["status"]==0 and prior==case["prior_slot0"],(case["id"],setup)
        assert checked_run(dev,"/run 3 2")["result"][3]==5
    dev.request("/use 1")
    dev.request("/mode 1")
    anchor=ask(dev,ref["anchor"])
    gen=emitted(anchor)
    assert gen==ref["generated_anchor"],(index,gen,ref["generated_anchor"])
    invocation=checked_run(dev,"/run 2 3")
    usable=anchor["status"]==0 and invocation["result"][0]==0
    assert usable==ref["operable"],(index,usable,anchor,invocation)
    last=invocation["result"][3] if usable else 0
    if usable:assert last==value(gen,2,3,0,0,prior)
    dev.request("/mode 5")
    response=ask(dev,ref["prompt"])
    route=response["route"][-1]
    expected_route=0 if ref["recalled"] else (1 if ref["default_route"]=="compact" else 2)
    assert response["route"]==[expected_route],(index,response["route"],expected_route,response)
    graph=emitted(response)
    assert graph==(gen if route==0 else ref["default_rows"]),(index,graph,response['status'])
    status=response["status"]
    if route==0:
        assert status==0 and anchor["state"][1]==response["state"][1] and response["state"][2]==last
        assert response["profiles"][0][7]==0
    elif status==0:
        assert response["state"][1]==anchor["state"][1]+1 and response["state"][2]==last
    else:
        assert response["state"][1]==anchor["state"][1] and response["state"][2]==last
    oracle=evaluate(graph,dict(case,prior_slot0=prior))
    if case["ambiguous"]:oracle["exact"]=bool(status==7 and graph==[])
    elif status:oracle["exact"]=False
    assert oracle["exact"]==ref["execution_pass"],(index,oracle,ref)
    # After an invalid query, the previously installed graph is still runnable.
    installed=graph if status==0 else gen if anchor["status"]==0 else None
    samples=[]
    if installed:
        for i,(x,y) in enumerate(((2,3),(-7,4),(5,-1),(8,2))):
            if case["fold"]:
                seq=[x,y,4,0,-2]
                text="/fold "+" ".join(map(str,seq))
                predicted=0;truth=0
                for item in seq:
                    predicted=value(installed,item,0,predicted,last,prior)
                    if predicted is None:break
                    truth=expected(case["group"],item,0,truth,last)
            else:
                text=f"/run {x} {y}"
                predicted=value(installed,x,y,0,last,prior)
                truth=None if case["ambiguous"] else expected(case["group"],x,y,0,last)
            answer=checked_run(dev,text)
            got=answer["result"]
            assert got[0]==(6 if predicted is None else 0)
            if predicted is not None:
                assert got[3]==predicted,(index,text,got,predicted)
                if oracle["exact"] and not status:assert got[3]==truth
                last=got[3]
            answer.update(expected_program_result=predicted,intended_math=truth)
            samples.append(answer)
    return dict(index=index,id=ref["id"],positive=ref["positive"],anchor_text=ref["anchor"],query_text=ref["prompt"],
                cosine=ref["cosine"],callee=setup,anchor=anchor,initial_run=invocation,query=response,
                actual_route=route,oracle=oracle,runs=samples,tsc_per_ms=dev.cycles_per_ms)


def run(image,root,out,jobs=3,quick=False,checkpoint=None):
    records=load(root/"records.json.gz")["held"]
    panel={c["id"]:c for c in cases()}
    # Guarantee both actual recalls and four of each label at fixed stride in a short replay.
    priority=[i for i,r in enumerate(records) if r["recalled"]]+[i for i in range(len(records)) if i%16 in (0,1)]
    priority=list(dict.fromkeys(priority))
    indexes=priority if quick else priority+[i for i in range(len(records)) if i not in priority]
    with image.open('rb') as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    def workers(path):
        path.mkdir(exist_ok=True,parents=True)
        def work(sub):
            with Terminal(image,timeout=300) as dev:
                for i in sub:
                    dest=path/f"{sha}-{i}.json"
                    if dest.exists():continue
                    r=trial(dev,i,records[i],panel[records[i]["id"]]);write(dest,r)
                    print(i,r["id"],r["positive"],r["actual_route"],r["query"]["wall_ms"],flush=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(work,[indexes[k::jobs] for k in range(jobs)]))
        return [load(path/f"{sha}-{i}.json") for i in sorted(indexes)]
    if checkpoint:rows=workers(checkpoint)
    else:
        with tempfile.TemporaryDirectory() as tmp:rows=workers(Path(tmp))
    hits=[r for r in rows if r["actual_route"]==0]
    def med(x):return statistics.median(x) if x else None
    report=dict(image_sha256=sha,n=len(rows),anchor_programs_matched=len(rows),routes_matched=len(rows),
                functional_verdict_matches=len(rows),recalled=len(hits),recalled_goal_correct=sum(r["positive"] for r in hits),
                complete_functional_success=sum(r["oracle"]["exact"] for r in rows),
                post_probes=sum(len(r["runs"]) for r in rows),forward_calls=sum(sum(v[7] for v in r["query"]["profiles"]) for r in rows),
                operational_anchors=sum(not r["initial_run"]["result"][0] for r in rows),
                priming_median_ms=med([r["anchor"]["wall_ms"] for r in rows]),
                recall_query_wall_median_ms=med([r["query"]["wall_ms"] for r in hits]),
                recall_compact_feature_median_ms=med([r["query"]["profiles"][0][0]/r["tsc_per_ms"] for r in hits]),
                recall_signature_check_median_ms=med([r["query"]["profiles"][0][5]/r["tsc_per_ms"] for r in hits]),
                recall_direct_cpl3_median_ms=med([a["exec_ms"] for r in hits for a in r["runs"]]),
                fallback_query_wall_median_ms=med([r["query"]["wall_ms"] for r in rows if r["actual_route"]!=0]))
    out.mkdir(exist_ok=True,parents=True)
    write(out/"guest-recall.json.gz",rows);write(out/"guest-recall-summary.json",report)
    print(report,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","recall","out"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--jobs",type=int,choices=(1,2,3,4),default=3);p.add_argument("--quick",action="store_true")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();run(a.image,a.recall,a.out,a.jobs,a.quick,a.checkpoint)
