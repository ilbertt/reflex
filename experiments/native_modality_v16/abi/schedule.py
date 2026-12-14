"""Exercise two freshly admitted numerical tasks in the standalone machine."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import time

from experiments.native_modality_v14.machine.transport import Terminal
from experiments.native_modality_v14.study.guest import ok, one, select

HERE = Path(__file__).resolve().parent
SHEET = json.loads((HERE.parent/"study/demo.json").read_text())
GOALS = json.loads((HERE/"demos.json").read_text())
FIELDS = ("id", "installed", "column", "pending", "completed",
          "state", "result", "status", "fuel", "weight")
SCHED = ("paused", "preference", "policy_forwards", "job_forwards", "bytes")


def numbers(values):
    return " ".join(map(str, values))


def stats(t):
    lines = ok(t, "/jobs")
    jobs = [dict(zip(FIELDS, row, strict=True)) for row in select(lines, "JOB16")]
    assert [job["id"] for job in jobs] == [0,1], lines
    return dict(jobs=jobs, **dict(zip(SCHED, one(lines, "SCHED16"), strict=True)))


def pair(s,field):
    return [j[field] for j in s["jobs"]]


def difference(after,before,field):
    return [a-b for a,b in zip(pair(after,field),pair(before,field))]


def forwards(s):
    return s["policy_forwards"], s["job_forwards"]


def measure(fn,*args):
    start=time.perf_counter_ns()
    result=fn(*args)
    return result,(time.perf_counter_ns()-start)/1e6


def timing(samples):
    ordered=sorted(samples)
    return dict(n=len(samples), median_ms=median(samples),
                p95_ms=ordered[(len(samples)*95+99)//100-1], max_ms=ordered[-1])


def install(t):
    ok(t, "/pause")
    ok(t, "/table 0 " + numbers(SHEET["types"]))
    for row in SHEET["rows"]:
        ok(t, "/row 0 " + numbers(row))
    durations=[]
    for goal in GOALS["tasks"]:
        def acquire():
            ok(t, f"/task {goal['job']} {goal['column']} {goal['request']}")
            ok(t, f"/admit {goal['probe']}")
        _,ms=measure(acquire)
        durations.append(ms)
    state=stats(t)
    if sum(pair(state,"pending")):
        ok(t, "/batch " + str(sum(pair(state,"pending"))))
        state=stats(t)
    assert state["paused"] and pair(state,"installed")==[1,1]
    assert pair(state,"column")==[1,0] and pair(state,"status")==[0,0]
    assert pair(state,"result")==[g["initial"] for g in GOALS["tasks"]],state
    return dict(request_to_admit_ms=durations, initial=state)


def controlled(t):
    # The policy is changed in place. Both queues remain continuously backlogged.
    for i in range(2):
        ok(t,f"/queue {i} 50000")
    results=[]
    for desired in (None,1,2,0):
        before=stats(t)
        ms=0
        if desired is not None:
            _,ms=measure(ok,t,"/policy " + GOALS["priorities"][desired])
        state=stats(t)
        assert state["paused"]
        assert state["job_forwards"]==before["job_forwards"]
        for field in ("installed","column","pending","completed","state","result","status"):
            assert pair(state,field)==pair(before,field), (field,state,before)
        assert state["policy_forwards"]-before["policy_forwards"]==int(desired is not None)
        assert state["preference"] in (0,1,2)
        expected=((600,600),(900,300),(300,900))[state["preference"]]
        last=state
        latencies=[]
        for _ in range(4):
            _,duration=measure(ok,t,"/batch 1200")
            latencies.append(duration)
            current=stats(t)
            assert tuple(difference(current,last,"completed"))==expected,(last,current)
            assert tuple(difference(last,current,"pending"))==expected
            assert pair(current,"result")==pair(last,"result")
            assert pair(current,"status")==[0,0]
            assert min(pair(current,"pending"))>0
            assert forwards(current)==forwards(state)
            last=current
        a,b=difference(last,state,"completed")
        results.append(dict(requested=desired, actual=state["preference"],
                            correct=state["preference"]==(desired or 0),
                            policy_ms=ms, policy_forwards=state["policy_forwards"],
                            weights=pair(state,"weight"), counts=[a,b],
                            pending_at_edit=pair(before,"pending"),
                            jain=(a+b)**2/(2*(a*a+b*b)), batch_ms=latencies,
                            jobs_per_s=1000*(a+b)/sum(latencies)))
    return results


def responsive(t):
    # Include transport and scheduler cost but no screen in this timing.
    before=stats(t)
    assert before["paused"]
    idle=[measure(stats,t)[1] for _ in range(20)]
    ok(t,"/resume")
    active=[]
    for _ in range(20):
        s,latency=measure(stats,t)
        assert not s["paused"] and min(pair(s,"pending"))>0
        active.append(latency)
    ok(t,"/pause")
    after=stats(t)
    assert after["paused"] and forwards(before)==forwards(after)
    completed=difference(after,before,"completed")
    assert completed==difference(before,after,"pending") and min(completed)>0
    return dict(paused=timing(idle),backlogged=timing(active),
                completed=completed,extra_forwards=0)


def isolate(t):
    before=stats(t)
    assert before["paused"] and min(pair(before,"pending"))>0
    ok(t,"/canceljob 0")
    stopped=stats(t)
    assert pair(stopped,"pending")==[0,before["jobs"][1]["pending"]]
    assert stopped["jobs"][1]==before["jobs"][1]
    ok(t,"/queue 0 12")
    armed=stats(t)
    ok(t,"/fail 0")
    ok(t,"/batch 12")
    failed=stats(t)
    fault,survivor=failed["jobs"]
    assert fault["status"]!=0 and fault["pending"]==0
    for field in ("state","result","completed"):
        assert fault[field]==armed["jobs"][0][field], (armed,failed)
    assert survivor["status"]==0
    assert survivor["result"]==GOALS["tasks"][1]["initial"]
    assert survivor["state"]==armed["jobs"][1]["state"]
    assert survivor["completed"]>armed["jobs"][1]["completed"]
    ok(t,"/canceljob 1")
    ok(t,"/queue 0 1")
    ok(t,"/batch 1")
    healthy=stats(t)
    assert pair(healthy,"status")==[0,0] and pair(healthy,"pending")==[0,0]
    assert difference(healthy,failed,"completed")==[1,0]
    assert pair(healthy,"result")==pair(armed,"result")
    assert forwards(before)==forwards(healthy)
    assert select(ok(t,"/export 0"),"ENTRY")==SHEET["rows"]
    return dict(cancelled=pair(before,"pending")[0], fault=fault, survivor=survivor,
                recovered=healthy,extra_forwards=0)


def run(image,out):
    out.mkdir(exist_ok=True,parents=True)
    with Terminal(image,timeout=60) as t:
        report={"boot_ms":t.boot_ns/1e6}
        try:
            report.update(install(t))
            report["conditions"]=controlled(t)
            report["policy_hits"]=sum(r["correct"] for r in report["conditions"][1:])
            report["latency"]=responsive(t)
            report["isolation"]=isolate(t)
        finally:
            with gzip.open(out/"schedule.json.gz","wt") as stream:
                json.dump(t.transcript,stream,separators=(",",":"))
    (out/"schedule.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("Scheduling, latency, cancellation, isolation and recovery passed.",
          report["policy_hits"],"of 3 policy requests matched.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
