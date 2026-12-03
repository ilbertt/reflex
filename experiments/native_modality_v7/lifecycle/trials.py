"""Controlled arrivals, repeated worker programs, completion deadlines and blocking measurement."""
from collections import Counter
import dataclasses
from functools import lru_cache
import math
import random
import statistics
import subprocess
import threading
import time

from experiments.native_modality_v6 import worker as w
from experiments.native_modality_v6.schedule_abi import E
from .device import NO_ACTION
from .mechanisms import NS, Control, clock
from .policies import Conventional, Legacy, manual
from .runtime import Runtime, Work, sha

SEEDS = (11,23,37,51,73)
METHODS = ("event-fifo","fixed-priority","manual","generated","poll-2","poll-20","v6-tick-5")
INTERVAL = {"poll-2":2,"poll-20":20,"v6-tick-5":5}

@lru_cache(maxsize=32)
def workdata(kind, slow=False):
    if kind==1 and not slow:
        data=bytes(range(256))*2
        return ((w.XOR,19),),data,bytes(v^19 for v in data)
    if kind==2 and not slow:
        data=bytes(range(256))*4
        return ((w.SAMPLE,32,32,2),),data,bytes(data[y*32+x] for y in range(0,32,2) for x in range(0,32,2))
    data=bytes(range(32))
    rounds=65536 if not slow else 8192
    if slow:
        data=bytes(range(256))*8
    value=14695981039346656037
    for _ in range(rounds):
        for byte in data:
            value=((value^byte)*1099511628211)&0xffffffffffffffff
    return ((w.FNV64,rounds),),data,value.to_bytes(8,"little")

def job(jid,kind,deadline,**kw):
    program,payload,expected=workdata(kind,kw.pop("slow",False))
    return Work(jid,kind,{1:9,2:4,3:1,4:2}[kind],len(payload),program,payload,expected,deadline,**kw)

def plan(seed, demo=False):
    rng=random.Random(seed)
    actions=[]
    times=(0,5,7,10,21,24,28,30,45,46,74,95)
    kinds=(1,3,2,1,1,4,3,2,3,2,1,3)
    for idx,(t,k) in enumerate(zip(times,kinds,strict=True),1):
        arrival=t if idx==1 else t+rng.randint(-1,1)
        actions.append((arrival,"arrival",job(idx,k,40 if k==1 else 95,slow=demo and idx==5)))
    actions.extend([(34,"edit",None),(67,"resource",None),(88,"resource",None)])
    return sorted(actions,key=lambda a:a[0])

def near_rank(values, p):
    if not values:
        return None
    s=sorted(values)
    return s[max(0,math.ceil(len(s)*p)-1)]

def attributes(j):
    return dict(id=j.id,kind=j.kind,priority=j.priority,cost=j.cost,program=j.program,
                input_sha256=sha(j.payload),expected_sha256=sha(j.expected),deadline_ms=j.deadline_ms)

def run(policies, method, seed, *, legacy=None, demo=False, generate=None):
    if method not in METHODS:
        raise ValueError(method)
    base=None if method=="generated" else Legacy(legacy) if method.startswith("v6") else Conventional(method)
    actions=plan(seed,demo)
    rt=Runtime(base)
    stop=threading.Event()
    sender=None
    inference=[]
    def install(revision):
        if method=="generated":
            key="revision" if revision else "initial"
            if generate:
                packets,stats=generate(policies[key+"_prompt"],rt.device.program.revision)
                inference.append(dict(stage=key,**stats))
                if not stats["numeric"]:
                    raise ValueError("the live controller requires numerical model output")
            else:
                packets=policies[key]
            return rt.install(packets)
        rt.generation=1+revision
        if hasattr(base,"revision"):
            base.revision=rt.generation
        for jid in list(rt.timers.active):
            rt.disarm(jid)
        return True
    try:
        # Worker launch and compiler are outside all measurement intervals.
        time.sleep(.025)
        install(0)
        interval=INTERVAL.get(method)
        polling=method.startswith("poll")
        idle_begin=clock()
        idle_before=[s.sleeping_sample() for s in rt.slots]
        cpu_start=time.process_time_ns()
        idle_target=idle_begin+120*NS
        tick=idle_begin+(interval or 120)*NS
        idle_returns=0
        while clock()<idle_target:
            rt.mail.wait(min(tick,idle_target))
            now=clock()
            if now>=tick and interval:
                idle_returns+=1
                tick=now+interval*NS
        idle_cpu=time.process_time_ns()-cpu_start
        idle_after=[s.sleeping_sample() for s in rt.slots]
        idle_end=clock()
        idle_states=[]
        if demo:
            for slot in rt.slots:
                idle_states.append(subprocess.check_output(["ps","-o","state=","-p",str(slot.child.pid)],text=True).strip())
        started=clock()
        active_cpu_start=time.process_time_ns()
        def issue():
            for offset,kind,data in actions:
                target=started+offset*NS
                if stop.wait(max(0,(target-clock())/1e9)):
                    return
                rt.mail.send(kind,(offset,data))
        sender=threading.Thread(target=issue,name="reflex-fixture-input")
        sender.start()
        tick=started+(interval or 1)*NS
        watchdog=started+(actions[-1][0]+500)*NS
        actions_seen=wakes=0
        while clock()<watchdog:
            if actions_seen==len(actions) and not any(j.state in ("running","queued") for j in rt.jobs.values()):
                break
            if polling:
                # A polling scheduler cannot be prompted early by incoming work.
                time.sleep(max(0,(min(tick,watchdog)-clock())/1e9))
                ready=False
            else:
                timers=[watchdog]
                if interval:timers.append(tick)
                if rt.timers.active:timers.append(rt.timers.nearest())
                ready=rt.mail.wait(min(timers))
            wakes+=1
            rt.record("host_wake",ready=ready)
            changes=[]
            for kind,data,posted in rt.mail.drain():
                seen=clock()
                if kind=="done":
                    slot,jid=data
                    rt.record("notice",kind=kind,id=jid,posted_ns=posted,seen_ns=seen)
                    event=rt.complete(slot,jid)
                    if not polling:
                        rt.dispatch(event, failed=jid if event==E.FAILURE else None)
                        rt.dispatch(E.RESOURCE)
                else:
                    actions_seen+=1
                    offset,value=data
                    rt.record("notice",kind=kind,posted_ns=posted,seen_ns=seen,planned_ns=started+offset*NS)
                    if kind=="arrival":
                        rt.submit(value,posted)
                        if not polling:rt.dispatch(E.ARRIVAL)
                    elif kind=="edit":
                        install(1)
                        if not polling:rt.dispatch(E.RESOURCE)
                    elif kind=="resource":
                        if not polling:rt.dispatch(E.RESOURCE)
            if interval and clock()>=tick:
                rt.record("tick",requested_ns=tick)
                rt.dispatch(E.TIMER,allow_timers=False)
                tick += max(1,(clock()-tick)//(interval*NS)+1)*interval*NS
            if not polling:
                rt.due()
        end=clock()
        active_cpu=time.process_time_ns()-active_cpu_start
        jobs=[dict(**attributes(j),state=j.state,submitted=j.submitted,started=j.started,finished=j.finished,
                   output_sha256=sha(j.output),correct=(j.state=="done" and j.output==j.expected)) for j in rt.jobs.values()]
        idle_record=dict(elapsed_ns=idle_end-idle_begin,parent_cpu_ns=idle_cpu,idle_wakes=idle_returns,
                         child_samples_before=idle_before,child_samples_after=idle_after,ps_states=idle_states)
        return dict(method=method,seed=seed,started_ns=started,ended_ns=end,active_parent_cpu_ns=active_cpu,
                    timed_out=actions_seen!=len(actions) or any(j.state in ("queued","running") for j in rt.jobs.values()),
                    idle=idle_record,active_wakes=wakes,trace=rt.trace,jobs=jobs,inference=inference)
    finally:
        stop.set()
        if sender is not None: sender.join()
        rt.close()

def summarize(raw):
    jobs=raw["jobs"]
    trace=raw["trace"]
    ended=raw["ended_ns"]
    latency=[(j["finished"]-j["submitted"])/NS for j in jobs if j["correct"]]
    prompt=[(j["finished"]-j["submitted"])/NS for j in jobs if j["correct"] and j["kind"]==1]
    obs=[(r["seen_ns"]-r["posted_ns"])/NS for r in trace if r["action"]=="notice"]
    arrivals=[(r["seen_ns"]-r["posted_ns"])/NS for r in trace if r["action"]=="notice" and r["kind"]=="arrival"]
    expiry=[(r["observed_ns"]-r["requested_ns"])/NS for r in trace if r["action"]=="expiry"]
    installed=[r for r in trace if r["action"]=="install"]
    dispatch=[r for r in trace if r["action"]=="wake_worker"]
    semantics=[tuple(r["outcome"])==manual(r["fields"],max(1,r["generation"])) for r in trace if r["action"]=="decision"]
    idle=raw["idle"]
    child_idle=sum(b[1]-a[1] for a,b in zip(idle["child_samples_before"],idle["child_samples_after"],strict=True))
    return dict(jobs=len(jobs),correct_outputs=sum(j["correct"] for j in jobs),
                missed_deadlines=sum(not j["correct"] or j["finished"]>j["submitted"]+j["deadline_ms"]*NS for j in jobs),
                starved=sum(j["state"]=="queued" for j in jobs),idle_parent_cpu_ms=idle["parent_cpu_ns"]/NS,
                idle_child_cpu_ms=child_idle/NS,idle_wakes=idle["idle_wakes"],active_wakes=raw["active_wakes"],
                job_p50_ms=near_rank(latency,.5),job_p95_ms=near_rank(latency,.95),job_p99_ms=near_rank(latency,.99),
                interactive_p95_ms=near_rank(prompt,.95),wake_notice_p95_ms=near_rank(obs,.95),
                arrival_notice_p95_ms=near_rank(arrivals,.95),timer_late_p95_ms=near_rank(expiry,.95),
                background_per_second=sum(j["correct"] and j["kind"]!=1 for j in jobs)*1e9/(ended-raw["started_ns"]),
                peak_worker_rss_bytes=max((r["rss_peak"] for r in trace if r["action"]=="receipt"),default=0),
                install_ms=installed[0]["install_ns"]/NS if installed else None,
                modify_ms=installed[1]["install_ns"]/NS if len(installed)>1 else None,
                routine_events=sum(r["action"]=="event" for r in trace),routine_inferences=0,
                full_decisions_correct=sum(semantics),full_decisions=len(semantics),
                wake_eligible=sum(manual(r["fields"],max(1,r["generation"]))[0] for r in dispatch),wake_total=len(dispatch),
                total_parent_cpu_ms=raw["active_parent_cpu_ns"]/NS,
                total_worker_cpu_ms=sum(r["cpu_ns"] for r in trace if r["action"]=="receipt")/NS)

def aggregate(rows):
    by_method={}
    for mode in METHODS:
        group=[summarize(r) for r in rows if r["method"]==mode]
        if not group:continue
        summary={}
        for key in group[0]:
            values=[g[key] for g in group if g[key] is not None]
            summary[key]=statistics.median(values) if values else None
        sums={k:sum(g[k] for g in group) for k in ("jobs","correct_outputs","missed_deadlines","starved",
             "full_decisions_correct","full_decisions","wake_eligible","wake_total","routine_events","routine_inferences")}
        by_method[mode]=dict(paired_trials=len(group),median=summary,total=sums)
    return by_method
