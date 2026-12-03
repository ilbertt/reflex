"""Directed live experiment crossing a maximum-age boundary with a real, occupied slot."""
import argparse
from pathlib import Path
from experiments.native_modality_v6 import worker as w
from experiments.native_modality_v6.schedule_abi import E, OK, STALE
from .benchmark import raw_save, read, save
from .mechanisms import Control, NS, clock
from .runtime import Runtime, Work
from .trials import job

def long_job(jid):
    # For an all-zero stream, each FNV step is multiplication modulo 2**64.
    data=bytes(2048)
    rounds=65536
    answer=(14695981039346656037*pow(1099511628211,len(data)*rounds,1<<64))%(1<<64)
    return Work(jid,1,9,len(data),((w.FNV64,rounds),),data,answer.to_bytes(8,"little"),1)

def drive(rt, stop, timeout_ms=1500):
    end=clock()+timeout_ms*NS
    while not stop() and clock()<end:
        rt.control((Control.WAIT,max(1,(end-clock())//NS)))
        for kind,data,posted in rt.mail.drain():
            assert kind=="done"
            slot,jid=data
            event=rt.complete(slot,jid)
            rt.dispatch(event,failed=jid if event==E.FAILURE else None)
            rt.dispatch(E.RESOURCE)
        rt.due()
    return bool(stop())

def probe(pair, emitter=None):
    rt=Runtime()
    def install(key):
        if emitter:
            rows,stats=emitter(pair[key+"_prompt"],rt.device.program.revision)
            assert stats["numeric"] and not stats["error"]
            rt.record("inference",stage=key,metrics=stats)
        else:
            rows=pair[key]
        return rt.install(rows)
    def submit(j):
        rt.submit(j,clock())
        rt.dispatch(E.ARRIVAL)
    try:
        assert install("initial")
        assert rt.control((Control.CLOCK,))[0]==OK
        submit(long_job(1))
        submit(job(2,2,200))
        token=rt.timers.active.get(2)
        complete=drive(rt,lambda:rt.jobs[2].state=="done")
        wake=next((r for r in rt.trace if r["action"]=="wake_worker" and r["id"]==2),None)
        maximum_verified=bool(complete and token and wake and wake["fields"][9]>0 and wake["fields"][6]>=80 and
                              any(r["action"]=="expiry" and r["id"]==2 for r in rt.trace))
        submit(job(3,2,200))
        previous=rt.timers.active.get(3)
        before=rt.snapshot()
        assert install("revision")
        assert before==rt.snapshot()
        stale=previous is not None and not rt.timers.consume(3,previous,rt.generation)
        rt.dispatch(E.RESOURCE)
        assert drive(rt,lambda:all(j.state=="done" for j in rt.jobs.values()))
        stale_commit=not rt.install([[1,0],[5]])
        actual_deadline_miss=rt.jobs[1].finished>rt.jobs[1].submitted+rt.jobs[1].deadline_ms*NS
        assert rt.generation==2 and stale_commit and actual_deadline_miss
        # The child's bounded interpreter, not an injected Python exception, refuses its output.
        bad=job(4,2,100,limits=w.Limits(output_bytes=1))
        submit(bad)
        assert drive(rt,lambda:bad.state=="failed")
        failed_record=next(r for r in rt.trace if r["action"]=="receipt" and r["id"]==4)
        assert bad.retries==0 and failed_record["reason"]==w.OUTPUT
        # Deferred cancellation disarms a real registration; a late token cannot be consumed.
        waiting=job(5,3,200)
        submit(waiting)
        old=rt.timers.active.get(5)
        assert old is not None and rt.control((Control.CANCEL,5))==(OK,)
        assert rt.control((Control.CANCEL,5))==(STALE,) and not rt.timers.consume(5,old,rt.generation)
        assert rt.control((Control.ARM,5,rt.generation,20))==(STALE,)
        active=long_job(6)
        active.kind=2
        submit(active)
        assert active.state=="running" and rt.control((Control.CANCEL,6))==(OK,)
        assert drive(rt,lambda:active.state=="cancelled")
        assert all(j.output==j.expected for j in (rt.jobs[1],rt.jobs[2],rt.jobs[3]))
        return dict(summary=dict(max_age_timer_reference_ms=80,first_background_start_age_ms=wake["fields"][6] if wake else None,
                                 other_interactive_at_start=wake["fields"][9] if wake else None,maximum_verified=maximum_verified,
                                 queued_at_edit=sum(x[1]=="queued" for x in before),running_at_edit=sum(x[1]=="running" for x in before),
                                 done_at_edit=sum(x[1]=="done" for x in before),retained_snapshot=True,old_timer_rejected=stale,
                                 stale_revision_rejected=stale_commit,real_quota_reason=failed_record["reason"],
                                 queued_cancel=waiting.state,active_cancel=active.state,missed_completion_deadline=actual_deadline_miss,
                                 correct_results=3),trace=rt.trace)
    finally:
        rt.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies",type=Path,required=True)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    generate=None
    if a.adapter:
        from ..learning.model import Emitter
        generate=Emitter(a.adapter)
    r=probe(read(a.policies),generate)
    a.output.mkdir(parents=True,exist_ok=True)
    raw_save(a.output/"probe.json.gz",r)
    save(a.output/"probe-summary.json",r["summary"])
    print(r["summary"])
