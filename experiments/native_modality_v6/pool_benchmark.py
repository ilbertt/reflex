"""Fresh scheduling generation, real competing workers, and repeated conventional controls."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import math
import os
import platform
import plistlib
import random
import statistics
import subprocess
import sys
import tempfile
import time

from . import suite
from .pool import RealPool,Job,sha,write_atomic,hardware_snapshot
from .schedule_abi import E,Field
from .worker import SAMPLE,AFFINE,XOR,FNV64,prepare,SUCCEEDED,CANCELLED,LIMITED


def jobs(seed,image_factory=None,fault=False):
    rng=random.Random(seed)
    h,w=96,127
    buf=rng.randbytes(w*h)
    thumb=((SAMPLE,w,h,2),) if image_factory is None else image_factory(w,h)
    short=rng.randbytes(1536)
    long=bytes(32768+seed%257)
    def image(j,at):
        want=bytes(buf[y*w+x] for y in range(0,h,2) for x in range(0,w,2))
        return at,Job(j,2,1,thumb,buf,100),want
    def interactive(j,at):
        return at,Job(j,1,3,((XOR,91),),short,25),bytes(x^91 for x in short)
    def index(j,at):
        count=768
        # FNV1a on zero bytes reduces exactly to repeated modular multiplication.
        value=(14695981039346656037*pow(1099511628211,len(long)*count,1<<64))%(1<<64)
        return at,Job(j,3,0,((FNV64,count),),long,200),value.to_bytes(8,"little")
    tasks=[index(1,0),image(2,1.5),index(3,3),interactive(4,4),
           image(5,6),interactive(6,7),index(7,8),interactive(8,10),image(9,12),interactive(10,14)]
    tasks.append((18,Job(13,4,1,((AFFINE,3,7),),short,50),bytes((3*x+7)%256 for x in short)))
    if seed%2:
        tasks += [image(11,16),interactive(12,17)]
    for _,job,_ in tasks:
        if fault and job.id==4:job.fault=True
    return sorted(tasks,key=lambda item:item[0])


def encode(emit,case,rows,revision):
    start=time.monotonic_ns()
    result=emit(case.prompt,rows,revision)
    if isinstance(result,tuple) and len(result)==2 and isinstance(result[1],dict):
        packets,meta=result
    else:packets,meta=result,{}
    return [list(map(int,p)) for p in packets],meta,time.monotonic_ns()-start


def quantile(values,fraction):
    if not values:return None
    data=sorted(values)
    i=(len(data)-1)*fraction;k=math.floor(i)
    return data[k]+(i-k)*(data[min(k+1,len(data)-1)]-data[k])


def action_audit(rounds,law):
    matches=busy_gates=changed_if_always_open=0
    by_event={}
    for r in rounds:
        options=[];ungated=[]
        for jid,fields,_,_ in r["candidates"]:
            allow,score,_=suite.reference(law,fields)
            if int(fields[-1]) in law.events:ungated.append((score,-jid,jid))
            if allow:options.append((score,-jid,jid))
            if (not allow and int(fields[-1]) in law.events and fields[0]!=law.preferred
                    and fields[int(law.measure)-1]>law.threshold):busy_gates+=1
        # The supplied workload's increasing IDs encode submission order except the
        # extra transform, which is deliberately the last arrival.
        chosen=max(options)[2] if options else 0
        any_chosen=max(ungated)[2] if ungated else 0
        matches+=chosen==r["selected"]
        changed_if_always_open+=chosen!=any_chosen
        key=str(r["event"])
        by_event[key]=by_event.get(key,0)+int(chosen!=r["selected"])
    return dict(observed_rounds=len(rounds),correct_choices=matches,
                measured_gate_rejections=busy_gates,
                reference_choice_changes_if_gate_removed=changed_if_always_open,mismatches_by_event=by_event)


def behavior(pool,case):
    incorrect=0;measured=0;refused_by_measured=0
    for event,jid,*row in pool.transitions:
        *obs,allow,rank=row
        desired=suite.reference(case.law,(*obs,event))
        incorrect+=bool(allow)!=desired[0]
        if obs[3]>0 and (obs[4]>0 or obs[5]>0):measured+=1
        if case.law.measure in (Field.RSS_MIB,Field.CPU_MS) and obs[0]!=case.law.preferred:
            if obs[int(case.law.measure)-1]>case.law.threshold and not allow:refused_by_measured+=1
    return dict(decisions=len(pool.transitions),incorrect_eligibility=incorrect,
                observed_live_rss_or_cpu=measured,deferrals_above_measured_threshold=refused_by_measured)


def summarize_rows(rows,elapsed):
    disp=[j for j in rows if j["status"]=="done"]
    lat=[j["completion_ms"] for j in disp];inter=[j["completion_ms"] for j in disp if j["class"]==1]
    waits=[j["wait_ms"] for j in disp]
    return dict(total=len(rows),completed=len(disp),interactive_completed=len(inter),
                correct_outputs=sum(j["verified"] for j in disp),
                deadlines_met=sum(j["status"]=="done" and j["completion_ms"]<=j["deadline_ms"] for j in rows),
                background_jobs_per_s=sum(j["class"]!=1 for j in disp)/max(elapsed,.000001),
                cpu_ms=sum(sum(t["cpu_ns"] for t in j["attempts"]) for j in rows)/1e6,
                worst_job_peak_rss_bytes=max([t["peak_rss_bytes"] for j in rows for t in j["attempts"]]+[0]),
                interactive_p50_ms=quantile(inter,.5),interactive_p95_ms=quantile(inter,.95),
                completion_p50_ms=quantile(lat,.5),completion_p95_ms=quantile(lat,.95),
                wait_p50_ms=quantile(waits,.5),wait_p95_ms=quantile(waits,.95),
                limit_refusals=sum(t["state"]==LIMITED for j in rows for t in j["attempts"]),
                unserved=[j["id"] for j in rows if j["status"]!="done"])


def snapshot_queue(pool):
    return [(j.id,j.kind,j.state,sha(j.payload),sha(j.output),len(j.attempts),j.retries) for j in pool.jobs.values()]


def execute(case,seed,baseline,packets,*,emit=None,new_case=None,fault=False,image_factory=None,slots=2,pool_type=RealPool):
    rows=suite.catalog(case)
    with tempfile.TemporaryDirectory(prefix="reflex-v6-real-") as tmp:
        path=Path(tmp)/"policy.bin";pool=pool_type(rows,slots,baseline,case.law,path)
        try:
            receipt=pool.install(packets) if baseline is None else None
            checks=suite.check(case,packets) if baseline is None else None
            tasks=jobs(seed,image_factory,fault)
            want={j.id:o for _,j,o in tasks};schedule={j.id:t for t,j,_ in tasks}
            first_sigs={j.id:sha(j.payload) for _,j,_ in tasks}
            edit=None;prev_fields=None;timeline=[]
            started=time.monotonic_ns();next_tick=0;idx=0;user_done=False
            while True:
                now=time.monotonic_ns();ms=(now-started)/1e6
                for ev,j in pool.sample():
                    timeline.append([round(ms,3),int(ev),j]);pool.dispatch(ev,j)
                while idx<len(tasks) and tasks[idx][0]<=ms:
                    _,job,_=tasks[idx];idx+=1;pool.submit(job)
                    timeline.append([round(ms,3),int(E.ARRIVAL),job.id]);pool.dispatch(E.ARRIVAL)
                if ms>=5 and not user_done:
                    pool.dispatch(E.INPUT);timeline.append([round(ms,3),int(E.INPUT),0]);user_done=True
                if ms>=next_tick:
                    pool.dispatch(E.TIMER);timeline.append([round(ms,3),int(E.TIMER),0]);next_tick=ms+4
                # A release/reallocation or a measured CPU/RSS change is a genuine resource update.
                readings=(len(pool.active),sum(s.cpu_ns for _,s in pool.active.values() if s)//1_000_000,
                          sum(s.rss_bytes for _,s in pool.active.values() if s)//(1<<20))
                if readings!=prev_fields:
                    pool.dispatch(E.RESOURCE);timeline.append([round(ms,3),int(E.RESOURCE),0]);prev_fields=readings
                if new_case is not None and edit is None and idx>=4 and any(j.state=="pending" for j in pool.jobs.values()):
                    before=snapshot_queue(pool);state=pool.state_signature();revision=pool.device.program.revision;cut=len(pool.rounds)
                    revised,meta,enc_time=encode(emit,new_case,rows,revision)
                    act=pool.install(revised);preserved=state==pool.state_signature()
                    edit=dict(request=new_case.prompt,round_cut=cut,generation=meta,encoding_ns=enc_time,packets=revised,
                              receipt=act,preserved=preserved,before=before,after=snapshot_queue(pool),
                              active_at_change=len(pool.active),pending_at_change=sum(j.state=="pending" for j in pool.jobs.values()),
                              semantic=suite.check(replace(new_case,revision=revision),revised,catalog=rows),
                              published_image_sha256=sha(pool.device.dump()))
                    if act["ok"]:pool.law=new_case.law
                    pool.dispatch(E.INPUT);timeline.append([round(ms,3),int(E.INPUT),0])
                if idx==len(tasks) and not pool.active and all(j.state!="pending" for j in pool.jobs.values()):break
                if ms>=500 and not pool.active:break
                if ms>3500:break
                time.sleep(.0008)
            elapsed=(time.monotonic_ns()-started)/1e9
            # Reap all experiment-owned children before exposing the final state.
            for jid,(h,_) in list(pool.active.items()):
                pool.supervisor.cancel(h);pool.supervisor.wait(h)
            pool.sample()
            raw=[]
            for j in pool.jobs.values():
                raw.append(dict(id=j.id,**{"class":j.kind},program=j.program,input_bytes=len(j.payload),output_hex=j.output.hex(),status=j.state,attempts=j.attempts,retries=j.retries,
                           deadline_ms=j.deadline_ms,scheduled_ms=schedule[j.id],actual_arrival_ms=(j.submitted-started)/1e6,
                           completion_ms=(j.finished-j.submitted)/1e6 if j.finished else None,
                           wait_ms=(j.started-j.submitted)/1e6 if j.started else None,
                           input_sha256=sha(j.payload),output_sha256=sha(j.output) if j.state=="done" else None,
                           expected_sha256=sha(want[j.id]),verified=j.state=="done" and j.output==want[j.id]))
            image_before=sha(pool.device.dump())
            invalid=pool.install([[1,pool.device.program.revision],[2,4,0,0],[5]]) if baseline is None else None
            return dict(case=case.id,prompt=case.prompt,seed=seed,baseline=baseline,first_install=receipt,semantics=checks,edit=edit,
                        events=timeline,dispatches=pool.dispatches,decisions=pool.transitions,rounds=pool.rounds,failures=pool.failures,
                        unavailable_measurements=pool.unknown_samples,
                        before_edit_actions=action_audit(pool.rounds[:edit["round_cut"]] if edit else pool.rounds,case.law),
                        after_edit_actions=action_audit(pool.rounds[edit["round_cut"]:],new_case.law) if edit else None,
                        old_policy_after_edit=action_audit(pool.rounds[edit["round_cut"]:],case.law) if edit else None,
                        invalid_unchanged=image_before==sha(pool.device.dump()),
                        jobs=raw,elapsed_s=elapsed,peak_simultaneous=pool.max_observed,peak_sampled_pool_rss=pool.max_rss,
                        counts=summarize_rows(raw,elapsed),expected_inputs_intact=all(first_sigs[j.id]==sha(j.payload) for j in pool.jobs.values()),
                        observation_audit=None if new_case else behavior(pool,case),invalid_edit=invalid,
                        committed_revision=pool.device.program.revision,terminal_observations=[list(pool.observe((9,jid))) for jid in pool.jobs],
                        pool_observation=list(pool.observe((8,))))
        finally:pool.close()


def cold(emit,case,image_factory=None):
    """Persist pending inputs and a published program, then compute in a new interpreter without model imports."""
    with tempfile.TemporaryDirectory(prefix="reflex-v6-resume-") as tmp:
        store=Path(tmp);rows=suite.catalog(case);pool=RealPool(rows,1,policy_path=store/"policy.bin")
        packets,meta,ns=encode(emit,case,rows,0)
        try:
            accepted=pool.install(packets)
            if not accepted["ok"]:return dict(success=False,install=accepted,packets=packets)
            tasks=jobs(42,image_factory)
            selected=[tasks[1],tasks[3]]
            raw=[dict(id=j.id,kind=j.kind,priority=j.priority,program=j.program,payload=j.payload,deadline=j.deadline_ms)
                 for _,j,_ in selected]
            write_atomic(store/"pending.bin",plistlib.dumps(raw,fmt=plistlib.FMT_BINARY))
        finally:pool.close()
        proc=subprocess.run([sys.executable,"-m","experiments.native_modality_v6.pool_resume",str(store)],capture_output=True,timeout=10)
        if proc.returncode:raise RuntimeError(proc.stderr.decode()[-1500:])
        result=plistlib.loads(proc.stdout)
        correct=result["outputs"]==[want for _,_,want in selected]
        return dict(success=correct and not result["neural"],ids=result["ids"],packets=packets,install=accepted,
                    outputs=[sha(d) for d in result["outputs"]],neural_modules=result["neural"],
                    status=result["status"],events=result["events"],generation=meta,encode_ns=ns)


def measured_probe(case,packets):
    """Offer the same queued job while real CPU telemetry is above and below the requested gate."""
    pool=RealPool(suite.catalog(case),2)
    try:
        installation=pool.install(packets)
        limit=case.law.threshold
        payload=bytes(32768)
        marker=Job(1,case.law.preferred,1,((FNV64,4096),),payload,1000)
        pool.submit(marker);pool.dispatch(E.ARRIVAL)
        if not pool.active:return dict(installed=installation["ok"],reached=False,reason="marker did not start")
        stop=time.monotonic()+1.0;hot=None
        while time.monotonic()<stop and pool.active:
            pool.sample()
            if pool.active and pool.fields(marker,E.ARRIVAL)[5]>limit+2:
                hot=pool.fields(marker,E.ARRIVAL);break
            time.sleep(.0005)
        if hot is None:return dict(installed=installation["ok"],reached=False,reason="no running sample above threshold")
        second=Job(2,2 if case.law.preferred==1 else 1,1,((XOR,3),),b"reflex",500)
        pool.submit(second);hot_fields=list(pool.fields(second,E.ARRIVAL))
        before=len(pool.rounds);pool.dispatch(E.ARRIVAL)
        was_deferred=second.state=="pending"
        until=time.monotonic()+1.5
        while pool.active and time.monotonic()<until:
            pool.sample()
            time.sleep(.0005)
        cold_fields=list(pool.fields(second,E.TIMER));pool.dispatch(E.TIMER)
        started_after=second.state=="running" and was_deferred
        until=time.monotonic()+1.
        while pool.active and time.monotonic()<until:pool.sample();time.sleep(.0005)
        expected=(14695981039346656037*pow(1099511628211,len(payload)*4096,1<<64))%(1<<64)
        outputs=marker.output==expected.to_bytes(8,"little") and second.output==bytes(x^3 for x in b"reflex")
        return dict(installed=installation["ok"],reached=True,threshold_cpu_ms=limit,hot=hot_fields,cold=cold_fields,
                    inspect_final=list(pool.observe((9,second.id))),pool_final=list(pool.observe((8,))),
                    deferred_hot=was_deferred,admitted_cold=started_after,outputs_correct=outputs,
                    success=bool(was_deferred and started_after and outputs),rounds=pool.rounds[before:])
    finally:pool.close()


def run(out,emit,trials=5,image_factory=None,image_receipt=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    prepare()
    A,B,C,D=suite.cases("live")
    canonical=replace(A,id="live.canonical.background",prompt=suite.wording(A.law))
    revised=replace(B,id="live.canonical.revision",prompt="Change the installed rule. "+suite.wording(B.law))
    report=dict(platform=platform.platform(),cpu_count=os.cpu_count(),slots=2,trials=trials,live={},comparisons=[],
                host_observation=list(hardware_snapshot()),
                image_source=image_receipt or {"source":"bounded SAMPLE reference operation","stride":2})
    can_c=replace(C,id="live.canonical.unseen",prompt=suite.wording(C.law))
    can_d=replace(D,id="live.canonical.recovery",prompt=suite.wording(D.law))
    for c,other,fault in ((A,B,False),(canonical,revised,False),(C,None,False),(D,None,True),
                          (can_c,None,False),(can_d,None,True)):
        p,meta,ns=encode(emit,c,suite.catalog(c),0)
        row=execute(c,543,None,p,emit=emit,new_case=other,fault=fault,image_factory=image_factory)
        row.update(packets=p,generation=meta,encoding_ns=ns)
        if c.law.measure==Field.CPU_MS:row["measured_probe"]=measured_probe(c,p)
        report["live"][c.id]=row
    report["cold"]=cold(emit,canonical,image_factory)
    methods=["native","native_canonical","fifo","fixed_priority","class_rr","manual"]
    p,meta,ns=encode(emit,A,suite.catalog(A),0)
    report["comparison_generation"]=dict(request=A.prompt,packets=p,generation=meta,encoding_ns=ns)
    cp,cm,cn=encode(emit,canonical,suite.catalog(canonical),0)
    report["canonical_comparison_generation"]=dict(request=canonical.prompt,packets=cp,generation=cm,encoding_ns=cn)
    for trial in range(trials):
        offset=trial%len(methods)
        for method in methods[offset:]+methods[:offset]:
            selected=canonical if method=="native_canonical" else A
            row=execute(selected,42+trial,None if method.startswith("native") else method,cp if method=="native_canonical" else p,image_factory=image_factory)
            row.update(trial=trial,method=method)
            report["comparisons"].append(row)
    summary={}
    for m in methods:
        group=[q for q in report["comparisons"] if q["method"]==m]
        stats={}
        for key in group[0]["counts"]:
            if key=="unserved":continue
            values=[q["counts"][key] for q in group if q["counts"][key] is not None]
            stats[key]=statistics.median(values) if values else None
        summary[m]=dict(trials=len(group),median_of_trial_metrics=stats,total_completed=sum(q["counts"]["completed"] for q in group),
                        total_jobs=sum(q["counts"]["total"] for q in group))
    report["summary"]=summary
    import gzip
    with gzip.GzipFile(filename=str(out/"records.json.gz"),mode="wb",mtime=0) as f:
        f.write(json.dumps(report,separators=(",",":"),allow_nan=False).encode())
    compact=dict(summary=summary,live={k:dict(completed=v["counts"]["completed"],offered=v["counts"]["total"],
                 correct_outputs=v["counts"]["correct_outputs"],installed=v["first_install"]["ok"],semantic=v["semantics"]["success"],
                 pending_at_change=v["edit"]["pending_at_change"] if v["edit"] else None,
                 changed=v["edit"]["receipt"]["ok"] if v["edit"] else None,
                 correct_change=v["edit"]["semantic"]["success"] if v["edit"] else None,
                 preserved=v["edit"]["preserved"] if v["edit"] else None,
                 before_actions=v["before_edit_actions"],after_actions=v["after_edit_actions"],old_policy_after_edit=v["old_policy_after_edit"],
                 invalid_unchanged=v["invalid_unchanged"],
                 measured_probe={key:value for key,value in v.get("measured_probe",{}).items() if key!="rounds"},
                 retried=sum(j["retries"] for j in v["jobs"]),events=len(v["events"]),observation_audit=v["observation_audit"])
                 for k,v in report["live"].items()},cold=report["cold"],platform=report["platform"])
    (out/"summary.json").write_text(json.dumps(compact,indent=2,sort_keys=True)+"\n")
    return compact


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--v5-evidence",type=Path);p.add_argument("--device",default="cpu");p.add_argument("--trials",type=int,default=5)
    a=p.parse_args()
    from .scheduler import load_emitter
    image=receipt=None
    if a.v5_evidence:
        from .legacy_image import image_factory
        image,receipt=image_factory(a.v5_evidence)
    print(json.dumps(run(a.out,load_emitter(a.adapter,device=a.device),a.trials,image,receipt),indent=2))
