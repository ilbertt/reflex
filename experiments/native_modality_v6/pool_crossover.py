"""Both policies are held out; score the revision on the identical live worker pool."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import tempfile
import time

from . import suite
from .pool import RealPool,Job,sha
from .pool_benchmark import action_audit,encode,snapshot_queue
from .pool_audit import install
from .schedule_abi import E,Field
from .worker import FNV64,AFFINE,XOR,LIMITED

ORIGINAL=suite.cases("live")[2]
NEW=suite.Law(suite.INTERACTIVE,Field.CPU_MS,12,suite.S2,True)
REQUEST=("Change the installed rule. Put interactive requests ahead of the rest at arrivals, timers and failures. "
         "Other jobs must wait whenever active workers have used more than 12 milliseconds of CPU in total. "
         "Give a failed job one more try.")


def endpoints(canonical):
    old=replace(ORIGINAL,prompt=suite.wording(ORIGINAL.law) if canonical else ORIGINAL.prompt)
    new=replace(old,id="combined.change",prompt=("Change the installed rule. "+suite.wording(NEW) if canonical else REQUEST),
                revision=1,law=NEW)
    return old,new


def work(image):
    buf=bytes((17*i+9)%251 for i in range(255*128))
    sampled=bytes(buf[y*255+x] for y in range(0,128,2) for x in range(0,255,2))
    byte_count=40*1024
    rounds=4096
    expected=(14695981039346656037*pow(1099511628211,byte_count*rounds,1<<64))%(1<<64)
    return {1:(Job(1,2,1,image(255,128),buf,800),sampled),
            2:(Job(2,3,0,((FNV64,rounds),),bytes(byte_count),800),expected.to_bytes(8,"little")),
            3:(Job(3,1,3,((XOR,3),),b"interactive",500),bytes(x^3 for x in b"interactive")),
            4:(Job(4,2,1,image(255,128),buf,500),sampled),
            5:(Job(5,4,0,((AFFINE,3,7),),b"backlog",800,fault=True),bytes((3*x+7)%256 for x in b"backlog"))}


def execute_pair(emit,image,canonical):
    old,new=endpoints(canonical);cat=suite.catalog(old)
    items=work(image)
    timeline=[]
    with tempfile.TemporaryDirectory(prefix="v6-crossover-") as tmp:
        pool=RealPool(cat,2,policy_path=Path(tmp)/"policy")
        try:
            def publish(case):
                rev=pool.device.program.revision
                packets,meta,ns=encode(emit,case,cat,rev)
                receipt=pool.install(packets)
                return dict(prompt=case.prompt,packets=packets,generation=meta,encoding_ns=ns,commit=receipt,
                            semantics=suite.check(replace(case,revision=rev),packets,cat))
            def event(kind,j=None):
                timeline.append([int(kind),j or 0,time.monotonic_ns()])
                pool.dispatch(kind,j)
            def poll():
                for kind,j in pool.sample():event(kind,j)
            def until(pred,timeout,ticks=False):
                end=time.monotonic()+timeout
                tick=0
                while time.monotonic()<end:
                    poll()
                    if pred():return True
                    now=time.monotonic()
                    if ticks and now>=tick:event(E.TIMER);tick=now+.004
                    time.sleep(.0006)
                poll()
                return bool(pred())
            def submit(j):
                pool.submit(items[j][0]);event(E.ARRIVAL)
            first=publish(old)
            submit(1);until(lambda:items[1][0].state=="done",.12,True)
            submit(2)
            reached=until(lambda:2 in pool.active and pool.fields(items[2][0],E.ARRIVAL)[5]>14,.35,True)
            # Controlled sequence is triggered by true live CPU measurements when available.
            poll();submit(3)
            hot=pool.fields(items[3][0],E.ARRIVAL)
            interactive_deferred=items[3][0].state=="pending"
            submit(4);until(lambda:items[4][0].state=="done" or 2 not in pool.active,.04)
            submit(5);poll()
            before=snapshot_queue(pool);signature=pool.state_signature()
            marker_live=2 in pool.active and pool.fields(items[2][0],E.TIMER)[5]>12
            pending=sum(j.state=="pending" for j in pool.jobs.values())
            cut=len(pool.rounds)
            second=publish(new)
            preserved=signature==pool.state_signature()
            after=snapshot_queue(pool)
            poll();event(E.TIMER)
            # At admission the pool still contains just the sampled marker. After
            # start the interactive child has no OS measurement yet, so using a
            # post-spawn sum would incorrectly report the decision input as -1.
            choice=next((r for r in pool.rounds[cut:] if r["selected"]==3),None)
            post=next((f for j,f,_,_ in choice["candidates"] if j==3),()) if choice else ()
            started_hot=bool(post and post[3]==1 and post[5]>12 and items[3][0].state=="running" and 2 in pool.active)
            transform_waited=items[5][0].state=="pending"
            until(lambda:all(j.state in ("done","failed","cancelled") for j in pool.jobs.values()),.65,True)
            for jid,(h,_) in list(pool.active.items()):
                pool.supervisor.cancel(h);pool.supervisor.wait(h)
            pool.sample()
            jobs=[dict(id=j.id,state=j.state,kind=j.kind,attempts=j.attempts,retries=j.retries,
                       input_sha256=sha(j.payload),output=j.output.hex(),expected_sha256=sha(expected),correct=j.output==expected and j.state=="done")
                  for j,expected in items.values()]
            before_actions=action_audit(pool.rounds[:cut],old.law)
            after_actions=action_audit(pool.rounds[cut:],new.law)
            old_after=action_audit(pool.rounds[cut:],old.law)
            image_before=sha(pool.device.dump())
            invalid=pool.install([(1,pool.device.program.revision),(2,5,0,0),(5,)])
            return dict(canonical=canonical,first=first,second=second,before=before,after=after,
                        pending=pending,marker_live=marker_live,reached=reached,hot_before=list(hot),hot_after=list(post),
                        initial_interactive_deferred=interactive_deferred,started_interactive_hot=started_hot,
                        nonpreferred_waited=transform_waited,preserved=preserved,jobs=jobs,round_cut=cut,rounds=pool.rounds,
                        decisions=pool.transitions,dispatches=pool.dispatches,failures=pool.failures,timeline=timeline,
                        before_actions=before_actions,after_actions=after_actions,old_after=old_after,
                        invalid_rejected=not invalid["ok"] and image_before==sha(pool.device.dump()))
        finally:pool.close()


def audit_one(row,image):
    old,new=endpoints(row["canonical"]);cat=suite.catalog(old)
    dev,accepted,replies=install(cat,row["first"]["packets"])
    assert accepted==row["first"]["commit"]["ok"] and replies==row["first"]["commit"]["receipts"]
    revised,accepted,replies=install(cat,row["second"]["packets"],dev)
    assert accepted==row["second"]["commit"]["ok"] and replies==row["second"]["commit"]["receipts"]
    assert row["first"]["semantics"]==suite.check(old,row["first"]["packets"],cat)
    assert row["second"]["semantics"]==suite.check(replace(new,revision=dev.program.revision),row["second"]["packets"],cat)
    cut=row["round_cut"];rounds=row["rounds"]
    expected=work(image);started=[]
    for i,r in enumerate(rounds):
        engine=dev if i<cut else revised
        options=[]
        for jid,fields,eligible,rank in r["candidates"]:
            assert tuple(engine.decide(fields)[:2])==(eligible,rank)
            if eligible:options.append((rank,-jid,jid))
        assert r["selected"]==(max(options)[2] if options else 0)
        if r["selected"]:started.append(r["selected"])
    assert started==[k["id"] for k in row["dispatches"]]
    for j in row["jobs"]:
        initial,want=expected[j["id"]]
        assert j["input_sha256"]==sha(initial.payload) and j["expected_sha256"]==sha(want)
        assert j["correct"]==(j["state"]=="done" and bytes.fromhex(j["output"])==want)
    assert row["before_actions"]==action_audit(rounds[:cut],old.law)
    assert row["after_actions"]==action_audit(rounds[cut:],new.law)
    assert row["old_after"]==action_audit(rounds[cut:],old.law)
    assert row["preserved"] and row["before"]==row["after"] and row["invalid_rejected"]
    data_ok=all(j["correct"] for j in row["jobs"])
    fault=row["jobs"][-1]
    recovered=fault["retries"]==1 and len(fault["attempts"])==2 and fault["attempts"][0]["state"]==LIMITED and fault["correct"]
    # Reconstruct the observed cold admission of the transformation, with the original input still present.
    cold=any(d["id"]==5 and d["fields"][3]==0 and d["fields"][5]==0 for d in row["dispatches"])
    first_ok=row["first"]["semantics"]["success"];second_ok=row["second"]["semantics"]["success"]
    old_disagrees=row["old_after"]["correct_choices"] < row["after_actions"]["correct_choices"]
    first_choices=row["before_actions"]["correct_choices"]==row["before_actions"]["observed_rounds"]
    second_choices=row["after_actions"]["correct_choices"]==row["after_actions"]["observed_rounds"]
    kept_completed=sum(q[2]=="done" for q in row["before"])
    complete=(first_ok and second_ok and data_ok and row["pending"]>0 and kept_completed and row["marker_live"]
              and row["reached"] and row["hot_before"][5]>12 and row["initial_interactive_deferred"] and row["started_interactive_hot"]
              and row["nonpreferred_waited"] and cold and old_disagrees and first_choices and second_choices and recovered)
    return dict(success=bool(complete),initial_semantics=first_ok,new_semantics=second_ok,all_outputs=data_ok,
                pending_at_change=row["pending"],retained_outputs=kept_completed,hot_cpu_ms=row["hot_before"][5],after_cpu_ms=row["hot_after"][5] if row["hot_after"] else None,
                actual_hot_change=row["started_interactive_hot"],subsequent_cold_admission=cold,recovery=recovered,
                old_policy_mismatched_choices=row["old_after"]["observed_rounds"]-row["old_after"]["correct_choices"],
                changed_was_distinguished=old_disagrees,first_choices_exact=first_choices,new_choices_exact=second_choices,invalid_rejected=row["invalid_rejected"])


def audit(folder,image):
    result={}
    for path in sorted(folder.glob("*.json.gz")):
        with gzip.open(path,"rt") as f:r=json.load(f)
        result[r["model"]]={k:audit_one(v,image) for k,v in r["runs"].items()}
    assert len(result)==12
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--models",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v5-evidence",type=Path,required=True);p.add_argument("--metrics",type=Path);p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    from .legacy_image import image_factory
    image,provenance=image_factory(args.v5_evidence)
    assert NEW not in suite.TRAIN and ORIGINAL.law not in suite.TRAIN
    if not args.replay:
        from .scheduler import load_emitter
        from .worker import prepare
        prepare();args.out.mkdir(parents=True,exist_ok=True)
        for folder in sorted(args.models.iterdir()):
            if not (folder/"adapter.safetensors").is_file() or folder.name.endswith("-reduced"):continue
            emit=load_emitter(folder,device="cpu")
            values={name:execute_pair(emit,image,canon) for name,canon in (("independent",False),("canonical",True))}
            with gzip.GzipFile(filename=str(args.out/(folder.name+".json.gz")),mode="wb",mtime=0) as f:
                f.write(json.dumps(dict(model=folder.name,source=provenance,runs=values),separators=(",",":"),allow_nan=False).encode())
            print(folder.name,{k:audit_one(v,image)["success"] for k,v in values.items()},flush=True)
    result=audit(args.out,image)
    if args.metrics:args.metrics.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("verified combined held-out policy transitions",len(result)*2)
