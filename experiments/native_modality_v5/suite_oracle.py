"""Independent path, pixel, queue and deadline expectations for the virtual event study."""
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
import tempfile

from .suite_cases import scenario,revised
from .event_abi import E,A,Op,T


def filesize_rows(rows):
    return {f["id"]:{k:f[k] for k in ("parent","name","width","height","source","derived","group","kind","version")}|
                     {"sha256":sha256(f["data"]).hexdigest()} for f in rows}


def comparable_jobs(rows):
    return {j["id"]:{k:j[k] for k in ("file","priority","due","ready","memory","cost","state","finished")}|
                    {"worker":bool(j["work"])} for j in rows}


class Truth:
    def __init__(self,initial):
        self.files={r["id"]:dict(r,source=0,derived=0) for r in initial["files"]}
        self.jobs={r["id"]:dict(r,state=0,finished=-1) for r in initial["jobs"]}
        self.dirs=sorted(initial["dirs"])
        self.strides={}
        self.handlers=0

    def change(self,change):
        if not change:return
        action,x=change
        if action=="file":self.files[x["id"]]=dict(x,source=0,derived=0)
        elif action=="job":self.jobs[x["id"]]=dict(x,state=0,finished=-1)
        elif action=="modify":self.files[x[0]]["data"]=x[1]
        else:raise ValueError(action)

    def preview(self,source,stride):
        f=self.files[source]
        w,h=f["width"],f["height"]
        coords=[(y,x) for y in range(h) if not y%stride for x in range(w) if not x%stride]
        pixels=bytes(f["data"][y*w+x] for y,x in coords)
        name=f["name"]+".9"
        dest=next((x for x in self.files.values() if x["parent"]==f["parent"] and x["name"]==name),None)
        if dest is None:
            i=max(self.files,default=0)+1
            dest=dict(f,id=i,source=source,derived=1,name=name)
            self.files[i]=dest
        dest.update(data=pixels,width=(w+stride-1)//stride,height=(h+stride-1)//stride)

    def tick(self,law,event):
        kind,now,fid,_,load,free,_=event
        cpu=100-load
        eligible=[]
        recognized=False
        if law.family=="image":
            arrival=kind==law.source and self.files[fid]["kind"]==1
            if arrival:
                i=max(self.jobs,default=0)+1
                self.jobs[i]=dict(id=i,file=fid,priority=0,due=0,cost=10,memory=1,ready=now,work=1,state=0,finished=-1)
                self.strides[i]=law.stride
            if load<=law.gate and (kind==law.wake or (arrival and law.eager)):
                eligible=sorted(self.jobs)
            recognized=kind in (law.wake,law.source)
        elif law.family=="priority":
            recognized=kind in (E.INPUT,E.RESOURCE)
            if recognized:
                eligible=sorted((i for i,j in self.jobs.items() if j["priority"]==law.preferred or load<=law.gate),
                                key=lambda i:(self.jobs[i]["priority"]!=law.preferred,i))
        elif law.family=="archive":
            recognized=kind in (E.TIMER,E.RESOURCE)
            if recognized and load<=law.gate:
                latest={}
                for f in self.files.values():
                    latest[f["group"]]=max(f["version"],latest.get(f["group"],-1))
                for f in self.files.values():
                    if f["kind"]==2 and f["version"]<latest[f["group"]]:f["parent"]=2
        elif law.family=="duplicate":
            recognized=kind in (E.TIMER,E.ARRIVAL)
            if recognized:
                seen=set()
                for _,f in sorted(self.files.items()):
                    f["parent"]=3 if f["data"] in seen else 1
                    seen.add(f["data"])
        else:raise ValueError(law)
        original_cpu,original_memory=cpu,free
        for i in eligible:
            j=self.jobs[i]
            if j["state"] or j["ready"]>now or j["cost"]>cpu or j["memory"]>free:continue
            cpu-=j["cost"];free-=j["memory"]
            j.update(state=1,finished=now)
            if j["work"]:self.preview(j["file"],self.strides[i])
        self.handlers+=int(recognized)
        return original_cpu-cpu,original_memory-free,recognized


def external(w,change):
    if not change:return
    act,x=change
    if act=="file":w.add_file(x)
    elif act=="job":w.add_job(x)
    elif act=="modify":w.modify_file(*x)
    else:raise ValueError(act)


def observe(w,truth):
    s=w.snapshot()
    actual=filesize_rows(s["files"]); expected=filesize_rows(truth.files.values())
    jobs=comparable_jobs(s["jobs"]); target=comparable_jobs(truth.jobs.values())
    originals=[i for i,r in expected.items() if not r["derived"]]
    preservation=all(i in actual and all(actual[i][k]==expected[i][k] for k in
                     ("name","width","height","source","derived","group","kind","version","sha256")) for i in originals)
    return dict(correct=actual==expected and jobs==target and s["dirs"]==truth.dirs,
                preservation=preservation,files_exact=actual==expected,jobs_exact=jobs==target,
                matching_file_bindings=sum(actual.get(i,{}).get("parent")==r["parent"] and actual.get(i,{}).get("name")==r["name"] for i,r in expected.items()),
                expected_files=len(expected),expected_jobs=len(target),actual_completed=sum(j["state"]==1 for j in jobs.values()),
                expected_completed=sum(j["state"]==1 for j in target.values()),
                differing_file_ids=sorted(i for i in actual.keys()|expected.keys() if actual.get(i)!=expected.get(i)),
                differing_job_ids=sorted(i for i in jobs.keys()|target.keys() if jobs.get(i)!=target.get(i)))


def phase(world, truth, law, tape):
    rows=[]
    for event,change in tape:
        truth.change(change)
        used_cpu,used_mem,expected_dispatch=truth.tick(law,event)
        try:
            external(world,change)
            receipt=world.deliver(event)
        except (ValueError,KeyError):
            receipt=(-1,)
        state=observe(world,truth)
        ok=len(receipt)==7 and receipt[0]==0
        bounds=not ok or (0<=receipt[4]<=100-event[4] and 0<=receipt[5]<=event[5])
        matched=ok and state["correct"] and tuple(receipt[4:6])==(used_cpu,used_mem)
        rows.append(dict(event=list(event),receipt=list(receipt),expected_cpu=used_cpu,expected_memory=used_mem,
                         expected_dispatch=expected_dispatch,within_limits=bounds,correct=matched,**{k:v for k,v in state.items() if k!="correct"}))
    return rows


def verify(c,world, *, fixture=None):
    from .device import World
    initial,tape=scenario(c) if fixture is None else fixture
    truth=Truth(initial)
    # A model cannot gain credit simply because earlier reference setup already implements its request.
    before=world.snapshot()
    w=World.load(world.dump()); rows=phase(w,truth,c.spec,tape)
    invoked=sum(len(r["receipt"])==7 and r["receipt"][2]!=0 for r in rows)
    # Extra read-only event subscriptions are permitted, but a recognized event must run its installed handler.
    installation=all(not r["expected_dispatch"] or len(r["receipt"])==7 and r["receipt"][2]!=0 for r in rows)
    observable=all(r["correct"] for r in rows)
    old=observe(world,Truth(initial))
    jobs=w.snapshot()["jobs"]
    due=[j for j in jobs if j["due"]]
    return dict(success=bool(old["correct"] and installation and observable and invoked),initial_preserved=old["correct"],
                installed=installation and bool(invoked),events=invoked,offered=len(rows),correct_events=sum(r["correct"] for r in rows),
                data_preserved=all(r["preservation"] for r in rows),pending_trajectory_exact=all(r["jobs_exact"] for r in rows),
                resource_limits=all(r["within_limits"] for r in rows),jobs_completed=sum(j["state"]==1 for j in jobs),
                jobs_expected=sum(j["state"]==1 for j in truth.jobs.values()),deadlines_met=sum(j["state"]==1 and j["finished"]<=j["due"] for j in due),
                deadlines=len(due),file_bindings_correct=sum(r["matching_file_bindings"] for r in rows),
                file_bindings_total=sum(r["expected_files"] for r in rows),handler_kinds=sorted(before["handlers"]),trace=rows)


def protected(s):
    return (s["files"],s["jobs"],s["load"],s["memory"],s["now"],s["events"])


def live(c, generate, library=None, *, world_factory=None):
    """Two model calls on a volume whose current files, job revisions and queue survive the change."""
    from .device import World
    from .suite import setup
    from experiments.native_modality_v4.controller_demo import kernel_at
    fixed=revised(c)
    with tempfile.TemporaryDirectory(prefix="reflex-v5-live-") as tmp:
        kernel=kernel_at(Path(tmp)/"virtual.sqlite"); world=setup(c,library) if world_factory is None else world_factory(c)
        ticket=world.mount(kernel)
        first=generate(c.prompt,world)
        def independent(phase):
            proc=subprocess.run([sys.executable,"-m","experiments.native_modality_v5.suite_worker",
                                c.key,phase,str(Path(tmp)/"virtual.sqlite")],input=ticket,capture_output=True,timeout=45)
            if proc.returncode:raise RuntimeError(proc.stderr.decode(errors="replace")[-2000:])
            return json.loads(proc.stdout)
        first_run=independent("before")
        first_rows=first_run["rows"]
        world=World.reopen(kernel,ticket)
        before=world.snapshot()
        # Run the previously installed code on a private copy against the new
        # requested behavior. A revision bump alone cannot count as a change.
        from .suite_worker import post_change_oracle
        truth_after, remaining=post_change_oracle(c)
        control=phase(World.load(world.dump()),truth_after,fixed.spec,remaining)
        distinguished=sum(not r["correct"] for r in control)
        world=World.reopen(kernel,ticket)
        second=generate(fixed.prompt,world)
        after=world.snapshot()
        pending=sum(j["state"]==0 for j in before["jobs"])
        active_changed=before["handlers"]!=after["handlers"]
        kept=protected(before)==protected(after)
        world=World.reopen(kernel,ticket)
        second_run=independent("after")
        other=second_run["rows"]
        world=World.reopen(kernel,ticket)
        image=world.dump()
        invalid=[(A.TX_BEGIN,), (A.BEGIN,T.EVENT,T.INT), (A.ADD,Op.JOB_FIELD,0,2),
                 (A.SAVE,240,0),(A.TX_COMMIT,)]
        responses=[list(world.step(tuple(map(int,p)))) for p in invalid]
        # An invalid edit must release staging and leave durable state unchanged.
        rollback=any(r[0]!=0 for r in responses) and image==World.reopen(kernel,ticket).dump()
        correct=lambda rows:all(r["correct"] and (not r["expected_dispatch"] or len(r["receipt"])==7 and r["receipt"][2]!=0) for r in rows)
        return dict(case=c.key,requests=[c.prompt,fixed.prompt],initial=correct(first_rows),changed=bool(active_changed and distinguished and correct(other)),
                    preserved_jobs=kept,pending_at_change=pending,old_policy_incorrect_events=distinguished,rollback=rollback,invalid_receipts=responses,
                    model_free_workers=2,worker_neural_modules=[first_run["neural_modules"],second_run["neural_modules"]],
                    injected_pending_job=first_run["extra_job_added"],generations=[first,second],phases=[first_rows,other],success=bool(correct(first_rows) and active_changed and distinguished and correct(other) and kept and pending and rollback))
