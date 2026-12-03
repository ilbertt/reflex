"""One controlled worker pool. Policy decisions flow through integer fields and bounded result handles."""
from dataclasses import dataclass,field
import hashlib
import math
import os
from pathlib import Path
import plistlib
import tempfile
import time

from .schedule_abi import PolicyDevice,E
from .worker import WorkerSupervisor,Limits,SUCCEEDED,FAILED,CANCELLED,LIMITED

TERMINAL=(SUCCEEDED,FAILED,CANCELLED,LIMITED)


@dataclass
class Job:
    id:int
    kind:int
    priority:int
    program:tuple
    payload:bytes
    deadline_ms:float
    fault:bool=False
    submitted:int=0
    started:int=0
    finished:int=0
    retries:int=0
    attempts:list=field(default_factory=list)
    state:str="pending"
    output:bytes=b""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        name=f.name
        try:
            f.write(data);f.flush();os.fsync(f.fileno())
        except BaseException:
            os.unlink(name);raise
    try:os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def hardware_snapshot():
    logical=os.cpu_count() or -1
    available=-1;source=0
    if hasattr(os,"sched_getaffinity"):
        try:available=len(os.sched_getaffinity(0));source=1
        except OSError:pass
    elif os.uname().sysname=="Darwin":
        import ctypes
        lib=ctypes.CDLL(None);value=ctypes.c_int();size=ctypes.c_size_t(ctypes.sizeof(value))
        if lib.sysctlbyname(b"hw.activecpu",ctypes.byref(value),ctypes.byref(size),None,0)==0:
            available=value.value;source=2
    quota=period=-1
    paths=[Path("/sys/fs/cgroup/cpu.max")]
    if os.uname().sysname=="Linux":
        try:
            group=next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
            rel=Path(group.lstrip("/"))
            if ".." not in rel.parts:paths.insert(0,Path("/sys/fs/cgroup")/rel/"cpu.max")
        except (OSError,StopIteration):pass
    for path in paths:
        try:
            a,b=path.read_text().split()
            quota=-1 if a=="max" else int(a);period=int(b);break
        except (OSError,ValueError):pass
    try:loads=tuple(round(x*1000) for x in os.getloadavg())
    except OSError:loads=(-1,-1,-1)
    return (0,source,logical,available,quota,period,*loads)


class RealPool:
    def __init__(self,catalog,slots=2,baseline=None,initial=None,policy_path=None):
        self.supervisor=WorkerSupervisor(max_workers=slots)
        self.slots=slots;self.baseline=baseline
        self.policy_path=Path(policy_path) if policy_path else None
        self.device=PolicyDevice(catalog)
        if self.policy_path and self.policy_path.exists():
            self.device=PolicyDevice.load(self.policy_path.read_bytes())
            if self.device.catalog()!=tuple(catalog):raise ValueError("catalog mismatch")
        self.jobs={};self.active={};self.last_class=0
        self.transitions=[];self.rounds=[];self.dispatches=[];self.failures=[];self.events=0;self.decisions=0
        self.law=initial
        self.max_observed=0;self.max_rss=0;self.unknown_samples=[]

    def close(self):
        self.supervisor.close()

    def install(self,packets):
        candidate=PolicyDevice.load(self.device.dump())
        before=candidate.program.revision
        start=time.monotonic_ns()
        replies=[candidate.step(p) for p in packets]
        valid=all(r[0]==0 for r in replies) and candidate.program.revision==before+1 and candidate.draft is None
        if valid:
            if self.policy_path:
                write_atomic(self.policy_path,candidate.dump())
                candidate=PolicyDevice.load(self.policy_path.read_bytes())
            self.device=candidate
        return dict(ok=valid,revision=self.device.program.revision,receipts=[list(r) for r in replies],
                    install_ns=time.monotonic_ns()-start)

    def state_signature(self):
        return [(j.id,j.state,j.retries,j.started,j.finished,sha(j.payload),sha(j.output),
                 self.active[j.id][0] if j.id in self.active else 0) for j in self.jobs.values()]

    def submit(self,job):
        if job.id in self.jobs or job.id<=0 or len(self.jobs)>=64:raise ValueError("invalid or full job queue")
        if len(job.payload)>1<<20:raise ValueError("oversized input")
        job.submitted=time.monotonic_ns()
        self.jobs[job.id]=job

    def sample(self):
        finished=[]
        for jid,(h,last) in list(self.active.items()):
            s=self.supervisor.poll(h)
            if s.state not in TERMINAL:
                self.active[jid]=(h,s)
                continue
            j=self.jobs[jid];j.finished=time.monotonic_ns()
            j.attempts.append(dict(state=int(s.state),reason=int(s.reason),cpu_ns=s.cpu_ns,wall_ns=s.wall_ns,
                                   peak_rss_bytes=s.peak_rss_bytes,rss_bytes=s.rss_bytes))
            j.state="done" if s.state==SUCCEEDED else "cancelled" if s.state==CANCELLED else "failed"
            if s.state==SUCCEEDED:j.output=s.output
            del self.active[jid]
            finished.append((E.COMPLETE if s.state==SUCCEEDED else E.CANCEL if s.state==CANCELLED else E.FAILURE,jid))
        return finished

    def fields(self,j,event):
        samples=[s for _,s in self.active.values() if s is not None]
        known=len(samples)==len(self.active) and all(s.rss_bytes>0 for s in samples)
        rss=sum(s.rss_bytes for s in samples)
        self.max_rss=max(self.max_rss,rss)
        return (j.kind,j.priority,sum(q.state=="pending" for q in self.jobs.values()),len(self.active),
                math.ceil(rss/(1<<20)) if known else -1,sum(s.cpu_ns for s in samples)//1_000_000 if known else -1,
                max(0,(time.monotonic_ns()-j.submitted)//1_000_000),j.retries,int(event))

    def observe(self, packet):
        """Read-only numerical resource interface. Job IDs have meaning only inside this pool."""
        if type(packet) not in (list,tuple) or not all(type(v) is int for v in packet):
            return (1,)
        if tuple(packet)==(10,):return hardware_snapshot()
        if tuple(packet)==(8,):
            samples=[s for _,s in self.active.values() if s is not None]
            known=len(samples)==len(self.active) and all(s.rss_bytes>0 for s in samples)
            return (0,self.slots,len(self.active),sum(j.state=="pending" for j in self.jobs.values()),
                    sum(s.cpu_ns for s in samples) if known else -1,sum(s.rss_bytes for s in samples) if known else -1,
                    sum(j.state=="done" for j in self.jobs.values()),sum(j.state=="failed" for j in self.jobs.values()))
        if len(packet)==2 and packet[0]==9 and packet[1] in self.jobs:
            j=self.jobs[packet[1]]
            state=("pending","running","done","failed","cancelled").index(j.state)+1
            sampled=self.active.get(j.id,(0,None))[1]
            known=j.state!="running" or (sampled is not None and sampled.rss_bytes>0)
            return (0,j.id,state,j.kind,j.retries,(sum(a["cpu_ns"] for a in j.attempts)+(sampled.cpu_ns if sampled else 0)) if known else -1,
                    (sampled.rss_bytes if sampled else 0) if known else -1,
                    max([a["peak_rss_bytes"] for a in j.attempts]+[sampled.peak_rss_bytes if sampled else 0]),
                    len(j.output),len(j.attempts))
        return (4,)

    def choice(self,fields):
        if self.baseline=="manual":
            from .suite import reference
            return reference(self.law,fields)
        if self.baseline=="fifo":return True,0,False
        if self.baseline=="fixed_priority":return True,int(fields[0]==1),False
        if self.baseline=="class_rr":
            # Round-robin across classes, non-preemptive within each job.
            return True,-((fields[0]-self.last_class-1)%4),False
        return self.device.decide(fields)

    def dispatch(self,event,failed_id=None):
        self.events+=1
        if self.baseline is None and int(event) not in self.device.program.events:return
        if self.baseline=="manual" and int(event) not in self.law.events:return
        if failed_id is not None and event==E.FAILURE:
            j=self.jobs[failed_id];fields=self.fields(j,event)
            _,_,retry=self.choice(fields);self.decisions+=1
            self.failures.append(dict(id=j.id,fields=list(fields),retry=bool(retry),retries=j.retries))
            if retry and j.retries<1:
                j.retries+=1;j.finished=0;j.state="pending"
        while len(self.active)<self.slots:
            pending=[j for j in self.jobs.values() if j.state=="pending"]
            known=all(s is not None and s.rss_bytes>0 for _,s in self.active.values())
            reads_measurement=(self.baseline=="manual" and self.law.measure in (5,6)) or (
                self.baseline is None and any(n[0]==2 and n[1] in (5,6) for n in self.device.program.nodes))
            if pending and not known and reads_measurement:
                self.unknown_samples.append([int(event),len(self.active),len(pending)])
                break
            options=[];candidates=[]
            for j in pending:
                fields=self.fields(j,event);allow,score,_=self.choice(fields);self.decisions+=1
                self.transitions.append((int(event),j.id,*fields[:8],int(allow),score))
                candidates.append([j.id,list(fields),bool(allow),int(score)])
                if allow:options.append((score,-j.submitted,-j.id,j,fields))
            selected=max(options,key=lambda row:row[:3])[3].id if options else 0
            self.rounds.append(dict(event=int(event),revision=self.device.program.revision,selected=selected,candidates=candidates))
            if not options:break
            score,_,_,j,fields=max(options,key=lambda row:row[:3])
            # A test-injected output quota is part of the actual worker limit. No output is fabricated.
            limits=Limits(cpu_ms=1500,wall_ms=3000,output_bytes=1 if j.fault and not j.retries else 1<<20)
            t=time.monotonic_ns()
            try:h=self.supervisor.start(j.program,j.payload,limits=limits)
            except ValueError as exc:
                j.state="failed";j.finished=time.monotonic_ns()
                self.failures.append(dict(id=j.id,preflight_refusal=type(exc).__name__))
                continue
            if not j.started:j.started=t
            j.state="running";self.active[j.id]=(h,None);self.last_class=j.kind
            self.max_observed=max(self.max_observed,len(self.active))
            self.dispatches.append(dict(id=j.id,event=int(event),score=score,fields=list(fields),attempt=j.retries+1,
                                        at_ns=t,revision=self.device.program.revision))
