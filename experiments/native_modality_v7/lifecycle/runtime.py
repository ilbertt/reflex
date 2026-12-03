"""One capability namespace per pool. Dispatch and timer ages come from the installed graph."""
from dataclasses import dataclass, field
import hashlib

from experiments.native_modality_v6 import worker as w
from experiments.native_modality_v6.schedule_abi import E, HANDLE, MALFORMED, OK, STALE
from .device import LifecycleDevice
from .mechanisms import Control, Mailbox, NS, Slot, Timers, clock

@dataclass
class Work:
    id: int
    kind: int
    priority: int
    cost: int
    program: tuple
    payload: bytes
    expected: bytes
    deadline_ms: int
    limits: w.Limits = field(default_factory=w.Limits)
    submitted: int = 0
    started: int = 0
    finished: int = 0
    state: str = "queued"
    retries: int = 0
    output: bytes = b""

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

class Runtime:
    def __init__(self, base=None, *, policy_image=None):
        self.device = LifecycleDevice() if policy_image is None else LifecycleDevice.load(policy_image)
        self.mail = Mailbox()
        self.timers = Timers()
        self.slots = []
        try:
            for i in range(2):
                self.slots.append(Slot(i, self.mail))
        except BaseException:
            self.close()
            raise
        self.base = base
        self.generation = self.device.program.revision
        self.jobs = {}
        self.running = {}
        self.trace = []

    def close(self):
        for slot in self.slots:
            slot.close()
        self.mail.close()

    def record(self, action, **data):
        self.trace.append(dict(action=action, observed_ns=clock(), generation=self.generation, **data))

    def install(self, packets):
        before = self.snapshot()
        start = clock()
        candidate, replies = self.device.transaction(packets)
        if candidate is not None:
            self.device = candidate
            self.generation += 1
            if hasattr(self.base, "revision"):
                self.base.revision = self.generation
            for jid in list(self.timers.active):
                self.disarm(jid)
        elapsed = clock() - start
        after = self.snapshot()
        self.record("install", ok=candidate is not None, install_ns=elapsed, before=before, after=after,
                    packets=packets, replies=replies)
        return candidate is not None

    def snapshot(self):
        return [(j.id, j.state, j.submitted, j.started, j.finished, sha(j.output),
                 self.slots[self.running[j.id]].child.pid if j.id in self.running else 0)
                for j in self.jobs.values()]

    def disarm(self, jid):
        old = self.timers.disarm(jid)
        if old is not None:
            self.record("disarm", id=jid, token=old)

    def control(self, packet):
        if type(packet) not in (tuple,list) or not packet or not all(type(v) is int or isinstance(v,Control) for v in packet):
            return (MALFORMED,)
        op, *args = packet
        if op == Control.CLOCK and not args:
            return OK, clock()
        if op == Control.WAIT and len(args)==1 and 0 <= args[0] <= 60000:
            now = clock()
            end = min(now + args[0]*NS, self.timers.nearest() or (now + args[0]*NS))
            ready = self.mail.wait(end)
            return OK, int(ready), clock()
        if op == Control.POLICY and len(args)==1:
            graph=self.device.program
            if args[0]==0:
                return OK, graph.revision, len(graph.nodes), len(graph.events), *graph.events, *graph.returns
            if 1 <= args[0] <= len(graph.nodes):
                return OK, *graph.nodes[args[0]-1]
            return (HANDLE,)
        if not args or args[0] not in self.jobs:
            return (HANDLE,)
        job = self.jobs[args[0]]
        if op == Control.INSPECT and len(args)==1:
            return OK, ("queued","running","done","failed","cancelled").index(job.state)+1, job.submitted, job.started, job.finished, job.deadline_ms, *self.timers.active.get(job.id,(-1,-1,-1))
        if op == Control.ARM and len(args)==3:
            _, generation, age = args
            if generation != self.generation or job.state != "queued":
                return (STALE,)
            if not 0 <= age <= 60000:
                return (MALFORMED,)
            target = job.submitted + age*NS
            if target <= clock():
                return (STALE,)
            old = self.timers.active.get(job.id)
            token = self.timers.arm(job.id, generation, target)
            if old != token:
                self.record("arm", id=job.id, age_ms=age, token=token)
            return OK, *token
        if op == Control.DISARM and len(args)==2:
            token=self.timers.active.get(job.id)
            if token is None or token[2]!=args[1]:
                return (STALE,)
            self.disarm(job.id)
            return (OK,)
        if op in (Control.SLEEP,Control.WAKE) and len(args)==1:
            if job.id not in self.running:
                return (STALE,)
            changed=self.slots[self.running[job.id]].sleep_or_wake(op==Control.SLEEP)
            self.record("suspend" if op==Control.SLEEP else "resume",id=job.id,changed=changed)
            return (OK if changed else STALE,)
        if op == Control.CANCEL and len(args)==1:
            if job.state not in ("queued","running"):
                return (STALE,)
            self.disarm(job.id)
            if job.state=="running":
                self.slots[self.running[job.id]].cancel()
            else:
                job.state="cancelled"
                job.finished=clock()
            self.record("cancel",id=job.id)
            return (OK,)
        return (MALFORMED,)

    def submit(self, job, posted):
        if type(job) is not Work or type(job.id) is not int or job.id <= 0 or job.id in self.jobs or len(self.jobs) >= 64:
            raise ValueError("invalid or full job queue")
        w._wire(job.program, job.payload, job.limits)  # Validate even if a policy never dispatches this job.
        if not (1 <= job.kind <= 4 and 0 <= job.deadline_ms <= 60000):
            raise ValueError("invalid job metadata")
        self.jobs[job.id] = job
        job.submitted = posted

    def fields(self, j, event):
        usages = [self.slots[i].usage() for i in self.running.values()]
        known = all(rss>0 for _, rss in usages)
        return (j.kind, j.priority, sum(x.state=="queued" for x in self.jobs.values()), len(usages),
                (sum(rss for _,rss in usages)+(1<<20)-1)//(1<<20) if known else -1,
                sum(cpu for cpu,_ in usages)//NS if known else -1,
                max(0,(clock()-j.submitted)//NS), j.retries, int(event),
                sum(q.id!=j.id and q.kind==1 and q.state in ("running","queued") for q in self.jobs.values()), j.cost)

    def decision(self, fields):
        return (self.device if self.base is None else self.base).decide(fields)

    def arm_from_decision(self, job, age, sampled_age):
        reply=self.control((Control.ARM,job.id,self.generation,age))
        if reply[0]==OK:
            return
        if reply[0]==STALE and sampled_age<age<=60000 and job.state=="queued":
            # The target was future at observation but passed while evaluating.
            # Deliver one immediate expiry; a repeated age is then past at sampling.
            token=self.timers.arm(job.id,self.generation,job.submitted+age*NS)
            self.record("arm_due",id=job.id,age_ms=age,token=token)
        else:
            self.disarm(job.id)
            self.record("timer_refusal",id=job.id,age_ms=age,status=reply[0])

    def dispatch(self, event, allow_timers=True, failed=None):
        self.record("event", event=int(event))
        if self.base is None and int(event) not in self.device.program.events:
            return
        if failed is not None:
            job = self.jobs[failed]
            fields = self.fields(job, event)
            outcome = self.decision(fields)
            self.record("retry",id=job.id,fields=fields,outcome=outcome)
            if outcome[2] and job.retries == 0:
                job.state="queued"
                job.retries=1
                job.finished=0
        while True:
            options=[]
            pending=[j for j in self.jobs.values() if j.state=="queued"]
            for j in pending:
                fields=self.fields(j,event)
                allow,rank,retry,age=self.decision(fields)
                self.record("decision",id=j.id,fields=fields,outcome=(allow,rank,retry,age))
                if allow_timers:
                    if age < 0:
                        self.disarm(j.id)
                    else:
                        self.arm_from_decision(j,age,fields[6])
                if allow:
                    options.append((rank,-j.submitted,-j.id,j,fields))
            if not options or len(self.running)==len(self.slots):
                break
            _,_,_,j,fields=max(options,key=lambda o:o[:3])
            number=next(slot.number for slot in self.slots if slot.number not in self.running.values())
            slot=self.slots[number]
            self.disarm(j.id)
            start=slot.wake(j.id,j.program,j.payload,j.limits)
            self.running[j.id]=number
            j.state="running"
            if not j.started:j.started=start
            self.record("wake_worker",id=j.id,fields=fields,slot=number,pid=slot.child.pid,first_start_ns=j.started,wake_ns=start)

    def complete(self, number, jid):
        if self.running.get(jid)!=number:
            raise RuntimeError("completion capability mismatch")
        sample=self.slots[number].collect()
        j=self.jobs[jid]
        del self.running[jid]
        j.finished=clock()
        j.output=sample.output
        j.state="done" if sample.state==w.SUCCEEDED else "cancelled" if sample.state==w.CANCELLED else "failed"
        self.record("receipt",id=jid,slot=number,state=sample.state,reason=sample.reason,cpu_ns=sample.cpu_ns,
                    wall_ns=sample.wall_ns,rss_peak=sample.peak_rss_bytes,output_sha256=sha(sample.output),
                    uid=sample.child_uid,sandbox=sample.filter_enabled,correct=(sample.output==j.expected and j.state=="done"))
        return E.COMPLETE if j.state=="done" else E.CANCEL if j.state=="cancelled" else E.FAILURE

    def due(self, allow_timers=True):
        for token,jid in self.timers.due(clock()):
            if self.timers.consume(jid,token,self.generation):
                self.record("expiry",id=jid,requested_ns=token[0],token=token)
                self.dispatch(E.TIMER,allow_timers)
