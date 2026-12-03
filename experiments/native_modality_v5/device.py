"""Transactional interpreter for bounded simulated event, storage and resource operations."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import plistlib
import sqlite3
from threading import RLock, get_ident

from .event_abi import *  # A single public numerical command and instruction table.

MAX_NODES, MAX_DEPTH, FUEL = 64, 16, 16384
MAX_FILES, MAX_JOBS, MAX_VERSIONS, MAX_HISTORY = 128, 128, 32, 256
MAX_BYTES, MAX_MEMORY, MAX_ID, MAX_SLOT = 65536, 65535, 65535, 255
MAX_TOTAL_BYTES, MAX_IMAGE = 524288, 2097152
MAGIC = b"RFXEV5\0"
FILE_FIELDS = ("", "kind", "parent", "group", "version", "width", "height", "id", "data")
JOB_FIELDS = ("", "file", "priority", "due", "cost", "memory", "ready", "state", "id")
EVENT_TYPES = (VOID, INT, INT, FILE, JOB, INT)


class Refusal(ValueError):
    def __init__(self, status):
        self.status = status
        super().__init__(int(status))


def check(ok, status=BAD):
    if not ok:
        raise Refusal(status)


def word(x):
    return type(x) in (int, A, Op, T, E) and -(1<<31) <= x < (1<<31)


def bounded(x, low, high, status=BAD):
    check(word(x) and low <= x <= high, status)
    return int(x)


def get(table, key):
    check(key in table, HANDLE)
    return table[key]


def slot_id(x):
    return bounded(x, 1, MAX_SLOT, HANDLE)


def uhandle(rows, val, limit):
    check(len(rows) < limit, QUOTA)
    ident = bounded(val if val is not None else max(rows, default=0)+1, 1, MAX_ID)
    check(ident not in rows, CONFLICT)
    return ident


def checked_data(data, width, height):
    check(type(data) is bytes and len(data) <= MAX_BYTES, QUOTA)
    bounded(width, 0, MAX_BYTES); bounded(height, 0, MAX_BYTES)
    check((not width and not height) or (width>0 and height>0 and width*height==len(data)), TYPE)
    return data


@dataclass
class State:
    dirs: tuple = (1, 2)
    files: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    objects: dict = field(default_factory=dict)
    saves: list = field(default_factory=list)
    handlers: dict = field(default_factory=dict)
    executions: dict = field(default_factory=dict)
    load: int = 0
    memory: int = 100
    now: int = 0
    events: int = 0
    completions: int = 0


def add_file(s, f):
    ident = uhandle(s.files, f.get("id"), MAX_FILES)
    parent = f.get("parent", 1)
    check(parent in s.dirs, HANDLE)
    name = f["name"]
    check(isinstance(name,str) and 0 < len(name.encode()) <= 160 and name not in (".","..") and
          not any(c in name for c in "/\x00"), BAD)
    check(not any((k["parent"],k["name"])==(parent,name) for k in s.files.values()),CONFLICT)
    data = checked_data(f.get("data",b""), f.get("width",0), f.get("height",0))
    check(sum(len(x["data"]) for x in s.files.values())+len(data)<=MAX_TOTAL_BYTES, QUOTA)
    row = {k:bounded(f.get(k, 0), 0, MAX_ID) for k in ("kind","group","version","width","height","source")}
    s.files[ident] = dict(row, id=ident, parent=parent, name=name, data=data, derived=int(bool(f.get("source"))))
    return ident


def add_job(s, j):
    ident = uhandle(s.jobs, j.get("id"), MAX_JOBS)
    f = j.get("file",0)
    check(f==0 or f in s.files, HANDLE)
    work = j.get("work",0)
    rev = j.get("work_revision",0)
    if work:
        obj = at_object(s,work,rev)
        check((obj.inp,obj.out)==(FILE,VOID), TYPE)
        rev=obj.revision
    else:
        check(not rev)
    row=dict(file=f, work=work, work_revision=rev, id=ident)
    for k,default,low,high in (("ready",s.now,0,2**30),("due",0,0,2**30),
            ("cost",10,0,100),("memory",1,0,MAX_MEMORY),("priority",0,-MAX_ID,MAX_ID),
            ("state",0,0,2),("finished",-1,-1,2**30)):
        row[k]=bounded(j.get(k,default),low,high)
    s.jobs[ident]=row
    return ident


@dataclass(frozen=True)
class Block:
    slot: int
    revision: int
    inp: int
    out: int
    nodes: tuple
    pins: dict
    caps: int
    reads: int
    writes: int
    preconditions: int
    depth: int


def at_object(s, slot, revision=0):
    versions=get(s.objects,slot_id(slot))
    if revision==0:return versions[-1]
    bounded(revision,1,len(versions),STALE)
    return versions[revision-1]


# Static resource declarations. References to other blocks inherit their complete masks.
META = {
    EVENT_FIELD:(OBSERVE,CLOCK,0,0), RESOURCE:(OBSERVE,RESOURCES,0,0),
    FILE_FIELD:(OBSERVE,FILES,0,NEEDS_FILE),JOB_FIELD:(OBSERVE,JOBS,0,NEEDS_JOB),
    EACH_JOB:(OBSERVE,JOBS,0,0),EACH_FILE:(OBSERVE,FILES,0,0),
    ENQUEUE:(QUEUE,FILES|CLOCK,JOBS,NEEDS_FILE),START_IF:(EXECUTE,JOBS|RESOURCES|CLOCK,JOBS,NEEDS_JOB|NEEDS_CAPACITY),
    DEFER_IF:(QUEUE,JOBS|CLOCK,JOBS,NEEDS_JOB),CANCEL_IF:(QUEUE,JOBS,JOBS,NEEDS_JOB),
    PRIORITY_IF:(QUEUE,JOBS,JOBS,NEEDS_JOB),MOVE_IF:(DATA,FILES,FILES,NEEDS_FILE|NEEDS_DIR),
    READ:(OBSERVE,FILES,0,NEEDS_FILE),SAMPLE:(OBSERVE,0,0,NEEDS_IMAGE),WRITE:(DATA,FILES,FILES,NEEDS_FILE),
    PEER_MIN:(OBSERVE,FILES,0,NEEDS_FILE), PEER_MAX:(OBSERVE,FILES,0,NEEDS_FILE),
}
ARITY={CONST:1,EVENT_FIELD:1,RESOURCE:1,FILE_FIELD:2,JOB_FIELD:2,EQ:2,LT:2,LE:2,AND:2,NOT:1,
       CALL:2,CALL_IF:3,EACH_JOB:2,EACH_FILE:2,ENQUEUE:3,START_IF:2,DEFER_IF:3,CANCEL_IF:2,
       PRIORITY_IF:3,MOVE_IF:3,READ:1,SAMPLE:2,WRITE:3,PEER_MIN:3,PEER_MAX:3,TRUE:0}


def verify(s, draft, slot, revision):
    inp,out,nodes=draft
    check(inp in (INT,BOOL,FILE,JOB,EVENT,BUFFER) and out in T._value2member_map_,TYPE)
    types=[inp]
    pins={}
    caps,reads,writes,pre,depth=OBSERVE,0,0,0,1

    def ref(i,required=None):
        bounded(i,0,len(types)-1,TYPE)
        t=types[i]
        check(t!=VOID and (required is None or t==required),TYPE)
        return t

    def callee(handle, arg_type, result=None):
        nonlocal caps,reads,writes,pre,depth
        b=at_object(s,handle)
        check(arg_type==b.inp and (result is None or b.out==result), TYPE)
        caps |= b.caps; reads |= b.reads | OBJECTS; writes |= b.writes
        pre |= b.preconditions; depth=max(depth,1+b.depth)
        check(depth<=MAX_DEPTH,QUOTA)
        pins[handle]=b.revision
        return b.out

    for node in nodes:
        op,*args=node
        check(op in ARITY and len(args)==ARITY[op])
        a,b,c=(args+[0,0,0])[:3]
        cap,rd,wr,cond=META.get(op,(0,0,0,0))
        caps|=cap; reads|=rd; writes|=wr; pre|=cond
        result=VOID
        if op==CONST:result=INT
        elif op==TRUE:result=BOOL
        elif op==EVENT_FIELD:
            check(inp==EVENT,TYPE);bounded(a,1,5,TYPE);result=EVENT_TYPES[a]
        elif op==RESOURCE:bounded(a,1,3,TYPE);result=INT
        elif op==FILE_FIELD:ref(a,FILE);bounded(b,1,7,TYPE);result=INT
        elif op==JOB_FIELD:ref(a,JOB);bounded(b,1,8,TYPE);result=FILE if b==1 else INT
        elif op==EQ:
            check(ref(a)==ref(b),TYPE);result=BOOL
        elif op in (LT,LE):ref(a,INT);ref(b,INT);result=BOOL
        elif op==AND:ref(a,BOOL);ref(b,BOOL);result=BOOL
        elif op==NOT:ref(a,BOOL);result=BOOL
        elif op==CALL:result=callee(a,ref(b))
        elif op==CALL_IF:ref(a,BOOL);callee(b,ref(c),VOID)
        elif op in (EACH_FILE,EACH_JOB):ref(a,BOOL);callee(b,FILE if op==EACH_FILE else JOB,VOID)
        elif op==ENQUEUE:
            ref(a,FILE);ref(c,INT)
            if b:callee(b,FILE,VOID)
            result=JOB
        elif op in (START_IF,CANCEL_IF):ref(a,BOOL);ref(b,JOB)
        elif op in (DEFER_IF,PRIORITY_IF):ref(a,BOOL);ref(b,JOB);ref(c,INT)
        elif op==MOVE_IF:ref(a,BOOL);ref(b,FILE);ref(c,INT)
        elif op==READ:ref(a,FILE);result=BUFFER
        elif op==SAMPLE:ref(a,BUFFER);ref(b,INT);result=BUFFER
        elif op==WRITE:ref(a,FILE);ref(b,BUFFER);bounded(c,0,MAX_ID);result=FILE
        elif op in (PEER_MIN,PEER_MAX):
            ref(a,FILE);bounded(b,1,8,TYPE);bounded(c,1,7,TYPE);result=INT
        types.append(result)
    check(out==VOID or types[-1]==out,TYPE)
    return Block(slot,revision,inp,out,tuple(nodes),pins,caps,reads,writes,pre,depth)


def describe(s, b):
    count=s.executions.get((b.slot,b.revision),0)
    row=[b.slot,b.revision,b.inp,b.out,b.caps,b.reads,b.writes,b.preconditions,1,
         OK if count else -1,count,len(b.pins)]
    for handle,revision in sorted(b.pins.items()):row.extend((handle,revision))
    row.append(len(b.nodes))
    for node in b.nodes:row.extend((len(node),*node))
    return tuple(map(int,row))


@dataclass
class Budget:
    cpu: int
    memory: int
    fuel: int=FUEL
    depth: int=0
    completed_jobs: list=field(default_factory=list)

    def charge(self, n=1):
        self.fuel-=n
        check(self.fuel>=0,QUOTA)


def execute(s, b, arg, budget, grants):
    check(b.caps & ~grants==0,DENIED)
    budget.depth+=1
    check(budget.depth<=MAX_DEPTH,QUOTA)
    budget.charge()
    vals=[arg]
    for node in b.nodes:
        budget.charge()
        op,*args=node
        a,i,j=(args+[0,0,0])[:3]
        out=0
        if op==CONST:out=a
        elif op==TRUE:out=1
        elif op==EVENT_FIELD:out=arg[{1:0,2:1,3:2,4:3,5:6}[a]]
        elif op==RESOURCE:out=(s.load,budget.memory,s.now)[a-1]
        elif op==FILE_FIELD:out=get(s.files,vals[a])[FILE_FIELDS[i]]
        elif op==JOB_FIELD:out=get(s.jobs,vals[a])[JOB_FIELDS[i]]
        elif op==EQ:out=int(vals[a]==vals[i])
        elif op==LT:out=int(vals[a]<vals[i])
        elif op==LE:out=int(vals[a]<=vals[i])
        elif op==AND:out=int(bool(vals[a] and vals[i]))
        elif op==NOT:out=int(not vals[a])
        elif op==CALL:out=execute(s,at_object(s,a,b.pins[a]),vals[i],budget,grants)
        elif op==CALL_IF and vals[a]:execute(s,at_object(s,i,b.pins[i]),vals[j],budget,grants)
        elif op in (EACH_JOB,EACH_FILE) and vals[a]:
            items=sorted(s.files) if op==EACH_FILE else sorted(k for k,row in s.jobs.items() if row["state"]==0)
            for key in items:
                execute(s,at_object(s,i,b.pins[i]),key,budget,grants)
        elif op==ENQUEUE:
            get(s.files,vals[a])
            out=add_job(s,dict(file=vals[a],work=i,work_revision=b.pins.get(i,0),priority=vals[j]))
        elif op in (START_IF,DEFER_IF,CANCEL_IF,PRIORITY_IF) and vals[a]:
            job=get(s.jobs,vals[i])
            if job["state"]==0:
                if op==START_IF and job["ready"]<=s.now and job["cost"]<=budget.cpu and job["memory"]<=budget.memory:
                    budget.cpu-=job["cost"];budget.memory-=job["memory"]
                    job["state"]=1;job["finished"]=s.now
                    budget.completed_jobs.append(job["id"])
                    if job["work"]:
                        execute(s,at_object(s,job["work"],job["work_revision"]),job["file"],budget,grants)
                elif op==DEFER_IF:job["ready"]=bounded(vals[j],s.now,2**30)
                elif op==CANCEL_IF:job["state"]=2
                elif op==PRIORITY_IF:job["priority"]=bounded(vals[j],-MAX_ID,MAX_ID)
        elif op==MOVE_IF and vals[a]:
            f=get(s.files,vals[i]);parent=vals[j]
            check(parent in s.dirs,HANDLE)
            check(not any(other["id"]!=f["id"] and (other["parent"],other["name"])==(parent,f["name"])
                          for other in s.files.values()),CONFLICT)
            f["parent"]=parent
        elif op==READ:
            f=get(s.files,vals[a]);out=(f["data"],f["width"],f["height"])
        elif op==SAMPLE:
            data,w,h=vals[a];stride=bounded(vals[i],1,MAX_BYTES,TYPE)
            check(w>0 and h>0 and w*h==len(data),TYPE)
            nw=(w+stride-1)//stride;nh=(h+stride-1)//stride
            budget.charge((nw*nh+63)//64)
            out=(b"".join(data[y*w:(y+1)*w:stride] for y in range(0,h,stride)),nw,nh)
        elif op==WRITE:
            f=get(s.files,vals[a]);data,w,h=vals[i]
            name=f["name"]+"."+str(j)
            dest=next((x for x in s.files.values() if (x["parent"],x["name"])==(f["parent"],name)),None)
            if dest is not None:
                check(dest["source"]==f["id"],CONFLICT)
                check(sum(len(x["data"]) for x in s.files.values())-len(dest["data"])+len(data)<=MAX_TOTAL_BYTES,QUOTA)
                dest.update(data=data,width=w,height=h);out=dest["id"]
            else:
                attrs={k:f[k] for k in ("parent","kind","group","version")}
                out=add_file(s,dict(attrs,source=f["id"],name=name,data=data,width=w,height=h))
        elif op in (PEER_MAX,PEER_MIN):
            f=get(s.files,vals[a]);key=FILE_FIELDS[i];result=FILE_FIELDS[j]
            budget.charge(len(s.files))
            peers=(g[result] for g in s.files.values() if g[key]==f[key])
            out=(min if op==PEER_MIN else max)(peers)
        vals.append(out)
    if b.slot:s.executions[(b.slot,b.revision)]=s.executions.get((b.slot,b.revision),0)+1
    budget.depth-=1
    return 0 if b.out==VOID else vals[-1]


def signed_event(event):
    check(type(event) in (tuple,list) and len(event)==7 and all(word(x) for x in event))
    kind,time,file,job,load,memory,value=map(int,event)
    bounded(kind,1,7);bounded(time,0,2**30)
    bounded(file,0,MAX_ID);bounded(job,0,MAX_ID)
    bounded(load,-1,100);bounded(memory,-1,MAX_MEMORY)
    return (kind,time,file,job,load,memory,value)


def update_resources(s, event):
    _,time,file,job,load,memory,_=event
    check(time>=s.now,STALE)
    if file:get(s.files,file)
    if job:get(s.jobs,job)
    s.now=time
    if load>=0:s.load=load
    if memory>=0:s.memory=memory


def handle_event(s, event, grants):
    update_resources(s,event)
    budget=Budget(100-s.load,s.memory)
    slot,rev=s.handlers.get(event[0],(0,0))
    if slot:
        execute(s,at_object(s,slot,rev),event,budget,grants)
    callback=s.handlers.get(E.COMPLETE)
    if callback:
        # New completions append to this bounded FIFO. The outer event owns one
        # shared budget, one lock and one tentative image throughout dispatch.
        index=0
        while index<len(budget.completed_jobs):
            j=s.jobs[budget.completed_jobs[index]]
            index+=1
            ce=(int(E.COMPLETE),s.now,j["file"],j["id"],s.load,s.memory,0)
            execute(s,at_object(s,*callback),ce,budget,grants)
            s.completions+=1
    s.events+=1
    return (OK,event[0],slot,rev,100-s.load-budget.cpu,s.memory-budget.memory,FUEL-budget.fuel)


def save_block(s,draft,slot,expected,grants):
    slot_id(slot)
    versions=s.objects.get(slot,())
    check(expected==len(versions),STALE)
    check(len(versions)<MAX_VERSIONS and len(s.saves)<MAX_HISTORY,QUOTA)
    b=verify(s,draft,slot,expected+1)
    check(b.caps & ~grants==0,DENIED)
    if versions:check((versions[-1].inp,versions[-1].out)==(b.inp,b.out),TYPE)
    s.objects.setdefault(slot,[]).append(b)
    s.saves.append((slot,b.revision))
    return b


def encode(s):
    image=dict(dirs=s.dirs,files=list(s.files.values()),jobs=list(s.jobs.values()),
               load=s.load,memory=s.memory,now=s.now,events=s.events,
               handlers=sorted((k,*v) for k,v in s.handlers.items()),
               executions=sorted((*k,v) for k,v in s.executions.items()),objects=[])
    if s.completions:image["completions"]=s.completions
    for slot,rev in s.saves:
        b=at_object(s,slot,rev)
        image["objects"].append([slot,rev,b.inp,b.out,b.nodes])
    body=plistlib.dumps(image,fmt=plistlib.FMT_BINARY,sort_keys=True)
    check(len(body)<=MAX_IMAGE,QUOTA)
    return MAGIC+hashlib.sha256(body).digest()+body


class World:
    """One trusted synthetic namespace. Guest input is confined to numerical packets."""
    def __init__(self, initial=None, grants=ALL_CAPS):
        initial={} if initial is None else initial
        self._grants=bounded(grants,0,ALL_CAPS)
        self._lock=RLock()
        self._db=None
        self._draft=None
        self._draft_owner=None
        self._tx=None
        self._tx_failed=False
        self._tx_owner=None
        self._s=State()
        s=self._s
        dirs=initial.get("dirs",(1,2))
        check(type(dirs) in (list,tuple) and 0<len(dirs)<=MAX_FILES)
        s.dirs=tuple(sorted({bounded(d,1,MAX_ID) for d in dirs}))
        check(1 in s.dirs)
        s.load=bounded(initial.get("load",0),0,100)
        s.memory=bounded(initial.get("memory",100),0,MAX_MEMORY)
        s.now=bounded(initial.get("now",0),0,2**30)
        for f in initial.get("files",()):add_file(s,f)
        for j in initial.get("jobs",()):add_job(s,j)

    def has(self, bits):
        check((self._grants&bits)==bits,DENIED)

    def _active(self):
        return self._s if self._tx is None else self._tx

    def catalog(self):
        with self._lock:
            self.has(OBSERVE)
            s=self._active() if self._tx_owner in (None,get_ident()) else self._s
            return tuple(describe(s,s.objects[k][-1]) for k in sorted(s.objects))

    def snapshot(self):
        with self._lock:
            self.has(OBSERVE)
            s=self._s
            return dict(dirs=list(s.dirs),files=[deepcopy(s.files[k]) for k in sorted(s.files)],
                        jobs=[s.jobs[k].copy() for k in sorted(s.jobs)],
                        load=s.load,memory=s.memory,now=s.now,events=s.events,completions=s.completions,
                        handlers=dict(s.handlers),revisions={k:len(v) for k,v in s.objects.items()})

    def dump(self):
        with self._lock:
            self.has(OBSERVE)
            return encode(self._s)

    @classmethod
    def load(cls, image, grants=ALL_CAPS):
        # Trusted host persistence channel. Numerical programs cannot supply blobs.
        check(type(image) is bytes and len(MAGIC)+32<len(image)<=MAX_IMAGE+len(MAGIC)+32)
        body=image[len(MAGIC)+32:]
        check(image.startswith(MAGIC) and hashlib.sha256(body).digest()==image[len(MAGIC):len(MAGIC)+32] and
              body.startswith(b"bplist00"))
        data=plistlib.loads(body,fmt=plistlib.FMT_BINARY)
        obj=cls({k:data[k] for k in ("dirs","files","load","memory","now")},grants)
        s=obj._s
        for slot,rev,inp,out,nodes in data["objects"]:
            check(0<=len(nodes)<=MAX_NODES)
            check(all(type(n) is list and 1<=len(n)<=4 and all(word(k) for k in n) for n in nodes))
            save_block(s,(inp,out,tuple(map(tuple,nodes))),slot,rev-1,ALL_CAPS)
        for j in data["jobs"]:add_job(s,j)
        for kind,slot,rev in data["handlers"]:
            bounded(kind,1,7)
            b=at_object(s,slot,rev);check((b.inp,b.out)==(EVENT,VOID),TYPE)
            s.handlers[kind]=(slot,rev)
        for slot,rev,count in data["executions"]:
            at_object(s,slot,rev);s.executions[(slot,rev)]=bounded(count,0,2**31-1)
        s.events=bounded(data["events"],0,2**31-1)
        s.completions=bounded(data.get("completions",0),0,2**31-1)
        return obj

    def _commit(self, new):
        if self._tx is not None:
            self._tx=new
        else:self._publish(new)

    def _publish(self, new):
        if self._db is not None:
            from experiments.native_modality_v3.workbench import volumes
            kernel,ticket,version=self._db
            blob=encode(new)
            with closing(kernel.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row=volumes.authorized(db,ticket,True)
                changed=db.execute("UPDATE event_v5 SET rev=rev+1,image=? WHERE volume=? AND rev=?",
                                   (blob,row["id"],version))
                check(changed.rowcount==1,STALE)
            self._db=(kernel,ticket,version+1)
        self._s=new

    def mount(self, kernel):
        """Allocate one opaque capability and atomically attach the complete v5 image."""
        from experiments.native_modality_v3.workbench import volumes
        with self._lock:
            self.has(ALL_CAPS);check(self._db is None and self._tx is None,CONFLICT)
            image=self.dump();volumes.initialize(kernel)
            with closing(kernel.connect()) as db,db:
                db.execute("BEGIN IMMEDIATE")
                ticket=volumes.allocate(db,1)
                row=volumes.authorized(db,ticket,True)
                db.execute("CREATE TABLE IF NOT EXISTS event_v5(volume INTEGER PRIMARY KEY, rev INTEGER NOT NULL, image BLOB NOT NULL)")
                db.execute("INSERT INTO event_v5 VALUES(?,1,?)",(row["id"],image))
            self._db=(kernel,ticket,1)
            return ticket

    @classmethod
    def reopen(cls,kernel,ticket,grants=ALL_CAPS):
        from experiments.native_modality_v3.workbench import volumes
        with closing(kernel.connect()) as db:
            volume=volumes.authorized(db,ticket,True)
            row=db.execute("SELECT rev,image FROM event_v5 WHERE volume=?",(volume["id"],)).fetchone()
            check(row is not None,HANDLE)
        obj=cls.load(row["image"],grants)
        obj._db=(kernel,ticket,row["rev"])
        return obj

    def _external(self,op,required):
        self.has(required)
        check(self._tx is None,CONFLICT)
        s=deepcopy(self._s)
        result=op(s)
        self._publish(s)
        return result

    def add_file(self,record):
        """Trusted fixture producer. Existing IDs and existing file paths cannot be reused."""
        with self._lock:return self._external(lambda s:add_file(s,record),DATA)

    def modify_file(self,ident,data,width=None,height=None):
        def change(s):
            f=get(s.files,ident)
            w=f["width"] if width is None else width
            h=f["height"] if height is None else height
            checked_data(data,w,h)
            check(sum(len(x["data"]) for x in s.files.values())-len(f["data"])+len(data)<=MAX_TOTAL_BYTES,QUOTA)
            f.update(data=data,width=w,height=h)
            return ident
        with self._lock:return self._external(change,DATA)

    def add_job(self,record):
        with self._lock:return self._external(lambda s:add_job(s,record),QUEUE)

    def arrive(self,record,event):
        with self._lock:
            try:
                def arrival(s):
                    e=list(signed_event(event));check(e[0]==E.ARRIVAL)
                    f=add_file(s,record);check(e[2] in (0,f),HANDLE);e[2]=f
                    return handle_event(s,tuple(e),self._grants)
                return self._external(arrival,DATA|EXECUTE)
            except Refusal as e:return (int(e.status),)
            except sqlite3.Error:return (CONFLICT,)

    def deliver(self,event):
        with self._lock:
            try:return self._external(lambda s:handle_event(s,signed_event(event),self._grants),EXECUTE)
            except Refusal as e:return (int(e.status),)
            except sqlite3.Error:return (CONFLICT,)

    def step(self,packet):
        """Device entry for generated actions. Never accepts or parses text."""
        with self._lock:
            try:
                check(type(packet) in (tuple,list) and 1<=len(packet)<=8 and all(word(x) for x in packet))
                if self._tx is not None:check(self._tx_owner==get_ident(),CONFLICT)
                if self._draft is not None and packet[0] in (BEGIN,ADD,SAVE,PROBE,ABORT):
                    check(self._draft_owner==get_ident(),CONFLICT)
                return tuple(map(int,self._step(tuple(map(int,packet)))))
            except (Refusal,sqlite3.Error) as e:
                if self._tx is not None and self._tx_owner==get_ident():self._tx_failed=True
                return (int(e.status) if isinstance(e,Refusal) else CONFLICT,)

    def _step(self,p):
        op,*a=p
        s=self._active()
        self.has(OBSERVE)
        if op==A.TX_BEGIN:
            check(not a and self._tx is None and self._draft is None,CONFLICT)
            self._tx=deepcopy(s);self._tx_failed=False;self._tx_owner=get_ident()
        elif op==A.TX_ABORT:
            check(not a and self._tx is not None,CONFLICT)
            self._tx=self._draft=self._tx_owner=self._draft_owner=None;self._tx_failed=False
        elif op==A.TX_COMMIT:
            check(not a and self._tx is not None and self._draft is None and not self._tx_failed,CONFLICT)
            self._publish(s);self._tx=self._tx_owner=None
        elif op==DISCOVER:
            check(not a)
            rows=self.catalog()
            return (OK,len(rows),*(x for row in rows for x in (len(row),*row)))
        elif op==BEGIN:
            self.has(PUBLISH);check(len(a)==2 and a[0] in (INT,BOOL,FILE,JOB,EVENT,BUFFER) and a[1] in T._value2member_map_,TYPE)
            self._draft=(a[0],a[1],[])
            self._draft_owner=get_ident()
        elif op==ADD:
            self.has(PUBLISH);check(self._draft is not None,CONFLICT)
            check(a and a[0] in ARITY and len(a)==1+ARITY[a[0]])
            nodes=self._draft[2];check(len(nodes)<MAX_NODES,QUOTA)
            nodes.append(tuple(a))
            return (OK,len(nodes))
        elif op==SAVE:
            self.has(PUBLISH);check(len(a)==2 and self._draft is not None,CONFLICT)
            new=deepcopy(s);block=save_block(new,self._draft,*a,self._grants)
            self._commit(new);self._draft=self._draft_owner=None
            return (OK,block.slot,block.revision)
        elif op==REGISTER:
            self.has(PUBLISH);check(len(a)==3)
            kind,slot,rev=a;bounded(kind,1,7)
            b=at_object(s,slot,rev);check((b.inp,b.out)==(EVENT,VOID),TYPE)
            check(b.caps & ~self._grants==0,DENIED)
            new=deepcopy(s);new.handlers[kind]=(slot,b.revision);self._commit(new)
        elif op==UNREGISTER:
            self.has(PUBLISH);check(len(a)==1);bounded(a[0],1,7)
            new=deepcopy(s);new.handlers.pop(a[0],None);self._commit(new)
        elif op==PROBE:
            check(self._draft is not None,CONFLICT);copy=deepcopy(s);b=verify(s,self._draft,0,0)
            if b.inp==EVENT:
                arg=signed_event(a);update_resources(copy,arg)
            else:
                check(len(a)==1)
                arg=a[0]
                if b.inp==FILE:get(copy.files,arg)
                elif b.inp==JOB:get(copy.jobs,arg)
                elif b.inp==BOOL:bounded(arg,0,1,TYPE)
                else:check(b.inp==INT,TYPE)
            budget=Budget(100-copy.load,copy.memory)
            val=execute(copy,b,arg,budget,self._grants)
            if b.out==BUFFER:
                data,w,h=val
                return (OK,BUFFER,w,h,len(data),*data)
            if b.out==EVENT:return (OK,EVENT,*val)
            return (OK,b.out,val)
        elif op==STATUS:
            check(not a)
            return (OK,s.now,s.load,s.memory,sum(j["state"]==0 for j in s.jobs.values()),len(s.handlers),s.events)
        elif op==ABORT:
            check(not a);self._draft=self._draft_owner=None
        elif op==A.HANDLERS:
            check(not a);rows=sorted(s.handlers.items())
            return (OK,len(rows),*(v for kind,pair in rows for v in (kind,*pair)))
        elif op==A.INSPECT_JOB:
            check(len(a)==1);j=get(s.jobs,a[0])
            return (OK,*(j[k] for k in JOB_FIELDS[1:]),j["work"],j["work_revision"],j["finished"])
        elif op==A.INSPECT_FILE:
            check(len(a)==1);f=get(s.files,a[0]);name=f["name"].encode()
            return (OK,*(f[k] for k in FILE_FIELDS[1:8]),f["source"],len(name),*name,len(f["data"]),*f["data"])
        else:raise Refusal(BAD)
        return (OK,)
