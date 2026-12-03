"""Offline verified teachers and public native event benchmark surface."""
from dataclasses import replace
from .event_abi import A, Op, T, E
from .suite_cases import Case, cases, limited_support, revised, scenario, stable
from . import suite_cases


# A compiler for offline teaching only. Numbers reference prior SSA nodes (0 = argument).
class Block:
    def __init__(self):self.body=[]
    def add(self,op,*operands):
        self.body.append(tuple(map(int,(op,*operands))))
        return len(self.body)
    def packets(self,slot,inp,out,rev=0):
        return [(int(A.BEGIN),int(inp),int(out)),*((int(A.ADD),*op) for op in self.body),
                (int(A.SAVE),int(slot),int(rev))]


LESSONS = (
    (1,"Read the current CPU utilization.",T.EVENT,T.INT,Op.RESOURCE,(1,)),
    (2,"Return the file's category.",T.FILE,T.INT,Op.FILE_FIELD,(0,1)),
    (3,"Read a file's image buffer.",T.FILE,T.BUFFER,Op.READ,(0,)),
    (4,"Fetch the priority assigned to the job.",T.JOB,T.INT,Op.JOB_FIELD,(0,2)),
    (5,"Find the maximum revision among files sharing this file's group.",T.FILE,T.INT,Op.PEER_MAX,(0,3,4)),
    (6,"Look up the revision number on this file.",T.FILE,T.INT,Op.FILE_FIELD,(0,4)),
)


def helpers():
    out=[]
    for slot,prompt,inp,typ,op,args in LESSONS:
        b=Block();b.add(op,*args);out.append((slot,prompt,b.packets(slot,inp,typ)))
    return out


memory_lessons=helpers


def reference_library():
    return {i:p for i,_,p in helpers()}


def library_slots(c):
    import random
    keys=list(range(1,7))
    random.Random(c.seed ^ 0xB50).shuffle(keys)
    return dict(zip(range(1,7),keys))


def setup(c, library=None):
    from .device import World
    initial,_=scenario(c)
    w=World(initial)
    slots=library_slots(c)
    for idx,rows in (library or {}).items():
        for packet in rows:
            packet=tuple(packet)
            if packet[0]==A.SAVE:packet=(int(A.SAVE),slots[int(idx)],packet[2])
            assert w.step(packet)[0]==0,packet
    if c.prior:
        before=replace(c,prior=None,spec=c.prior,law=c.prior.key)
        apply(w,teacher(before,world=w))
    return w


def apply(world,packets):
    for p in packets:
        r=world.step(p)
        if r[0]:raise ValueError((p,r))
    return world


def teacher(c,arm="inline",library=None,world=None):
    memory=arm in ("memory","flat","typed","dependency","dependency_memory","oracle","graph")
    if not memory and arm not in ("inline","direct","interactive","assembly","progressive"):raise ValueError(arm)
    slots=library_slots(c)
    l=c.spec
    revs=world.snapshot()["revisions"] if world is not None else {}
    out=[(int(A.DISCOVER),)] if memory else []
    out.append((int(A.TX_BEGIN),))
    def define(slot,inp,b):
        rev=revs.get(slot,int(world is None and c.prior is not None))
        out.extend(b.packets(slot,inp,T.VOID,rev))
    def reg(kind,slot):
        out.append((int(A.REGISTER),int(kind),slot,revs.get(slot,int(world is None and c.prior is not None))+1))
    def access(b,key,arg=0):
        if memory:return b.add(Op.CALL,slots[key],arg)
        _,_,_,_,op,args=LESSONS[key-1]
        return b.add(op,*(args if key==1 else (arg,*args[1:])))
    def idle(b):return b.add(Op.LE,access(b,1),b.add(Op.CONST,l.gate))
    if l.family=="image":
        b=Block()
        buf=access(b,3)
        pic=b.add(Op.SAMPLE,buf,b.add(Op.CONST,l.stride))
        b.add(Op.WRITE,0,pic,9)
        define(17,T.FILE,b)
        b=Block();b.add(Op.ENQUEUE,0,17,b.add(Op.CONST,0));define(18,T.FILE,b)
        b=Block();b.add(Op.START_IF,b.add(Op.TRUE),0);define(19,T.JOB,b)
        b=Block();b.add(Op.EACH_JOB,idle(b),19);define(20,T.EVENT,b)
        b=Block()
        f=b.add(Op.EVENT_FIELD,3)
        is_image=b.add(Op.EQ,access(b,2,f),b.add(Op.CONST,1))
        b.add(Op.CALL_IF,is_image,18,f)
        if l.eager:b.add(Op.CALL_IF,is_image,20,0)
        define(21,T.EVENT,b)
        reg(l.source,21);reg(l.wake,20)
    elif l.family=="priority":
        b=Block()
        preferred=b.add(Op.EQ,access(b,4),b.add(Op.CONST,l.preferred))
        b.add(Op.START_IF,preferred,0);define(17,T.JOB,b)
        b=Block();b.add(Op.START_IF,b.add(Op.TRUE),0);define(18,T.JOB,b)
        b=Block();b.add(Op.EACH_JOB,b.add(Op.TRUE),17);b.add(Op.EACH_JOB,idle(b),18);define(20,T.EVENT,b)
        reg(E.INPUT,20);reg(E.RESOURCE,20)
    elif l.family=="archive":
        b=Block()
        doc=b.add(Op.EQ,access(b,2),b.add(Op.CONST,2))
        older=b.add(Op.LT,access(b,6),access(b,5))
        b.add(Op.MOVE_IF,b.add(Op.AND,doc,older),0,b.add(Op.CONST,2))
        define(17,T.FILE,b)
        b=Block();b.add(Op.EACH_FILE,idle(b),17);define(20,T.EVENT,b)
        reg(E.TIMER,20);reg(E.RESOURCE,20)
    elif l.family=="duplicate":
        b=Block();ident=b.add(Op.FILE_FIELD,0,7);first=b.add(Op.PEER_MIN,0,8,7)
        oldest=b.add(Op.EQ,ident,first);b.add(Op.MOVE_IF,oldest,0,b.add(Op.CONST,1))
        b.add(Op.MOVE_IF,b.add(Op.NOT,oldest),0,b.add(Op.CONST,3));define(17,T.FILE,b)
        b=Block();b.add(Op.EACH_FILE,b.add(Op.TRUE),17);define(20,T.EVENT,b)
        reg(E.ARRIVAL,20);reg(E.TIMER,20)
    else:raise ValueError(l)
    out.append((int(A.TX_COMMIT),))
    return out


def verify(c,world):
    from .suite_oracle import verify as judge
    return judge(c,world)


def live(c,generate,library=None):
    from .suite_oracle import live as run
    return run(c,generate,library)


def coverage_cases():
    return limited_support(cases("train"))
