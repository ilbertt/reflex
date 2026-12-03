"""Finite numerical score programs for a capability-scoped worker pool."""
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import plistlib


class A(IntEnum):
    BEGIN, ADD, SAVE, BIND, COMMIT, DISCOVER, ABORT = range(1,8)


class Op(IntEnum):
    CONST, FIELD, EQ, LT, LE, AND, OR, NOT, SELECT, ADD = range(1,11)


class Field(IntEnum):
    CLASS, PRIORITY, PENDING, ACTIVE, RSS_MIB, CPU_MS, AGE_MS, RETRIES, EVENT = range(1,10)


class E(IntEnum):
    ARRIVAL, TIMER, COMPLETE, FAILURE, INPUT, RESOURCE, CANCEL = range(1,8)


OK, MALFORMED, STALE, TYPE, HANDLE, QUOTA = range(6)
INT, BOOL = 1, 2
ARITY = {Op.CONST:1,Op.FIELD:1,Op.EQ:2,Op.LT:2,Op.LE:2,Op.AND:2,Op.OR:2,Op.NOT:1,Op.SELECT:3,Op.ADD:2}
MAX_NODES=32


class Invalid(ValueError):
    def __init__(self,status):
        self.status=status
        super().__init__(str(status))


def require(condition,status=MALFORMED):
    if not condition:raise Invalid(status)


@dataclass(frozen=True)
class Program:
    nodes: tuple
    returns: tuple
    events: tuple
    revision: int


def check_node(node,types):
    op,*args=node
    require(op in ARITY and len(args)==ARITY[op])
    if op==Op.CONST:
        require(-65535<=args[0]<=65535)
        return INT
    if op==Op.FIELD:
        require(args[0] in Field._value2member_map_,HANDLE)
        return INT
    require(all(1<=n<=len(types) for n in args),HANDLE)
    used=[types[n-1] for n in args]
    if op==Op.EQ:
        require(used[0]==used[1],TYPE)
        return BOOL
    if op in (Op.LT,Op.LE,Op.ADD):
        require(all(t==INT for t in used),TYPE)
        return INT if op==Op.ADD else BOOL
    if op==Op.SELECT:
        require(used[0]==BOOL and used[1]==used[2],TYPE)
        return used[1]
    require(all(t==BOOL for t in used),TYPE)
    return BOOL


class PolicyDevice:
    """One volume owns the installed policy; integer handles cannot select another volume."""
    def __init__(self,catalog):
        rows=tuple(tuple(map(int,r)) for r in catalog)
        require(len(rows)==7 and len({r[0] for r in rows})==7 and {r[1] for r in rows}==set(range(1,8)))
        require(all(len(r)==3 and 0<r[0]<=65535 for r in rows))
        self._catalog=rows
        self._event={r[0]:r[1] for r in rows}
        self.program=Program((),(),(),0)
        self.draft=None

    def catalog(self):
        return self._catalog

    def step(self,packet):
        try:return self._step(packet)
        except Invalid as exc:
            if self.draft is not None:self.draft["bad"]=True
            return (exc.status,)

    def _step(self,packet):
        require(type(packet) in (tuple,list) and 1<=len(packet)<=6 and all(isinstance(v,int) and not isinstance(v,bool) and -(1<<31)<=v<(1<<31) for v in packet))
        op,*a=map(int,packet)
        if op==A.DISCOVER:
            require(not a)
            return (OK,len(self._catalog),*(n for r in self._catalog for n in r),self.program.revision)
        if op==A.ABORT:
            require(not a)
            self.draft=None
            return (OK,)
        if op==A.BEGIN:
            require(len(a)==1 and self.draft is None)
            require(a[0]==self.program.revision,STALE)
            self.draft=dict(nodes=[],types=[],events=[],returns=None,bad=False)
            return (OK,)
        d=self.draft
        require(d is not None and not d["bad"])
        if op==A.ADD:
            require(len(a)>=2 and d["returns"] is None)
            require(len(d["nodes"])<MAX_NODES,QUOTA)
            typ=check_node(a,d["types"])
            d["nodes"].append(tuple(a));d["types"].append(typ)
            return (OK,len(d["nodes"]),typ)
        if op==A.SAVE:
            require(len(a)==3 and d["returns"] is None)
            require(all(1<=r<=len(d["nodes"]) for r in a),HANDLE)
            require([d["types"][r-1] for r in a]==[BOOL,INT,BOOL],TYPE)
            d["returns"]=tuple(a)
        elif op==A.BIND:
            require(len(a)==1 and d["returns"] is not None)
            require(a[0] in self._event,HANDLE)
            kind=self._event[a[0]]
            require(kind not in d["events"])
            d["events"].append(kind)
        elif op==A.COMMIT:
            require(not a and d["returns"] is not None and d["events"])
            self.program=Program(tuple(d["nodes"]),d["returns"],tuple(sorted(d["events"])),self.program.revision+1)
            self.draft=None
        else:raise Invalid(MALFORMED)
        return (OK,)

    def decide(self,fields):
        """Return eligibility, rank and failure-retry permission; fields are trusted typed observations."""
        if not self.program.revision:return False,0,False
        if fields[Field.EVENT-1] not in self.program.events:return False,0,False
        values=[0]
        for op,*a in self.program.nodes:
            if op==Op.CONST:v=a[0]
            elif op==Op.FIELD:v=fields[a[0]-1]
            elif op==Op.EQ:v=values[a[0]]==values[a[1]]
            elif op==Op.LT:v=values[a[0]]<values[a[1]]
            elif op==Op.LE:v=values[a[0]]<=values[a[1]]
            elif op==Op.AND:v=values[a[0]] and values[a[1]]
            elif op==Op.OR:v=values[a[0]] or values[a[1]]
            elif op==Op.NOT:v=not values[a[0]]
            elif op==Op.SELECT:v=values[a[1]] if values[a[0]] else values[a[2]]
            elif op==Op.ADD:v=max(-(1<<31),min((1<<31)-1,values[a[0]]+values[a[1]]))
            values.append(v)
        eligible,rank,retry=(values[r] for r in self.program.returns)
        return bool(eligible),int(rank),bool(retry)

    def dump(self):
        blob=plistlib.dumps(dict(catalog=self._catalog,nodes=self.program.nodes,returns=self.program.returns,
                                 events=self.program.events,revision=self.program.revision),fmt=plistlib.FMT_BINARY)
        return b"V6SP"+hashlib.sha256(blob).digest()+blob

    @classmethod
    def load(cls,data):
        require(type(data) is bytes and len(data)<=16384 and data.startswith(b"V6SP") and hashlib.sha256(data[36:]).digest()==data[4:36])
        state=plistlib.loads(data[36:]);w=cls(state["catalog"])
        if state["revision"]:
            require(type(state["revision"]) is int and state["revision"]>0)
            inverse={r[1]:r[0] for r in w.catalog()}
            stream=[(A.BEGIN,0),*((A.ADD,*n) for n in state["nodes"]),(A.SAVE,*state["returns"]),
                    *((A.BIND,inverse[k]) for k in state["events"]),(A.COMMIT,)]
            for p in stream:require(w.step(p)[0]==OK)
            p=w.program;w.program=Program(p.nodes,p.returns,p.events,state["revision"])
        return w
