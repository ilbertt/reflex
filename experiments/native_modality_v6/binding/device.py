"""Authorized numeric event, handler and exact condition-operand capabilities over the v5 device."""
import random
from experiments.native_modality_v3.binding.runtime import Field, expose
from experiments.native_modality_v5.event_abi import A, Op, T, OK, BAD, TYPE, HANDLE, STALE, DENIED, CONFLICT

DISCOVER_BINDINGS, BIND, ADD_LITERAL = 100,101,102
EVENT,HANDLER,LITERAL=1,2,3
MAX_EVENTS,MAX_HANDLERS,MAX_LITERALS=11,12,8
# Producer 1 is the study environment; producer 2 has observations but no registration grant.
PAYLOAD=(0,T.FILE,T.FILE,T.INT,T.INT,T.JOB,T.INT,T.INT)

class BindingDevice:
    def __init__(self,world,prompt,seed,*,handle_base=0):
        self.world=world; self.seed=seed; self.poisoned=False
        self.in_transaction=False;self.drafting=False
        rng=random.Random(seed ^ 0x65f312)
        self.event_ids=[handle_base+x for x in rng.sample(range(300,600),MAX_EVENTS)]
        self.handler_ids=[handle_base+x for x in rng.sample(range(700,1400),256)]
        self.literal_ids=rng.sample(range(1500,1650),MAX_LITERALS)
        self.events=[(self.event_ids[k-1],k,1,int(PAYLOAD[k]),1) for k in range(1,8)]
        for i,k in enumerate(rng.sample(range(1,8),4)):
            self.events.append((self.event_ids[7+i],k,2,int(PAYLOAD[k]),0))
        rng.shuffle(self.events)
        parsed=expose(prompt,[Field("load",0)])
        self.literals=[]
        for i,item in enumerate(parsed.values):
            # Nearby token features are language input, not a decoded program.
            from experiments.native_modality_v4.controller_codec import hash_index
            around=parsed.words[max(item.token-2,0):item.token]+parsed.words[item.token+1:item.token+3]
            self.literals.append((self.literal_ids[i],item.value,item.token,*[hash_index(t)%65521 for t in around]))
        rng.shuffle(self.literals)
    def catalog(self):
        rows=[(self.handler_ids[b[0]],*b) for b in self.world.catalog()]
        rows.sort(key=lambda r:r[0])
        return (tuple(self.events),tuple(rows),tuple(self.literals))
    def discover(self):
        return self.step((DISCOVER_BINDINGS,))
    def _refuse(self,code):
        self.poisoned=True
        return (code,)
    def step(self,p):
        if type(p) not in (tuple,list) or not p or any(type(x) is not int for x in p):return self._refuse(BAD)
        if p[0]==DISCOVER_BINDINGS and len(p)==1:
            events,handlers,literals=self.catalog()
            return (OK,*[v for group,rows in ((EVENT,events),(HANDLER,handlers),(LITERAL,literals))
                         for v in (group,len(rows),*(x for row in rows for x in (len(row),*row)))])
        if p[0]==A.TX_BEGIN:
            result=self.world.step(p)
            if result[0]==OK:self.poisoned=False;self.in_transaction=True;self.drafting=False
            return result
        if p[0]==A.TX_COMMIT and self.poisoned:
            self.world.step((int(A.TX_ABORT),));self.in_transaction=False;self.drafting=False;return (CONFLICT,)
        if p[0]==ADD_LITERAL:
            if len(p)!=2:return self._refuse(BAD)
            lit=next((x for x in self.literals if x[0]==p[1]),None)
            if lit is None:return self._refuse(HANDLE)
            return self.world.step((int(A.ADD),int(Op.CONST),lit[1]))
        if p[0]==BIND:
            if len(p) not in (4,8):return self._refuse(BAD)
            ev=next((x for x in self.events if x[0]==p[1]),None)
            if ev is None:return self._refuse(HANDLE)
            if not ev[4]:return self._refuse(DENIED)
            obj=next((x for x in self.catalog()[1] if x[0]==p[2]),None)
            if obj is None:return self._refuse(HANDLE)
            if obj[2]!=p[3]:return self._refuse(STALE)
            if (obj[3],obj[4])!=(T.EVENT,T.VOID):return self._refuse(TYPE)
            if len(p)==8:
                # The caller selects the condition, handler, version, fresh wrapper address
                # and event. Only an explicit outer transaction may install the compound bind.
                if not self.in_transaction or self.drafting:return self._refuse(CONFLICT)
                pred=next((x for x in self.catalog()[1] if x[0]==p[4]),None)
                if pred is None:return self._refuse(HANDLE)
                if pred[2]!=p[5]:return self._refuse(STALE)
                if (pred[3],pred[4])!=(T.EVENT,T.BOOL):return self._refuse(TYPE)
                if p[7]!=0:return self._refuse(STALE)
                operations=((A.BEGIN,T.EVENT,T.VOID),(A.ADD,Op.CALL,pred[1],0),
                            (A.ADD,Op.CALL_IF,1,obj[1],0),(A.SAVE,p[6],0),
                            (A.REGISTER,ev[1],p[6],1))
                for op in operations:
                    rc=self.world.step(tuple(map(int,op)))
                    if rc[0]!=OK:return self._refuse(rc[0])
                return (OK,p[6],1)
            return self.world.step((int(A.REGISTER),ev[1],obj[1],p[3]))
        rc=self.world.step(p)
        if rc[0]==OK:
            if p[0]==A.BEGIN:self.drafting=True
            if p[0] in (A.ABORT,A.SAVE):self.drafting=False
            if p[0] in (A.TX_COMMIT,A.TX_ABORT):self.in_transaction=False;self.drafting=False
        return rc

def unpack(receipt):
    if not receipt or receipt[0]!=0:raise ValueError("unsuccessful catalog discovery")
    rows=[];i=1
    for group in (EVENT,HANDLER,LITERAL):
        if receipt[i]!=group:raise ValueError("catalog kind mismatch")
        n=receipt[i+1];i+=2;part=[]
        for _ in range(n):
            size=receipt[i];i+=1;part.append(tuple(receipt[i:i+size]));i+=size
        rows.append(part)
    if i!=len(receipt):raise ValueError("trailing catalog fields")
    return rows
