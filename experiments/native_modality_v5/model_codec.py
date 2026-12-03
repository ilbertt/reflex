"""Numerical features for the controller, and the separate lexical control codec."""
from collections import Counter

import numpy as np
from experiments.native_modality_v4.controller_codec import request_features, numeric_features
from .event_abi import A, Op, T

WIDTH, LOW, HIGH = 8, -16, 255
PAD, STOP, EMPTY = 0, 1, 2
VOCAB = HIGH - LOW + 4
SLOTS, NODES = 32, 48
KEY, NODE, OBS = 64, 16, 32
MAX_PACKETS, MAX_PASSES = 160, 800
ARMS = ("direct", "interactive", "flat", "typed", "assembly", "progressive")
MEMORY = {"flat", "typed", "progressive"}
TYPED = {"typed", "progressive"}
FEEDBACK = MEMORY | {"interactive"}
# Operands after Op; indices classify integer references in the published device grammar.
EDGE = {
    Op.FILE_FIELD:(0,), Op.JOB_FIELD:(0,), Op.EQ:(0,1), Op.LT:(0,1), Op.LE:(0,1),
    Op.AND:(0,1), Op.NOT:(0,), Op.CALL:(1,), Op.CALL_IF:(0,2),
    Op.EACH_JOB:(0,), Op.EACH_FILE:(0,), Op.ENQUEUE:(0,2),
    Op.START_IF:(0,1), Op.DEFER_IF:(0,1,2), Op.CANCEL_IF:(0,1),
    Op.PRIORITY_IF:(0,1,2), Op.MOVE_IF:(0,1,2), Op.READ:(0,),
    Op.SAMPLE:(0,1), Op.WRITE:(0,1), Op.PEER_MAX:(0,), Op.PEER_MIN:(0,),
}
SLOT = {Op.CALL:0, Op.CALL_IF:1, Op.EACH_JOB:1, Op.EACH_FILE:1, Op.ENQUEUE:1}


def word(n):
    if not LOW <= n <= HIGH:
        raise ValueError(f"controller numerical field outside [{LOW},{HIGH}]: {n}")
    return int(n) - LOW + 3


def encode(packet):
    if not 0 < len(packet) <= WIDTH:
        raise ValueError(f"invalid controller packet: {packet}")
    return tuple(word(n) for n in packet) + (EMPTY,) * (WIDTH-len(packet))


def decode(ids):
    if ids[0] == STOP:
        return None
    packet=[]
    for n in ids:
        if n==EMPTY: break
        if n < 3: return ()
        packet.append(int(n)+LOW-3)
    return tuple(packet)


class Assembly:
    """The lexical comparator learns to spell one device command per line."""
    names = tuple(["<pad>", "<stop>", "\n"] + ["@"+a.name for a in A]
                  + ["."+op.name for op in Op] + [str(i) for i in range(LOW,HIGH+1)])
    index = {x:i for i,x in enumerate(names)}

    @classmethod
    def line(cls, packet):
        tag,*args = packet
        pieces = ["@"+A(tag).name]
        if tag==A.ADD:
            pieces.append("."+Op(args.pop(0)).name)
        pieces.extend(str(n) for n in args)
        return [cls.index[p] for p in (*pieces,"\n")]

    @classmethod
    def parse(cls, pieces):
        words=" ".join(cls.names[i] for i in pieces).split()
        if not words or not words[0].startswith("@"): raise ValueError("unknown control mnemonic")
        out=[A[words[0][1:]].value]
        for j,x in enumerate(words[1:]):
            if j==0 and out[0]==A.ADD:
                if not x.startswith("."):raise ValueError("unknown dataflow mnemonic")
                out.append(Op[x[1:]].value)
            else:out.append(int(x))
        return tuple(out)


def object_keys(catalog, typed):
    keys=np.zeros((SLOTS,KEY),np.float32)
    for row in catalog:
        slot=row[0]
        if not 1<=slot<=SLOTS:continue
        ndep=row[11];body_at=12+2*ndep
        body=row[body_at:]
        # Identity is not a feature. Operand handles in the code remain observable.
        if typed:
            keys[slot-1,:KEY//2]=numeric_features(row[1:body_at],KEY//2)
            keys[slot-1,KEY//2:]=numeric_features(body,KEY//2)
        else:
            keys[slot-1]=numeric_features(body,KEY)
    return keys


def parse_catalog(receipt):
    n=receipt[1]; pos=2; rows=[]
    for _ in range(n):
        size=receipt[pos];pos+=1
        rows.append(receipt[pos:pos+size]);pos+=size
    if pos!=len(receipt): raise ValueError("malformed numeric object reply")
    return rows


class Observed:
    def __init__(self, arm, masked=False):
        self.arm=arm; self.masked=masked
        self.response=np.zeros(OBS,np.float32)
        self.bank=np.zeros((SLOTS,KEY),np.float32)
        self.nodes=np.zeros((NODES,NODE),np.float32)
        self.length=0
        self.discovered=[]
        self.latest=()
        self.pending=[]

    def copy(self):
        return self.response.copy(),self.bank.copy(),self.nodes.copy()

    def update(self, packet, receipt):
        if self.arm in FEEDBACK and not self.masked:
            self.response=numeric_features(receipt[:48],OBS)
            self.response[:8]=0
            if receipt and 0<=receipt[0]<8:self.response[receipt[0]]=1
        if not receipt or receipt[0]!=0 or not packet:return
        action=packet[0]
        if action==A.DISCOVER and self.arm in MEMORY:
            self.discovered=parse_catalog(receipt)
            self.bank=object_keys(self.discovered,self.arm in TYPED)
        if self.arm not in TYPED:return
        if action==A.BEGIN and len(packet)==3:
            self.nodes.fill(0); self.nodes[0]=numeric_features([0,packet[1]],NODE)
            self.length=1; self.pending=[]
        elif action==A.ADD and len(receipt)>=2 and 0<receipt[1]<NODES:
            idx=receipt[1]
            self.nodes[idx]=numeric_features(packet[1:],NODE)
            self.length=idx+1; self.pending.append(tuple(packet[1:]))
        elif action in (A.SAVE,A.ABORT,A.TX_ABORT):
            self.nodes.fill(0); self.length=0


def plan(packets):
    installed={p[1] for p in packets if p[0]==A.REGISTER and len(p)>1}
    saves=sum(p[0]==A.SAVE for p in packets)
    return [min(8,saves),*[int(i in installed) for i in range(1,8)]]


def align_oracle(packet, reference, occurrences, condition):
    """Diagnostic: only replace operands of an already emitted matching operation."""
    if len(packet)<2 or packet[0]!=A.ADD:return packet
    op=packet[1]; number=occurrences[op]; occurrences[op]+=1
    candidates=[p for p in reference if len(p)>=2 and p[:2]==packet[:2]]
    if number>=len(candidates):return packet
    gold=candidates[number];args=list(packet)
    if condition in ("oracle_slot","oracle_both") and op in SLOT:
        field=2+SLOT[op]
        if field < min(len(gold),len(args)):args[field]=gold[field]
    if condition in ("oracle_edge","oracle_both"):
        for j in EDGE.get(op,()):
            if j+2<min(len(gold),len(args)):args[j+2]=gold[j+2]
    return tuple(args)
