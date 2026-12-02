"""Numerical, request-scoped references to exact integer objects and arena fields."""
from copy import copy
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import re
import secrets
import struct
import sys
from threading import Lock

ABI = Path(__file__).resolve().parents[2] / "native_computational_abi"
sys.path.insert(0, str(ABI))
from kernel import Op

class Action(IntEnum):
    SET = 1800
    ADD = 1801
    SUB = 1802

DECLINE, COMMIT = 1803, 1804
FIELD, INTEGER = 2000, 3000
MAX_FIELDS, MAX_VALUES = 16, 8
WORD = re.compile(r"[+-]?(?:0[xX][\da-fA-F]+|[0-9]+(?:\.[0-9]+)?)(?:[a-zA-Z_]\w*)?|[a-zA-Z_]\w*|[^\s]")
NUMBER = re.compile(r"[+-]?(?:[0-9]+|0[xX][0-9a-fA-F]+)")

@dataclass(frozen=True)
class Field:
    name: str
    offset: int
    bits: int = 32
    signed: bool = False

    def __post_init__(self):
        if (not re.fullmatch(r"[a-zA-Z_]\w*", self.name) or type(self.bits) is not int
            or self.bits not in (8,16,32,64) or type(self.offset) is not int
            or type(self.signed) is not bool or not 0 <= self.offset <= 65536-self.width
            or self.offset % self.width):
            raise ValueError("invalid field name, width, offset or signedness")

    @property
    def width(self):
        return self.bits // 8

    def pack(self, value):
        try:
            return value.to_bytes(self.width,"little",signed=self.signed)
        except OverflowError as exc:
            raise ValueError("result outside field range") from exc

@dataclass(frozen=True)
class IntegerObject:
    value: int
    signed: bool
    bits: int
    token: int

@dataclass(frozen=True)
class Input:
    words: tuple
    values: tuple
    mentions: tuple  # (token position, schema slot), all explicit mentions, including distractors

def expose(request, fields):
    if not isinstance(request,str) or not 0 < len(request) <= 1024:
        raise ValueError("invalid request length")
    if re.search(r"(?<![a-zA-Z0-9_])\.[0-9]|[0-9][,_][0-9]{3}(?![0-9])|0[xX][0-9a-fA-F]+\.[0-9]", request):
        raise ValueError("unsupported numerical literal")
    if not 1 <= len(fields) <= MAX_FIELDS:
        raise ValueError("invalid field count")
    names = {field.name.casefold():i for i,field in enumerate(fields)}
    ordered = sorted(fields,key=lambda f:f.offset)
    if len(names)!=len(fields) or any(a.offset+a.width>b.offset for a,b in zip(ordered,ordered[1:])):
        raise ValueError("overlapping or duplicate schema fields")
    words, values, mentions = [], [], []
    for match in WORD.finditer(request):
        token = match.group().casefold()
        pos = len(words)
        if NUMBER.fullmatch(token):
            value = int(token,16 if "x" in token else 10)
            signed = token.startswith(("+","-"))
            if not (-(1<<63) <= value < ((1<<63) if signed else (1<<64))):
                raise ValueError("integer exceeds request type")
            values.append(IntegerObject(value,signed,64,pos))
            words.append("<integer>")
        elif re.match(r"[+-]?[0-9]",token):
            raise ValueError("unsupported numerical literal")
        elif token in names:
            mentions.append((pos,names[token]))
            words.append("<field>")
        else:
            words.append(token)
    if len(values)>MAX_VALUES or not 0<len(words)<=128:
        raise ValueError("request exceeds input quota")
    return Input(tuple(words),tuple(values),tuple(mentions))

def read_span(session, offset, count, version):
    return session.request(Op.READ,struct.pack("<HII",1,offset,count),version).body

class RequestScope:
    def __init__(self,session,request,fields):
        self.session = session
        # Session.resume/open can retarget its ticket. All operations on this scope
        # retain the capability that supplied its original observation.
        self._pinned = copy(session)
        self._lock = Lock()
        self._active = True
        self.fields = tuple(fields)
        self.input = expose(request,self.fields)
        self.values = self.input.values
        snapshot = self._pinned.request(Op.OBSERVE)
        self.program,self.version = snapshot.program,snapshot.version
        self.nonce = secrets.token_bytes(16)
        self.observed = tuple(int.from_bytes(read_span(self._pinned,f.offset,f.width,self.version),
                                             "little",signed=f.signed) for f in self.fields)

    def close(self):
        with self._lock:
            self._active = False

    def _consume(self):
        with self._lock:
            if not self._active:
                raise ValueError("expired request scope")
            self._active = False

@dataclass(frozen=True)
class Packet:
    nonce: bytes
    words: tuple

def apply(session,scope,packet):
    receipt = dict(ok=False,applied=False,status="refused",program=scope.program,
                   expected_version=scope.version,words=[],before=list(scope.observed))
    try:
        if not isinstance(packet,Packet) or not isinstance(packet.words,tuple) or len(packet.words)>3*MAX_VALUES+1:
            raise ValueError("invalid packet")
        if any(isinstance(w,bool) or not isinstance(w,int) for w in packet.words):
            raise ValueError("expected numerical action IDs")
        receipt["words"] = list(packet.words)
        if session is not scope.session or type(packet.nonce) is not bytes or not secrets.compare_digest(packet.nonce,scope.nonce):
            raise ValueError("expired or foreign request handles")
        scope._consume()
        current = session.request(Op.OBSERVE)
        if current.program!=scope.program or current.version!=scope.version:
            raise ValueError("stale application or version")
        words = packet.words
        if words==(DECLINE,COMMIT):
            return receipt | dict(ok=True,status="declined",version=scope.version,after=list(scope.observed))
        if not (4<=len(words)<=3*MAX_VALUES+1 and len(words)%3==1 and words[-1]==COMMIT):
            raise ValueError("invalid transaction length or commit")
        changes = {}
        after = list(scope.observed)
        for i in range(0,len(words)-1,3):
            op, dest, handle = words[i:i+3]
            slot, index = dest-FIELD, handle-INTEGER
            if op not in (Action.SET,Action.ADD,Action.SUB):
                raise ValueError("unknown numerical operation")
            if not 0<=slot<len(scope.fields) or not 0<=index<len(scope.values):
                raise ValueError("unknown handle or mismatched object type")
            if slot in changes:
                raise ValueError("duplicate destination")
            operand = scope.values[index].value
            result = operand if op==Action.SET else scope.observed[slot] + (operand if op==Action.ADD else -operand)
            field = scope.fields[slot]
            changes[slot] = field.pack(result)
            after[slot] = result
        lo = min(scope.fields[i].offset for i in changes)
        hi = max(scope.fields[i].offset+len(payload) for i,payload in changes.items())
        image = bytearray(read_span(scope._pinned,lo,hi-lo,scope.version))
        for slot,payload in changes.items():
            pos = scope.fields[slot].offset-lo
            image[pos:pos+len(payload)] = payload
        # The existing kernel checks the revision and the full contiguous write grant
        # inside one SQLite transaction. Bytes between named fields retain their value.
        reply = scope._pinned.request(Op.WRITE,struct.pack("<HI",1,lo)+image,scope.version)
        receipt.update(ok=True,applied=True,status="written",version=reply.version,after=after)
    except ValueError as exc:
        receipt["error"]=str(exc)
    return receipt
