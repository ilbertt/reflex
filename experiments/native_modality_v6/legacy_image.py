"""Recognize the numerical image object in the earlier learned Reflex executable."""
import gzip
import hashlib
import json
from pathlib import Path
from experiments.native_modality_v5.event_abi import A, Op, T
from .worker import SAMPLE

def extract(packets):
    """Lower the supported v5 FILE-to-VOID image DAG; reject unsupported or unbound instructions."""
    draft=None
    for p in packets:
        if p[0]==A.BEGIN:draft=(tuple(p[1:]),[])
        elif p[0]==A.ADD and draft is not None:draft[1].append(tuple(p[1:]))
        elif p[0]==A.SAVE and draft is not None:
            signature,body=draft;draft=None
            if signature!=(T.FILE,T.VOID) or len(body)!=4:continue
            if (body[0]==(Op.READ,0) and len(body[1])==2 and body[1][0]==Op.CONST and
                    body[2]==(Op.SAMPLE,1,2) and body[3]==(Op.WRITE,0,3,9)):
                stride=body[1][1]
                if not 1<=stride<=256:raise ValueError("unrepresentable v5 stride")
                return int(stride),[list(n) for n in body]
    raise ValueError("no supported generated image object")

def image_factory(v5,phase=0):
    path=Path(v5)/"models/direct-42/records.json.gz"
    with gzip.open(path,"rt") as f:raw=json.load(f)
    demo=raw["demos"][0]
    if not demo["success"]:raise ValueError("unverified source")
    g=demo["generations"][phase];stride,body=extract(g["packets"])
    def program(width,height):return ((SAMPLE,width,height,stride),)
    receipt=dict(source="v5/direct-42/demo-0",phase=phase,request=demo["requests"][phase],body=body,
                 source_record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stride=stride,
                 emitted_packets_sha256=hashlib.sha256(json.dumps(g["packets"],separators=(",",":")).encode()).hexdigest())
    return program,receipt
