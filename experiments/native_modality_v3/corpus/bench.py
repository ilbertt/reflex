"""Independent Python state transitions; full arena/frame comparisons on bounded guest execution."""
from pathlib import Path
import random
import struct
import sys

ABI=Path(__file__).resolve().parents[2]/"native_computational_abi"
sys.path.insert(0,str(ABI))
from frame import PIXEL_BYTES, run_frame

MASK=0xffffffff

def word(buf,off): return struct.unpack_from("<I",buf,off)[0]
def store(buf,off,x): struct.pack_into("<I",buf,off,x & MASK)

def specification(row,state,pixels,tick,keys):
    s=row["oracle"]
    method=s["method"]
    a,b=struct.unpack_from("<II",state)
    x={"A":a,"B":b,"keys":keys,"tick":tick}.get(s.get("src"),0)
    if row["family"]=="delay_display":
        old=word(state,s["off"])
        v={"delta":x-old,"plus":x+old,"changed":x^old,"novel":x&~old,"union":x|old,
           "weighted":x+2*old,"shared":x&old,"distance":abs(x-old)}[method]
        store(pixels,0,v);store(pixels,4,old);store(state,s["off"],x)
    elif method in ("union_above","difference_below"):
        count=total=0
        for i in range(s["n"]):
            sample=word(state,32+i*4)
            if method=="union_above" and sample>x:
                total|=sample;count+=1
            if method=="difference_below" and sample<x:
                total-=sample;count+=1
            store(pixels,640+i*4,total)
        store(state,16,total);store(state,20,count);store(pixels,0,count)
    elif row["family"]=="raster_filter":
        for i in range(s["n"]):
            value=word(state,32+i*4)
            y={"subtract":value-x,"toggle":value^x,"intersect":value&x,"offset":value+x,
               "mask_out":value&~x,"multiply":value*x,"clip":min(value,x)}[method]
            store(pixels,640+i*4,y)
    elif row["family"]=="event_bank":
        off=32+4*(x%4);value=word(state,off)
        if keys&s["key"]:
            value={"counter":value+1,"down":value-1,"mix":value^a,"scale":a*value,
                   "install":a,"remember_bits":value|a,"keep_bits":value&a,
                   "rise_delta":value+a-word(state,16)}[method]
            store(state,off,value)
        store(pixels,0,value)
        if method=="rise_delta": store(state,16,a)
    elif row["family"]=="hysteresis_alarm":
        sample=x%256
        alarm=int(sample>=s["high"]) if sample<s["low"] or sample>=s["high"] else word(state,16)%2
        store(state,16,alarm);store(pixels,0,alarm)
    elif row["family"]=="bit_histogram":
        bins=[0]*4
        for i in range(s["n"]): bins[(word(state,32+4*i)>>s["shift"])%4]+=1
        for i,v in enumerate(bins):
            store(state,64+4*i,v);store(pixels,4*i,v)
    elif row["family"]=="repeat_streak":
        sample=x%256
        count=word(state,20)+1 if sample==word(state,16)%256 else 0
        store(state,16,sample);store(state,20,count);store(pixels,0,count)
    else:
        raise ValueError(f"unknown law {s}")

def tapes(hidden,seed):
    rng=random.Random((926141 if hidden else 65203) if seed is None else seed)
    for j in range(2 if hidden else 1):
        state=bytearray(rng.randbytes(65536));pixels=bytearray(rng.randbytes(PIXEL_BYTES))
        # Include extrema in the scanned memory so both comparisons execute.
        for i,value in enumerate((0,MASK,1,7,17,29,53,97)):
            store(state,32+i*4,value if j==0 else rng.getrandbits(32))
        inputs=[]
        key_masks=(0,8,8,16,1,31,2,0,17,9,24,16)
        levels=(0,47,48,191,192,255,90,90,7,7,250,127)
        # Each channel visits hard boundaries and repeats. Inject higher bits independently.
        for i,key in enumerate(key_masks):
            a=levels[(i+j)%12]|(rng.getrandbits(24)<<8)
            b=levels[(i+3+j)%12]|(rng.getrandbits(24)<<8)
            tick=levels[(i+6+j)%12]|(rng.getrandbits(24)<<8)
            inputs.append((a,b,tick,key))
        yield state,pixels,inputs

def verify(row,code,*,hidden=True,seed=None):
    n=0
    try:
        for state,pixels,inputs in tapes(hidden,seed):
            guest=bytes(state);rendered=bytes(pixels);stack=None
            for a,b,tick,keys in inputs:
                g=bytearray(guest)
                struct.pack_into("<II",state,0,a,b);struct.pack_into("<II",g,0,a,b)
                specification(row,state,pixels,tick,keys)
                frame=run_frame(code,bytes(g),tick,keys,rendered,stack=stack,fuel=100_000,timeout_us=150_000)
                n+=1
                if frame.status or frame.state!=state or frame.pixels!=pixels:
                    return dict(functional_pass=False,functional=False,frames=n,error="state, pixels or frame status differs")
                guest,rendered,stack=frame.state,frame.pixels,frame.stack
    except ValueError as exc:
        return dict(functional_pass=False,functional=False,frames=n,error=str(exc))
    return dict(functional_pass=True,functional=True,frames=n,error=None)
