"""Independent state-transition and framebuffer oracle for the workbench corpus."""
import random
import struct
try:
    from . import paths
except ImportError:
    import paths
from frame import PIXEL_BYTES, run_frame

MASK = (1<<32)-1


def word(buf, offset):
    return struct.unpack_from("<I",buf,offset)[0]


def put(buf, offset, value):
    struct.pack_into("<I",buf,offset,value & MASK)


def transition(spec, state, pixels, keys):
    """Derive expected output solely from the application contract and event."""
    a,b,index = struct.unpack_from("<III",state)
    law = spec["law"]
    if spec["category"]=="calculator":
        result = {"sum":a+b,"product":a*b,"difference":a-b,"union":a|b,
                  "mean":((a+b)&MASK)//2,"double_sum":a*2+b}[law]
        put(state,spec["dst"],result)
        put(pixels,spec["x"]*4,result)
    elif spec["category"]=="drawing":
        if keys & spec["mask"]:
            pixel=4*index
            old=word(pixels,pixel)
            shade={"paint":a,"toggle":old^a,"highlight":old|a,"stencil":old&a,"subtract":old-a}[law]
            put(pixels,pixel,shade)
    elif spec["category"]=="files":
        first,n=spec["base"],spec["n"]
        offset=first+8*(index % n)
        if keys & 16:
            put(state,offset,a)
            put(state,offset+4,b)
        elif keys & spec["mask"]:
            if law=="rename": put(state,offset,a)
            elif law=="erase": state[offset:offset+8]=bytes(8)
            elif law=="exchange":
                title,contents=struct.unpack_from("<II",state,offset)
                struct.pack_into("<II",state,offset,contents,title)
            else: raise ValueError(f"unknown file operation {law}")
        put(state,32,word(state,offset+4))
        for i in range(n):
            put(pixels,i*4,word(state,first+i*8))
    else: raise ValueError(spec["category"])


def verify(row, code, *, hidden=True, seed=None):
    rng=random.Random((0x8e51 if hidden else 0x4131) if seed is None else seed)
    count=0
    try:
        for trial in range(2 if hidden else 1):
            state=bytearray(rng.randbytes(65536))
            pixels=bytearray(rng.randbytes(PIXEL_BYTES))
            observed,visible,stack=bytearray(state),bytes(pixels),None
            indices=[0,159,19199,1,1,1,159,0,rng.randrange(19200),rng.randrange(19200),1,0]
            for i,(index,keys) in enumerate(zip(indices,[16,31,16,16,0,1,2,4,8,31,2,0])):
                a=(0xffffffff if i==0 else rng.getrandbits(32))
                b=(2 if i==0 else rng.getrandbits(32))
                for buf in (state,observed):struct.pack_into("<III",buf,0,a,b,index)
                transition(row["oracle"],state,pixels,keys)
                frame=run_frame(code,bytes(observed),25*i,keys,visible,stack=stack,
                                fuel=100_000,timeout_us=150_000)
                count+=1
                if frame.status or frame.state!=state or frame.pixels!=pixels:
                    return dict(functional_pass=False,functional=False,frames=count,
                                error="state, pixels or frame status differs")
                observed,visible,stack=bytearray(frame.state),frame.pixels,frame.stack
    except ValueError as exc:
        return dict(functional_pass=False,functional=False,frames=count,error=str(exc))
    return dict(functional_pass=True,functional=True,frames=count,error=None)
