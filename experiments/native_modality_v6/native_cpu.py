"""Compile one validated score object to an import-free, straight-line WebAssembly binary."""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time

from .schedule_abi import PolicyDevice, Op

def leb(n,signed=False):
    if n<0 and not signed:raise ValueError(n)
    out=bytearray()
    while True:
        byte=n&127;n>>=7
        done=(n==0 and (not signed or not byte&64)) or (signed and n==-1 and byte&64)
        out.append(byte if done else byte|128)
        if done:return bytes(out)

def section(tag,body):return bytes([tag])+leb(len(body))+body

def compile_score(p):
    # Nine i64 observations, three i64 results. Empty import set, no linear memory,
    # no table, no control flow, one bounded local per validated SSA node.
    sig=b"\x60"+leb(9)+b"\x7e"*9+b"\x03\x7e\x7e\x7e"
    body=bytearray(b"\x01"+leb(len(p.nodes))+b"\x7e")
    def get(i):return b"\x20"+leb(i)
    def set_(i):return b"\x21"+leb(i)
    def const(n):return b"\x42"+leb(n,True)
    def node(i):return get(8+i)
    def truth64():return b"\xad"    # i64.extend_i32_u
    def truth32():return b"\x50\x45"   # i64.eqz, i32.eqz
    for j,(op,*a) in enumerate(p.nodes):
        idx=9+j
        if op==Op.CONST:expression=const(a[0])
        elif op==Op.FIELD:expression=get(a[0]-1)
        elif op in (Op.EQ,Op.LT,Op.LE):
            expression=node(a[0])+node(a[1])+bytes([{Op.EQ:0x51,Op.LT:0x53,Op.LE:0x57}[op]])+truth64()
        elif op in (Op.AND,Op.OR):
            expression=node(a[0])+node(a[1])+bytes([0x83 if op==Op.AND else 0x84])
        elif op==Op.NOT:expression=node(a[0])+b"\x50"+truth64()
        elif op==Op.SELECT:expression=node(a[1])+node(a[2])+node(a[0])+truth32()+b"\x1b"
        elif op==Op.ADD:
            # Inputs are i32-range signed values; intermediate i64 cannot overflow.
            hi,lo=(1<<31)-1,-(1<<31)
            expression=(node(a[0])+node(a[1])+b"\x7c"+set_(idx)+const(hi)+get(idx)+get(idx)+const(hi)+b"\x55\x1b"+set_(idx)
                        +const(lo)+get(idx)+get(idx)+const(lo)+b"\x53\x1b")
        else:raise ValueError("unsupported operation")
        body.extend(expression+set_(idx))
    for ref in p.returns:
        body.extend(node(ref)+const(0)+b"\x41\x00")
        for kind in p.events:body.extend(get(8)+const(kind)+b"\x51\x72")
        body.append(0x1b)
    body.append(0x0b)
    return (b"\0asm\x01\0\0\0"+section(1,b"\x01"+sig)+section(3,b"\x01\x00")+
            section(7,b"\x01\x05score\x00\x00")+section(10,b"\x01"+leb(len(body))+body))

def permissions(module):
    from wasmtime import _bindings as api
    start=ctypes.c_void_p();end=ctypes.c_void_p()
    api.wasmtime_module_image_range(module.ptr(),ctypes.byref(start),ctypes.byref(end))
    low,high=start.value,end.value
    if not low or high<=low:raise ValueError("invalid native image extent")
    regions=[]
    if sys.platform=="linux":
        for line in Path("/proc/self/maps").read_text().splitlines():
            span,perms,*_=line.split()
            a,b=(int(v,16) for v in span.split("-"))
            if b>low and a<high:regions.append((max(low,a),min(high,b),perms[:3]))
    elif sys.platform=="darwin":
        lib=ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        u32,u64=ctypes.c_uint32,ctypes.c_uint64
        task=u32.in_dll(lib,"mach_task_self_").value
        a=u64(low)
        while a.value<high:
            size=u64();info=(ctypes.c_int32*16)();count=u32(16);port=u32()
            rc=lib.mach_vm_region(task,ctypes.byref(a),ctypes.byref(size),9,info,ctypes.byref(count),ctypes.byref(port))
            if rc or not size.value:raise ValueError("Mach VM protection query failed")
            if port.value:lib.mach_port_deallocate(task,port)
            perms="".join(ch if info[0]&bit else "-" for ch,bit in zip("rwx",(1,2,4)))
            regions.append((max(a.value,low),min(a.value+size.value,high),perms))
            a.value+=size.value
    else:raise NotImplementedError(sys.platform)
    if sum(b-a for a,b,_ in regions)!=high-low:raise ValueError("incomplete native image inspection")
    ps={p for _,_,p in regions}
    if not any("x" in p for p in ps) or any("w" in p and "x" in p for p in ps):
        raise ValueError("native code permissions not established")
    return [dict(bytes=b-a,protection=p) for a,b,p in regions]

def child():
    import wasmtime
    blob=sys.stdin.buffer.read(16385);world=PolicyDevice.load(blob)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(5,6))
    if os.getuid()==0:
        os.setgroups([]);os.setgid(65534);os.setuid(65534)
    if not world.program.revision:raise ValueError("no installed policy")
    binary=compile_score(world.program);cfg=wasmtime.Config();cfg.strategy="cranelift";cfg.consume_fuel=True
    engine=wasmtime.Engine(cfg)
    tic=time.perf_counter_ns();mod=wasmtime.Module(engine,binary);compile_ns=time.perf_counter_ns()-tic
    if mod.imports or len(mod.exports)!=1:raise ValueError("unexpected module interface")
    pages=permissions(mod);s=wasmtime.Store(engine);s.set_fuel(2_000_000)
    evaluate=wasmtime.Instance(s,mod,[]).exports(s)["score"]
    rng=random.Random(606)
    tests=[[rng.randrange(1,5),rng.randrange(8),rng.randrange(16),rng.randrange(3),rng.randrange(24),
            rng.randrange(32),rng.randrange(500),rng.randrange(2),rng.randrange(1,8)] for _ in range(512)]
    native=[];tic=time.perf_counter_ns()
    for fields in tests:native.append(tuple(evaluate(s,*fields)))
    elapsed=time.perf_counter_ns()-tic
    expected=[tuple(map(int,world.decide(fields))) for fields in tests]
    if native!=expected:raise AssertionError("native decisions differ")
    return dict(platform=sys.platform,arch=platform.machine(),wasmtime=importlib.metadata.version("wasmtime"),backend="Cranelift",
                source_image_sha256=hashlib.sha256(blob).hexdigest(),binary_module_sha256=hashlib.sha256(binary).hexdigest(),
                imported_host_functions=0,linear_memories=0,guest_tables=0,privileged_executor=os.getuid()==0,
                mappings=pages,comparisons=len(tests),unique_outputs=len(set(native)),fuel_remaining=s.get_fuel(),
                compile_ns=compile_ns,calls_and_host_boundary_ns=elapsed,
                result_sha256=hashlib.sha256(bytes(x&255 for row in native for x in row)).hexdigest())

def run(image,python=sys.executable):
    p=subprocess.run([python,"-m","experiments.native_modality_v6.native_cpu","--child"],
                     input=image,capture_output=True,timeout=12,check=False)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors="replace")[-2000:])
    return json.loads(p.stdout)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--child",action="store_true");p.add_argument("--image",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.child:print(json.dumps(child()))
    else:
        d=run(a.image.read_bytes());a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
        print(d["arch"],d["comparisons"],d["mappings"])
