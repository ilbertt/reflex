"""Time the trusted pinned text assembler and Rust encoder on the same x86 Linux CPU.
Only the five pinned golden sources are inputs. Output machine code is treated as data.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

from rebuild import SOURCE_SHA256

ROOT=Path(__file__).resolve().parents[1]
GOLDEN={
    'arkanoid':'e41a7407e392d1a3619e80250fab408657ed1ffa895c5b97979ca18697cf7eef',
    'flappy_bird':'65c66b5663f4de41713b3a9590db6527da6dd330c5594af0efff52e70b14d8e0',
    'falling_sand':'206a915d93b915b925ad8336c5c0ce6832b2addf0d78067bc7f591ae0fcc5f4c',
    'snake':'f0cdf50a4289313d95a3ad885a7d5f4a4fb0b17cf69d99e6de702f9a24e3314e',
    'mandelbrot':'7492fd004f32cefc805632b6ca5f36c10bdbbf0157c9ab1fab9bbbb712f1b941',
}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream_src',type=Path,help='pinned directory containing uasm.asm and constants.inc')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if platform.system()!='Linux' or platform.machine()!='x86_64' or os.geteuid()==0:
        parser.error('run as an unprivileged user on x86-64 Linux')
    src=args.upstream_src.resolve()
    rows={}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for f,expected in SOURCE_SHA256.items():
            raw=(src/f).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=expected:
                raise ValueError(f'pinned assembler digest mismatch for {f}')
            (work/f).write_bytes(raw)
        subprocess.run(['nasm','-f','elf64','-o','uasm.o','uasm.asm'],cwd=work,check=True)
        subprocess.run(['cc','-shared','-Wl,-z,noexecstack,-Bsymbolic','uasm.o','-o','uasm.so'],cwd=work,check=True)
        fn=ctypes.CDLL(str(work/'uasm.so')).uasm_assemble
        fn.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
        fn.restype=ctypes.c_int64
        for name,expected in GOLDEN.items():
            app=ROOT/'artifacts'/name
            source=(app/'source.uasm').read_bytes()
            if hashlib.sha256(source).hexdigest()!=expected:
                raise ValueError(f'not a pinned fixture: {name}')
            buf=ctypes.create_string_buffer(65536)
            text_ns=[]
            abi_ns=[]
            for _ in range(32):
                start=time.perf_counter_ns()
                n=fn(source,len(source),buf,len(buf))
                text_ns.append(time.perf_counter_ns()-start)
                if n<0 or buf.raw[:n]!=(app/'upstream.bin').read_bytes():
                    raise ValueError('native assembler disagreed with reference')
                p=subprocess.run([ROOT/'target/release/reflex-encode',app/'program.rabi',work/'output.bin'],
                                 check=True,capture_output=True,text=True)
                values={k:int(v) for k,v in (f.split('=') for f in p.stdout.split())}
                abi_ns.append(values['decode_encode_ns']+values['link_ns'])
                if (work/'output.bin').read_bytes()!=buf.raw[:n]+bytes.fromhex('0f0b'):
                    raise ValueError('linked binaries differ')
            rows[name]=dict(uasm_median_ns=statistics.median(text_ns[1:]),abi_median_ns=statistics.median(abi_ns[1:]),
                            uasm_samples_ns=text_ns[1:],abi_samples_ns=abi_ns[1:])
    args.out.write_text(json.dumps(dict(platform=platform.platform(),cpu=platform.machine(),
        backend='native pre-execution construction only',samples=31,discarded_warmups=1,apps=rows,
        scope='uasm parse+encode+link via a warm ctypes entry. Rust internal decode+encode+link in fresh CLI instances. Excludes ELF load, source conversion, file IO and subprocess startup.'),indent=2)+'\n')
if __name__=='__main__':
    main()
