"""Compositional practice programs with a separate behavioral specification."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import struct
import sys

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1] / "native_modality_v1"
sys.path.insert(0,str(V1))
from native_path import link, wire
from convert import convert
from frame import PIXEL_BYTES, run_frame
from reference import assemble

MASK = 0xffffffff
BINARY = {
    "sum":("add","the sum of {x} and {y}"),
    "difference":("sub","{x} minus {y}"),
    "product":("imul","the product of {x} and {y}"),
    "intersection":("and","the bitwise intersection of {x} and {y}"),
    "union":("or","the bitwise union of {x} and {y}"),
    "exclusive":("xor","the bitwise exclusive-or of {x} and {y}"),
}
UNARY = {
    "negate":("neg eax","the two's complement of {x}"),
    "invert":("not eax","the bitwise complement of {x}"),
    "eighth":("shr eax,3","{x} shifted right three bits with zero fill"),
    "triple":("imul eax,3","three times {x}"),
}
COMPARE = {
    "below":("jae","strictly below","unsigned"),
    "above":("jbe","strictly above","unsigned"),
    "less":("jge","strictly less than","signed"),
    "greater":("jle","strictly greater than","signed"),
    "equal":("jne","equal to","unsigned"),
    "different":("je","different from","unsigned"),
}
MODE = {
    "increase":("jbe","the new sample exceeds the previous one as an unsigned word"),
    "decrease":("jae","the new sample is below the previous one as an unsigned word"),
    "repeat":("jne","the new sample equals the previous one"),
    "change":("je","the new sample differs from the previous one"),
}
CONTRACT = (" A and B are unsigned 32-bit words at arena byte offsets 0 and 4. "
            "All results wrap to 32 bits. Present each frame and preserve every other pixel and arena byte.")


def binary_text(op,x,y):
    return BINARY[op][1].format(x=x,y=y)


def build_task(family, first, second, prompt, lines):
    return dict(id=f"practice.{family}.{first}.{second}",family=f"practice_{family}",
                split="train",template=f"practice.{family}.{first}.{second}",template_group="practice."+family,
                prompt=prompt+CONTRACT,oracle=dict(family=family,first=first,second=second),
                assembly="\n".join(["mov rbp,0x10100000",*lines,"xor eax,eax","jmp exit"])+"\n")


def designs():
    for op,(ins,_) in BINARY.items():
        for unary,(transform,description) in UNARY.items():
            y=description.format(x="that value")
            yield build_task("channels",op,unary,
                f"Give me a two-channel inspection display. Compute {binary_text(op,'A','B')}. "
                f"Show the result at pixel (0,0) and {y} at (1,0).",
                ["mov eax,[rbp]",f"{ins} eax,[rbp+4]","mov [r15],eax",transform,"mov [r15+4],eax"])
            y=description.format(x="A")
            yield build_task("accumulate",op,unary,
                f"Make an accumulator controlled by the Action key (bit 16). The running word lives at arena byte 16. "
                f"While Action is held, take a sample equal to {y}. Replace the running word with "
                f"{binary_text(op,'its previous value','the sample')}. While released, retain the running word. "
                "Display the running word at pixel (0,0) and the raw input A at (1,0).",
                ["mov edx,[rbp+16]","test r13d,16","je show","mov eax,[rbp]",transform,
                 f"{ins} edx,eax","mov [rbp+16],edx","show:","mov [r15],edx",
                 "mov eax,[rbp]","mov [r15+4],eax"])
        for mode,(skip,when) in MODE.items():
            yield build_task("sample_change",op,mode,
                "Build a change-triggered sampler. A is the new sample. Read the previous sample from arena byte 20 "
                f"and the running value from byte 16. When {when}, update the running value to "
                f"{binary_text(op,'the running value','B')}. Otherwise keep it. Always save A as the previous sample. "
                "Display the running value and the previous sample from before the update at pixels (0,0) and (1,0).",
                ["mov eax,[rbp]","mov ecx,[rbp+20]","mov edx,[rbp+16]","cmp eax,ecx",f"{skip} store",
                 f"{ins} edx,[rbp+4]","mov [rbp+16],edx","store:","mov [rbp+20],eax",
                 "mov [r15],edx","mov [r15+4],ecx"])
    for comparison,(skip,relation,signedness) in COMPARE.items():
        for unary,(transform,description) in UNARY.items():
            yield build_task("compare",comparison,unary,
                f"Show a comparison and its selected value side by side. Interpret A and B as {signedness} for "
                f"the comparison. If A is {relation} B, set pixel (0,0) to 1 and pixel (1,0) to "
                f"{description.format(x='A')}. Otherwise set pixel (0,0) to 0 and pixel (1,0) to B.",
                ["mov eax,[rbp]","cmp eax,[rbp+4]",f"{skip} other",transform,
                 "mov ecx,1","jmp draw","other:","mov eax,[rbp+4]","xor ecx,ecx","draw:",
                 "mov [r15],ecx","mov [r15+4],eax"])


def binary(op,x,y):
    return {"sum":x+y,"difference":x-y,"product":x*y,"intersection":x&y,"union":x|y,"exclusive":x^y}[op]&MASK


def unary(name,x):
    return {"negate":-x,"invert":~x,"eighth":x>>3,"triple":3*x}[name]&MASK


def signed(x):
    return x-(1<<32) if x>>31 else x


def expected(spec,a,b,running,previous,keys):
    """Return successive running/previous words and both observable pixels."""
    family,first,second=spec["family"],spec["first"],spec["second"]
    if family=="channels":
        value=binary(first,a,b)
        return running,previous,value,unary(second,value)
    if family=="accumulate":
        if keys&16:
            running=binary(first,running,unary(second,a))
        return running,previous,running,a
    if family=="sample_change":
        take={"increase":a>previous,"decrease":a<previous,"repeat":a==previous,"change":a!=previous}[second]
        if take:
            running=binary(first,running,b)
        return running,a,running,previous
    if family=="compare":
        take={"below":a<b,"above":a>b,"less":signed(a)<signed(b),"greater":signed(a)>signed(b),
              "equal":a==b,"different":a!=b}[first]
        return running,previous,int(take),unary(second,a) if take else b
    raise ValueError(f"unknown practice family {family}")


def tape(seed):
    rng=random.Random(seed)
    a,b=rng.getrandbits(32),rng.getrandbits(32)
    # Nondegenerate words first, before an all-zero/all-one input can saturate
    # multiplication and bitwise accumulation to an indistinguishable fixed point.
    prefix=[(0x4643c1d9,0x3589a2c5,16),(0x6719b421,0x2146a13d,16),
            (0x6719b421,0x5c4822e9,0),(0x51325523,0x539680b1,16)]
    return prefix+[(0,0,0),(MASK,3,16),(MASK,0x80000000,16),(3,MASK,0),(0x80000000,3,16),
            (0x7fffffff,0x7fffffff,16),(a,b,0),(a,b,31),(b,a,16)]


def verify(row,code,seed=392621):
    rng=random.Random(seed)
    arena=bytearray(rng.randbytes(65536))
    pixels=bytearray(rng.randbytes(PIXEL_BYTES))
    state=bytes(arena)
    frame_pixels=bytes(pixels)
    signature=hashlib.sha256()
    running,previous=struct.unpack_from("<II",state,16)
    frames=0
    try:
        for a,b,keys in tape(seed):
            struct.pack_into("<II",arena,0,a,b)
            writable=bytearray(state)
            struct.pack_into("<II",writable,0,a,b)
            running,previous,x,y=expected(row["oracle"],a,b,running,previous,keys)
            struct.pack_into("<II",arena,16,running,previous)
            struct.pack_into("<II",pixels,0,x,y)
            frame=run_frame(code,bytes(writable),rng.getrandbits(32),keys,frame_pixels,
                            fuel=4000,timeout_us=150000)
            frames+=1
            if frame.status or frame.state!=arena or frame.pixels!=pixels:
                return {"functional_pass":False,"frames":frames}
            signature.update(struct.pack("<IIII",running,previous,x,y))
            state,frame_pixels=frame.state,frame.pixels
    except ValueError:
        return {"functional_pass":False,"frames":frames}
    return {"functional_pass":True,"frames":frames,"behavior_sha256":signature.hexdigest()}


def build(out):
    if not out.is_dir():
        out.mkdir(parents=True)
    rows=[]
    for row in designs():
        symbols=wire.symbols(convert(row["assembly"]))
        machine=link(symbols)
        upstream=assemble(row["assembly"])
        native_check=verify(row,machine)
        asm_check=verify(row,upstream)
        if (not native_check["functional_pass"] or native_check!=asm_check or
                verify(row,bytes.fromhex("31c0cd80"))["functional_pass"]):
            raise RuntimeError(f"failed functional controls for {row['id']}: {native_check}, {asm_check}")
        row.update(native=symbols,code_hex=machine.hex(),upstream_code_hex=upstream.hex(),
                   code_sha256=hashlib.sha256(machine).hexdigest(),
                   source_sha256=hashlib.sha256(row["assembly"].encode()).hexdigest(),
                   behavior_sha256=native_check["behavior_sha256"],verification={"original":asm_check,"abi":native_check},
                   provenance="Reflex v2 deterministic train-only practice")
        rows.append(row)
    for field in ("prompt","id","code_sha256","behavior_sha256"):
        if len({r[field] for r in rows})!=len(rows):
            groups={}
            for record in rows:
                groups.setdefault(record[field],[]).append(record["id"])
            raise RuntimeError(f"duplicate practice {field}: {[v for v in groups.values() if len(v)>1]}")
    path=out/"practice.jsonl"
    path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    stats=dict(rows=len(rows),families=Counter(r["family"] for r in rows),
               unique_machine_images=len(rows),unique_finite_behavior_signatures=len(rows),
               verified_frames_per_encoder=sum(r["verification"]["abi"]["frames"] for r in rows),
               blank_control_false_positives=0,dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               groups=sorted({r["template_group"] for r in rows}),split="train")
    (out/"audit.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    build(parser.parse_args().out)
