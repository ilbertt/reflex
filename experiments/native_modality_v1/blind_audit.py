"""Eight outcome-blinded app specifications, independent pixel oracles, and offline migration fixtures."""

import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

from native_path import link, wire
from frame import FrameFault, run_frame

HERE = Path(__file__).resolve().parent
MASK = 0xffffffff
# Prompt, offline reference implementation and broad difficulty stratum.
CASES = {
    "seconds": ("Give me a seconds counter. Show the number of whole seconds since tick zero as the value of the top-left pixel. Leave the other pixels alone.", """
mov eax,r12d
xor edx,edx
mov ebx,1000
div ebx
mov [r15],eax
""", "single"),
    "larger": ("Show whichever is larger, A or B, as the 32-bit value of the second pixel in the top row. Compare them as unsigned numbers. Leave the other pixels alone.", """
mov rbp,0x10100000
mov eax,[rbp]
cmp eax,[rbp+4]
jae paint
mov eax,[rbp+4]
paint:
mov [r15+4],eax
""", "single"),
    "direction_light": ("Make the top-left pixel a blue light while either Left or Down is held. Turn it black when neither is held. Leave the other pixels alone.", """
xor eax,eax
test r13d,9
jz paint
mov eax,255
paint:
mov [r15],eax
""", "single"),
    "difference": ("Put A minus B in the bottom-right pixel, with 32-bit wraparound. That should be the only pixel you change.", """
mov rbp,0x10100000
mov eax,[rbp]
sub eax,[rbp+4]
mov [r15+76796],eax
""", "single"),
    "marching_dash": ("Draw a white four-pixel dash on a black top row. Start its left tip at x=0, move it one pixel every 50 milliseconds, and wrap the dash around the right edge. Leave lower rows alone.", """
xor ecx,ecx
clear:
mov dword [r15+rcx*4],0
inc ecx
cmp ecx,160
jb clear
mov eax,r12d
xor edx,edx
mov ecx,50
div ecx
xor edx,edx
mov ecx,160
div ecx
mov ebx,4
draw:
mov dword [r15+rdx*4],0xffffff
inc edx
cmp edx,160
jb next
xor edx,edx
next:
dec ebx
jnz draw
""", "composed"),
    "two_button_counter": ("Start a counter at zero. Each frame add one for Right and subtract one for Left. Action resets it to zero even if an arrow is held. Put the running 32-bit total in the top-left pixel and leave the rest alone.", """
mov rbp,0x10100000
mov eax,[rbp+8]
test r13d,16
jz arrows
xor eax,eax
jmp paint
arrows:
test r13d,2
jz left
inc eax
left:
test r13d,1
jz paint
dec eax
paint:
mov [rbp+8],eax
mov [r15],eax
""", "composed"),
    "sample_hold": ("Start the top-left pixel at zero. Each time Action goes from up to down, copy the current value of A into that pixel. Hold the value until the next press and leave all other pixels alone.", """
mov rbp,0x10100000
mov ecx,r13d
and ecx,16
jz paint
cmp dword [rbp+12],0
jne paint
mov eax,[rbp]
mov [rbp+8],eax
paint:
mov [rbp+12],ecx
mov eax,[rbp+8]
mov [r15],eax
""", "composed"),
    "checker": ("Draw a four-by-four checkerboard in the top-left corner. Alternate red and green, starting red at the corner at time zero. Swap the colors every half second. Leave the rest of the screen alone.", """
mov eax,r12d
xor edx,edx
mov ebx,500
div ebx
mov esi,eax
mov rdi,r15
xor edx,edx
row:
xor ecx,ecx
column:
mov eax,ecx
xor eax,edx
xor eax,esi
test eax,1
jnz green
mov eax,0xff0000
jmp paint
green:
mov eax,0x00ff00
paint:
mov [rdi+rcx*4],eax
inc ecx
cmp ecx,4
jb column
add rdi,r14
inc edx
cmp edx,4
jb row
""", "composed"),
}
END = "xor eax,eax\njmp exit\n"
FROZEN_DESIGN = "d90f03c80f70216d786f1d67809abcfd779e3509359c8bb5aa079e474bb3a81a"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def design_hash():
    return digest(json.dumps(CASES, sort_keys=True, separators=(",",":")).encode())


def trials(hidden, seed):
    # Neither the oracle nor the training model consumes the reference assembly.
    rng = random.Random((0xb11d12 if hidden else 0x5173) if seed is None else seed)
    for trial in range(2):
        ticks = [0, 49, 50, 499, 500, 999, 1000, 7950, 8000, 8755]
        offset = 0 if trial == 0 else rng.randrange(3,13)*8000
        keys = [0, 1, 2, 3, 18, 16, 0, 8, 24, 4]
        args = [(rng.getrandbits(32), rng.getrandbits(32)) for _ in ticks]
        args[:4] = [(0,1), (0xffffffff,0x7fffffff), (5,5), (0x1234,0x9234)]
        if trial:
            keys[3], keys[7] = keys[7], keys[3]
        # A nonblack initial background exposes full-screen clears and missed erasures.
        background = struct.pack("<I", rng.randrange(1,1<<24)) * (160*120)
        yield background, list(zip([t+offset for t in ticks],keys,args))


def put(pixels, x, y, value):
    struct.pack_into("<I", pixels, (160*y+x)*4, value & MASK)


def expected(case, pixels, persistent, t, k, a, b):
    if case == "seconds":
        put(pixels,0,0,t//1000)
    elif case == "larger":
        put(pixels,1,0,max(a,b))
    elif case == "direction_light":
        put(pixels,0,0,255 if k & 9 else 0)
    elif case == "difference":
        put(pixels,159,119,a-b)
    elif case == "marching_dash":
        tip = t//50 % 160
        pixels[:640] = b"".join(struct.pack("<I", 0xffffff if (x-tip)%160 < 4 else 0)
                                for x in range(160))
    elif case == "two_button_counter":
        persistent[0] = 0 if k & 16 else (persistent[0]+bool(k & 2)-bool(k & 1)) & MASK
        put(pixels,0,0,persistent[0])
    elif case == "sample_hold":
        if (k & 16) and not persistent[1]:
            persistent[0] = a
        persistent[1] = bool(k & 16)
        put(pixels,0,0,persistent[0])
    elif case == "checker":
        for y in range(4):
            for x in range(4):
                put(pixels,x,y,0x00ff00 if (x+y+t//500)%2 else 0xff0000)
    else:
        raise ValueError(f"unknown blind case {case!r}")


def verify_blind(row, code, *, hidden=True, seed=None):
    case = row["oracle"]["case"]
    frames = 0
    try:
        for background, tape in trials(hidden,seed):
            state = bytes(65536)
            pixels, stack = background, None
            want = bytearray(background)
            persistent = [0,False]
            for ticks, keys, (a,b) in tape:
                # The input words can change between frames; all private scratch persists.
                data = struct.pack("<II",a,b) + state[8:]
                guest = run_frame(code,data,ticks,keys,pixels,stack=stack,fuel=100_000,timeout_us=150_000)
                frames += 1
                expected(case,want,persistent,ticks,keys,a,b)
                if guest.status or guest.pixels != want:
                    return dict(functional_pass=False,frames=frames,error="state, pixels or frame status differs")
                state,pixels,stack = guest.state,guest.pixels,guest.stack
    except FrameFault as exc:
        return dict(functional_pass=False,frames=frames,error=str(exc))
    return dict(functional_pass=True,frames=frames)


def build():
    # Offline migration and reference pipeline only. Inference uses only prompt.
    from convert import convert
    from reference import assemble
    if design_hash() != FROZEN_DESIGN:
        raise ValueError("the locked request/reference design changed")
    negative = [assemble(END), assemble("mov dword [r15],42\n"+END)]
    rows = []
    for case,(prompt,source,stratum) in CASES.items():
        src = source.strip()+"\n"+END
        words = wire.symbols(convert(src))
        original, code = assemble(src), link(words)
        row = dict(id="blind."+case,template="blind."+case,family="blind_"+stratum,
                   split="test",prompt=prompt,assembly=src,native=words,
                   oracle={"case":case},code_hex=code.hex(),upstream_code_hex=original.hex(),
                   code_sha256=digest(code),source_sha256=digest(src.encode()),
                   provenance="fresh hand-authored ABI black-box audit",design_sha256=design_hash())
        refs = {k:verify_blind(row,b) for k,b in (("original",original),("abi",code))}
        neg = [verify_blind(row,b) for b in negative]
        if not all(v["functional_pass"] for v in refs.values()) or any(v["functional_pass"] for v in neg):
            raise RuntimeError(f"fixture mismatch: {case}, {refs}, {neg}")
        row["verification"] = dict(**refs, blank_negative=neg[0], constant_pixel_negative=neg[1])
        rows.append(row)
    return rows


def overlap(rows, datasets):
    """Consult only IDs and machine digests, after the design and references are frozen."""
    known = {}
    for dataset in datasets:
        for line in dataset.read_text().splitlines():
            row = json.loads(line)
            if row.get("code_sha256"):
                known.setdefault(row["code_sha256"],[]).append((dataset.name,row["id"]))
    return {r["id"]:known.get(r["code_sha256"],[]) for r in rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"dataset/blind.jsonl")
    p.add_argument("--compare",type=Path,nargs="*",default=[])
    args = p.parse_args()
    rows = build()
    comparisons = overlap(rows,args.compare)
    for row in rows:
        row["machine_hash_overlaps"] = comparisons[row["id"]]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    print(json.dumps(dict(n=len(rows),design_sha256=design_hash(),
                          dataset_sha256=digest(args.out.read_bytes()),machine_hash_overlaps=comparisons)))
