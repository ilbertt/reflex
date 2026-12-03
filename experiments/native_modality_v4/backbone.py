"""Frozen assembly diagnostic on stock backbones. Generated code runs only in the frame emulator."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import time

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from native_modality_v3.corpus import bench, designs
from reference import assemble
from frame import run_frame

SYSTEM = """Produce only compact Intel x86-64 uasm for a bounded 160x120 frame device. No sections, directives, globals, calls, macros, or comments. Use labels on their own lines. mov rbp,0x10100000 gives the arena base; A and B are unsigned 32-bit words at [rbp] and [rbp+4]. r15 is the framebuffer base, r14 is the 640-byte stride, r12d is the tick and r13d is the key mask. Each pixel is a 32-bit word. Return zero in eax and jmp exit to present. Preserve every unmentioned arena byte and pixel. For example, to display A at pixel (0,0):
mov rbp,0x10100000
mov eax,[rbp]
mov [r15],eax
xor eax,eax
jmp exit"""
# Distinct frame laws with two independently authored ways of asking for each.
FRESH = [
    ("gap", "The readings are unsigned. Light the first pixel with how far A is ahead of B; if B is ahead, leave the displayed number at zero.",
     "At (0,0) store max(A-B,0) using an unsigned comparison before subtracting.", lambda a,b,p,k: max(a-b,0),
     ["mov eax,[rbp]", "cmp eax,[rbp+4]", "ja ahead", "xor eax,eax", "jmp show", "ahead:", "sub eax,[rbp+4]", "show:"]),
    ("replace", "Keep A's upper three bytes on the first pixel, but borrow the bottom byte from B.",
     "Write (A AND 0xffffff00) OR (B AND 255) at pixel zero.", lambda a,b,p,k:(a & 0xffffff00)|(b&255),
     ["mov eax,[rbp]", "and eax,0xffffff00", "mov edx,[rbp+4]", "and edx,255", "or eax,edx"]),
    ("mux", "At the top left I want B while the action button is down and A the rest of the time.",
     "Pixel (0,0) is B if bit 4 of keys is one, otherwise A.", lambda a,b,p,k:b if k&16 else a,
     ["mov eax,[rbp]", "test r13d,16", "jz show", "mov eax,[rbp+4]", "show:"]),
    ("changed", "Mark the bits that flipped from the last top-left pixel to reading A by displaying that mask there.",
     "Overwrite pixel zero with its previous 32-bit value XOR A.", lambda a,b,p,k:p^a,
     ["mov eax,[r15]", "xor eax,[rbp]"]),
    ("mid", "Show the unsigned midpoint of A and B, rounding down. It has to work even when their sum would overflow a word.",
     "Pixel zero must equal floor((A+B)/2) in mathematical unsigned arithmetic.",lambda a,b,p,k:(a+b)//2,
     ["mov eax,[rbp]", "mov edx,eax", "and edx,[rbp+4]", "xor eax,[rbp+4]", "shr eax,1", "add eax,edx"]),
    ("selectbits", "For the first pixel, take A at the positions where B has a one. Leave the other bits of that pixel alone.",
     "Set pixel zero to (A AND B) OR (old_pixel_zero AND NOT B).",lambda a,b,p,k:(a&b)|(p&~b),
     ["mov eax,[rbp+4]", "mov edx,eax", "and eax,[rbp]", "not edx", "and edx,[r15]", "or eax,edx"]),
]

def panel():
    rows = []
    for key, plain, explicit, _, body in FRESH:
        reference = "\n".join(["mov rbp,0x10100000", *body, "mov [r15],eax", "xor eax,eax", "jmp exit", ""])
        for form, prompt in (("plain",plain),("explicit",explicit)):
            rows.append(dict(id=key+"."+form, law=key, cohort="new_"+form, prompt=prompt, assembly=reference))
    prior = sorted((r for r in designs.designs() if r["split"]=="test"), key=lambda r:r["id"])
    selected = {}
    for r in prior:
        selected.setdefault((r["template"], r["cohort"]=="paraphrase"), r)
    rows += [dict(r,law=r["template"]) for r in selected.values()]
    return rows

def assess(row, source, hidden):
    try:
        # A single wrapping fence is presentation; no instruction rewriting is permitted.
        fenced = re.fullmatch(r"```[^\n]*\n(.*?)\n```", source.strip(), re.S)
        code = assemble((fenced[1] if fenced else source).strip()+"\n")
    except (ValueError, UnicodeError) as err:
        return dict(passed=False, linked=False, error=str(err))
    return assess_code(row, code, hidden)

def assess_code(row, code, hidden):
    answer = dict(linked=True, image=hashlib.sha256(code).hexdigest())
    n = 0
    try:
        for state,pixels,inputs in bench.tapes(hidden, None):
            stack=None
            for a,b,tick,keys in inputs:
                struct.pack_into("<II",state,0,a,b)
                frame=run_frame(code,bytes(state),tick,keys,bytes(pixels),stack=stack,fuel=100_000,timeout_us=150_000)
                n+=1
                if row["cohort"].startswith("new_"):
                    func=next(f[3] for f in FRESH if f[0]==row["law"])
                    bench.store(pixels,0,func(a,b,bench.word(pixels,0),keys))
                else:
                    bench.specification(row,state,pixels,tick,keys)
                if frame.status:
                    raise ValueError(f"frame {n}: expected present status 0, got {frame.status}")
                for label,actual,expected in (("arena",frame.state,state),("pixels",frame.pixels,pixels)):
                    if actual!=expected:
                        off=next(i for i,(x,y) in enumerate(zip(actual,expected)) if x!=y)
                        raise ValueError(f"frame {n}: {label} byte {off} expected {expected[off]}, got {actual[off]}")
                stack=frame.stack
    except ValueError as err:
        return dict(answer,passed=False,frames=n,error=str(err))
    return dict(answer,passed=True,frames=n)

def infer(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tk=AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16).cuda().eval()
    cases=panel()
    jobs=[(r,[{"role":"system","content":SYSTEM},{"role":"user","content":r["prompt"]}]) for r in cases]
    with args.out.open("x") as log, torch.inference_mode():
        for attempt in (1,2):
            retries=[]
            for offset in range(0,len(jobs),4):
                batch=jobs[offset:offset+4]
                texts=[tk.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for _,m in batch]
                inputs=tk(texts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
                torch.cuda.synchronize()
                start=time.perf_counter()
                calls=[]
                with model.model.register_forward_pre_hook(lambda *_:calls.append(1)):
                    result=model.generate(**inputs,do_sample=False,max_new_tokens=384,pad_token_id=tk.pad_token_id)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                for (row,msg),seq in zip(batch,result,strict=True):
                    ids=seq[inputs.input_ids.shape[1]:].tolist()
                    if tk.eos_token_id in ids: ids=ids[:ids.index(tk.eos_token_id)+1]
                    source=tk.decode(ids,skip_special_tokens=True)
                    public=assess(row,source,False)
                    entry=dict(id=row["id"],law=row["law"],cohort=row["cohort"],prompt=row["prompt"],attempt=attempt,
                               source=source,ids=ids,public=public,hidden=assess(row,source,True),
                               batch_forwards=len(calls),batch_first=row is batch[0][0],batch_seconds=elapsed,
                               peak_cuda_bytes=torch.cuda.max_memory_allocated())
                    print(json.dumps(entry),file=log,flush=True)
                    if not public["passed"]:
                        retries.append((row,msg+[{"role":"assistant","content":source},{"role":"user","content":
                            "The bounded runtime returned: "+public["error"]+". Submit one complete corrected program."}]))
                print(args.model.name,attempt,offset,len(jobs),flush=True)
            jobs=retries

def verify(paths):
    rows={r["id"]:r for r in panel()}
    for r in rows.values():
        assert assess(r,r["assembly"],True)["passed"],r["id"]
        assert not assess(r,"xor eax,eax\njmp exit",True)["passed"],r["id"]
    for path in paths:
        records=[json.loads(line) for line in path.read_text().splitlines()]
        expected={(i,1) for i in rows} | {(r["id"],2) for r in records if r["attempt"]==1 and not r["public"]["passed"]}
        assert {(r["id"],r["attempt"]) for r in records}==expected and len(records)==len(expected)
        for r in records:
            for key,hidden in (("public",False),("hidden",True)):
                assert assess(rows[r["id"]],r["source"],hidden)==r[key],(path,r["id"],key)
        print(path.name,len(records),"neural answers replayed")
    print(len(rows),"positive and blank-program controls passed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest="action",required=True)
    f=s.add_parser("infer"); f.add_argument("--model",type=Path,required=True); f.add_argument("--out",type=Path,required=True)
    v=s.add_parser("verify");v.add_argument("paths",type=Path,nargs="*")
    a=p.parse_args()
    if a.action=="infer": infer(a)
    else: verify(a.paths)
