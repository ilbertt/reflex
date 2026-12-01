"""Deterministic application corpus and an executable, independent behavioral oracle."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys
import time

ROOT = Path(__file__).resolve().parent
V0 = ROOT.parent / "native_computational_abi"
sys.path.insert(0, str(V0))
from convert import convert
from frame import run_frame
from kernel import _encode
from reference import assemble
import wire

MASK = 0xffffffff
PREFACE = "mov rbp,0x10100000"
END = "xor eax,eax\njmp exit"
INPUTS = {"A": "[rbp]", "B": "[rbp+4]", "keys": "r13d", "tick": "r12d"}
CONTRACT = (" Zero-App 160x120. A and B are unsigned 32-bit arena words at offsets 0 and 4. "
            "Keys are L=1 R=2 U=4 D=8 Action=16. Use wrapping 32-bit arithmetic. "
            "Tick is the current u32 millisecond input. Present each frame and leave all other pixels "
            "and all other first 96 arena bytes unchanged. Remaining arena bytes are scratch.")
FOLD = {"add": lambda a,b: a+b, "sub": lambda a,b: a-b, "xor": lambda a,b: a^b,
        "and": lambda a,b: a&b, "or": lambda a,b: a|b, "imul": lambda a,b: a*b}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def recipe(family, template, variant, spec, prompt, instructions):
    return dict(id=f"{family}.{template}.{variant}", family=family,
                template=f"{family}.{template}", prompt=prompt+CONTRACT,
                assembly="\n".join([PREFACE, *instructions, END])+"\n",
                oracle={"family":family, **spec})


def calculators():
    transforms = {"low_byte": ("keep its low byte", ["and eax,255"]),
                  "mix": ("XOR it with itself shifted right by four", ["mov ecx,eax","shr ecx,4","xor eax,ecx"]),
                  "half": ("shift it right logically by one", ["shr eax,1"]),
                  "negate": ("negate it", ["neg eax"]),
                  "bits": ("extract bits 3 to 7 inclusive", ["shr eax,3","and eax,31"])}
    for op in FOLD:
        for tr,(desc,tail) in transforms.items():
            for left,right in [("A","B"),("A","keys"),("tick","B")]:
                prompt = (f"Build a live word calculator. Compute {left} {op} {right}, then {desc}. "
                          "Write the entire result as pixel (0,0).")
                asm = [f"mov eax,{INPUTS[left]}",f"{op} eax,{INPUTS[right]}",*tail,"mov [r15],eax"]
                yield recipe("word_calculator",op+"."+tr,left+right,dict(op=op,tr=tr,left=left,right=right),prompt,asm)


def reductions():
    filters = {"odd": ("accept odd words", ["test edx,1","jz next"]),
               "small": ("accept unsigned words below 64", ["cmp edx,64","jae next"]),
               "nonzero": ("skip zeros", ["test edx,edx","jz next"]),
               "bit3": ("accept words with bit 3 set", ["test edx,8","jz next"]),
               "even": ("accept even words", ["test edx,1","jnz next"])}
    operations = {"sum": ["add eax,edx"], "xor": ["xor eax,edx"], "count": ["inc eax"],
                  "max": ["cmp eax,edx","jae next","mov eax,edx"],
                  "min": ["cmp eax,edx","jbe next","mov eax,edx"]}
    for pred,(rule,guard) in filters.items():
        for reduction,combine in operations.items():
            for n in (4,8,16):
                initial = MASK if reduction == "min" else 0
                p = (f"Summarize {n} contiguous u32 samples at arena byte 32. {rule.capitalize()}. "
                     f"Compute their {reduction} (empty result {initial}) and show the result as pixel (0,0).")
                asm = [f"mov eax,{initial}", "xor ecx,ecx","loop:","mov edx,[rbp+rcx*4+32]",
                       *guard,*combine,"next:","inc ecx",f"cmp ecx,{n}","jb loop","mov [r15],eax"]
                yield recipe("sample_reducer",pred+"."+reduction,str(n),dict(pred=pred,reduce=reduction,n=n),p,asm)


def events():
    effects = {"up": ("increment", ["inc eax"]), "down": ("decrement", ["dec eax"]),
               "double_plus_one": ("double then add one to", ["add eax,eax","inc eax"]),
               "flip": ("invert all bits of",["not eax"]),
               "mix_B": ("XOR B into", ["xor eax,[rbp+4]"])}
    for edge in ("held","press","release","idle"):
        for op,(description,effect) in effects.items():
            for key,mask in [("Left",1),("Down",8),("Action",16)]:
                cond = {"held":["test ecx,ecx","jz done"],"idle":["test ecx,ecx","jnz done"],
                        "press":["test ecx,ecx","jz done","cmp dword [rbp+20],0","jne done"],
                        "release":["test ecx,ecx","jnz done","cmp dword [rbp+20],0","je done"]}[edge]
                p=(f"Build an event instrument. On {key} {edge}, {description} the u32 counter at arena byte "
                   "16. Save the current masked key value at byte 20 for the next frame. Show counter as pixel (0,0).")
                asm=["mov eax,[rbp+16]","mov ecx,r13d",f"and ecx,{mask}",*cond,*effect,"done:",
                     "mov [rbp+20],ecx","mov [rbp+16],eax","mov [r15],eax"]
                yield recipe("event_counter",edge+"."+op,key,dict(edge=edge,op=op,mask=mask),p,asm)


def graphics():
    formulas = {"grid": ("x XOR y", ["mov eax,ecx","xor eax,edx"]),
                "product": ("x times y", ["mov eax,ecx","imul eax,edx"]),
                "radius": ("x squared plus y squared", ["mov eax,ecx","imul eax,ecx",
                           "mov esi,edx","imul esi,edx","add eax,esi"]),
                "triangle": ("(x AND y) times three",["mov eax,ecx","and eax,edx","imul eax,eax,3"]),
                "diagonal": ("x minus twice y",["mov eax,ecx","sub eax,edx","sub eax,edx"]),
                "sum": ("x plus y", ["mov eax,ecx","add eax,edx"])}
    for fun,(desc,formula) in formulas.items():
        for palette in ("bands","threshold","gray"):
            for phase in ("tick","keys","A"):
                paint = {"bands":["and eax,3","imul eax,eax,0x335511"],
                         "threshold":["and eax,8","neg eax","and eax,0xff8800"],
                         "gray":["and eax,255","imul eax,eax,65793"]}[palette]
                explain = {"bands":"(v & 3) times 0x335511", "threshold":"0xff8800 if bit 3 is set, else black",
                           "gray":"gray with red, green and blue each equal to v's low byte"}[palette]
                p=(f"Draw a 16 by 8 mathematical tile at the top left. For each (x,y) let v be {desc}, "
                   f"then add {phase}. Set the pixel to {explain}.")
                asm=["mov rdi,r15","xor edx,edx","row:","xor ecx,ecx","column:",*formula,
                     f"add eax,{INPUTS[phase]}",*paint,"mov [rdi+rcx*4],eax","inc ecx","cmp ecx,16",
                     "jb column","add rdi,r14","inc edx","cmp edx,8","jb row"]
                yield recipe("math_tile",fun+"."+palette,phase,dict(fun=fun,palette=palette,phase=phase),p,asm)


def simulations():
    # Independent state laws coupled to a real visual position. Acceleration,
    # integration and boundary rules yield different trajectories across frames.
    for law in ("gravity","drag","spring","control"):
        for boundary in ("wrap","clamp","bounce"):
            for stride in (1,2,3):
                accel = {"gravity":[f"add ecx,{stride}"], "drag":["cmp ecx,0","je drift","jl negative",
                        "dec ecx","jmp drift","negative:","inc ecx","drift:",f"add ecx,{stride}"],
                        "spring":["cmp eax,16","jl positive",f"sub ecx,{stride}","jmp drift","positive:",
                                  f"add ecx,{stride}","drift:"],
                        "control":["test r13d,1","jz right",f"sub ecx,{stride}","right:","test r13d,2",
                                   "jz drift",f"add ecx,{stride}","drift:"]}[law]
                walls = ["and eax,31"] if boundary=="wrap" else [
                    "cmp eax,0","jge high","xor eax,eax",*(["neg ecx"] if boundary=="bounce" else []),
                    "high:","cmp eax,31","jle save","mov eax,31",*(["neg ecx"] if boundary=="bounce" else []),"save:"]
                definitions = {"gravity": f"increase velocity by {stride}", "drag": f"move velocity one toward zero then add {stride}",
                    "spring":f"add {stride} to velocity left of 16, otherwise subtract {stride}",
                    "control":f"subtract {stride} from velocity for Left and add {stride} for Right"}
                p=(f"Simulate a particle on a 32-pixel rail. Arena offsets 16 and 20 hold signed position and velocity. "
                   f"Erase old pixel (position,0), {definitions[law]}, then add velocity to position. "
                   f"Use {boundary} boundaries from 0 to 31" +
                   (" (clamp and negate velocity on crossing)" if boundary=="bounce" else "") +
                   ". Save both words and paint the new pixel white.")
                asm=["mov eax,[rbp+16]","mov ecx,[rbp+20]","mov dword [r15+rax*4],0",*accel,
                     "add eax,ecx",*walls,"mov [rbp+16],eax","mov [rbp+20],ecx","mov dword [r15+rax*4],0xffffff"]
                yield recipe("rail_simulation",law+"."+boundary,str(stride),
                             dict(law=law,boundary=boundary,stride=stride),p,asm)


def games():
    for policy in ("press","held","on_target"):
        for reward in ("score","toggle","streak"):
            for target in (4,9,13):
                trigger = [] if policy=="on_target" else ["test r13d,16","jz done"]
                if policy=="press":
                    trigger+=["cmp dword [rbp+24],0","jne done"]
                change={"score":["inc ecx"],"toggle":["xor ecx,1"],"streak":["add ecx,ecx","inc ecx"]}[reward]
                rule={"press":"on an Action rising edge","held":"whenever Action is held",
                      "on_target":"on every frame"}[policy]
                update={"score":"add one","toggle":"toggle the low bit","streak":"double then add one"}[reward]
                p=(f"Build a 16-cell catch game. Position is at arena 16, score at 20, previous Action mask at 24. "
                   f"Erase old position, move one cell for Left/Right with wrap, draw target cell {target} red, player "
                   f"green. {rule.capitalize()} at the target, {update} to score. Persist the three words.")
                asm=["mov eax,[rbp+16]","mov ecx,[rbp+20]","mov dword [r15+rax*4],0",
                     "test r13d,1","jz right","dec eax","right:","test r13d,2","jz moved","inc eax","moved:",
                     "and eax,15",f"mov dword [r15+{4*target}],0xff0000","mov dword [r15+rax*4],0xff00",
                     f"cmp eax,{target}","jne done",*trigger,*change,"done:","mov [rbp+16],eax","mov [rbp+20],ecx",
                     "mov edx,r13d","and edx,16","mov [rbp+24],edx"]
                yield recipe("catch_game",policy+"."+reward,str(target),dict(policy=policy,reward=reward,target=target),p,asm)


def rhythm_games():
    for mode in ("add","double","flip"):
        for penalty in ("reset","decrement"):
            for bit in (4,8,16):
                hit={"add":["inc eax"],"double":["add eax,eax","inc eax"],"flip":["xor eax,1"]}[mode]
                rule={"add":"increment score","double":"double score and add one","flip":"toggle score bit 0"}[mode]
                miss=["xor eax,eax"] if penalty=="reset" else ["dec eax"]
                p=(f"Build a reaction game. While tick bit mask {bit} is set, light pixel (0,0) green, otherwise black. "
                   f"On an Action rising edge while lit, {rule}; on a miss {penalty} the score. "
                   "Score lives at arena byte 16, previous Action mask at byte 20. Display score as pixel (1,0).")
                asm=["mov eax,[rbp+16]","mov edx,r12d",f"and edx,{bit}","mov ecx,0","test edx,edx",
                     "jz lamp","mov ecx,0xff00","lamp:","mov [r15],ecx","mov ecx,r13d","and ecx,16",
                     "test ecx,ecx","jz show","cmp dword [rbp+20],0","jne show","test edx,edx",
                     "jz miss",*hit,"jmp show","miss:",*miss,"show:","mov [rbp+16],eax",
                     "mov [rbp+20],ecx","mov [r15+4],eax"]
                yield recipe("reaction_game",mode+"."+penalty,str(bit),dict(mode=mode,penalty=penalty,bit=bit),p,asm)


def designs():
    for build in (calculators,reductions,events,graphics,simulations,games,rhythm_games):
        yield from build()


def signed(x):
    return ((x + (1 << 31)) & MASK) - (1 << 31)


def put(buf, offset, value):
    struct.pack_into("<I",buf,offset,value & MASK)


def get(buf, offset):
    return struct.unpack_from("<I",buf,offset)[0]


def expected(spec, state, pixels, tick, keys):
    fam = spec["family"]
    a,b = get(state,0),get(state,4)
    inputs = dict(A=a,B=b,tick=tick,keys=keys)
    if fam=="word_calculator":
        value=FOLD[spec["op"]](inputs[spec["left"]],inputs[spec["right"]]) & MASK
        out={"low_byte":value & 255,"mix":value^(value>>4),"half":value>>1,
             "negate":-value,"bits":(value>>3)&31}[spec["tr"]]
        put(pixels,0,out)
    elif fam=="sample_reducer":
        data=[get(state,32+4*i) for i in range(spec["n"])]
        valid={"odd":lambda x:x%2,"even":lambda x:x%2==0,"small":lambda x:x<64,
               "nonzero":bool,"bit3":lambda x:bool(x&8)}[spec["pred"]]
        accepted=[v for v in data if valid(v)]
        import functools, operator
        value={"count":len(accepted),"sum":sum(accepted),"xor":functools.reduce(operator.xor,accepted,0),
               "min":min(accepted,default=MASK),"max":max(accepted,default=0)}[spec["reduce"]]
        put(pixels,0,value)
    elif fam=="event_counter":
        value, previous = get(state,16),get(state,20)
        active=keys&spec["mask"]
        if {"held":active,"idle":not active,"press":active and not previous,
            "release":previous and not active}[spec["edge"]]:
            value={"up":value+1,"down":value-1,"double_plus_one":value*2+1,"flip":~value,
                   "mix_B":value^b}[spec["op"]]
        put(state,16,value); put(state,20,active); put(pixels,0,value)
    elif fam=="math_tile":
        for y in range(8):
            for x in range(16):
                value={"grid":x^y,"product":x*y,"radius":x*x+y*y,"triangle":3*(x&y),
                       "diagonal":x-2*y,"sum":x+y}[spec["fun"]] + inputs[spec["phase"]]
                color={"bands":(value&3)*0x335511,"threshold":0xff8800 if value&8 else 0,
                       "gray":(value&255)*65793}[spec["palette"]]
                put(pixels,4*(160*y+x),color)
    elif fam=="rail_simulation":
        pos,vel=get(state,16),signed(get(state,20))
        put(pixels,4*pos,0)
        step=spec["stride"]
        vel += {"gravity":step,"control":step*(bool(keys&2)-bool(keys&1)),
                "drag":step+(vel<0)-(vel>0),"spring":step if pos<16 else -step}[spec["law"]]
        pos += vel
        if spec["boundary"]=="wrap":
            pos%=32
        elif not 0<=pos<=31:
            pos=max(0,min(31,pos))
            if spec["boundary"]=="bounce":
                vel=-vel
        put(state,16,pos);put(state,20,vel);put(pixels,4*pos,0xffffff)
    elif fam=="catch_game":
        pos,score,old=get(state,16),get(state,20),get(state,24)
        put(pixels,4*pos,0)
        pos=(pos+bool(keys&2)-bool(keys&1))%16
        action=keys&16
        if pos==spec["target"] and {"press":action and not old,"held":action,"on_target":True}[spec["policy"]]:
            score={"score":score+1,"toggle":score^1,"streak":score*2+1}[spec["reward"]]
        put(pixels,4*spec["target"],0xff0000);put(pixels,4*pos,0xff00)
        put(state,16,pos);put(state,20,score);put(state,24,action)
    elif fam=="reaction_game":
        score,old=get(state,16),get(state,20)
        active=bool(tick&spec["bit"])
        if keys&16 and not old:
            if active:
                score={"add":score+1,"double":2*score+1,"flip":score^1}[spec["mode"]]
            else:
                score=0 if spec["penalty"]=="reset" else score-1
        put(state,16,score);put(state,20,keys&16)
        put(pixels,0,0xff00 if active else 0);put(pixels,4,score)
    else:
        raise ValueError(f"unknown oracle {fam}")


def tapes(spec, hidden, seed=None):
    # Every candidate receives precisely the same exogenous inputs for this
    # task. Do not feed the seed, input tape, or oracle fields to the model.
    rng=random.Random((27737 if hidden else 9331) if seed is None else seed)
    for trial in range(2 if hidden else 1):
        state=bytearray(65536)
        put(state,0,rng.getrandbits(32));put(state,4,rng.getrandbits(32))
        data=[rng.choice([0,31,64,rng.randrange(128),rng.getrandbits(32)]) for _ in range(16)]
        if trial==0:
            # Every tested prefix contains both parity classes and a nonzero
            # minimum. An all-black frame must fail even when the fold is MIN.
            data=[3,12,91,72,17,255,1,86,46,142,63,512,44,0x80000000,33,18]
            if not hidden:
                data=[v+2 for v in data]
        for i,value in enumerate(data):
            put(state,32+4*i,value)
        if spec["family"]=="rail_simulation":
            put(state,16,30 if trial==0 else 1);put(state,20,4 if trial==0 else -3)
        elif spec["family"]=="catch_game":
            put(state,16,spec["target"]-1);put(state,20,7)
        else:
            put(state,16,rng.getrandbits(32))
        if spec["family"]=="catch_game":
            keys=[18,16,0,16,1,2,16,16]
        else:
            tail=[1,2,8,16]
            rng.shuffle(tail)
            keys=[0,31,31,0,*tail]
        base=rng.randrange(80)*64
        yield state, [(base+dt,k) for dt,k in zip([0,31,45,63,64,78,88,96],keys)]


def verify(row, code:bytes, *, hidden=True, seed=None):
    spec=row["oracle"]
    frames=0
    try:
        for initial, series in tapes(spec,hidden,seed):
            state=bytearray(initial)
            pixels=bytearray(160*120*4)
            f=None
            for tick,keys in series:
                f=run_frame(code,f.state if f else bytes(initial),tick,keys,
                            f.pixels if f else None,stack=f.stack if f else None,
                            fuel=100_000,timeout_us=150_000)
                frames+=1
                expected(spec,state,pixels,tick,keys)
                if f.status or f.pixels!=pixels or f.state[:96]!=state[:96]:
                    return dict(functional_pass=False,frames=frames,error="state, pixels or frame status differs")
    except ValueError as exc:
        return dict(functional_pass=False,frames=frames,error=str(exc))
    return dict(functional_pass=True,frames=frames)


def assign_splits(rows):
    """Keep both authored algorithm groups and identical normalized assembly shapes together."""
    roots={}
    def find(k):
        while roots.get(k,k)!=k:
            k=roots[k]
        return k
    for row in rows:
        shape=re.sub(r"(?<![a-z0-9_])(?:0x[0-9a-f]+|[0-9]+)(?![a-z0-9_])","K",row["assembly"])
        group="shape/"+digest(shape.encode())
        a,b=find(row["template"]),find(group)
        if a!=b:
            roots[max(a,b)]=min(a,b)
    grouped=defaultdict(list)
    for row in rows:
        grouped[find(row["template"])].append(row)
    for family in sorted({r["family"] for r in rows}):
        groups=[k for k,g in grouped.items() if min(r["family"] for r in g)==family]
        groups.sort(key=lambda k:digest(("rabi-v1/"+k).encode()))
        for i,k in enumerate(groups):
            batch=grouped[k]
            if any(r["family"]=="reaction_game" for r in batch):
                split="held_out_family"
            elif i < max(1,len(groups)//8):
                split="test"
            elif i < 2*max(1,len(groups)//8):
                split="validation"
            else:
                split="train"
            for row in batch:
                row["split"]=split
                row["template_group"]=k


def audit_behavior(rows):
    """Compare independent semantic signatures and test the zero-output control."""
    signatures=defaultdict(list)
    blank_pass=[]
    for row in rows:
        # A separate, shared challenge per row; no learned model sees these values.
        rng=random.Random(137987)
        observed=hashlib.sha256()
        for scenario in range(16):
            state=bytearray(65536)
            for offset in range(0,96,4):
                put(state,offset,rng.choice([0,31,64,rng.randrange(128),rng.getrandbits(32)]))
            if scenario==0:
                for i in range(16):
                    put(state,32+4*i,[1,70,100,98][i%4])
            put(state,16,scenario)
            put(state,20,-7 if scenario%2 else 7)
            put(state,24,0)
            pixels=bytearray(76800)
            for keys in [0,31,31,0,1,1,0,2,2,0,8,8,0,16,16,0]:
                expected(row["oracle"],state,pixels,rng.randrange(5000),keys)
                observed.update(state[:96])
                observed.update(pixels)
        signatures[observed.hexdigest()].append(row["id"])
        if verify(row,bytes.fromhex("31c0cd80"))["functional_pass"]:
            blank_pass.append(row["id"])
    return dict(shared_semantic_probe_trials=16,frames_per_probe=16,
                unique_probe_signatures=len(signatures),
                matching_probe_signatures=[v for v in signatures.values() if len(v)>1],
                blank_program_passes=blank_pass)


def compile_verify(row):
    then=time.perf_counter()
    try:
        original=assemble(row["assembly"])
        stream=convert(row["assembly"])
        code=_encode(stream)
        a=verify(row,original)
        b=verify(row,code)
        if not (a["functional_pass"] and b["functional_pass"]):
            raise ValueError(f"original {a}, abi {b}")
        return dict(**row, native=wire.symbols(stream),code_sha256=digest(code),
                    source_sha256=digest(row["assembly"].encode()),code_hex=code.hex(),
                    upstream_code_hex=original.hex(),provenance="reflex-v1 procedural authored",
                    verification=dict(original=a,abi=b)), None
    except Exception as exc:
        return None,dict(id=row["id"],error=str(exc),elapsed_s=time.perf_counter()-then)


def generate(out,workers):
    from concurrent.futures import ProcessPoolExecutor
    rows=list(designs())
    assign_splits(rows)
    out.mkdir(parents=True,exist_ok=True)
    accepted=[]; rejected=[]; seen=set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record,error in pool.map(compile_verify,rows,chunksize=3):
            if error:
                rejected.append(error)
            elif record["code_sha256"] in seen:
                rejected.append(dict(id=record["id"],error="duplicate machine image"))
            else:
                seen.add(record["code_sha256"]); accepted.append(record)
            if (len(accepted)+len(rejected))%40==0:
                print("verified",len(accepted),"rejected",len(rejected),flush=True)
    tmp=out/"verified.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in accepted))
    tmp.replace(out/"verified.jsonl")
    audit=dict(attempted=len(rows),accepted=len(accepted),rejected=rejected,
               splits=dict(Counter(r["split"] for r in accepted)),
               families=dict(Counter(r["family"] for r in accepted)),
               authored_templates=len({r["template"] for r in accepted}),
               normalized_groups=len({r["template_group"] for r in accepted}),
               unique_machine_images=len(seen),behavior_audit=audit_behavior(accepted))
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="rejected"}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"dataset")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    generate(args.out,args.workers)
