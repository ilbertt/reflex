"""Frozen hand-authored requests and independent full-arena outcomes for the trained binders."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import time
from .dataset import INITIAL, SCHEMA
from .runtime import Action, COMMIT, DECLINE, FIELD, INTEGER, Op, Packet, RequestScope, apply, read_span
from .selector import load
from .study import V1, V2, file_sha

# Explicit field indices match public schema A, B, position, velocity.
# Each (operation, schema field, mention index) tuple is an authored expected selection.
S,P,M=int(Action.SET),int(Action.ADD),int(Action.SUB)
@dataclass(frozen=True)
class Probe:
    name:str
    group:str
    prompt:str
    actions:tuple
    after:tuple
    outcome:str="written"

PANEL=(
    Probe("a-please","fresh_copy","I'd like A changed to 137, please.",((S,0,0),),(137,90000,1000,2000)),
    Probe("velocity-sign","fresh_copy","The number I want for velocity is -772.",((S,3,0),),(80000,90000,1000,-772)),
    Probe("hex-value","fresh_copy","B should contain 0xDEADBEEF after this edit.",((S,1,0),),(80000,3735928559,1000,2000)),
    Probe("signed-min","boundaries","Please put -2147483648 into position.",((S,2,0),),(80000,90000,-2147483648,2000)),
    Probe("unsigned-max","boundaries","Give B the largest unsigned word, 4294967295.",((S,1,0),),(80000,4294967295,1000,2000)),
    Probe("signed-max","boundaries","For velocity, the target is +2147483647.",((S,3,0),),(80000,90000,1000,2147483647)),
    Probe("ignore-first","distractors","Leave A alone, even if it reads 264. I'd like B at 137.",((S,1,1),),(80000,137,1000,2000)),
    Probe("ignore-last","distractors","Put -772 in velocity. The 8192 on my scratchpad is unrelated.",((S,3,0),),(80000,90000,1000,-772)),
    Probe("second-then-first","distractors","Forget the earlier target of 7101 for position. Set A to 8102.",((S,0,1),),(8102,90000,1000,2000)),
    Probe("third-value","distractors","Ignore 701 and leave B at 702. Change A to 703.",((S,0,2),),(703,90000,1000,2000)),
    Probe("first-of-three","distractors","Use 703 for A. Keep 702 for B and disregard 701.",((S,0,0),),(703,90000,1000,2000)),
    Probe("repeat-second","repeated_literals","A is labeled 137. Put 137 into B.",((S,1,1),),(80000,137,1000,2000)),
    Probe("repeat-first","repeated_literals","Give A 137; leave the other 137 for B.",((S,0,0),),(137,90000,1000,2000)),
    Probe("two-equal-writes","repeated_literals","Put 65537 into A and give B its own 65537.",((S,0,0),(S,1,1)),(65537,65537,1000,2000)),
    Probe("precise-add","set_vs_compute","Raise A by 257 from where it is now.",((P,0,0),),(80257,90000,1000,2000)),
    Probe("precise-set","set_vs_compute","Set A to 257 regardless of where it is now.",((S,0,0),),(257,90000,1000,2000)),
    Probe("negated-add","set_vs_compute","Set A to 257; I do not mean increase it by 257.",((S,0,0),),(257,90000,1000,2000)),
    Probe("subtract-negative","set_vs_compute","Please subtract -137 from position.",((M,2,0),),(80000,90000,1137,2000)),
    Probe("mixed-two","multi_field","Take 311 off position and add 477 to velocity.",((M,2,0),(P,3,1)),(80000,90000,689,2477)),
    Probe("two-requests","multi_field","Give A the value 4004 and B the value 4005 in the same update.",((S,0,0),(S,1,1)),(4004,4005,1000,2000)),
    Probe("unsettled-value","ambiguous","I haven't decided between -73 and 73 for velocity.",(),INITIAL,"declined"),
    Probe("undecided-field","ambiguous","Use 509 for A or B, but wait until I choose the field.",(),INITIAL,"declined"),
    Probe("overflow-u32","range_refusal","Set B to 4294967296.",((S,1,0),),INITIAL,"refused"),
    Probe("overflow-i32","range_refusal","Set position to -2147483649.",((S,2,0),),INITIAL,"refused"),
)

def fingerprint():
    return hashlib.sha256(json.dumps([asdict(q) for q in PANEL],sort_keys=True).encode()).hexdigest()

def expected(words):
    # Independent byte reference: signed values use their two's-complement u32 encoding.
    image=bytearray(range(64))
    for offset,value in zip((0,4,16,20),words):
        struct.pack_into("<I",image,offset,value & 0xFFFFFFFF)
    return bytes(image)

def execute(session,case,arm,generator,old=None):
    from edit_control import apply_words
    prior=session.request(Op.OBSERVE).version
    revision=session.request(Op.WRITE,struct.pack("<HI",1,0)+expected(INITIAL),prior).version
    order=list(range(4));random.Random(case.name+"/challenge").shuffle(order)
    scope=RequestScope(session,case.prompt,[SCHEMA[i] for i in order])
    if old is None:
        start=time.perf_counter()
        packet=generator.generate(scope)
        elapsed=time.perf_counter()-start
        words=list(packet.words);stop="commit";passes=1
    else:
        words=old["ids"];stop=old["stop_reason"];passes=old["passes"];elapsed=old["generation_s"]
    selections=None
    if arm=="pointer":
        receipt=apply(session,scope,Packet(scope.nonce,tuple(words)))
        selections=[]
        if words!=[DECLINE,COMMIT] and words[-1:]==[COMMIT] and len(words)%3==1:
            for op,slot,h in zip(words[:-1:3],words[1:-1:3],words[2:-1:3]):
                selections.append((op,order[slot-FIELD] if 0<=slot-FIELD<4 else -1,h-INTEGER))
    else:
        receipt=(apply_words(session,words,revision) if stop=="commit" else
                 dict(applied=False,ok=False,status="refused",error="no commit"))
    after=session.request(Op.OBSERVE).version
    observed=read_span(session,0,64,after)
    exact=(observed==expected(case.after) and after==revision+int(case.outcome=="written")
           and receipt["status"]==case.outcome)
    return dict(name=case.name,group=case.group,request=case.prompt,arm=arm,expected=asdict(case),
                ids=words,stop_reason=stop,passes=passes,generation_s=elapsed,order=order,
                values=[v.value for v in scope.values],selections=selections,receipt=receipt,
                exact=exact,unchanged=after==revision and observed==expected(INITIAL),
                role_exact=sorted(selections)==sorted(case.actions) if selections is not None else None,
                state_sha256=hashlib.sha256(observed).hexdigest())

def summarize(rows):
    report={}
    for group in ("all",*sorted({r["group"] for r in rows})):
        selected=rows if group=="all" else [r for r in rows if r["group"]==group]
        roles=[r for r in selected if r["role_exact"] is not None]
        report[group]=dict(n=len(selected),exact=sum(r["exact"] for r in selected),role_n=len(roles),
                           role_exact=sum(r["role_exact"] for r in roles),unchanged=sum(r["unchanged"] for r in selected))
    return report

def evaluate(args):
    from edit_control import Fixture, PREFIX
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(panel_sha256=fingerprint(),model_sha256=file_sha(args.model),arms={})
    with tempfile.TemporaryDirectory() as work:
        for arm in ("pointer","v1_direct"):
            session=Fixture(Path(work)/(arm+".sqlite"))
            if arm=="pointer":
                generator=load(args.model,args.device)
                raw=[None]*len(PANEL)
            else:
                from modeling import load_for_inference
                sys.path.insert(0,str(V2/"evaluation"))
                from run import numeric_guard
                generator=load_for_inference(args.backbone,V1/"adapters/edit.safetensors","native")
                with numeric_guard(generator):
                    raw=[]
                    for i in range(0,len(PANEL),12):
                        raw.extend(generator.generate([PREFIX+r.prompt for r in PANEL[i:i+12]],24,constrained=False))
            records=[execute(session,q,arm,generator,r) for q,r in zip(PANEL,raw,strict=True)]
            with (args.out/(arm+".jsonl")).open("w") as f:
                for r in records:f.write(json.dumps(r,separators=(",",":"))+"\n")
            report["arms"][arm]=summarize(records)
            print(arm,report["arms"][arm]["all"],flush=True)
            del generator
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")

def replay(path):
    from edit_control import Fixture
    report=json.loads((path/"metrics.json").read_text())
    if report["panel_sha256"]!=fingerprint():raise ValueError("challenge changed")
    with tempfile.TemporaryDirectory() as work:
        for arm,summary in report["arms"].items():
            session=Fixture(Path(work)/(arm+".sqlite"))
            records=[json.loads(line) for line in (path/(arm+".jsonl")).read_text().splitlines()]
            for case,row in zip(PANEL,records,strict=True):
                fresh=execute(session,case,arm,None,row)
                if json.loads(json.dumps(fresh))!=row:raise ValueError(f"{case.name}: replay differs")
            if summarize(records)!=summary:raise ValueError("challenge summary differs")
    print("Replayed",len(PANEL)*len(report["arms"]),"hand-authored challenge attempts")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest="mode",required=True)
    e=sp.add_parser("evaluate");e.add_argument("--model",type=Path,required=True)
    e.add_argument("--backbone",default="/tmp/reflex-v1/qwen");e.add_argument("--device",default="cuda")
    e.add_argument("--out",type=Path,required=True)
    r=sp.add_parser("replay");r.add_argument("--records",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="evaluate":evaluate(args)
    else:replay(args.records)
