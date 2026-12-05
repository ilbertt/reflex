"""Issue only human utterances and requested numeric answers to each independent QEMU session."""
import argparse
import hashlib
from pathlib import Path
import time
from experiments.native_modality_v11.study.experiment import read, write
from experiments.native_modality_v11.study.guest import select
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v11.study.trials import BeforeCommit
from ..machine.transport import Terminal
from .panel import cases, answer
from .verifier import Judge, wanted

ARMS = {
    "D-grammar": (3,3,5), "A": (0,3,0), "B": (1,3,0), "C": (2,3,0), "D": (3,3,0), "multistart": (0,3,4),
    "no-review": (2,0,0), "v11-review": (2,1,0), "v12-review": (2,2,0), "adaptive-review": (2,4,0),
    "fixed-actions": (2,3,1), "permuted-prompt": (2,3,2), "permuted-feedback": (2,3,3),
}
BUDGETS = {"exec": (4096,0), "wall": (0,20000)}
CPU_INPUTS = ((0,0),(-3,6),(3,-1),(3,3),(-(1<<31),1),((1<<31)-1,-1),(7,-2))

def transaction(t,text,reply):
    pool={};questions=[];waves=[];start=time.monotonic_ns();lines=t.request(text)
    while True:
        for i,line in enumerate(lines):
            if line.startswith("CANDIDATE "):
                idx,src,rank,n=map(int,line.split()[1:])
                code=select(lines[i+1:i+1+n],"ROW");assert len(code)==n
                pool[idx]=dict(source=src,rank=rank,rows=code)
        waves.extend(select(lines,"GENERATE"))
        q=select(lines,"QUESTION")
        if q:
            assert len(questions)<3 and len(q)==1
            q=q[0][1:];v=reply(q)
            questions.append(dict(probe=q,answer=v))
            cmd="/unknown" if v is None else "/answer "+("overflow" if v[0] else str(v[1]))
            lines=t.request(cmd)
            continue
        ready=select(lines,"READY")
        chosen=None;idx=None
        if ready:
            idx=ready[0][0];lines=t.request("/confirm")
            install=select(lines,"INSTALL")
            if install:
                assert len(install)==1 and install[0][2]==idx
                chosen=pool[idx]
        if not chosen:
            assert select(lines,"ABSTAIN"),lines[-10:]
            idx=None
        return dict(selected=chosen,id=idx,questions=questions,waves=waves,candidates=pool,
                    foundation=select(lines,"DONE")[0][4],seconds=(time.monotonic_ns()-start)/1e9)

def command(t,s):
    response=t.request(s)
    assert select(response,"DONE")[0][0]==0, (s,response)

def configure(t,mode,review,control,executions,ms):
    for s in (f"/synth {mode}",f"/ask {review}",f"/control {control}",f"/limits {executions} {ms}"):
        command(t,s)

def run_case(t,c,arm,budget,judge):
    command(t,"/reset")
    start=len(t.transcript)
    callee=c["prior_slot0"]; setup=None
    if callee:
        # Fixed established acquisition, outside the paired measured transaction.
        configure(t,1,0,0,0,0)
        setup=transaction(t,"Square x.",lambda q:candidate_answer(callee,q))
        good=setup["selected"] and all(candidate_answer(setup["selected"]["rows"],q)==candidate_answer(callee,q) for _,q in judge.visits)
        if not good:
            return dict(id=c["id"],group=c["group"],cohort=c["cohort"],setup=setup,setup_failed=True,serial=t.transcript[start:])
        command(t,"/use 1")
    prereq=t.transcript[start:].copy()
    mode,review,control=ARMS[arm]
    configure(t,mode,review,control,*BUDGETS[budget])
    check=BeforeCommit(t)
    off=len(t.transcript)
    tx=transaction(check,c["prompt"],lambda q:wanted(c,q))
    serial=t.transcript[off:].copy()
    cpu=[]; extra=len(t.transcript)
    selected=tx["selected"]
    if selected:
        last=0
        for x,y in CPU_INPUTS:
            result=t.request(f"/run {x} {y}")
            v=select(result,"RESULT")[0]; st=select(result,"STATE")[0]
            actual=(v[0],v[3] if not v[0] else 0)
            reference=candidate_answer(selected["rows"],(x,y,0,last,0,0),callee)
            assert actual==reference and v[6]==tx["foundation"],(c["id"],actual,reference,v)
            expect=None if c["ambiguous"] else answer(c,x,y,0,last)
            if actual[0]==0:last=actual[1]
            assert st[2]==last
            cpu.append(dict(input=[x,y],output=actual,expected=expect,last=last,forwards=v[6]))
        reuse=t.request(c["prompt"])
        assert select(reuse,"REUSE") and select(reuse,"DONE")[0][4]==tx["foundation"]
    else:
        assert select(t.request("/inspect"),"STATE")==check.start
    return dict(id=c["id"],group=c["group"],cohort=c["cohort"],mode=mode,arm=arm,budget=budget,
                review=review,control=control,tx=tx,score=judge.score(selected["rows"]) if selected else None,
                setup=setup,setup_serial=prereq,setup_failed=False,
                candidate_scores={str(i):judge.score(r["rows"]) for i,r in tx["candidates"].items()},
                cpu=cpu,extra_serial=t.transcript[extra:],serial=serial,tsc_per_ms=t.cycles_per_ms)

def run(image,out,arms,budgets,start,step,only,replay):
    image_hash=hashlib.file_digest(image.open("rb"),"sha256").hexdigest()
    jobs=[]
    for case_number,c in enumerate(cases()):
        if (case_number-start)%step or (only and c["id"] not in only):continue
        for budget in budgets:
            # Cycle method order across requests to avoid confounding temperature with arm.
            for arm in arms[case_number%len(arms):]+arms[:case_number%len(arms)]:
                if budget=="wall" and arm not in ("A","B","C","D","multistart","D-grammar"):continue
                if c["cohort"]=="transfer" and arm in ("fixed-actions","permuted-prompt","permuted-feedback"):continue
                dest=out/(budget+"-"+arm)/(c["id"]+".json.gz")
                if not dest.exists() or replay:jobs.append((c,arm,budget,dest))
                elif read(dest)["image_sha256"]!=image_hash:raise ValueError(f"image changed: {dest}")
    if not jobs:return
    cache={}
    for c,arm,budget,dest in jobs:
        with Terminal(image) as t:
            dest.parent.mkdir(parents=True,exist_ok=True)
            if c["id"] not in cache:cache[c["id"]]=Judge(c)
            row=run_case(t,c,arm,budget,cache[c["id"]])
            row.update(image_sha256=image_hash, arm=arm,budget=budget,cold_boot=True,boot_ns=t.boot_ns)
            if replay:
                before=read(dest)
                import json
                for k in ("score","setup_failed","candidate_scores","cpu"):
                    assert json.loads(json.dumps(row.get(k)))==before.get(k),(dest,k)
                if not row["setup_failed"]:
                    for k in ("selected","waves","candidates","questions"):assert json.loads(json.dumps(row["tx"][k]))==before["tx"][k],(dest,k)
            else:
                tmp=dest.with_name(dest.stem+".partial.gz")
                write(tmp,row);tmp.replace(dest)
            print(budget,arm,c["id"],"done",flush=True)
            t.transcript.clear()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("image","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--arms",default="A,B,C,D,multistart")
    p.add_argument("--budgets",default="exec,wall")
    p.add_argument("--start",type=int,default=0);p.add_argument("--step",type=int,default=1)
    p.add_argument("--only",action="append");p.add_argument("--replay",action="store_true")
    a=p.parse_args();run(a.image,a.out,a.arms.split(","),a.budgets.split(","),a.start,a.step,a.only,a.replay)
