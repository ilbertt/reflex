"""Reissue transaction commands against immutable serial transcripts and reevaluate every admitted graph."""
import argparse
import json
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.guest import select
from experiments.native_modality_v11.study.oracle import candidate_answer
from .guest import CPU_INPUTS,transaction
from .panel import cases,answer
from .verifier import Judge,wanted

class Wire:
    def __init__(self,serial):
        self.rows=serial;self.i=0
    def request(self,command):
        if command=="/confirm" and self.rows[self.i]["line"]=="/inspect":
            self.request("/inspect")
        row=self.rows[self.i];self.i+=1
        assert row["direction"]=="human" and row["line"]==command,(row,command)
        response=[]
        while self.i<len(self.rows) and self.rows[self.i]["direction"]=="guest":
            response.append(self.rows[self.i]["line"])
            self.i+=1
        assert select(response,"DONE"),response
        return response

def canonical(x):return json.loads(json.dumps(x))


def witnesses(record,c):
    """Check all logged alternative programs against replies and unanimous survivors."""
    lines=[r["line"] for r in record["serial"] if r["direction"]=="guest"]
    pool=record["tx"]["candidates"];answers=iter(record["tx"]["questions"])
    answered=[];live=[];alt=None;checks=0
    for i,line in enumerate(lines):
        if line.startswith("SURVIVORS "):live=list(map(int,line.split()[1:]))
        if line.startswith("COUNTERFACT "):
            assert alt is None
            receipt=list(map(int,line.split()[1:]));n=receipt[-1]
            alt=select(lines[i+1:i+1+n],"COUNTERFACT_ROW")
            assert len(alt)==n and live[0]==receipt[0] and len(live)==receipt[1]
            assert receipt[-2]==len(answered)
            for q,a in answered:
                assert a is not None and candidate_answer(alt,q,c["prior_slot0"])==tuple(a)
        if line.startswith("QUESTION "):
            given=next(answers);q=given["probe"]
            if alt is not None:
                for idx in live:
                    assert candidate_answer(pool[str(idx)]["rows"],q,c["prior_slot0"])==tuple(receipt[6:8])
                assert candidate_answer(alt,q,c["prior_slot0"])==tuple(receipt[8:10])!=tuple(receipt[6:8])
                checks+=1;alt=None
            answered.append((q,given["answer"]))
    assert next(answers,None) is None
    return checks

def check(path,c,judge):
    record=read(path)
    if record["setup_failed"]:
        assert c["prior_slot0"] and record["setup"]
        return (0,0,0,0,0)
    wire=Wire(record["serial"])
    tx=transaction(wire,c["prompt"],lambda q:wanted(c,q))
    assert wire.i==len(wire.rows)
    for k in ("waves","candidates","questions","id","selected","foundation"):
        if k in tx:assert canonical(tx[k])==record["tx"][k],(path,k)
    count=0
    for i,program in tx["candidates"].items():
        score=judge.score(program["rows"]);count+=score["test_count"]
        assert canonical(score)==record["candidate_scores"][str(i)],(path,i)
    chosen=tx["selected"]
    assert (canonical(judge.score(chosen["rows"])) if chosen else None)==record["score"]
    cpu=0;checks=Wire(record["extra_serial"])
    if chosen:
        last=0
        for (x,y),saved in zip(CPU_INPUTS,record["cpu"],strict=True):
            obs=checks.request(f"/run {x} {y}");v=select(obs,"RESULT")[0];st=select(obs,"STATE")[0]
            numerical=candidate_answer(chosen["rows"],(x,y,0,last,0,0),c["prior_slot0"])
            expected=None if c["ambiguous"] else answer(c,x,y,0,last)
            assert saved["input"]==[x,y] and saved["expected"]==expected
            assert numerical==(v[0],v[3] if not v[0] else 0)==tuple(saved["output"])
            assert v[6]==tx["foundation"]==saved["forwards"]
            if not v[0]:last=v[3]
            assert last==st[2]==saved["last"]
            cpu+=1
        assert select(checks.request(c["prompt"]),"REUSE")
    else:assert select(checks.request("/inspect"),"STATE")
    assert checks.i==len(checks.rows)
    return (len(tx["candidates"]),count,cpu,len(tx["questions"]),witnesses(record,c))

def replay(out):
    stats={}
    for c in cases():
        judge=Judge(c)
        for f in sorted(out.glob("*-"+ "*/"+c["id"]+".json.gz")):
            arm=f.parent.name
            counters=stats.setdefault(arm,[0,0,0,0,0,0])
            rec=check(f,c,judge)
            for i,n in enumerate((1,*rec)):counters[i]+=n
    assert stats
    return dict(columns=["requests","candidates","offline_tests","cpu_checks","replies","counterfactuals_checked"],arms=stats)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();d=replay(a.out);result=a.out/"semantic-replay.json"
    if a.check:assert d==read(result)
    else:write(result,d)
    print(d)
