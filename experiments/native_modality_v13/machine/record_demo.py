"""Elicit a human-answer-only development dialogue, then seal its serial inputs."""
import argparse
import json
from pathlib import Path
from .lifetime import tx,select
from .transport import Terminal

def generate(image,out,script,legacy=False):
    stages=[];trace=[]
    with Terminal(image) as t:
        def cmd(s,status=0):
            r=t.request(s);assert select(r,"DONE")[0][0]==status,(s,r[-10:])
            return r
        def learn(slot,text,name):
            cmd(f"/use {slot}");stage=tx(t,text,name);stages.append(stage)
            if not stage["selected"]:raise RuntimeError((name,text))
            return stage["selected"]
        try:
            cmd("/reset");cmd("/inspect");cmd("/trace 1")
            cmd("/discover 0" if legacy else "/synth 3");cmd("/ask 3");cmd("/limits 8192 60000")
            product="Multiply the two inputs."
            learn(0,product,"product")
            cmd("/memo 3" if legacy else "/memo 4")
            if legacy:cmd("/discover 5")
            text="Keep a running total by adding the product of the two readings to the accumulator."
            p=learn(1,text,"weighted")
            assert any(r[0]==12 and r[1]==0 for r in p["rows"]),p
            gate="Subtract the second input from the first."
            cmd("/memo 2");learn(2,gate,"sub")
            learn(3,"Keep a running total by adding the incoming x to the accumulator.","acc")
            cmd("/records 0");cmd("/append 0 2 5");cmd("/append 0 4 4");cmd("/append 0 -3 2")
            cmd("/bind 0 0 1 2 0 0");cmd("/preview 0");cmd("/accept 0 5",7);cmd("/accept 0 4");cmd("/onappend 0")
            assert select(cmd("/append 0 7 -2"),"CELL_EVENT")[0][2:4]==[0,-10]
            cmd("/bind 0 0 1 -1 0 0");cmd("/accept 0 6");cmd("/eval 0");cmd("/undo-cell 0");cmd("/onappend 0")
            cmd("/use 1");cmd("/memory")
            cmd("/use 3");before=select(cmd("/memory"),"OP_META")[0]
            cmd("/use 0");learn(0,"/replace Add the two input numbers.","sum")
            cmd("/eval 0",2);cmd("/use 1");cmd("/memory");cmd("/use 0");cmd("/rollback")
            assert select(cmd("/eval 0"),"CELL_RESULT")[0][2:4]==[0,-10]
            cmd("/use 3");assert select(cmd("/memory"),"OP_META")[0]==before
            cmd("/use 1");cmd(text);cmd("/onappend 0");cmd("/cell 0");cmd("/get 0")
        finally:
            trace=t.transcript;out.write_text(json.dumps(dict(stages=stages,transcript=trace,cycles_per_ms=t.cycles_per_ms,boot_ns=t.boot_ns),indent=2)+"\n")
    steps=[]
    important={"DONE","CANDIDATE","QUESTION","READY","INSTALL","CELL_RESULT","CELL_PREVIEW","CELL_EVENT","CELL_CONFIRMED","CELL_COUNTEREXAMPLE","OP_RECHECK","CELL_RECHECK","REUSE","RECORD_Y","I32S","OP_META","OP_PIN","COUNTEREXAMPLE","CELL_META","ON_APPEND"}
    for e in trace:
        if e["direction"]=="human":steps.append(dict(send=e["line"],expect=[]))
        elif steps and e["line"].split()[0] in important:steps[-1]["expect"].append(e["line"])
    script.write_text(json.dumps(dict(steps=steps),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("image","out","script"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--legacy",action="store_true");a=p.parse_args();generate(a.image,a.out,a.script,a.legacy)
