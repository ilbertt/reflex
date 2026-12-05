"""Elicit a new numerical notebook from a fresh neural guest and retain all failures."""
import argparse
import json
from pathlib import Path
from .transport import Terminal
from .cohort import answer,select,transaction,checked

def outcome(name,q):
    if name!="sum_squares":return answer(name,q)
    x,y,a,last,k,n=q
    try:
        v=checked(a+checked(x*x))
        if k:v=checked((v if k==1 else a)+checked(n*n))
        return 0,v
    except OverflowError:return 6,0

def demo(t,out):
    log={"complete":False}
    steps=[]
    def command(s,code=0):
        rows=t.request(s);assert select(rows,"DONE")[0][0]==code,(s,rows[-6:])
        return rows
    def learn(slot,text,name):
        command(f"/use {slot}")
        r=transaction(t,text,lambda q:outcome(name,q));steps.append({"prompt":text,"goal":name,"result":r})
        if not r["selected"]:raise RuntimeError(("unresolved",text))
        return r
    try:
        command("/inspect");command("/discover 5");command("/memo 2")
        learn(0,"Subtract the second input from the first.","sub")
        learn(1,"Keep a running total by adding the incoming x to the accumulator.","acc")
        command("/put 0 2 0 -3 4")
        command("/bind 0 0 1 0 0 1");command("/preview 0");command("/accept 0 3")
        assert select(command("/eval 0"),"CELL_RESULT")[0][3:8]==[3,0,3,1,3]
        command("/put 0 0 5 2")
        assert select(command("/eval 0"),"CELL_RESULT")[0][3:8]==[10,3,10,2,2]
        learn(2,"Accumulate the square of each incoming x in the running total.","sum_squares")
        command("/bind 0 0 2 0 0 1");command("/accept 0 38",7);command("/accept 0 39")
        assert select(command("/get 0"),"I32S")==[[0,5,2]]
        command("/tick 0 30")
        event=t._line(5);assert event.startswith("CELL_EVENT ") and list(map(int,event.split()[1:]))[2:6]==[0,39,10,39],event
        command("/undo-cell 0")
        assert select(command("/eval 0"),"CELL_RESULT")[0][3:6]==[46,39,46]
        command("/memory");command("/cell 0")
        command("/put 1 -3 0 3 6");command("/bind 1 1 2 0 3 0");command("/accept 1 45")
        assert select(command("/eval 1"),"CELL_RESULT")[0][3:8]==[45,0,45,1,3]
        assert select(command("Accumulate the square of each incoming x in the running total."),"REUSE")
        command("/cell 1");command("/get 0");command("/get 1")
        log["complete"]=True
    finally:
        log.update({"stages":steps,"transcript":t.transcript,"cycles_per_ms":t.cycles_per_ms,"boot_ns":t.boot_ns})
        out.write_text(json.dumps(log,indent=2)+"\n")
    print("verified fresh generated notebook",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    with Terminal(a.image) as t:demo(t,a.out)
