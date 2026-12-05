"""Derive the fixed retrospective case-E notebook dialogue from live, answer-only exploration."""
import argparse
import json
from pathlib import Path
from .transport import Terminal
from .cohort import answer,select,transaction,PROMPTS

def run(image,out):
    log={"complete":False,"case":"E"}
    with Terminal(image) as t:
        def cmd(s,code=0):
            rows=t.request(s);assert select(rows,"DONE")[0][0]==code,(s,rows[-15:]);return rows
        def learn(slot,text,goal):
            cmd(f"/use {slot}");r=transaction(t,text,lambda q:answer(goal,q))
            assert r["selected"],(text,r);return r
        try:
            cmd("/reset");cmd("/discover 0")
            learn(0,PROMPTS["product"],"product")
            learn(1,PROMPTS["square"],"square")
            cmd("/use 2");cmd("/memo 3");cmd("/discover 5")
            text="Square the product of the two supplied readings."
            r=learn(2,text,"E")
            assert r["selected"]["source"]==12 and [z[1] for z in r["selected"]["rows"] if z[0]==12]==[0,1],r
            log["composition"]=r["selected"]
            assert select(cmd("/probe -2 5 123 -6"),"PROBE_RESULT")[0][-2:]==[0,100]
            cmd("/put 0 2 -3 4");cmd("/bind 0 0 2 -1 2 0");cmd("/preview 0")
            cmd("/accept 0 63",7);cmd("/accept 0 64")
            assert select(cmd("/eval 0"),"CELL_RESULT")[0][3:6]==[64,0,64]
            cmd("/put 1 -2 1 -4");cmd("/bind 1 1 2 -1 3 0");cmd("/accept 1 144")
            cmd("/tick 1 30");ev=t._line(5);assert ev.startswith("CELL_EVENT ") and ev.split()[4]=="144",ev
            assert select(cmd(text),"REUSE")
            cmd("/use 0");cmd("/discover 0");cmd("/memo 2")
            learn(0,"/replace "+PROMPTS["sum"],"sum")
            cmd("/use 2");cmd("/run 2 3",4);cmd("/eval 0",2);cmd("/eval 1",2)
            assert select(cmd("/memory"),"COUNTEREXAMPLE")
            cmd("/use 0");rr=cmd("/rollback")
            assert any(r[1]==0 for r in select(rr,"OP_RECHECK")) and len(select(rr,"CELL_RECHECK"))==2,rr
            cmd("/use 2");cmd("/memory")
            assert select(cmd("/probe -2 5 123 -6"),"PROBE_RESULT")[0][-2:]==[0,100]
            assert select(cmd("/eval 1"),"CELL_RESULT")[0][3:6]==[144,144,144]
            assert select(cmd("/get 0"),"I32S")==[[2,-3,4]] and select(cmd("/get 1"),"I32S")==[[-2,1,-4]]
            assert select(cmd(text),"REUSE")
            cmd("/cell 0");cmd("/cell 1");log["complete"]=True
        finally:
            log.update({"transcript":t.transcript,"cycles_per_ms":t.cycles_per_ms,"boot_ns":t.boot_ns})
            out.write_text(json.dumps(log,indent=2)+"\n")
    print("verified fresh generated composition in two retained collections",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();run(a.image,a.out)
