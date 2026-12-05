"""Fixed mechanism fixtures exercise notebook isolation, pin repair and atomic collection execution."""
import argparse
import json
from pathlib import Path
from .transport import Terminal
from experiments.native_modality_v12.machine.cohort import answer,select,transaction

def run(image,out,fixture):
    checks={}
    with Terminal(image) as t:
        def check(name,v):
            checks[name]=bool(v)
            if not v:raise AssertionError((name,t.transcript[-12:]))
        def cmd(s,code=0):
            r=t.request(s);check(f"{s} status {code}",select(r,"DONE")[0][0]==code);return r
        def install(slot,prompt,target):
            cmd(f"/use {slot}");r=transaction(t,prompt,lambda q:answer(target,q))
            check(f"confirmed {target} in {slot}",r.get("selected"));return r
        try:
            rows=cmd("/inspect");check("all slots empty",all(s[1:]==[0,0,0,0] for s in select(rows,"STATE")))
            rows=cmd("/test");check("protected workspace",select(rows,"WORKSPACE_CHECK")==[[236,236]])
            check("protected model pages",select(rows,"PAGES")[0][2:]==[0,1,1,9,9,9,11])
            if fixture:
                cmd("/discover 0");install(0,"fixture-pair","sum")
                cmd("/use 1");r=transaction(t,"fixture-link",lambda q:answer("sum",q));check("real linked fixture",r["selected"])
                cmd("/put 0 2 4 0");cmd("/bind 0 0 0 -1 3 0")
                check("provisional calculation",select(cmd("/preview 0"),"CELL_PREVIEW")[0]==[0,0,3,3])
                cmd("/eval 0",2);cmd("/accept 0 4",7);cmd("/accept 0 3")
                check("confirmed typed inputs",select(cmd("/eval 0"),"CELL_RESULT")[0][2:6]==[0,3,0,3])
                cmd("/use 0");install(0,"/replace fixture-one","last")
                check("dependent does not run with contradicted examples",not select(cmd("/use 1"),"REUSE") and select(cmd("/run 1 4",4),"RESULT")[0][0]==4)
                cmd("/eval 0",2);check("retained data",select(cmd("/get 0"),"I32S")==[[2,4,0]])
                check("stored counterexample",bool(select(cmd("/memory"),"COUNTEREXAMPLE")))
                cmd("/use 0");rows=cmd("/rollback")
                check("dependent rechecked on rollback",select(rows,"OP_RECHECK")[0][1]==0 and select(rows,"CELL_RECHECK")[0][1]==0)
                cmd("/use 1");check("dependent repaired by supported computation",select(cmd("/run 1 4"),"RESULT")[0][3]==5)
                cmd("/put 0");check("empty iteration",select(cmd("/eval 0"),"CELL_RESULT")[0][3]==0)
                cmd("/put 0 2 4 0");cmd("/bind 0 0 0 0 0 0");cmd("/accept 0 4")
                check("gate skips zero",select(cmd("/eval 0"),"CELL_RESULT")[0][7]==2)
                cmd("/undo-cell 0");check("rolled back cell retained latest state",select(cmd("/cell 0"),"CELL_META")[0][10]==4)
                cmd("/put 0 2147483647");rows=cmd("/eval 0",6)
                check("overflow leaves retained state",select(rows,"CELL_RESULT")[0][4:6]==[4,4])
                cmd("/put 0 2");cmd("/tick 0 70");cmd("/put 0 99")
                check("pending immutable snapshot rejects data edit",t._line(3).startswith("CELL_EVENT 0 ") and t.transcript[-1]["line"].split()[3]=="2")
                cmd("/tick 0 30");raw=t._line(3);check("true timer executes",raw.split()[3:5]==["0","102"])
                cmd("/records 1");cmd("/append 1 4 -8");cmd("/append 1 -3 9")
                cmd("/bind 1 1 0 -1 777 0");cmd("/accept 1 6");cmd("/onappend 1")
                rows=cmd("/append 1 5 -9");check("paired event uses per-record y",select(rows,"CELL_EVENT")[0][2:4]==[0,-4])
                cmd("/append 0 2 3",3)
                for i in range(61):cmd("/append 1 0 0")
                cmd("/append 1 0 0",5)
                cmd("/reset");cmd("/get 0",4);cmd("/eval 0",2)
        finally:
            out.write_text(json.dumps({"checks":checks,"transcript":t.transcript,"fixture":fixture},indent=2)+"\n")
    print("verified",len(checks),"checks",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--fixture",action="store_true");a=p.parse_args();run(a.image,a.out,a.fixture)
