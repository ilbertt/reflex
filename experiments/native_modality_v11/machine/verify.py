"""Mechanism and page invariants on a disposable, disconnected QEMU machine."""
import argparse
import json
from pathlib import Path
from .transport import Terminal


def records(lines, tag):
    return [list(map(int, row.split()[1:])) for row in lines if row.startswith(tag+" ")]


def verify(image, fixture=True):
    checks = {}
    with Terminal(image) as guest:
        def check(name, condition):
            if not condition:
                raise AssertionError((name, guest.transcript[-12:]))
            checks[name] = True
        def ask(cmd, status=0):
            rows = guest.request(cmd)
            check(cmd+" status "+str(status), records(rows,"DONE")[-1][0] == status)
            return rows
        def states():
            return records(ask("/inspect"),"STATE")
        def result(x,y):
            return records(ask(f"/run {x} {y}"),"RESULT")[0][3]
        def clarify(rows, fn):
            count=0
            while questions:=records(rows,"QUESTION"):
                _,x,y,acc,last,kind,nxt = questions[0]
                v=fn(x,y,acc,last)
                if kind and -(1<<31)<=v<(1<<31):
                    v=fn(nxt,y,v if kind==1 else acc,v if kind==2 else last)
                value=v if -(1<<31)<=v<(1<<31) else "overflow"
                rows=guest.request(f"/answer {value}")
                count+=1
                check("bounded number of requests",count<=3)
            check("ready gated on labelled example",bool(records(rows,"READY")))
            return rows
        check("empty boot",all(r[1:]==[0,0,0,0] for r in states()))
        protected=ask("/test")
        check("workspace tests",records(protected,"WORKSPACE_CHECK")==[[236,236]])
        pages=records(protected,"PAGES")[0]
        check("protected code and private model and state pages",pages[2:]==[0,1,1,9,9,9,11])
        if fixture:
            rows=ask("fixture-pair")
            check("duplicate and malformed graphs excluded",len(records(rows,"CANDIDATE"))==2 and len(records(rows,"SKIP"))==2)
            ask("/confirm",2)
            ask("/answer 2147483648",1)
            ask("/answer 1 extra",1)
            check("candidate execution preserved empty slots", all(r[1:]==[0,0,0,0] for r in states()))
            add=lambda x,y,a,l:x+y
            clarify(rows,add)
            ask("/run 3 4",4)
            ask("/confirm")
            check("candidate committed after confirmation", result(3,4)==7)
            rows=ask("fixture-pair")
            check("reuse without new generation",bool(records(rows,"REUSE")) and not records(rows,"GENERATE"))
            ask("/use 1")
            rows=ask("fixture-one")
            clarify(rows,lambda x,y,a,l:l+x)
            ask("/confirm")
            check("retained-state program",result(8,0)==8)
            pending=ask("/after 20 3 0")
            event=list(map(int,guest.wait_event(5).split()[1:]))
            check("timer executes without inference",event[:4]==[0,1,1,11])
            unrelated=states()[1]
            ask("/use 0")
            current=states()[0]
            rows=ask("/replace fixture-one")
            clarify(rows,lambda x,y,a,l:l+x)
            check("draft did not overwrite current state",states()[0]==current)
            ask("/confirm")
            check("update preserved prior LAST",result(3,0)==10)
            ask("/rollback")
            check("rollback preserved latest LAST",states()[0][2]==10)
            check("previous program restored",result(3,4)==7)
            ask("/use 2")
            clarify(ask("fixture-link"),lambda x,y,a,l:x+y)
            ask("/confirm")
            check("confirmed dependency execution",result(5,6)==11)
            ask("/use 0")
            rows=ask("/correct 0 123456",7)
            check("wrong answers trigger fresh wave and abstention",bool(records(rows,"INVALIDATED")) and any(a[0]==1 for a in records(rows,"GENERATE")))
            ask("/cancel")
            mem=records(ask("/memory"),"CONSTRAINT")
            check("correction survives cancelled revision",mem[0][-1]==123456)
            ask("/confirm",2)
            ask("/run 4 2",4)
            rows=ask("fixture-pair",7)
            check("contradicted executable not reused",not records(rows,"REUSE"))
            ask("/use 2")
            ask("/run 4 2",4)
            check("unrelated computation preserved across failures",states()[1]==unrelated)
            ask("/use 3")
            rows=ask("fixture-pair")
            rows=ask("/constraint 5 2 0 0 0 0 10")
            check("all-wrong initial set generated new evidence-compatible candidate",
                  bool(records(rows,"READY")) and any(a[0]==1 for a in records(rows,"GENERATE")))
            ask("/confirm")
            check("revised candidate multiplication",result(12,-5)==-60)
            ask("/run 2147483647 2",6)
            check("overflow preserved state",states()[3][2]==-60)
            ask("/after 100 3 4")
            ask("/revoke")
            event=list(map(int,guest.wait_event(5).split()[1:]))
            check("timer pin revoked",event[0]==2)
            ask("/run 2 3",4)
            ask("/reset")
            ask("fixture-pair")
            ask("/unknown",7)
            ask("/confirm",2)
            check("ambiguous decline kept workspace empty",all(r[1:]==[0,0,0,0] for r in states()))
            ask("/review 1")
            rows=ask("fixture-one")
            rows=ask("/answer 7")
            check("review uses the fixed independent observation",records(rows,"REVIEW_PROBE")==[[1]] and
                  records(rows,"QUESTION")==[[1,-3,5,11,-7,0,0]])
            ask("/confirm",2)
            rows=ask("/answer -10")
            check("review answered before confirmation",records(rows,"READY")[0][-1]==2)
            ask("/confirm")
            ask("/reset")
            rows=ask("fixture-one")
            rows=ask("/answer 7")
            check("reset restores primary mode",bool(records(rows,"READY")) and not records(rows,"REVIEW_PROBE"))
        return {"fixture":fixture,"checks":checks,"pages":pages,"transcript":guest.transcript,
                "command":guest.command,"cycles_per_ms":guest.cycles_per_ms}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--fixture",action="store_true")
    args=p.parse_args()
    evidence=verify(args.image,args.fixture)
    args.out.write_text(json.dumps(evidence,indent=2)+"\n")
    print("Successful checks",len(evidence["checks"]),flush=True)
