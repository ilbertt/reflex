"""Drive independently authored intentions over an unmodified offline serial terminal."""
import argparse
import json
from pathlib import Path
import time
from ..bench.panel import cases,answer
from ..machine.transport import Terminal
from .experiment import read,write
from .oracle import Judge,target_answer,candidate_answer
from experiments.native_modality_v10.learn.oracle import value

def select(lines,label):
    return [list(map(int,l.split()[1:])) for l in lines if l.startswith(label+" ")]

def transaction(t,text,reply,initial_lines=None):
    pool={};questions=[];waves=[];start=time.monotonic_ns();lines=t.request(text) if initial_lines is None else initial_lines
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
            lines=t.request(cmd);continue
        ready=select(lines,"READY")
        if ready:
            i=ready[0][0];lines=t.request("/confirm")
            install=select(lines,"INSTALL");assert len(install)==1
            return dict(selected=pool[i],id=i,questions=questions,waves=waves,candidates=pool,
                        foundation=select(lines,"DONE")[0][4],seconds=(time.monotonic_ns()-start)/1e9)
        assert select(lines,"ABSTAIN"),lines[-10:]
        return dict(selected=None,questions=questions,waves=waves,candidates=pool,
                    foundation=select(lines,"DONE")[0][4],seconds=(time.monotonic_ns()-start)/1e9)

def main(image,out,host,start,step,replay=False):
    out.mkdir(exist_ok=True,parents=True);all_cases=cases();byid={r["id"]:r for r in read(host)} if host else {}
    records=[]
    with Terminal(image) as t:
        for c in all_cases[start::step]:
            line0=len(t.transcript);t.request("/reset");callee=c.get("prior_slot0")
            if callee:
                prior=transaction(t,"Square x.",lambda q:candidate_answer(callee,q))
                assert prior["selected"] is not None
                assert all(candidate_answer(prior["selected"]["rows"],q)==candidate_answer(callee,q) for q in Judge(c).probes)
                t.request("/use 1")
            tx=transaction(t,c["prompt"],lambda q:target_answer(c,q));chosen=tx["selected"]
            expected=byid.get(c["id"],{}).get("arms",{}).get("information_with_revision")
            predicted=chosen["rows"] if chosen else None
            checks=[];last=0;run_ok=True;kept=0;previous_forwards=tx["foundation"]
            hidden=Judge(c)
            if chosen:
                for n,q in enumerate(hidden.probes):
                    x,y=q[:2]
                    if n%7==3 and c["fold"]:
                        xs=[x,-3,1,7];cmd="/fold "+" ".join(map(str,xs))
                        def fold(fn):
                            a=0
                            for item in xs:
                                a=fn(item,0,a,last)
                                if a is None:break
                            return a
                        want=fold(lambda *args:answer(c,*args))
                        numerical=fold(lambda *args:value(predicted,*args,callee))
                    else:
                        cmd=f"/run {x} {y}";want=answer(c,x,y,0,last);numerical=value(predicted,x,y,0,last,callee)
                    response=t.request(cmd)
                    rc,_,_,out_value,_,_,f=select(response,"RESULT")[0]
                    got=out_value if rc==0 else None;assert rc in (0,6) and f==previous_forwards
                    assert got==numerical,(c["id"],cmd,got,numerical)
                    run_ok &= want==got
                    if rc==0:last=got
                    state=select(response,"STATE")[0];assert state[2]==last
                    checks.append(dict(command=cmd,expected=want,actual=got,revision=state[1],last=state[2],forwards=f))
                again=t.request(c["prompt"]);assert select(again,"REUSE") and select(again,"DONE")[0][4]==previous_forwards
                kept=1
            else:
                r=t.request("/run 3 2");assert select(r,"RESULT")[0][0]!=0
            exact=hidden.assess(predicted)["exact"] if chosen else c["ambiguous"]
            stored=dict(id=c["id"],transaction=tx,held_exact=exact,direct_tests=len(checks),cpu_outputs_agree=run_ok,
                        cache_reuse=kept,host_program_match=expected is None or expected["rows"]==predicted,checks=checks,
                        transcript=t.transcript[line0:])
            if expected:
                tr=byid[c["id"]]["traces"]["information_with_revision"]
                stored["host_questions_match"]=[q["probe"] for q in tr["questions"]]==[q["probe"] for q in tx["questions"]]
            records.append(stored)
            dest=out/(c["id"]+".json.gz")
            if replay:
                stored=json.loads(json.dumps(stored))
                before=read(dest)
                for k in ("held_exact","checks","host_program_match","host_questions_match"):
                    assert before.get(k)==stored.get(k),(k,c["id"])
                for k in ("selected","questions","waves","candidates"):
                    assert before["transaction"][k]==stored["transaction"][k],(k,c["id"])
            else:write(dest,stored)
            print(c["id"],bool(chosen),exact,stored["host_program_match"],len(checks),round(tx["seconds"],2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--host",type=Path);p.add_argument("--start",type=int,default=0);p.add_argument("--step",type=int,default=1)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    host=a.host or a.out.parent/"comparisons.json.gz"
    main(a.image,a.out,host if host.exists() else None,a.start,a.step,a.replay)
