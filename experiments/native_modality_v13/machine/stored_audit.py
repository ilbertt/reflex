"""Find counterexamples to prior stored functions using only recorded guest outputs."""
import argparse
import gzip
import json
from pathlib import Path
from .lifetime import CASES,answer

def audit(folder):
    result={}
    for mode in range(6):
        result[mode]={}
        for name,(_,_,prompt) in CASES.items():
            with gzip.open(folder/f"{name}.{mode}.json.gz","rt") as f:raw=json.load(f)
            stored={};witness={}
            for e in raw["transcript"]:
                line=e["line"]
                if e["direction"]=="human":
                    if line=="/reset":stored={};witness={}
                    if line==prompt:break
                if line.startswith("INSTALL "):
                    slot,rev,*_=map(int,line.split()[1:]);stored[slot]=rev;witness.pop(slot,None)
                if line.startswith("PROBE_RESULT "):
                    slot,rev,x,y,acc,last,st,v=map(int,line.split()[1:])
                    target=answer(name,[x,y,acc,last,0,0])
                    if slot in stored and rev==stored[slot] and slot not in witness and [st,v]!=target:
                        witness[slot]=dict(revision=rev,input=[x,y,acc,last],actual=[st,v],later_goal=target)
            assert sorted(witness)==sorted(stored),(name,mode,stored,witness)
            result[mode][name]=witness
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--folder",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(audit(a.folder),indent=2)+"\n")
