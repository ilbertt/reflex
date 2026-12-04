"""Compare complete replay outcomes with the released evidence independent of execution timing."""
import argparse
import gzip
import json
from pathlib import Path


def load(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as file:
        return json.load(file)


def semantic_trace(events):
    kept=[]
    for event in events:
        line=event["line"]
        first=line.split(" ",1)[0]
        if event["direction"]=="guest":
            if first in ("EXEC","TOTAL","GEN_TICKS","TRIAL_TICKS","CUMULATIVE_TRIAL_TICKS"):
                continue
            if line.startswith("REFLEX11 READY "):
                line="REFLEX11 READY"
        kept.append((event["direction"],line))
    return kept


def normalize(data):
    if isinstance(data,list):
        return [normalize(x) for x in data]
    if not isinstance(data,dict):
        return data
    result={}
    for key,v in data.items():
        if key in ("seconds","boot_ns","cycles_per_ms","timing_seconds"):
            continue
        if key=="command" and isinstance(v,list):
            # Host argument paths vary by checkout. Check offline transport explicitly.
            assert "-nic" in v and v[v.index("-nic")+1]=="none",v
            continue
        result[key]=semantic_trace(v) if key=="transcript" else normalize(v)
    return result


def challenge(data):
    tx=data["transaction"]
    return {key:data[key] for key in ("id","exact","committed","questions","extra")} | {
        "selected":tx["selected"],"questions_before_confirmation":tx["questions"],
        "generations":tx["waves"],"candidates":tx["candidates"],"foundation":tx["foundation"]}

def trials(data):
    rows=data["trials"]
    assert all(len(r)==11 and isinstance(r[-1],int) and r[-1]>=0 for r in rows)
    return data | {"trials":[r[:-1] for r in rows]}

def memory_grid(data):
    return [{k:r[k] for k in ("mode","ram_mib","reached_ready","verified")} for r in data]

def compare(old,new,project=normalize):
    a=project(load(old));b=project(load(new))
    if a!=b:
        differences=[]
        def walk(a,b,path):
            if a==b or len(differences)>=3:
                return
            if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
                for key in a:
                    walk(a[key],b[key],path+[str(key)])
            elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)) and len(a)==len(b):
                for i,(l,r) in enumerate(zip(a,b)):
                    walk(l,r,path+[str(i)])
            else:
                differences.append((".".join(path),str(a)[:140],str(b)[:140]))
        walk(a,b,[])
        raise AssertionError((str(old),str(new),differences))
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old",type=Path);parser.add_argument("new",type=Path)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--challenge",action="store_const",dest="compare_mode",const="challenge")
    group.add_argument("--trials",action="store_const",dest="compare_mode",const="trials")
    group.add_argument("--ram",action="store_const",dest="compare_mode",const="ram")
    args=parser.parse_args()
    project={None:normalize,"challenge":challenge,"trials":trials,"ram":memory_grid}[args.compare_mode]
    if args.old.is_dir():
        names=sorted(p.name for p in args.old.glob("*.json.gz"))
        newer=sorted(p.name for p in args.new.glob("*.json.gz"))
        assert names and names==newer,(names,newer)
        for name in names:
            compare(args.old/name,args.new/name,project)
        print("Matched",len(names),"complete numerical interaction records.")
    else:
        compare(args.old,args.new,project)
        print("Matched",args.old.name,flush=True)


if __name__=="__main__":
    main()
