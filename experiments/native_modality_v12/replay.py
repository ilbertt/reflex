"""Verify notebook serialization and parse the paired stock textual baseline from raw generations."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def load(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as stream:
        return json.load(stream)


def semantic(data):
    if isinstance(data,list):
        return [semantic(x) for x in data]
    if not isinstance(data,dict):
        return data
    result={}
    for k,v in data.items():
        if k=="checkpoint_sha256":
            assert len(v)==64 and all(c in "0123456789abcdef" for c in v)
            continue
        if k=="checkpoint_bytes":
            assert isinstance(v,int) and v>0
            continue
        if k in ("seconds","boot_ns","boot_ms","through_last_receipt_s","cycles_per_ms","tsc_per_ms","timing_seconds"):
            continue
        if k=="command" and isinstance(v,list):
            assert "-nic" in v and v[v.index("-nic")+1]=="none"
            continue
        if k in ("transcript","serial") and isinstance(v,list):
            events=[]
            for e in v:
                line=e["line"]
                if e["direction"]=="guest":
                    tag=line.split(" ",1)[0]
                    if tag.endswith("_TICKS") or tag in ("TOTAL","EXEC"):continue
                    if "REFLEX12 READY " in line:line="REFLEX12 READY"
                events.append([e["direction"],line])
            result[k]=events
        else:result[k]=semantic(v)
    return result


def compare(a,b):
    if a.is_dir():
        names=sorted(p.name for p in a.glob("*.json.gz"))
        assert names and names==sorted(p.name for p in b.glob("*.json.gz"))
        for name in names:compare(a/name,b/name)
        return
    old,new=semantic(load(a)),semantic(load(b))
    if old!=new:
        def mismatch(x,y,path):
            if isinstance(x,dict) and isinstance(y,dict) and x.keys()==y.keys():
                for k in x:
                    if x[k]!=y[k]:return mismatch(x[k],y[k],path+[str(k)])
            if isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
                for i,(l,r) in enumerate(zip(x,y)):
                    if l!=r:return mismatch(l,r,path+[str(i)])
            return ".".join(path),str(x)[:140],str(y)[:140]
        raise AssertionError((str(a),mismatch(old,new,[])))
    print("Matched",a.name,flush=True)

def hardware(prior,fresh,mode):
    a,b=load(prior),load(fresh)
    if mode=="ram":
        def result(rows):return [{k:r[k] for k in ("mode","ram_mib","reached_ready","verified")} for r in rows]
    else:
        def result(r):
            stable={k:v for k,v in r.items() if k not in ("calibrated_tsc_per_ms","constructor_ticks","head_ticks",
                    "final_trial_ticks","guest_runtime_us","host_transaction_us")}
            for name in ("guest_runtime_us","host_transaction_us"):
                sample=r[name]
                assert 0<sample["min"]<=sample["median"]<=sample["p95"]<=sample["max"]
                stable[name]=sample["n"]
            return semantic(stable)
    assert result(a)==result(b),mode
    print("Matched",mode,"outcomes",flush=True)


def frozen(folder):
    for name in ("FROZEN.sha256","TRANSFER.sha256"):
        manifest=folder/name
        entries=manifest.read_text().splitlines()
        assert entries
        for line in entries:
            digest,filename=line.split(maxsplit=1)
            assert Path(filename).name==filename and not filename.startswith(".")
            assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==digest,filename
        print("Verified",name,"against",len(entries),"preregistered files.")


def textual(path):
    from experiments.native_modality_v10.learn.text_baseline import parse
    from experiments.native_modality_v10.learn.oracle import typed
    from .study.cohorts import all_cases
    src=load(path)
    cases=all_cases()
    assert len(src)==len(cases)
    checks=0
    for case,r in zip(cases,src,strict=True):
        assert r["id"]==case["id"] and len(r["samples"])==4
        programs=[]
        for sample in r["samples"]:
            try:rows=parse(sample["text"])
            except (ValueError,TypeError,SyntaxError,KeyError,RecursionError):rows=None
            good=bool(rows) and typed(rows,case.get("prior_slot0"))
            assert rows==sample["parsed"] and good==sample["executable"],r["id"]
            if good:programs.append(dict(rows=rows,source=6,rank=sample["rank"]))
            checks+=1
        assert programs==r["candidates"]
    print("Reparsed",checks,"stock textual generations",flush=True)

def record(transcript,dest):
    evidence=load(transcript)
    assert evidence["completed"] and evidence["reuse"]
    header=dict(version=2,width=110,height=34,title="Reflex v12 verified notebook",
                env={"SHELL":"Reflex UART","TERM":"xterm-256color"})
    with dest.open("w") as out:
        print(json.dumps(header),file=out)
        for event in evidence["transcript"]:
            line=event["line"]
            if event["direction"]=="human":line="> "+line
            print(json.dumps([round(event["ns"]/1e9,6),"o",line+"\r\n"]),file=out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    c=sub.add_parser("compare");c.add_argument("old",type=Path);c.add_argument("new",type=Path)
    t=sub.add_parser("textual");t.add_argument("records",type=Path)
    c=sub.add_parser("freeze");c.add_argument("folder",type=Path)
    c=sub.add_parser("record");c.add_argument("transcript",type=Path);c.add_argument("dest",type=Path)
    c=sub.add_parser("hardware");c.add_argument("mode",choices=("ram","latency"));c.add_argument("old",type=Path);c.add_argument("new",type=Path)
    a=p.parse_args()
    if a.action=="compare":compare(a.old,a.new)
    elif a.action=="freeze":frozen(a.folder)
    elif a.action=="record":record(a.transcript,a.dest)
    elif a.action=="hardware":hardware(a.old,a.new,a.mode)
    else:textual(a.records)
