"""Validate saved hardware executions and both live native scoring generations without timing assumptions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from . import native_cpu,suite
from .pool_audit import inspect,install
from .schedule_abi import PolicyDevice

def verify(data):
    out={}
    for host in ("mac","linux"):
        report=json.loads((data/"native"/(host+".json")).read_text())
        good=[];correct=[]
        live=suite.cases("live")
        for r in report["cases"]:
            c=next(c for c in live if c.id==r["id"])
            w=PolicyDevice(suite.catalog(c))
            if r["expected_revision"]:
                prev=next(x for x in report["cases"] if x["id"]==live[0].id and x["form"]=="original")
                # Previous policy used the new volume's own handles; replay its original packets after
                # relocating only the explicit BIND handles between the two known initial catalogs.
                old={h:k for h,k,_ in suite.catalog(live[0])};new={k:h for h,k,_ in suite.catalog(c)}
                # Fresh model inference can depend on the catalog permutation. This prior is useful
                # only to establish a valid revision: installation fully replaces all nodes and bindings.
                from . import schedule_abi as abi
                for packet in prev["packets"]:
                    w.step([int(abi.A.BIND),new[old[packet[1]]]] if packet[:1]==[abi.A.BIND] else packet)
            receipts=[list(w.step(p)) for p in r["packets"]]
            assert receipts==r["receipts"]
            if not r["installed"]:continue
            n=r["native"];assert not n["privileged_executor"] and n["imported_host_functions"]==n["linear_memories"]==n["guest_tables"]==0
            assert hashlib.sha256(w.dump()).hexdigest()==n["source_image_sha256"]
            assert hashlib.sha256(native_cpu.compile_score(w.program)).hexdigest()==n["binary_module_sha256"]
            assert any("x" in x["protection"] for x in n["mappings"])
            assert not any("x" in x["protection"] and "w" in x["protection"] for x in n["mappings"])
            rng=random.Random(606)
            test=[[rng.randrange(1,5),rng.randrange(8),rng.randrange(16),rng.randrange(3),rng.randrange(24),
                  rng.randrange(32),rng.randrange(500),rng.randrange(2),rng.randrange(1,8)] for _ in range(512)]
            answers=[w.decide(fields) for fields in test]
            assert hashlib.sha256(bytes(int(v)&255 for a in answers for v in a)).hexdigest()==n["result_sha256"]
            assert r["semantic_success"]==suite.check(c,r["packets"],revision=r["expected_revision"])["success"]
            good.append(n["comparisons"]);correct.append(r["semantic_success"])
        results={}
        for tag in ("-pool-pilot","-pool"):
            with gzip.open(data/"native"/(host+tag+".json.gz"),"rt") as f:trial=json.load(f)
            parts=[]
            for row in trial["runs"]:
                c=suite.cases("live")[0];cat=suite.catalog(c);t=row["case"]
                checked=inspect(t,c,row["initial_packets"]);programs={}
                w,ok,_=install(cat,row["initial_packets"])
                if ok:programs[w.program.revision]=w
                if t["edit"]:
                    v,ok,_=install(cat,t["edit"]["packets"],w)
                    if ok:programs[v.program.revision]=v
                n=0
                for phase in row["phases"]:
                    assert phase["rx"]>0 and phase["wx"]==0 and phase["uid"]>0
                    ref=programs[phase["revision"]]
                    for fields,result in phase["queries"]:
                        assert result==list(map(int,ref.decide(fields)));n+=1
                assert checked["outputs"]==t["counts"]["correct_outputs"]
                parts.append(dict(form=row["form"],candidate_decisions=n,revisions=len(row["phases"]),checked=checked,
                                  initial=t["semantics"]["success"],revised=t["edit"]["semantic"]["success"] if t["edit"] else False))
            results[tag]=parts
        out[host]=dict(arch=trial["architecture"],installed=len(good),correct_policy_count=sum(correct),native_comparisons=sum(good),dispatch=results)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(verify(a.data),indent=2,sort_keys=True)+"\n")
