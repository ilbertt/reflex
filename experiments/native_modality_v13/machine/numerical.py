"""Verify numerical candidate rows, host UART inputs, and symbols used by the frozen production build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

def audit(kernel,transcript,script):
    syms={r.split()[-1] for r in subprocess.check_output([os.environ.get("LLVM_NM","llvm-nm"),"--defined-only",str(kernel)],text=True).splitlines() if r.strip()}
    required={"guest_main","v11_generate","lm_forward","v12_augment","v12_choose","v12_propose","v12_revalidate","v12_eval","v13_propose","v13_score","v13_witness","v13_install","v13_record","v10_trial","v10_run","v10_install"}
    assert required<=syms and not ({"system","execve","popen"}&syms) and not any(s.startswith("fixture_") for s in syms)
    data=json.loads(transcript.read_text());assert data["completed"]
    assert data["script_sha256"]==hashlib.sha256(script.read_bytes()).hexdigest()
    tx=[e["line"] for e in data["transcript"] if e["direction"]=="human"]
    assert tx==[s["send"] for s in json.loads(script.read_text())["steps"] if "send" in s]
    g=[e["line"] for e in data["transcript"] if e["direction"]=="guest"];graphs=rows=0;sources=set()
    for i,line in enumerate(g):
        if line.startswith("CANDIDATE "):
            idx,src,rank,n=map(int,line.split()[1:]);assert 0<=idx<48 and 1<=n<=16 and 1<=src<=13
            sources.add(src);graphs+=1
            for r in g[i+1:i+1+n]:
                assert r.startswith("ROW ");op,a,b,c=map(int,r.split()[1:]);assert 1<=op<=12;rows+=1
    assert bool({12,13}&sources) and rows==sum(r.startswith("ROW ") for r in g) and graphs>0
    assert data["command"][data["command"].index("-nic")+1]=="none"
    return {"script_hash":data["script_sha256"],"numeric_graphs":graphs,"numeric_rows":rows,"sources":sorted(sources),
            "required_symbols":sorted(required),"fixture_symbols":0,"all_host_inputs_match_fixed_script":True,
            "network_device":False,"scope":"Executed paths and static symbol checks for this released ELF."}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--kernel64",required=True,type=Path);p.add_argument("--transcript",required=True,type=Path)
    p.add_argument("--script",default=Path(__file__).with_name("sealed-records.json"),type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(audit(a.kernel64,a.transcript,a.script),indent=2)+"\n")
