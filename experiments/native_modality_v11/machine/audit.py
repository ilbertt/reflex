"""Audit the freestanding symbol set and the observable model-to-execution path in the sealed run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def audit(symbols,transcript,script):
    nm=os.environ.get("LLVM_NM","llvm-nm")
    def names(option):
        output=subprocess.check_output([nm,option,str(symbols)],text=True)
        return {line.split()[-1] for line in output.splitlines() if line.split()}
    present=names("--defined-only")
    required={"guest_main","v11_generate","v11_from_features","v10_compact_features","lm_forward",
              "v11_choose","v10_trial","v11_confirm","v10_install","v10_run"}
    assert required<=present and not ({"main","system","popen","execve"}&present)
    assert not any(name.startswith("fixture_") for name in present)
    data=json.loads(transcript.read_text())
    steps=json.loads(script.read_text())["steps"]
    assert data["completed"] and data["script_sha256"]==hashlib.sha256(script.read_bytes()).hexdigest()
    tx=[e["line"] for e in data["transcript"] if e["direction"]=="human"]
    assert tx==[s["send"] for s in steps if "send" in s]
    assert data["command"][data["command"].index("-nic")+1]=="none"
    guests=[e["line"] for e in data["transcript"] if e["direction"]=="guest"]
    installs=sum(line.startswith("INSTALL ") for line in guests)
    waves=sum(line.startswith("GENERATE ") for line in guests)
    nrows=0;ncandidates=0
    for i,line in enumerate(guests):
        if line.startswith("CANDIDATE "):
            index,source,rank,n=map(int,line.split()[1:])
            assert index>=0 and 1<=source<=5 and rank>=1 and 1<=n<=16
            rows=guests[i+1:i+1+n]
            assert len(rows)==n
            for row in rows:
                assert row.startswith("ROW ")
                fields=list(map(int,row.split()[1:]))
                assert len(fields)==4 and 1<=fields[0]<=12
            ncandidates+=1;nrows+=n
    assert ncandidates>0 and waves>0 and installs>0
    assert nrows==sum(line.startswith("ROW ") for line in guests)
    return {"script_sha256":data["script_sha256"],"numeric_candidates":ncandidates,"numeric_rows":nrows,
            "model_generations":waves,"confirmed_installs":installs,"required_symbols":sorted(required),
            "fixture_symbols":0,"host_transmitted_script_exact":True,"network_device":False,
            "scope":"Executed paths and static symbol set in the released build."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kernel64",required=True,type=Path);p.add_argument("--transcript",required=True,type=Path)
    p.add_argument("--script",type=Path,default=Path(__file__).with_name("sealed.json"));p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();d=audit(a.kernel64,a.transcript,a.script)
    a.out.write_text(json.dumps(d,indent=2)+"\n");print(d)
