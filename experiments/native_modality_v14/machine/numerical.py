"""Audit production symbols, UART input provenance and numerical candidate graphs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import zlib

from .verify import select


def audit(kernel, transcript, script):
    listing = subprocess.check_output([os.environ.get("LLVM_NM","llvm-nm"),
                                       "--defined-only",str(kernel)],text=True)
    symbols = {row.split()[-1] for row in listing.splitlines() if row.strip()}
    required = {"guest_main","v11_generate","lm_forward","v12_augment","v12_choose",
                "v12_revalidate","v12_eval","v13_propose","v13_score","v13_witness",
                "v13_install","v14_save","v14_restore","v14_rebuild","v14_project",
                "t14_append","t14_restore","v10_trial","v10_run","v10_install"}
    assert required<=symbols, sorted(required-symbols)
    assert not ({"system","execve","popen"}&symbols)
    data = json.loads(transcript.read_text())
    assert data["completed"] and len(data["boots"])==2
    assert data["script_sha256"]==hashlib.sha256(script.read_bytes()).hexdigest()
    commands = json.loads(script.read_text())
    human, machine = [], []
    for boot in data["boots"]:
        assert boot["command"][boot["command"].index("-nic")+1]=="none"
        human.append([e["line"] for e in boot["trace"] if e["direction"]=="human"])
        machine.append([e["line"] for e in boot["trace"] if e["direction"]=="guest"])
    assert human[0]==commands["before"]+["/save"]
    payload = bytes.fromhex("".join(line[6:] for line in machine[0] if line.startswith("BLOCK ")))
    crc = struct.pack("<I",zlib.crc32(payload))
    assert hashlib.sha256(payload+crc).hexdigest()==data["snapshot_sha256"]
    assert select(machine[0],"SNAPSHOT")==[[len(payload),int.from_bytes(crc,"little",signed=True)]]
    framing = [f"/load {len(payload)} {int.from_bytes(crc,'little',signed=True)}"]
    framing.extend("/block "+payload[i:i+384].hex() for i in range(0,len(payload),384))
    assert human[1]==framing+["/restore","/save"]+commands["after"]
    assert not any(cmd.startswith(("/block","/restore","/load","/save")) for cmd in
                   commands["before"]+commands["after"])
    assert not select(machine[1],"GENERATE") and not select(machine[1],"ACTION_COUNTS")
    graphs = rows = 0
    sources = set()
    admitted, installed = {}, {}
    for i, line in enumerate(machine[0]):
        if line.startswith("GENERATE 0 "):
            admitted.clear()
        if line.startswith("CANDIDATE "):
            idx,src,rank,n = map(int,line.split()[1:])
            assert 0<=idx<48 and 1<=n<=16 and 1<=src<=13
            assert idx not in admitted
            graph = select(machine[0][i+1:i+1+n],"ROW")
            assert len(graph)==n
            for j,(op,a,b,c) in enumerate(graph):
                assert 1<=op<=12
                if op<=5:
                    assert (op==5 or not a) and not b and not c
                elif op==12:
                    assert a in installed and 0<=b<j and 0<=c<j
                else:
                    assert 0<=a<j and 0<=b<j and (0<=c<j if op==11 else c==0)
            admitted[idx]=(src, graph)
            sources.add(src)
            graphs+=1
            rows+=n
        if line.startswith("INSTALL "):
            slot,revision,index,nlabels = map(int,line.split()[1:])
            assert nlabels>0 and index in admitted
            installed[slot]=admitted[index]
    assert graphs>0 and rows==len(select(machine[0],"ROW"))
    assert any(src==1 for src,_ in installed.values())
    assert any(r[0]==12 for _,g in installed.values() for r in g)
    return dict(graphs=graphs,numeric_rows=rows,sources=sorted(sources),installed=installed,
                script_sha256=data["script_sha256"],snapshot_sha256=data["snapshot_sha256"],
                required_symbols=sorted(required),network_device=False,
                fixed_human_inputs=True,snapshot_exactly_relayed=True,
                scope="Production ELF symbols and recorded UART transactions only.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("kernel64","transcript","script","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(audit(args.kernel64,args.transcript,args.script),indent=2)+"\n")
