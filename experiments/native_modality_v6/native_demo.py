"""Generate the validation-selected policy afresh; execute only successfully published numerical graphs."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import torch
from . import native_cpu,suite
from .schedule_abi import PolicyDevice
from .scheduler import load_emitter

def demonstrate(scheduler,python):
    selected=json.loads((scheduler/"selection.json").read_text())["selected"]
    path=scheduler/selected/"adapter.safetensors"
    emit=load_emitter(path,"cpu")
    cases=[]
    for case in suite.cases("live"):
        cases.extend([("original",case),("specified",replace(case,prompt=suite.wording(case.law,0)))])
    records=[]
    for form,c in cases:
        cat=suite.catalog(c)
        world=PolicyDevice(cat)
        if c.revision:
            prior=suite.cases("live")[0];p,_=emit(prior.prompt,cat,0)
            for packet in p:world.step(packet)
        rev=world.program.revision
        packets,g=emit(c.prompt,cat,rev)
        before=world.dump();receipts=[world.step(p) for p in packets]
        installed=all(rc[0]==0 for rc in receipts) and world.program.revision==rev+1 and world.draft is None
        record=dict(id=c.id,form=form,prompt=c.prompt,packets=packets,receipts=receipts,
                    expected_revision=rev,installed=installed,unchanged=world.dump()==before,
                    semantic_success=suite.check(c,packets,catalog=cat,revision=rev)["success"],forward_passes=g["forward_passes"])
        if installed:record["native"]=native_cpu.run(world.dump(),python)
        records.append(record)
    return dict(selected=selected,adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cases=records)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scheduler",type=Path,required=True);p.add_argument("--engine-python",default=sys.executable)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    d=demonstrate(a.scheduler,a.engine_python);a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print([(r["id"],r["form"],r["installed"],r["semantic_success"]) for r in d["cases"]])
