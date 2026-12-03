"""Audit the guest's serial numerical readbacks against an independent host reference.

The comparison processes never send weights, activations, expected decisions or numerical
transactions to the guest. Preview commands supply the same revision observation as v7.
"""
import argparse
import gzip
import json
from pathlib import Path
import re
import numpy as np
from experiments.native_modality_v7.learning.model import Emitter, observed_numbers
from experiments.native_modality_v7.edits.model import Editor
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from ..intent.quantities import normalize
from ..machine.transport import Terminal
from .audit import reference, readgz


def macs(prompt, model, prior):
    """Dense dot product sizes, omitting convolution padding and ignoring zero-row speedups."""
    tokens=min(88,max(1,len(re.findall(r"\d+|[^\W\d_]+|[^\s\w]",prompt.lower()))))
    quantities=len(observed_numbers(prompt))
    common=64*1024+tokens*128*64+(3*tokens-2)*64*64
    if isinstance(model,Editor):
        consts=sum(n[0]==1 for n in prior.program.nodes)
        return common+1154*256+1411*6+quantities*(2049*192+193*2)+consts*256*3
    return common+1154*384+1539*model.w["readout"].shape[1]+quantities*(2049*272+273*3)


def write_json(path,value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if path.suffix==".gz":
        path.write_bytes(gzip.compress(raw,mtime=0))
    else:
        path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def audit(v7,intent,baseline_image,improved_image,out):
    out.mkdir(exist_ok=True,parents=True)
    records,stages=[],[]
    def verify(term,group,case,model,prompt,rev,query,prior=None,archived=None,meaning=None,taps=False,norm=False):
        encoded=normalize(prompt) if norm else prompt
        wanted,commands=reference(model,encoded,rev,prior)
        lines=term.request(query+prompt)
        packets=[list(map(int,line.split()[1:])) for line in lines if line.startswith("PACKET ")]
        inference=int(next(row.split()[1] for row in lines if row.startswith("INFERENCE ")))
        if archived is not None and commands!=archived:
            raise ValueError((group,case,"host diverged from archived model"))
        if packets!=commands:
            raise ValueError((group,case,"guest diverged from model",packets,commands))
        record=dict(group=group,id=case,revision=rev,prior_nodes=prior.program.nodes if prior else None,
                    prompt=prompt,query=query,host_packets=commands,guest_packets=packets,
                    inference_status=inference,lines=lines,macs=int(macs(encoded,model,prior)),
                    semantic_exact=meaning)
        records.append(record)
        if taps:
            deltas=[]
            for idx,host_tensor in enumerate(wanted):
                guest_tensor=np.asarray(term.stage(idx),np.float32)
                if guest_tensor.shape!=host_tensor.shape:
                    raise ValueError((group,case,idx,guest_tensor.shape,host_tensor.shape))
                error=float(np.abs(guest_tensor-host_tensor).max(initial=0))
                deltas.append(error)
                stages.append(dict(group=group,id=case,stage=idx,max_abs_error=error,
                                   host=host_tensor.tolist(),guest=guest_tensor.tolist()))
                if not error<=5.e-5:raise ValueError((group,case,idx,error))
            record["max_abs_by_stage"]=deltas
        return packets,lines

    ctor=Emitter(v7/"learning/typed-42")
    editor=Editor(v7/"edits/editor-42")
    with Terminal(baseline_image,timeout=60) as term:
        for split in ("test","validation"):
            rows=readgz(v7/f"learning/typed-42/{split}.json.gz")
            tapped=set()
            for row in rows:
                good=row["score"]["exact"]
                tap=good not in tapped
                if tap:tapped.add(good)
                verify(term,"v7-"+split,row["id"],ctor,row["prompt"],row["revision"],
                       f"/preview{row['revision']} ",archived=row["packets"],meaning=good,taps=tap)
        # Entirely missing quantity bank must return the same partial prefix and an error.
        verify(term,"unresolved","no-quantities",ctor,"Please change how work runs.",0,"/preview0 ",taps=True)
        assert records[-1]["inference_status"]!=0
        live=json.loads((v7/"learning/demo.json").read_text())
        held=readgz(v7/"edits/editor-42.json.gz")
        device=LifecycleDevice()
        for name in ("initial_canonical","revision_canonical"):
            source=live[name]["prompt"]
            revision=device.program.revision
            packets,lines=verify(term,"installed",name,ctor,source,revision,"/new ")
            device,_=device.transaction(packets)
            if device is None or int(lines[-1].split()[1])!=0:raise ValueError(lines)
            # Acknowledged, freshly generated prior. The guest sees no rearranged teacher graph.
            for i,r in enumerate(held[::2]):
                verify(term,"guest-editor",f"{name}/{r['id']}",editor,r["prompt"],
                       device.program.revision,"/peek ",prior=device,taps=i in (0,17))
        print("Verified original guest constructor and prior-conditioned editor",flush=True)

    selected=json.loads((intent/"selection.json").read_text())["selected"]
    model=Emitter(intent/selected)
    corpus=readgz(intent/"corpus.json.gz")
    with Terminal(improved_image,timeout=60) as term:
        for split in ("test","kimi"):
            applied=readgz(intent/f"{selected}-{split}.json.gz")
            tapped=set()
            for fixture,result in zip(corpus[split],applied,strict=True):
                assert fixture["id"]==result["id"]
                rev=fixture["revision"]
                key=result["score"]["exact"]
                tap=key not in tapped
                if tap:tapped.add(key)
                verify(term,"improved-"+split,fixture["id"],model,fixture["prompt"],rev,f"/preview{rev} ",
                       archived=result["packets"],meaning=key,taps=tap,norm=True)
        print("Verified selected improved guest on the held and independent panels",flush=True)

    report={}
    for group in sorted({r["group"] for r in records}):
        rows=[r for r in records if r["group"]==group]
        tapped=[r for r in rows if "max_abs_by_stage" in r]
        known=[r for r in rows if r["semantic_exact"] is not None]
        report[group]=dict(cases=len(rows),exact_packets=len(rows),inference_errors=sum(r["inference_status"]!=0 for r in rows),
                           evaluated_semantics=len(known),correct_semantics=sum(r["semantic_exact"] for r in known),
                           full_tensor_cases=len(tapped),dense_macs_range=[min(r["macs"] for r in rows),max(r["macs"] for r in rows)],
                           max_abs_by_stage=np.max([r["max_abs_by_stage"] for r in tapped],axis=0).tolist() if tapped else [])
    write_json(out/"guest-parity-records.json.gz",records)
    write_json(out/"guest-parity-stages.json.gz",stages)
    write_json(out/"guest-parity.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("v7","intent","baseline-image","improved-image","out"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(audit(a.v7,a.intent,a.baseline_image,a.improved_image,a.out),indent=2))
