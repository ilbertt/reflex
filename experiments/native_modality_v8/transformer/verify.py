"""Observe the guest transformer over serial and compare with independent batched NumPy."""
import argparse
import gzip
import json
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import load_file
from experiments.native_modality_v8.machine.transport import Terminal
from experiments.native_modality_v8.demo import INITIAL,nums
from .reference import Decoder
from .export import cases,NODES,VALUES

def check(image,src,data,out):
    ref=Decoder(src)
    head=load_file(str(data/"head.safetensors"))["head"]
    raw=[]
    with Terminal(image) as guest:
        assert nums(guest.request(INITIAL),"DONE")[0][0]==0
        for split in ("matched","novel"):
            for i,case in enumerate(cases(split)):
                prompt=case["prompt"]
                start=time.perf_counter_ns()
                ids,hidden,lm=ref.forward(prompt)
                y=np.r_[hidden,np.float32(1)]@head
                host_ns=time.perf_counter_ns()-start
                lines=guest.request("/transform "+prompt)
                packets=nums(lines,"PACKET")
                edit=[9,NODES[int(y[:3].argmax())],VALUES[int(y[3:].argmax())]]
                assert packets[1]==edit and nums(lines,"DONE")[0][0]==0
                expected=[hidden,lm,y,np.array(ids)]
                actual=[guest.stage(k) for k in range(4)]
                errors=[float(np.max(np.abs(b-a))) for a,b in zip(expected,actual)]
                assert max(errors[:3])<.001 and errors[3]==0,(prompt,errors)
                assert np.argmax(actual[1])==lm.argmax()
                raw.append(dict(split=split,**case,packets=packets,guest_stages=actual,
                                host_stages=[a.tolist() for a in expected],abs_max=errors,
                                cycles_per_ms=guest.cycles_per_ms,request=lines,host_oracle_ns=host_ns,
                                exact=edit[1:]==[case["node"],case["value"]]))
        # Same final token and different preceding tokens must produce different LM logits.
        a,b=[r for r in raw if r["split"]=="matched" and r["value"] in (7,17)][:2]
        assert a["guest_stages"][3][-1]==b["guest_stages"][3][-1] and a["guest_stages"][3]!=b["guest_stages"][3]
        prefix_delta=float(np.max(np.abs(np.array(a["guest_stages"][1])-b["guest_stages"][1])))
        assert prefix_delta>1e-4
    stats=dict(guest_requests=len(raw),packet_parity=len(raw),vocab_argmax_parity=len(raw),
               max_abs=[max(r["abs_max"][i] for r in raw) for i in range(4)],
               same_final_token_prefix_delta=prefix_delta,
               semantic_exact={s:sum(r["exact"] for r in raw if r["split"]==s) for s in ("matched","novel")},
               token_count=sum(len(r["guest_stages"][3]) for r in raw),vocab=512,layers=5,
               attention_heads=8,kv_heads=4,dim=64,hidden_dim=172,context_limit=128)
    out.mkdir(parents=True,exist_ok=True)
    (out/"guest-transformer.json").write_text(json.dumps(stats,sort_keys=True,indent=2)+"\n")
    (out/"guest-transformer-records.json.gz").write_bytes(gzip.compress(json.dumps(raw,separators=(",",":")).encode(),mtime=0))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","source","data","out"): p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    check(a.image,a.source,a.data,a.out)
