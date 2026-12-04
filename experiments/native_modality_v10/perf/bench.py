"""Paired cold/prefix traces. The guest timing driver never supplies transformer inputs beyond human text."""
import argparse
import ctypes as C
import gzip
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
from experiments.native_modality_v9.guest.transport import Terminal
from experiments.native_modality_v9.infer.native import Native, F32, I32
from experiments.native_modality_v9.infer.guest_audit import Head

TRACE=("Set the maximum wait to 73 ms.","Set the maximum wait to 73 ms.",
       "Set the maximum wait to 17 ms.","Set the maximum wait",
       "Set the maximum wait to 73 ms.","Show me the current settings.")
BUCKETS=("qkv_projection","attention_output_projection","ffn_projections","quantize_activations",
         "rope_attention_kv","norm_and_nonlinears","embedding_and_final_norm")
CLOCK=time.perf_counter_ns

def from_stage(values):
    assert len(values)%4==0
    return [sum(int(v)<<(16*j) for j,v in enumerate(values[i:i+4])) for i in range(0,len(values),4)]

def _digest_from_c(api):
    buf=(C.c_ulonglong*6)()
    api.lm_digest(buf)
    return list(buf)

def _profile_from_c(api):
    buf=(C.c_ulonglong*10)()
    api.lm_profile(buf)
    return list(buf)

def native_one(net,head,text):
    a=net.api
    ids=np.zeros(a.lm_context(),np.int32)
    token_start=CLOCK()
    n=a.lm_encode(text.encode(),ids.ctypes.data_as(I32),len(ids))
    assert n>0
    ids=ids[:n]
    ends=np.array([a.lm_offset(i) for i in range(n)],dtype=np.int32)
    encode_end=CLOCK()
    hidden=np.empty((n,net.dim),np.float32)
    last=np.empty(net.dim,np.float32)
    start=CLOCK()
    rc=a.lm_forward(ids.ctypes.data_as(I32),n,last.ctypes.data_as(F32),hidden.ctypes.data_as(F32))
    end=CLOCK()
    assert rc==0
    objects,actions=head.score(text,dict(ids=ids,ends=ends,hidden=hidden),[0]*5)
    finish=CLOCK()
    return dict(prompt=text,ids=ids.tolist(),objects=objects,rows=actions,counters=_profile_from_c(a),
                digest=_digest_from_c(a),clock="host steady wall ns; hardware-counter tick breakdown",
                encode_ns=encode_end-token_start,forward_ns=end-start,head_with_catalog_ns=finish-end,
                wall_ns=finish-token_start)

def native(lib,evidence,scratch,reps=5,original=None):
    net=Native(lib)
    with_temp=scratch/"head"
    with_temp.mkdir(parents=True,exist_ok=False)
    head=Head(V9_ROOT,evidence/"learn/head.bin",lib,with_temp)
    rows=[]
    for rep in range(reps):
        net.api.lm_clear_cache()
        for i,s in enumerate(TRACE):
            r=native_one(net,head,s)
            r.update(rep=rep,index=i)
            rows.append(r)
    if original:
        ref=Native(original)
        # Compare actual full outputs against an unmodified v9 cold implementation.
        for s in TRACE:
            a,b=ref.features(s),net.features(s)
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            for i in range(5):np.testing.assert_array_equal(ref.tap(i),net.tap(i))
    return rows

V9_ROOT=Path(__file__).resolve().parents[2]/"native_modality_v9"

def _ints(rows,tag):
    return [[int(n,0) for n in r.split()[1:]] for r in rows if r.startswith(tag+" ")]

def guest(image):
    rows=[]
    with Terminal(image,timeout=150) as t:
        for i,s in enumerate(TRACE):
            # The graph is reset to give every request exactly the same numerical action context.
            t.request("/reset")
            start=CLOCK(); result=t.request("/one "+s);elapsed=CLOCK()-start
            ticks=from_stage(t.stage(30));digests=from_stage(t.stage(31))
            phases=_ints(result,"MODEL_PROFILE")[0]
            rows.append(dict(index=i,prompt=s,ids=t.stage(0),rows=_ints(result,"ROW"),
                             objects=[x[1:] for x in _ints(result,"OBJECT")],counters=ticks,digest=digests,
                             tsc_per_ms=t.cycles_per_ms,boot_ns=t.boot_ns,wall_ns=elapsed,
                             catalog_ns=round(phases[0]*1e6/t.cycles_per_ms),
                             encode_ns=round(phases[1]*1e6/t.cycles_per_ms),
                             forward_ns=round(phases[2]*1e6/t.cycles_per_ms),
                             head_ns=round(phases[3]*1e6/t.cycles_per_ms),
                             validation_compile_ticks=_ints(result,"TIMING")[0][1],
                             terminal=result))
            print("guest",i,round(elapsed/1e9,3),"s, prefix",ticks[8],flush=True)
    return rows

def compare(a,b):
    for x,y in zip(a,b,strict=True):
        for k in ("prompt","ids","objects","rows","digest"):
            assert x[k]==y[k],(k,x["prompt"],x[k],y[k])

def summary(rows):
    assert all(0<=sum(r["counters"][1:8])<=r["counters"][0] for r in rows)
    sections={k:sum(r["counters"][i+1] for r in rows) for i,k in enumerate(BUCKETS)}
    total=sum(r["counters"][0] for r in rows)
    return dict(requests=len(rows),input_tokens=sum(r["counters"][9] for r in rows),
                reused_tokens=sum(r["counters"][8] for r in rows),
                median_prefill_ms=statistics.median(r["forward_ns"] for r in rows)/1e6,
                summed_prefill_ms=sum(r["forward_ns"] for r in rows)/1e6,
                phase_share={k:round(v/total,6) for k,v in sections.items()},
                other_share=round((total-sum(sections.values()))/total,6))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib",required=True,type=Path);p.add_argument("--image",type=Path)
    p.add_argument("--v9-evidence",type=Path,required=True);p.add_argument("--original",type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--prior",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory() as work:
        native_rows=native(a.lib.resolve(),a.v9_evidence.resolve(),Path(work),original=a.original)
    host=native_rows[:len(TRACE)]
    data=dict(native=native_rows,host=platform.platform(),native_summary=summary(native_rows))
    if a.image:
        qt=guest(a.image); compare(host,qt)
        data.update(guest=qt,guest_summary=summary(qt))
    if a.prior:
        before=json.loads(gzip.decompress(a.prior.read_bytes()))
        compare(before["native"],native_rows)
        if a.image:compare(before["guest"],qt)
    (a.out/"records.json.gz").write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    stats={k:v for k,v in data.items() if k.endswith("summary")}
    print(stats)
    (a.out/"summary.json").write_text(json.dumps(stats,sort_keys=True,indent=2)+"\n")
