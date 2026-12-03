"""Compare original, simulated W8A8 and real int8-C states and numerical LM observations."""
import argparse
import gzip
import json
from pathlib import Path
import time
import numpy as np
from .host import Features
from .native import Native

PROMPTS=("Set the maximum wait to five seconds.", "Keep the old timer; prefer image jobs.",
         "Move the deadline back by 17 ms.", "Only wake when the worker fails.",
         "Does object #17 use -9 or +21?", "Make that better.")


def delta(a,b):
    flat=(a-b).astype(np.float64).ravel()
    return dict(max_abs=float(np.max(np.abs(flat))),rms=float(np.mean(flat*flat)**.5),
                cosine=float(np.dot(a.ravel().astype(float),b.ravel().astype(float))/(np.linalg.norm(a)*np.linalg.norm(b))))


def audit(src,lib,out,device):
    native=Native(lib)
    captures={}
    timers={}
    for mode,model in [("native",native),("quant",None),("full",None)]:
        if model is None:model=Features(src,quant=mode=="quant",device=device)
        captures[mode]=[];timers[mode]=[]
        for text in PROMPTS:
            t=time.perf_counter_ns();row=model.features(text);ms=(time.perf_counter_ns()-t)/1e6
            capture={k:row[k] for k in ("ids","ends","hidden","ffn","prenorm")}
            sample=[32,33,40,44,220,720,1234,10000]
            capture["vocab_logits"]=np.array([model.word_logit(row["hidden"][-1],i) for i in sample])
            if mode=="native":
                capture["taps"]={i:native.tap(i).tolist() for i in range(5)}
            captures[mode].append(capture);timers[mode].append(ms)
        del model
    rows=[]
    for i,prompt in enumerate(PROMPTS):
        exact,q,src=[captures[m][i] for m in ("native","quant","full")]
        for row in (q,src):
            assert np.array_equal(exact["ids"],row["ids"])
            assert np.array_equal(exact["ends"],row["ends"])
        errors={}
        for name,a,b in (("independent_quant_vs_native",q,exact),("full_vs_native",src,exact)):
            errors[name]={key:delta(a[key],b[key]) for key in ("hidden","prenorm","ffn","vocab_logits")}
        rows.append(dict(prompt=prompt,ids=exact["ids"].tolist(),ends=exact["ends"].tolist(),
                         time_ms={m:timers[m][i] for m in timers},delta=errors,
                         final={m:captures[m][i]["hidden"][-1].tolist() for m in captures},
                         native_taps=exact["taps"]))
    packed=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    out.mkdir(exist_ok=True,parents=True);(out/"numerical.json.gz").write_bytes(packed)
    stats=dict(n=len(rows),token_matches=sum(len(r["ids"]) for r in rows),
               worst_native_vs_independent_quant_cos=min(r["delta"]["independent_quant_vs_native"]["hidden"]["cosine"] for r in rows),
               worst_native_vs_full_cos=min(r["delta"]["full_vs_native"]["hidden"]["cosine"] for r in rows),
               max_native_vs_independent_quant_abs=max(r["delta"]["independent_quant_vs_native"]["hidden"]["max_abs"] for r in rows),
               times_ms={m:float(np.median(v)) for m,v in timers.items()})
    print(json.dumps(stats,indent=2))
    (out/"numerical-summary.json").write_text(json.dumps(stats,sort_keys=True,indent=2)+"\n")
    assert stats["worst_native_vs_independent_quant_cos"]>.97

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","lib","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="cpu");a=p.parse_args()
    audit(a.source,a.lib,a.out,a.device)
