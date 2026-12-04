"""Recompute the archived cross-machine numerical checks and exercise cache lifetime boundaries."""
import argparse
import ctypes as C
import gzip
import json
from pathlib import Path
import tempfile
import statistics
import numpy as np
from experiments.native_modality_v9.infer.native import Native,I32,F32
from experiments.native_modality_v9.infer.guest_audit import Head
from .bench import TRACE,V9_ROOT,compare,summary,_profile_from_c,_digest_from_c

def read(path):return json.loads(gzip.decompress(path.read_bytes()))

def boundaries(lib,evidence):
    net=Native(lib)
    api=net.api
    api.lm_reuse(1);api.lm_clear_cache()
    text="If image work has priority, set the batch floor to 7 ms; otherwise, set the maximum wait to 7 ms."
    with tempfile.TemporaryDirectory() as work:
        head=Head(V9_ROOT,evidence/"learn/head.bin",lib,Path(work))
        z=net.features(text);n=len(z["ids"]);previous=_digest_from_c(api)
        assert _profile_from_c(api)[8]==0
        # A bad ID and a bad length return before changing the usable previous sequence.
        for ids,count,status in (([-1],1,2),([0],0,1),([0],129,1)):
            inp=np.asarray(ids,dtype=np.int32);out=np.empty(net.dim,np.float32)
            rc=api.lm_forward(inp.ctypes.data_as(I32),count,out.ctypes.data_as(F32),None)
            assert rc==status and _digest_from_c(api)==previous
        same=net.features(text);assert _profile_from_c(api)[8]==n
        for key in z:np.testing.assert_array_equal(z[key],same[key])
        rows=[]
        for cls in (1,2):
            objects,out=head.score(text,z,[cls,20,80,10,4])
            # v9.score provides the same typed catalog, but for the returned inspection we
            # pass feedback=1 instead of the request's initial feedback=0.
            bank=np.asarray(objects,np.int32);state=np.array([cls,20,80,10,4],np.int32)
            ret=np.zeros((2,3),np.int32)
            k=head.api.v9_score(z["hidden"].ctypes.data_as(F32),n,net.dim,z["ends"].ctypes.data_as(I32),
                                bank.ctypes.data_as(I32),len(bank),state.ctypes.data_as(I32),1,ret.ctypes.data_as(I32))
            rows.append(dict(prior_class=cls,before=out,after=ret[:k].tolist()))
        assert rows[0]["after"]!=rows[1]["after"]
        api.lm_clear_cache();net.features(text);assert _profile_from_c(api)[8]==0
        assert _digest_from_c(api)==previous
    return dict(invalid_inputs=3,clear_cold_tokens=n,repeated_tokens_reused=n,identical_hidden_changed_decision=rows)

def stress_prefixes(lib,original):
    """Cold reference vs. a mutable token prefix, including a full-context truncation."""
    ordinary=Native(original); cached=Native(lib)
    cached.api.lm_reuse(1);cached.api.lm_clear_cache()
    rng=np.random.default_rng(692301)
    inputs=[list(rng.integers(10,5000,128))]
    inputs.extend([inputs[0].copy(),inputs[0][:127],inputs[0][:1],[1789]])
    for i in range(24):
        prev=inputs[-1]
        cut=int(rng.integers(0,len(prev)+1))
        suffix=[] if i%4==0 else list(rng.integers(0,32000,int(rng.integers(1,13))))
        inputs.append((prev[:cut]+suffix or [212])[:128])
    output={}
    for ids in inputs:
        ids=np.asarray(ids,dtype=np.int32);n=len(ids)
        for tag,net in (("original",ordinary),("cached",cached)):
            states=np.empty((n,net.dim),np.float32);last=np.empty(net.dim,np.float32)
            rc=net.api.lm_forward(ids.ctypes.data_as(I32),n,last.ctypes.data_as(F32),states.ctypes.data_as(F32))
            assert rc==0
            taps=[net.tap(k) for k in range(5)]
            for getter,width in ((net.api.lm_prenorm,net.dim),(net.api.lm_ffn_input,net.ffn_width)):
                taps.append(np.array([np.ctypeslib.as_array(getter(i),shape=(width,)).copy() for i in range(n)]))
            output[tag]=[states,last,*taps]
        for x,y in zip(output["original"],output["cached"],strict=True):np.testing.assert_array_equal(x,y)
    return dict(sequences=len(inputs),positions=sum(map(len,inputs)),max_length=max(map(len,inputs)),complete_tensor_matches=True)

def audit(root,linux=None):
    cold=read(root/"baseline/records.json.gz")
    warm=read(root/"reuse/records.json.gz")
    result={}
    for mode,data in (("cold",cold),("reuse",warm)):
        for branch in ("native","guest"):
            assert data[branch+"_summary"]==summary(data[branch])
        compare(data["native"][:len(TRACE)],data["guest"])
        result[mode]={k:data[k+"_summary"] for k in ("native","guest")}
    for branch in ("native","guest"):compare(cold[branch],warm[branch])
    if linux:
        x=read(linux/"native-linux.json.gz")
        for a,b in (("cold",cold),("reuse",warm)):
            compare(x["runs"][a],b["native"])
        result["linux"]=x["metadata"]["summary"]
    if (root/"rowblock/records.json.gz").is_file():
        comp=read(root/"rowblock/records.json.gz")
        compare(cold["guest"],comp["guest"])
        result["rowblock_guest"]=summary(comp["guest"])
        paired=json.loads((root/"rowblock/paired.json").read_bytes())
        diffs=[]
        for i in range(3):
            for j in range(2):
                v=[next(r for r in paired["records"] if r["pair"]==i and r["index"]==j and r["mode"]==m)
                   for m in ("v9","rowblock")]
                assert v[0]["complete_digests"]==v[1]["complete_digests"] and v[0]["rows"]==v[1]["rows"]
                diffs.append(1-v[1]["prefill_ms"]/v[0]["prefill_ms"])
        assert diffs==paired["paired_prefill_fraction_reduction"]
        result["rowblock_paired"]=dict(median_fraction_reduction=statistics.median(diffs),faster=sum(d>0 for d in diffs),n=len(diffs))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records",type=Path,required=True);p.add_argument("--linux",type=Path)
    p.add_argument("--lib",type=Path);p.add_argument("--original",type=Path);p.add_argument("--evidence",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args()
    res=audit(a.records,a.linux)
    if a.lib:res["lifetime"]=boundaries(a.lib.resolve(),a.evidence.resolve())
    if a.original:res["prefix_stress"]=stress_prefixes(a.lib.resolve(),a.original.resolve())
    if a.out:a.out.write_text(json.dumps(res,sort_keys=True,indent=2)+"\n")
    print("Verified cold, warm and cross-machine numerical parity.",res.get("lifetime"),res.get("prefix_stress"))
