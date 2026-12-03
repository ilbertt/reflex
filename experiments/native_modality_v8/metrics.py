"""Derive compact metrics from the observed guest traces and independent executable oracles."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from .demo import nums


def read(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix==".gz" else data)


def collect(d):
    protected=read(d/"demo/protection.json")
    demo=read(d/"demo/standalone.json")
    parity=read(d/"parity/guest-parity.json")
    port=read(d/"port/neural-native.json")
    rows=read(d/"parity/guest-parity-records.json.gz")
    assert len(rows)==sum(r["exact_packets"] for r in parity.values())==401
    study=read(d/"intent/summary.json")
    scores={}
    for name,r in study["fits"].items():
        raw=read(d/f"intent/{name}-test.json.gz")
        assert sum(t["score"]["exact"] for t in raw)==r["test"]["exact"]
        scores[name]={k:r[k]["exact"] for k in ("validation","test","kimi")}
        scores[name]["all_three_views"]=r["all_three_wordings"]
    field=read(d/"live/live-language.json")
    proofs={r["arm"]:dict(wake=r["action"][3],semantic_exact=r["exact"],events=r["events"],
                            observed_wall_ms=r["input_through_last_observation_ms"])
            for r in field if r["id"]=="regression"}
    tr=read(d/"transformer/guest-transformer-records.json.gz")
    trans=read(d/"transformer/guest-transformer.json")
    assert sum(r["exact"] for r in tr)==sum(trans["semantic_exact"].values())
    elapsed=[nums(r["request"],"TIMING")[0][-1]/r["cycles_per_ms"] for r in tr]
    lengths=[len(r["guest_stages"][3]) for r in tr]
    trans["median_request_through_commit_ms"]=median(elapsed)
    trans["observed_input_tokens_per_second"]=1000*sum(lengths)/sum(elapsed)
    trans["median_numpy_reference_ms"]=median(r["host_oracle_ns"]/1e6 for r in tr)
    # 5 attention/MLP blocks; causal dot products and value products; final LM/edit projections.
    macs=[226560*n+320*n*(n+1)+33536 for n in lengths]
    trans["dense_mac_range"]=[min(macs),max(macs)]
    trans["live"]= {k:v for k,v in read(d/"transformer/transformer-live.json").items()
                     if k in ("edits","age_at_change","original_requested_age","revised_requested_age","event","model_calls","memory")}
    images={p.stem:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted((d/"images").glob("*.elf"))}
    return dict(images=images,port=port,guest_parity=parity,performance=read(d/"performance/performance.json"),
                isolated_commit_ms=read(Path(__file__).parent/"results/compiler-timing.json")["median_ms"],
                standalone={k:v for k,v in demo.items() if k not in ("qemu_argv","transcript")},
                protection={k:v for k,v in protected.items() if k not in ("qemu_args","transcript")},
                intent=dict(fits=scores,selected=study["selected"],five_seconds=proofs,crossover=read(d/"intent/crossover-summary.json"),
                            edit_passes=study["edit_passes"]),
                transformer=trans,infrastructure=read(Path(__file__).parent/"results/infrastructure.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    r=collect(a.data)
    if a.check:
        assert r==read(a.out)
        print("Verified recorded v8 metrics.")
    else:
        a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+"\n")
