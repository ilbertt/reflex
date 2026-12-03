"""Pair raw hashed-feature and frozen-7B storage outcomes and account for cold/warm inference."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from . import corpus


def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def md(values):
    return round(median(values)*1000,4) if values else None


def paired(rows):
    standard_only, pretrained_only, both, neither = [], [], [], []
    for hashed, encoded in rows:
        meta = ("case","cohort","prompt","layout_seed","law")
        if any(hashed[k]!=encoded[k] for k in meta):
            raise ValueError("unmatched storage case")
        a,b = hashed["execution"]["success"], encoded["execution"]["success"]
        if a and b:
            both.append(hashed["case"])
        elif a:
            standard_only.append(hashed["case"])
        elif b:
            pretrained_only.append(hashed["case"])
        else:
            neither.append(hashed["case"])
    return dict(n=len(rows), hashed=len(standard_only)+len(both), pretrained=len(pretrained_only)+len(both),
                both=len(both), neither=len(neither), hashed_only=standard_only, pretrained_only=pretrained_only)


def compare(data):
    encroot=data/"request-encoder"
    fit_meta=read(encroot/"fit-encoder-manifest.json")
    eval_meta=read(encroot/"evaluate-encoder-manifest.json")
    cold=read(encroot/"cold-verification.json")
    train_prompts={c.prompt for c in corpus.cases("train")}
    train_prompts.update(p for _,p,_ in corpus.memory_lessons())
    if sorted(hashlib.sha256(p.encode()).hexdigest() for p in train_prompts)!=fit_meta["allowed_train_prompt_digests"]:
        raise ValueError("wrong allowed training requests")
    if not cold["encoder"]==fit_meta["encoder"]==eval_meta["encoder"]:
        raise ValueError("source encoder revisions differ")
    groups={}
    frozen=("interactive_memory-42","interactive_memory-91","interactive_memory-137","direct-42","assembly-42")
    if set(fit_meta["runs"])!=set(frozen) or set(eval_meta["runs"])!=set(frozen) or set(cold["runs"])!=set(frozen):
        raise ValueError("incomplete matched encoder panel")
    for run in frozen:
        root=encroot/run
        standard=read(data/"storage"/run/"evaluation.json.gz")
        encoded=read(root/"evaluation.json.gz")
        if {k:v for k,v in encoded["config"].items() if k!="request_encoder"} != standard["config"]:
            raise ValueError("controller conditions differ beyond the request encoder")
        if encoded["config"]["request_encoder"]!=cold["encoder"]:
            raise ValueError("incorrect adapter request encoder")
        rows=list(zip(standard["trials"]["test/primary"],encoded["trials"]["test/primary"],strict=True))
        if {b["case"] for _,b in rows}!={c.key for c in corpus.cases("test")}:
            raise ValueError("missing primary held-out cases")
        enc=[b["generation"] for _,b in rows]
        batches=[b["generation"] for cases in encoded["trials"].values() for b in cases]
        batches += encoded["helper_generation"]+[encoded["demo"][p]["generation"] for p in ("first","second")]
        if sum(b["request_encoder"]["forward_calls"] for b in batches)!=eval_meta["runs"][run]["forward_calls"]:
            raise ValueError("encoder accounting mismatch")
        if any(b["request_encoder"]["cache_hit"] != (b["request_encoder"]["forward_calls"]==0) for b in batches):
            raise ValueError("inconsistent cache receipt")
        live=encoded["demo"]
        repeated=cold["runs"][run]
        train=read(root/"training.json")
        groups[run]=dict(primary=paired(rows),
            cohorts={c:paired([pair for pair in rows if pair[0]["cohort"]==c])
                     for c in sorted({b["cohort"] for _,b in rows})},
            warm_panel=dict(actual_encoder_forwards=sum(g["request_encoder"]["forward_calls"] for g in enc),
                        action_forwards=sum(g["forward_passes"] for g in enc),
                        hashed_action_forwards=sum(b["generation"]["forward_passes"] for b,_ in rows),
                        actual_total_ms_median=md([g["seconds"] for g in enc]),
                        hashed_total_ms_median=md([b["generation"]["seconds"] for b,_ in rows]),
                        action_ms_median=md([g["controller_seconds"] for g in enc]),
                        actual_cold_encoder_ms_median=md([g["request_encoder"]["seconds"] for g in enc
                                                         if not g["request_encoder"]["cache_hit"]]),
                        hits=sum(g["request_encoder"]["cache_hit"] for g in enc)),
            cold_repeat=dict(all_matched=repeated["matches"],n=len(repeated["requests"]),
                             actual_forwards=sum(v["actual_encoder"]["forward_calls"] for v in repeated["requests"].values()),
                             total_median_ms=md([v["seconds"] for v in repeated["requests"].values()]),
                             encoder_median_ms=md([v["actual_encoder"]["seconds"] for v in repeated["requests"].values()])),
            live={p:dict(success=live[p]["execution"]["success"],total_ms=1000*live[p]["generation"]["seconds"],
                         actual_pretrained_forwards=live[p]["generation"]["request_encoder"]["forward_calls"])
                  for p in ("first","second")},
            full_evaluation=eval_meta["runs"][run],fit_cache=fit_meta["runs"][run],
            training={k:train[k] for k in ("targets","positions","targets_per_second","optimization_seconds",
                                           "peak_allocated_bytes","trainable","adapter_sha256") if k in train})
    wording={}
    for c in corpus.cases("test"):
        bucket=wording.setdefault(c.cohort,dict(n=0,familiar_exact_request=0))
        bucket["n"]+=1
        bucket["familiar_exact_request"]+=int(c.prompt in train_prompts)
    return dict(model=cold["encoder"]["model"],revision=cold["encoder"]["revision"],
                projection_sha256=cold["encoder"]["projection_sha256"],
                training_prompt_count=len(train_prompts),test_wording_overlap=wording,runs=groups)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=json.dumps(compare(args.data),indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result,end="")
