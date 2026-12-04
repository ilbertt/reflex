"""Measure the one-time cost of a verified teacher transfer on the physical host CPU."""
import argparse
from pathlib import Path
import statistics
import time
import numpy as np
from experiments.native_modality_v9.infer.native import Native
from experiments.native_modality_v7.learning.model import language,read_base
from .corpus import cases,objects
from .model import qpool,tape,fit,binary
from .oracle import evaluate
from .study import load, Readout,write


def run(root,lib,base,out):
    teacher=Readout(root,"foundation")
    source=cases("train");net=Native(lib);compact=read_base(base)
    compact_vectors=[];targets=[];records=[]
    for r in source:
        text=r["prompt"];obj=objects(text)
        start=time.perf_counter_ns();feat=net.features(text);q=qpool(feat["hidden"]);backbone=time.perf_counter_ns()
        gen=teacher(text,q,None);predicted=time.perf_counter_ns()
        verdict=evaluate(gen["rows"],r);checked=time.perf_counter_ns()
        if verdict["exact"]:
            compact_vectors.append(language(text,0,compact))
            targets.append(tape(gen["rows"],obj))
        encoded=time.perf_counter_ns()
        records.append(dict(id=r["id"],tokens=len(feat["ids"]),teacher_ms=(backbone-start)/1e6,
                            prediction_ms=(predicted-backbone)/1e6,verification_ms=(checked-predicted)/1e6,
                            compact_encoding_ms=(encoded-checked)/1e6,correct=verdict["exact"],
                            probes=verdict["probes"]))
    start=time.perf_counter_ns()
    model,classes=fit(np.array(compact_vectors),targets,load(root/"selection.json")["distilled"])
    exported=binary(model,classes)
    end=time.perf_counter_ns()
    assert exported==(root/"distilled.bin").read_bytes()
    summary=dict(teacher_requests=len(records),verified_support=len(targets),teacher_tokens=sum(r["tokens"] for r in records),
                 checks=sum(r["probes"] for r in records),fitted_binary_bytes=len(exported),refit_and_pack_ms=(end-start)/1e6,
                 totals_ms={k:sum(r[k] for r in records) for k in ("teacher_ms","prediction_ms","verification_ms","compact_encoding_ms")},
                 medians_ms={k:statistics.median(r[k] for r in records) for k in ("teacher_ms","prediction_ms","verification_ms","compact_encoding_ms")})
    write(out,dict(summary=summary,records=records));print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","lib","base","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();run(a.root,a.lib,a.base,a.out)
