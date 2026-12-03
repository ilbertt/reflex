"""Recompute paired outcomes, costs and budget-limited deployment from raw experiments."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics

from . import corpus
from .screen_metrics import summarize

def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as f:return json.load(f)
    return json.loads(path.read_text())

def make(data, billing):
    cases={c.key:c for c in corpus.cases("test")}
    base={k:corpus.verify(c,corpus.build(c))["success"] for k,c in cases.items()}
    storage={}
    for folder in sorted((data/"storage").iterdir()):
        raw=read(folder/"evaluation.json.gz")
        training=read(folder/"training.json")
        summary=read(folder/"evaluation-summary.json")
        panels=summary["panels"]
        primary=raw["trials"]["test/primary"]
        config=raw["config"]
        library={int(k):v for k,v in raw["library"].items()}
        cap_scores=Counter({c:0 for c in (16,32,64,96)})
        files=Counter()
        invalid=Counter()
        binding=Counter()
        complete=0
        output_flags={}
        for r in primary:
            case=cases[r["case"]]
            g=r["generation"]
            s=r["execution"]
            complete+=bool(s["success"] and g["completed"])
            output_flags[case.key]=s["success"]
            for state in [s["initial_state"],*s["future_states"]]:
                files["correct_paths"]+=state["paths_correct"]
                files["observed_files"]+=state["files_expected"]
            for rc in g["receipts"]:
                if rc[0]:invalid[rc[0]]+=1
            env=corpus.build(case,memory=config["memory"],learned_library=library)
            packets=g["packets"]
            for packet,receipt in zip(packets,g["receipts"],strict=True):
                if packet and packet[0]==5 and len(packet)==2:
                    kind=next((node["kind"] for node in env.snapshot() if node["id"]==packet[1]),"absent")
                    binding["probe_count"]+=1
                    binding["probe_target_"+kind]+=1
                    binding["successful_probe"]+=int(receipt[0]==0)
                assert list(env.step(tuple(packet)))==receipt
            env=corpus.build(case,memory=config["memory"],learned_library=library)
            if "lexical_tokens" in g:
                # The lexical control dispatches one completed line for each newline (ID 2).
                costs=[i+1 for i,tok in enumerate(g["lexical_tokens"]) if tok==2][:len(packets)]
            else: costs=list(range(1,1+len(packets)))
            assert len(costs)==len(packets)
            index=0
            for cap in cap_scores:
                while index<len(costs) and costs[index]<=cap:
                    assert list(env.step(tuple(packets[index])))==g["receipts"][index]
                    index+=1
                cap_scores[cap]+=corpus.verify(case,env)["success"]
        total=panels["test/primary"]
        storage[folder.name]=dict(passed=total["passed"],complete_and_passed=complete,
               by_cohort={k:[v["passed"],v["n"]] for k,v in total["cohorts"].items()},
               counts={k:v for k,v in total.items() if k not in ("cohorts","selection")},
               selection=total["selection"],panels={k:[v["passed"],v["n"]] for k,v in panels.items()},
               panel_selections={k:v["selection"] for k,v in panels.items()},
               status_errors=invalid, probe_binding=binding, file_path_observations=files, by_recurrent_pass_budget=cap_scores,
               latency_median_ms=round(1000*statistics.median(r["generation"]["seconds"] for r in primary),3),
               pass_median=statistics.median(r["generation"]["forward_passes"] for r in primary),
               trained_objects=summary["helper_slots"],demo=summary["demo"],outcomes=output_flags,
               parameters=training["trainable"],targets=training["targets"],targets_per_s=training["targets_per_second"],
               optimization_s=training["optimization_seconds"],peak_allocated_bytes=training["peak_allocated_bytes"])
    transfer={}
    for arm in ("assembly","progressive"):
        top=read(data/"transfer"/(arm+".summary.json"))
        measured=read(data/"transfer"/(arm+".training.json"))
        repeat=[json.loads(line) for line in (data/"transfer"/(arm+".retention.jsonl")).read_text().splitlines()]
        transfer[arm]=dict(overall=top["overall"],cohorts=top["cohorts"],same_screen_passes=[r["id"] for r in repeat if r["passed"]],
                           same_screen_n=len(repeat),training={k:measured[k] for k in ("steps","trainable_parameters",
                             "training_s","target_tokens_total","target_tokens_per_s","peak_cuda_bytes")})
    from .effects.replay import summarize as effect_summary
    from .encoder_metrics import compare
    effects=effect_summary(data/"effects",(42,91,137))
    enc=compare(data)["runs"]
    return dict(effect_composition={s:{a:v["passed"] for a,v in r["conditions"].items()} for s,r in effects.items()},
                pretrained_request_encoder={a:{k:r["primary"][k] for k in ("n","pretrained","hashed")} for a,r in enc.items()},
                backbone=summarize(data/"screen"),storage=storage,transfer_7b=transfer,after_empty_controller=sum(base.values()),
                infrastructure=read(billing))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--check",action="store_true")
    a=p.parse_args();res=Path(__file__).parent/"results";dst=res/"metrics.json"
    d=json.dumps(make(a.data,res/"infrastructure.json"),indent=2,sort_keys=True,allow_nan=False)+"\n"
    if a.check:
        if dst.read_text()!=d:raise ValueError("published metrics differ")
    else:dst.write_text(d)
    print("Verified storage, transfer and backbone measurements")
