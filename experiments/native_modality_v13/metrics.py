"""Consolidate the pinned experiment receipts and independently verify their denominators."""
import argparse
from collections import Counter
import json
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from .study.panel import cases
from .replay import budget
from .machine.summary import summarize

def run(root):
    study=root/"study";audit=root/"audit";machine=root/"machine";guide=root/"guidance"
    summary=read(study/"summary.json");training=read(guide/"training.json")
    blocked=set(read(Path(__file__).with_name("guidance")/"blocked-rows.json"))
    assert not any(blocked&set(v) for v in read(guide/"row-digests.json").values())
    ids={c["id"]:c for c in cases()};counts={};cost=Counter()
    for dirname,split in summary["arms"].items():
        datasets={k:Counter() for k in split}
        for f in (study/dirname).glob("*.json.gz"):
            r=read(f);c=ids[r["id"]];t=datasets[c["cohort"]];acct=budget(r)
            t["n"]+=1;cost["cold_transactions"]+=int(r["cold_boot"])
            if r.get("setup_failed"):t["failed_setup"]+=1;continue
            t["correct"]+=acct["correct"];t["wrong"]+=bool(acct["selected"] and not acct["correct"])
            t["questions"]+=len(r["tx"]["questions"]);cost["admitted_instances"]+=len(r["tx"]["candidates"])
            cost["independent_hidden_checks"]+=sum(x["test_count"] for x in r["candidate_scores"].values())
            cost["ok_followup_cpu_outputs"]+=len(r["cpu"])
        for co,t in datasets.items():
            for k in ("n","correct","wrong","questions"):assert t[k]==split[co][k],(dirname,co,k)
        counts[dirname]={co:{k:v for k,v in s.items() if k not in ("by_category",)} for co,s in split.items()}
    solo=read(study/"wall-concurrency.json");assert solo["max_qemu"]==1 and not solo["over_one"] and solo["exit"]==0
    machine_summary=read(machine/"lifetime-summary.json")
    assert machine_summary==summarize(machine/"lifetime")
    exposure=read(audit/"oracle-summary.json");queues=read(audit/"queues.json.gz")
    strict=read(root/"strict/study/summary.json")
    strict_fit=read(root/"strict/learned/training.json")
    timing=read(root/"timing/summary.json")
    history=read(audit/"coarse.json")
    disjoint={group for group,rec in history.items() if not rec["train_matches"] and not rec["dev_matches"]}
    strict_subsets={}
    for dirname in (b+"-"+arm for b in ("exec","wall") for arm in ("A","B","C","D")):
        selected=[read(f) for f in (study/dirname).glob("*.json.gz") if not f.name.startswith("external.")]
        subset=[r for r in selected if r["group"] in disjoint]
        strict_subsets[dirname]=dict(n=len(subset),correct=sum(bool(r.get("score") and r["score"]["exact"]) for r in subset),
                                     installed=sum(bool(r.get("tx",{}).get("selected")) for r in subset))
    outcome_data=read(audit/"outcomes.json.gz")
    assert outcome_data["admitted_graph_instances"]==cost["admitted_instances"] and outcome_data["hidden_checks"]==cost["independent_hidden_checks"]
    return dict(base="4c9a854c1ef8378e8f7cf62699a7a70b6ab42892",coarse_unseen_subset=strict_subsets,
        stricter_training={k:strict_fit[k] for k in ("train","dev","seeds","selected","weights_sha256")},
        stricter_fit={b:{co:strict[b][co]["arms"]["strict_C"] for co in ("primary","transfer")} for b in ("exec","wall")},
        timing_sensitivity=dict(flagged=timing["flagged"],complete=timing["complete"],used_attempt=timing["used_attempt"],
                                primary=timing["cohorts"]["primary"]["arms"]),
        cohorts={k:sum(c["cohort"]==k for c in ids.values()) for k in ("primary","transfer")},
        costs=cost,methods=counts,sign_tests=summary["paired_against_A"],primary_holm_p=summary["primary_holm_p"],textual=summary["textual"],
        solo_wall_timing=solo,search_oracles=exposure,counterfactual_challenges=read(audit/"challenges-summary.json"),
        guide_validation=training,feature_ablations=read(audit/"components.json")["ablations"],
        held_queue_diagnostic={k:v for k,v in queues.items() if k!="decisions"},
        archive_scopes=read(audit/"history.json")["unique_contextual_functions"],
        verified_sequence=read(audit/"sequence.json"),memory=machine_summary,
        boot=dict(standalone_steps=read(machine/"sealed-direct.json")["steps"],firmware_steps=read(machine/"sealed-uefi.json")["steps"],
                  numerical_path=read(machine/"numerical-path.json"),guest_runtime_us=read(machine/"latency.json")["guest_runtime_us"],
                  checkpoint_bytes=read(machine/"checkpoint.json")["checkpoint_bytes"],link_span_bytes=read(machine/"layout.json")["direct"]["linked_span_bytes"]),
        resources=dict(runpod_usd=0,experiment_pods=0,experiment_storage_volumes=0,physical_hardware=False,
                       local="M3 Pro; MPS stock textual baseline; QEMU TCG for protected x86-64 execution",kimi="existing subscription"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    res=run(a.data)
    if a.check:assert json.loads(json.dumps(res))==read(a.out)
    else:write(a.out,res)
    print("Verified observed counts from cold transactions, sequence records and measured caps.")
