"""Recompute the compact v12 receipt from immutable study and notebook evidence."""
import argparse
from collections import Counter
from pathlib import Path
from .assets import IMAGES,BUNDLE_SHA
from .machine.summary import summarize
from .verification.witnesses import load,save
from .verification.work import analyze

def metrics(root):
    study=root/"study";mroot=root/"machine";vroot=root/"verification"
    held=load(study/"summary-0,1,2,3,4,5,6.json")
    proofs=load(vroot/"witnesses.json.gz")
    adjudication={};lookup={}
    for mode in range(7):
        for cohort in ("primary","transfer"):
            key=f"{cohort}/{mode}";arm=held["modes"][str(mode)][cohort]
            recs=[r for r in proofs if r["cohort"]==cohort and r["mode"]==mode]
            assert len(recs)==arm["committed"]
            false_success=sum(r["empirical_correct"] and r["proof"]["status"]=="sat" for r in recs)
            assert all(r["empirical_correct"] or r["proof"]["status"]!="unsat" for r in recs)
            adjudication[key]=dict(finitely_correct=arm["correct"],empirical_false_successes=false_success,
                correct_with_known_counterexamples_removed=arm["correct"]-false_success,
                wrong_with_demonstrated_counterexamples=arm["wrong"]+false_success,
                scalar_universal=sum(r["proof"]["status"]=="unsat" for r in recs),
                scalar_unknown=sum(r["proof"]["status"]=="unknown" for r in recs))
            for r in recs:lookup[mode,r["id"]]=r
    probes=load(vroot/"proof-probes.json.gz");checked=Counter()
    for r in probes:
        record=lookup[r["mode"],r["id"]]
        point=r["point"];event=r["protected_receipt"];assert event[2:6]==point and event[6] in (0,6)
        actual=None if event[6] else event[7]
        proof=record["proof"] if r["purpose"]=="exact_comparison" else record["scope"]["attempts"][-1]
        assert point==proof["point"] and proof["common"]==actual
        if r["purpose"]=="exact_comparison":assert r["expected"]!=actual
        checked[r["purpose"]]+=1
    assert checked["exact_comparison"]==sum(r["proof"]["status"]=="sat" for r in proofs)
    assert checked["blind_consensus_challenge"]==sum(bool(r.get("symbolic")) for r in proofs)
    notebook=summarize(mroot);assert notebook==load(mroot/"notebook-summary.json")
    arch=load(vroot/"archive.json")
    return dict(base="1ccf6dd07e54529066b4e25eb3a26f2be6da8bf7",primary_n=32,transfer_n=6,
        study=held,adjudication=adjudication,symbolic_challenge=load(vroot/"summary.json"),
        protected_witness_checks=dict(checked),guest_work=analyze(study),
        held_structure_screen=arch["unique_per_pool"],novel_notebook_targets=[
            g for g,scopes in arch["goals"].items() if g.startswith("notebook-") and all(not v["universal_matches"] and not v["solver_unknown"] for v in scopes.values())],
        notebook=notebook,historical_development=load(root/"discovery/historical.json"),
        machine=dict(runtime=load(mroot/"latency.json")["guest_runtime_us"],qemu=True,physical=False,
                     audit=load(mroot/"numerical-path.json"),assets=IMAGES,bundle_sha256=BUNDLE_SHA),
        resources=dict(runpod_usd=0,new_model_training_runs=0,experiment_pods=0,experiment_volumes=0,
                       inference="local M3 Pro, MPS stock textual control and QEMU x86-64 guest",kimi="subscription"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    result=metrics(a.data)
    if a.check:assert result==load(a.out),"aggregate changed"
    else:save(a.out,result)
    print("Verified per-request adjudication, aggregate work and six composition tasks.")
