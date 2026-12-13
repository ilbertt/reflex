"""Reconstruct the compact release metrics from versioned per-run evidence."""
import argparse
from pathlib import Path
from statistics import mean
from experiments.native_modality_v11.study.experiment import read, write
from .machine.workflow import evaluate
from .study.report import report

def metrics(root):
    study=root/"study"
    machine=root/"machine"
    guidance=root/"guidance"
    summaries=report(study,None)
    assert summaries==read(study/"summary.json")
    timing=read(study/"wall-isolation.json")
    assert timing["exit"]==0 and timing["max_qemu"]==1 and not timing["over_one"]
    training=read(guidance/"training.json")
    assert not training["blocked_overlap"]
    diagnostics=read(guidance/"diagnostics.json")
    policies={}
    for arm in ("legacy","operands"):
        seeds=diagnostics[arm]["seeds"]
        tests=next(iter(seeds.values()))["selection"]
        accuracy={k:mean(s["selection"][k]["accuracy"] for s in seeds.values()) for k in tests}
        policies[arm]=dict(mean_accuracy=accuracy,collisions=diagnostics[arm]["collisions"],
                           per_seed=seeds,pairwise=training["dev_pairwise"][arm])
    controls={}
    for check in ("fixture","protection"):
        tests=read(machine/(check+".json"))["checks"]
        assert tests and all(t["passed"] for t in tests)
        controls[check]=len(tests)
    demonstrations={}
    for boot in ("direct","uefi"):
        for flow in ("expenses","inventory"):
            data=read(machine/boot/(flow+".json"))
            evaluate(flow,data)
            proof=read(machine/(boot+"-"+flow+"-numerical.json"))
            assert proof["fixed_human_inputs"] and proof["snapshot_exactly_relayed"] and not proof["network_device"]
            demonstrations[boot+"_"+flow]=dict(
                **{k:data[k] for k in ("operator_commands","questions","compact","foundation","policy_scores",
                    "candidate_executions","cell_executions","events","restored_values","snapshot_bytes",
                    "snapshot_sha256","image_sha256","script_sha256")},
                boot_ms=[round(row["boot_ns"]/1e6,4) for row in data["boots"]],
                graphs=proof["graphs"],numeric_rows=proof["numeric_rows"])
    archive=read(root/"audit/history.json")
    for scope in archive["scopes"].values():
        assert not any(scope["matches"][k] for k in archive["later_targets"])
    latency=read(machine/"latency.json")
    assert latency["calls"]==64 and latency["forwards"]==0
    return dict(base="e479f49d6c3911ddb294fd1a3cd1730ba06c4eac",policies=policies,
                training={k:v for k,v in training.items() if k!="structures"},
                benchmark=summaries,clock=dict(samples=timing["samples"],max_parallel_guests=timing["max_qemu"]),
                functions=read(root/"audit/certificates.json.gz")["counts"],
                archive={k:v["graphs"] for k,v in archive["scopes"].items()},
                demonstrations=demonstrations,controls=controls,
                execution={k:v for k,v in latency.items() if k!="transcript"},
                footprint=read(machine/"layout.json")["direct"],hardware_tested=False,
                resources=read(root/"infrastructure.json"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    res=metrics(args.data)
    if args.check:assert read(args.out)==res,"aggregate receipt changed"
    else:write(args.out,res)
    print("Verified historical exclusions, all held sessions, protection checks and cold-boot workflows.")
