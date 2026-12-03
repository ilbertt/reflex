"""Recompute the report tables from released numerical records."""
import argparse
import json
from pathlib import Path

from .lifecycle.benchmark import raw_read, verify
from .lifecycle.trials import summarize
from .lifecycle.demo import verdict as demo_verdict
from . import guest_lifecycle, remote


def read(path):
    return json.loads(path.read_text())


def host_stats(root, legacy):
    result={}
    for wording in ("canonical","independent"):
        folder=root/("bench-"+wording)
        rows=raw_read(folder/"trials.json.gz")
        methods=verify(rows,legacy)
        assert methods==read(folder/"summary.json")["methods"]
        summary={k:{**v["median"],"pooled":v["total"]} for k,v in methods.items()}
        paired={}
        for seed in sorted({r["seed"] for r in rows}):
            s={r["method"]:summarize(r) for r in rows if r["seed"]==seed}
            paired[str(seed)]={k:s["generated"][k]-s["manual"][k] for k in
                              ("interactive_p95_ms","background_per_second","idle_parent_cpu_ms","active_wakes")}
        demo_folder=root/("demo-"+wording)
        demo=demo_verdict(raw_read(demo_folder/"demo.json.gz"))
        assert demo==read(demo_folder/"demo-summary.json")
        result[wording]=dict(methods=summary,paired_generated_minus_manual=paired,demo=demo)
    result["stress"]=read(root/"probe/probe-summary.json")
    assert result["stress"]==raw_read(root/"probe/probe.json.gz")["summary"]
    return result


def summarize_study(data):
    v=Path(__file__).parent
    learned=read(data/"learning/summary.json")
    training={}
    for folder in sorted((data/"learning").glob("*-*")):
        path=folder/"fit.json"
        if path.is_file():
            training[folder.name]=read(path)
    guest=read(data/"guest/guest.json")
    five=read(data/"five-seconds.json")
    results=dict(
        primary=learned, training=training, temporal=read(data/"learning/temporal/summary.json"),
        variable_shape=read(data/"learning/shape/summary.json"), feedback=read(v/"results/feedback.json"),
        edits=read(data/"edits/summary.json"), short_change=read(data/"short-change.json"),
        cold_restart=read(data/"host/cold.json"),
        v6=read(v/"results/v6-diagnosis.json"),host=host_stats(data/"host",read(v/"results/legacy.json")),
        v6_guest={k:remote.compact({k:st})[k] for k,st in read(data/"remote.json").items()},
        v7_guest={k:guest_lifecycle.compact(st) for k,st in read(data/"guest-lifecycle.json").items()},
        five_seconds={k:{f:r[f] for f in ("semantic_exact","decision","wall_ms","requested_5000","released_at_5000")}
                      for k,r in five.items()},
        guest_fixture=dict(abi_responses=len(guest["step_observations"]),decision_probes=len(guest["decision_observations"]),
                           page_fault_error_codes=guest["page_fault_error_codes"],image_sha256=guest["image_sha256"],
                           image_bytes=guest["image_bytes"],boot_mode=guest["boot_mode"],ram_bytes=guest["guest_ram_bytes"]),
        infrastructure=read(v/"results/infrastructure.json"),
    )
    assert results["v6_guest"]==read(v/"results/remote.json")
    assert results["v7_guest"]==read(v/"results/guest-lifecycle.json")
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    stats=summarize_study(a.data)
    if a.check:
        assert stats==read(a.out)
        print("Verified aggregate metrics against archived experiments.")
    else:
        a.out.write_text(json.dumps(stats,indent=2,sort_keys=True,allow_nan=False)+"\n")
