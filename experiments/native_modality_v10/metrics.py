"""Recompute the aggregate release claims from actual programs, outputs, timings and routes."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from .perf.verify import audit as perf_audit


def read(path):
    b=path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix==".gz" else b)


def collect(d):
    rows=read(d/"final-panel/records.json.gz")
    modes=read(d/"final-panel/summary.json")
    duration={}
    for mode,s in modes.items():
        subset=[r for r in rows if r["mode"]==int(mode)]
        assert len(subset)==32 and sum(r["verdict"]["exact"] for r in subset)==s["exact"]
        assert sum(len(r["executions"]) for r in subset)==s["actual_invocations"]
        hits=[r for r in subset if r["again"]["route"]==[0]]
        cold=[r["first"]["wall_ms"] for r in subset]
        assert s["cold_median_ms"]==median(cold)
        duration[mode]=dict(**s,wrong_commits=sum(r["first"]["status"]==0 and not r["verdict"]["exact"] for r in subset),
                cache_hits_correct=sum(r["verdict"]["exact"] for r in hits),
                median_cache_hit_ms=median(r["again"]["wall_ms"] for r in hits) if hits else None,
                median_routine_exec_us=median(t["exec_cycles"]/r["tsc_per_ms"]*1000 for r in subset for t in r["executions"]),
                cold_sum_seconds=sum(cold)/1000,
                cold_qwen_tokens=sum(p[6] for r in subset for p in r["first"]["profiles"]))
    indexed={m:{r["id"]:r for r in rows if r["mode"]==m} for m in (1,2)}
    best=[]
    for i,fast in indexed[2].items():
        slow=indexed[1][i]
        best.append(slow if slow["verdict"]["exact"] and not fast["verdict"]["exact"] else fast)
    oracle=dict(exact=sum(r["verdict"]["exact"] for r in best),n=len(best),
                foundation_calls=sum(r["mode"]==1 for r in best),counterfactual_median_ms=median(r["first"]["wall_ms"] for r in best))
    calibration=read(d/"router/calibration.json");assert oracle["exact"]==calibration["report"]["oracle"]["exact"]
    demo=read(d/"demo/standalone.json")
    assert demo["child_launches"]==["qemu-system-x86_64"] and demo["retained_arithmetic"]==[15,19,16,21]
    ex=read(d/"examples/guest-examples.json.gz");stats=read(d/"examples/summary.json")
    for k,sub in ex.items():
        assert sum(r["verdict"]["exact"] for r in sub)==stats[k]["exact"]
        stats[k]["incorrect_commits"]=sum(r["first"]["status"]==0 and not r["verdict"]["exact"] for r in sub)
    perf=perf_audit(d/"perf",d/"linux")
    sec=read(d/"learn/secondary/summary.json");sel=read(d/"learn/selection.json")
    recall=read(d/"recall/summary.json")
    disk=read(d/"firmware/firmware.json")
    prot=read(d/"machine/release.json")
    link=read(d/"learn/link/summary.json")
    result=dict(inference_profile=perf,physical_linux=read(d/"linux/native-linux-summary.json"),
        learning=dict(selected=sel,held=read(d/"learn/held-summary.json"),distillation=read(d/"learn/distillation-cost.json.gz"),
                      stock_text_exact=sum(r["exact"] for r in read(d/"learn/text.json.gz")),
                      secondary_selection=sec["selection"],link_selected=link["selected"],link=link["fits"][str(link["selected"])]),
        calibrated_router=calibration["policy"],guest=duration,oracle_routing=oracle,example_feedback=stats,
        semantic_recall=recall,guest_recall=read(d/"recall/guest-recall-summary.json"),
        guest_link=read(d/"learn/link/guest-summary.json"),
        demo={k:v for k,v in demo.items() if k not in ("steps","transcript","qemu_argv")},
        routine=read(d/"routine/routine-summary.json"),hardware=read(d/"firmware/layout.json"),
        firmware=dict(boot_ms=disk["boot_ms"],through_result_ms=disk["through_result_ms"],exact=disk["semantic_exact"],
                      inference_and_output=disk["result"],read_only=disk["boot_image_read_only"],physical_hardware=disk["physical_hardware"]),
        protection={k:v for k,v in prot.items() if k not in ("transcript","qemu_args")},
        infrastructure=read(Path(__file__).parent/"results/infrastructure.json"))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();res=collect(a.data)
    if a.check:
        assert res==read(a.out);print("Verified archived v10 aggregates and measured guest verdicts.")
    else:a.out.write_text(json.dumps(res,allow_nan=False,indent=2,sort_keys=True)+"\n")
