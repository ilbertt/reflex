"""Audit preserved clock evidence, repeat every affected group, and compute the declared sensitivity table."""
import argparse
from pathlib import Path
import sys
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.guest import select
from experiments.native_modality_v12.study.analysis import paired
from .analysis import status,summarize
from .panel import cases
from .replay import replay
from .solo import monitor

ORDER=["A","B","C","D","multistart","D-grammar"]

def eligibility(folder, groups=None, recorded=None):
    rows=[];flagged=set();prev=None
    for i,c in enumerate(cases()):
        if groups is not None and c["group"] not in groups:continue
        for arm in ORDER[i%len(ORDER):]+ORDER[:i%len(ORDER)]:
            f=folder/("wall-"+arm)/(c["id"]+".json.gz")
            raw=read(f);mtime=recorded[c["id"],arm] if recorded is not None else f.stat().st_mtime_ns
            row=dict(id=c["id"],group=c["group"],arm=arm,completion_unix_ns=mtime,reasons=[])
            if prev:
                gap=(mtime-prev["completion_unix_ns"])/1e9
                row["completion_gap_s"]=gap
                if gap>120:
                    row["reasons"].append("completion_gap")
                    flagged.add(prev["group"])
            if not raw["setup_failed"]:
                lines=[e["line"] for e in raw["serial"] if e["direction"]=="guest"]
                active=select(lines,"ACTIVE_TICKS")
                assert len(active)==1
                active=active[0][0]/raw["tsc_per_ms"]/1000
                uart=raw["tx"]["seconds"]
                row.update(active_s=active,uart_s=uart)
                if uart>120:row["reasons"].append("uart_over_120")
                if abs(active-uart)>max(2,0.2*uart):row["reasons"].append("clock_disagreement")
            if row["reasons"]:flagged.add(c["group"])
            rows.append(row);prev=row
    return dict(flagged=sorted(flagged),records=rows)

def verify_eligibility(path,report,groups=None):
    clocks={(r["id"],r["arm"]):r["completion_unix_ns"] for r in report["records"]}
    assert eligibility(path,groups,clocks)==report

def replace_summary(primary, folder, eligible, chosen):
    groups=set(eligible["flagged"]);cs=cases();measured={}
    for arm in ORDER:
        rs=[]
        for c in cs:
            src=folder/chosen if chosen and c["group"] in groups else primary
            raw=read(src/("wall-"+arm)/(c["id"]+".json.gz"))
            rs.append(status(c,raw))
        measured[arm]=rs
    co={}
    for cohort in ("primary","transfer"):
        table={k:[r for r in v if r["cohort"]==cohort] for k,v in measured.items()}
        co[cohort]=dict(arms={k:summarize(v) for k,v in table.items()},paired=paired(table["A"],table["C"]))
    return dict(cohorts=co,used_attempt=chosen,flagged=sorted(groups),complete=bool(chosen or not groups))

def run(primary,folder,image,check):
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/"eligibility.json"
    if not file.exists():
        if check:raise FileNotFoundError(file)
        write(file,eligibility(primary))
    eligible=read(file);groups=eligible["flagged"]
    if check:verify_eligibility(primary,eligible)
    chosen=None
    if groups:
        for i in range(1,4):
            name=f"attempt-{i}";out=folder/name;result=out/"integrity.json"
            if not result.exists():
                if check:raise FileNotFoundError(result)
                if out.exists():raise RuntimeError(f"Unfinished attempt: {out}")
                out.mkdir()
                cmd=[sys.executable,"-m","experiments.native_modality_v13.study.guest","--image",str(image),
                    "--out",str(out),"--arms",",".join(ORDER),"--budgets","wall"]
                for c in cases():
                    if c["group"] in groups:cmd+=["--only",c["id"]]
                try:
                    monitor(cmd,out/"clock.json",clock_check=True)
                except RuntimeError as err:
                    write(result,dict(valid=False,reason=str(err)))
                else:
                    flags=eligibility(out,groups);write(out/"eligibility.json",flags)
                    write(out/"semantic-replay.json",replay(out))
                    write(result,dict(valid=not flags["flagged"],groups=flags["flagged"]))
            if read(result)["valid"]:
                chosen=name
                if check:
                    assert replay(out)==read(out/"semantic-replay.json")
                    receipt=read(out/"clock.json")
                    samples=receipt["clock_samples"]
                    assert receipt["exit"]==0 and receipt["max_qemu"]==1 and receipt["invalid_reason"] is None
                    assert all(b[1]-a[1]<=120 and abs((b[0]-a[0])-(b[1]-a[1]))<=5 for a,b in zip(samples,samples[1:]))
                    restored=read(out/"eligibility.json");verify_eligibility(out,restored,groups)
                    assert not restored["flagged"]
                break
    d=replace_summary(primary,folder,eligible,chosen);dest=folder/"summary.json"
    if check:assert read(dest)==d
    else:write(dest,d)
    print("flagged",groups,"first valid",chosen,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("primary","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--image",type=Path);p.add_argument("--check",action="store_true")
    a=p.parse_args();run(a.primary,a.out,a.image,a.check)
