"""Exploratory sensitivity comparison of one stricter historical fit against the frozen primary methods."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v12.study.analysis import paired
from .analysis import status,summarize
from .panel import cases
from .replay import replay
from .guest import BUDGETS

def run(primary, strict):
    cs=cases();result={}; rows={};proof={}
    for budget in BUDGETS:
        per={};hashes={}
        for arm,source,dirname in (("primary_A",primary,"A"),("primary_C",primary,"C"),("strict_C",strict,"C")):
            data=[read(source/(budget+"-"+dirname)/(c["id"]+".json.gz")) for c in cs]
            assert all(r["cold_boot"] and r["budget"]==budget and r["arm"]==dirname for r in data)
            identity={r["image_sha256"] for r in data};assert len(identity)==1;hashes[arm]=identity.pop()
            per[arm]=[status(c,r) for c,r in zip(cs,data,strict=True)]
        assert hashes["primary_A"]==hashes["primary_C"]!=hashes["strict_C"]
        result[budget]={"images":hashes}
        for cohort in ("primary","transfer"):
            subset={k:[r for r in rs if r["cohort"]==cohort] for k,rs in per.items()}
            result[budget][cohort]=dict(arms={k:summarize(rs) for k,rs in subset.items()},
                paired_vs_A=paired(subset["primary_A"],subset["strict_C"]),
                paired_vs_C=paired(subset["primary_C"],subset["strict_C"]))
        rows[budget]=per["strict_C"]
    proof=replay(strict)
    assert proof["arms"]["exec-C"][0]==proof["arms"]["wall-C"][0]==28
    return result,rows,proof

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--primary",type=Path,required=True)
    p.add_argument("--strict",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();d,rows,proof=run(a.primary,a.strict)
    for name,obj in (("summary.json",d),("rows.json.gz",rows),("semantic-replay.json",proof)):
        f=a.strict/name
        if a.check:assert read(f)==obj
        else:write(f,obj)
