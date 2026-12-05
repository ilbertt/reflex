"""Measure and independently verify every admitted-candidate probe in three traced diagnostic transactions."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v11.study.guest import transaction,select
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v11.study.trials import BeforeCommit
from ..machine.transport import Terminal
from .cohorts import all_cases
from .verifier import wanted

def run(image,out,replay=False):
    c=next(r for r in all_cases() if r["id"]=="04.primary")
    folder=out/"trace";folder.mkdir(exist_ok=True,parents=True)
    for mode in (2,5,6):
        with Terminal(image) as t:
            t.request("/reset");t.request(f"/discover {mode}");t.request("/trace 1")
            check=BeforeCommit(t);i=len(t.transcript)
            result=transaction(check,c["prompt"],lambda q:wanted(c,q))
            if not result["selected"]:assert select(t.request("/inspect"),"STATE")==check.start
            raw=read(out/str(mode)/(c["id"]+".json.gz"))
            assert raw["tx"]["selected"]==result["selected"]
            assert raw["tx"]["waves"]==result["waves"]
            assert [q["probe"] for q in raw["tx"]["questions"]]==[q["probe"] for q in result["questions"]]
            lines=[p["line"] for p in t.transcript[i:] if p["direction"]=="guest"]
            rows=[]
            for row,ticks in zip(select(lines,"TRIAL"),select(lines,"TRIAL_TICKS"),strict=True):
                ix,*fields=row
                assert len(fields)==9 and fields[8]==0 and ticks[0]>=0
                actual=candidate_answer(result["candidates"][ix]["rows"],fields[:6],c["prior_slot0"])
                assert actual==tuple(fields[6:8])
                rows.append(row+ticks)
            data=dict(id=c["id"],mode=mode,candidates=result["candidates"],selected=result["selected"],trials=rows,
                      cycle_scale=t.cycles_per_ms,unchanged_until_confirmation=True,question_states=result["questions"])
            path=folder/(f"mode-{mode}.json.gz")
            if replay:
                old=read(path);assert old["selected"]==data["selected"] and [r[:-1] for r in old["trials"]]==[r[:-1] for r in rows]
            else:write(path,data)
            print(mode,c["id"],len(rows),"independent outcomes checked",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--replay",action="store_true")
    a=p.parse_args();run(a.image,a.out,a.replay)
