"""Measure whether the original screen wins survive progressive migration into Reflex RABI."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

from backbone import assess, assess_code, panel, EXP
sys.path.insert(0,str(EXP/"native_modality_v2"))
from evaluation.run import construct, forward_counter, numeric_guard

def trial(row, emission, arm):
    if arm=="assembly":
        return assess(row,emission["source"],True)
    try:
        code,_,_=construct(emission,arm)
    except (ValueError, KeyError, IndexError) as err:
        return dict(linked=False,passed=False,error=str(err))
    return assess_code(row,code,True)

def main(args):
    rows=panel()
    if args.replay:
        records=[json.loads(line) for line in args.out.read_text().splitlines()]
        assert [r["id"] for r in records]==[r["id"] for r in rows]
        for r,case in zip(records,rows,strict=True):
            assert trial(case,r["emission"],r["arm"])==r["observed"]
        print("Replayed",len(rows),args.out.name)
        return
    from modeling import load_for_inference
    engine=load_for_inference(args.backbone,args.adapter,args.arm)
    with args.out.open("x") as f, (numeric_guard(engine) if args.arm=="native" else nullcontext([])) as disabled:
        for i in range(0,len(rows),4):
            batch=rows[i:i+4]
            with forward_counter(engine) as calls:
                start=time.perf_counter()
                emissions=engine.generate([r["prompt"] for r in batch],384,constrained=True,temperature=0,seed=7123)
                wall=time.perf_counter()-start
            for row,emission in zip(batch,emissions,strict=True):
                outcome=trial(row,emission,args.arm)
                complete=emission["stop_reason"]==("commit" if args.arm=="native" else "eos")
                rec=dict(id=row["id"],law=row["law"],cohort=row["cohort"],arm=args.arm,emission=emission,
                         observed=outcome,complete=complete,passed=outcome["passed"] and complete,
                         batched_forwards=calls[0],batched_seconds=wall,disabled_text_interfaces=disabled)
                print(json.dumps(rec),file=f,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arm",choices=("native","assembly"))
    p.add_argument("--backbone");p.add_argument("--adapter",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replay",action="store_true");main(p.parse_args())
