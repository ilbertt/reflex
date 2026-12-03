"""Generate host-only oracle streams for comparing independently booted guest outputs."""
import argparse
import json
from pathlib import Path
from experiments.native_modality_v7.learning.model import Emitter
from experiments.native_modality_v7.learning.corpus import Law
from experiments.native_modality_v7.learning.study import unz
from .corpus import REGRESSION
from .study import evaluate_one, publish


def panel(root, v7, replay):
    data=unz(root/"corpus.json.gz")
    label=json.loads((root/"selection.json").read_text())["selected"]
    models={"v7-42":Emitter(v7/"learning/typed-42"),label:Emitter(root/label)}
    from dataclasses import asdict
    reg=dict(id="regression.five",group="regression",held=False,dialect="verbatim",
             revision=0,law=asdict(Law(1,10,0,20,5000,4)),prompt=REGRESSION)
    rows=[]
    for row in [*data["test"],*data["kimi"],reg]:
        observed={}
        for name,model in models.items():
            r=evaluate_one(model,row,name==label)
            observed[name]=dict(packets=r["packets"],exact=r["score"]["exact"],valid=r["score"]["valid"],
                                expected_events=Law(**row["law"]).events,number_bank=r["bank"])
        rows.append(dict(id=row["id"],group=row["group"],prompt=row["prompt"],revision=row["revision"],
                         law=row["law"],expected=observed))
    publish(root,"guest-panel.json.gz",rows,replay)
    print(f"{len(rows)} host reference requests for v7 and {label}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v7",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    panel(args.out,args.v7,args.replay)
