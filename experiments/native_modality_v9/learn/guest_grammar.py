"""Fixed-stride eight-case guest check for the secondary numerical grammar decoder."""
import argparse
from pathlib import Path
from experiments.native_modality_v9.bench.guest_eval import subset
from experiments.native_modality_v9.bench.panel import cases
from .dataset import load_json,write_json


def run(image,native,out):
    held=cases()
    ids=[0,5,10,15,20,25,30,33]
    rows=subset(image,[held[i] for i in ids])
    oracle={r["id"]:r for r in load_json(native)}
    matches=0;total=0
    for r in rows:
        expected=oracle[r["id"]]
        for j,request in enumerate(r["passes"]):
            goal=expected["first"] if j==0 else expected["second"]
            matches+=int(request["rows"]==goal)
            total+=1
    summary=dict(requests=len(rows),actions_matched=matches,model_passes=total,
                 exact_one_shot=sum(r["passes"][0]["score"]["exact"] for r in rows),
                 exact_interactive=sum(r["passes"][-1]["score"]["exact"] for r in rows),
                 guest_decisions=sum(len(r["guest_probes"]) for r in rows))
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"grammar-guest.json.gz",rows)
    write_json(out/"grammar-guest-summary.json",summary)
    print(summary)
    assert matches==total,summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","native","out"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.image,a.native,a.out)
