"""Condense the measured two-policy native success without losing its selection provenance."""
import argparse
import gzip
import json
from pathlib import Path
from .legacy_image import image_factory
from .pool_crossover import audit_one

def read(data,v5):
    image,_=image_factory(v5);result={}
    for host in ("mac","linux"):
        with gzip.open(data/"pool"/(host+"-crossover")/"joint-137.json.gz","rt") as f:raw=json.load(f)["runs"]["independent"]
        score=audit_one(raw,image)
        assert score["success"] and raw["before"]==raw["after"]
        result[host]=dict(score=score,requests=[raw[x]["prompt"] for x in ("first","second")],
                          before_packets=raw["first"]["packets"],after_packets=raw["second"]["packets"],
                          hot_observations=[raw["hot_before"],raw["hot_after"]],new_choices=raw["after_actions"],old_choices=raw["old_after"],
                          outcomes=[{k:j[k] for k in ("id","kind","state","correct","expected_sha256","retries")} for j in raw["jobs"]])
    return dict(model="joint-137",selection="retrospective illustration from all twelve frozen fits",hosts=result)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--v5",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(read(a.data,a.v5),indent=2,sort_keys=True)+"\n")
