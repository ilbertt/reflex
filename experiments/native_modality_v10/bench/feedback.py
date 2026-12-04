"""Supply explicit numerical observations only; never supply an executable or a proposed repair."""
import argparse
import gzip
import json
from pathlib import Path
from .guest import trial
from .panel import cases
from ..machine.transport import Terminal


def run(image,out):
    evidence={}
    with Terminal(image) as device:
        for count in (0,1,3):
            evidence[str(count)]=[trial(device,c,6,example_count=count) for c in cases()]
    summary={k:dict(n=len(rs),exact=sum(r["verdict"]["exact"] for r in rs),
                    both=sum(all(r["verdict"]["exact"] for r in rs if r["group"]==g) for g in {r["group"] for r in rs}),
                    installed=sum(r["first"]["status"]==0 for r in rs),novel=sum(r["verdict"]["exact"] for r in rs
                    if r["group"] in ("scaled-selection","squared-selection","absolute-gap"))) for k,rs in evidence.items()}
    out.mkdir(exist_ok=True,parents=True)
    (out/"guest-examples.json.gz").write_bytes(gzip.compress(json.dumps(evidence,sort_keys=True).encode(),mtime=0))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(summary)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();run(a.image,a.out)
