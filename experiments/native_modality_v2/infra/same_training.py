"""Compare complete numerical state between a fresh pilot and a saved checkpoint."""
import argparse
import json
from pathlib import Path
import torch


def identical(a,b):
    if type(a)!=type(b):
        return False
    if isinstance(a,torch.Tensor):
        return (a.dtype==b.dtype and a.shape==b.shape and
                torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                            b.contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(identical(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a==b


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("fresh",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    a,b=[torch.load(path/"adapter.pt",map_location="cpu",weights_only=True) for path in (args.original,args.fresh)]
    def trace(data):
        return [{k:v for k,v in m.items() if k!="elapsed_s"} for m in data["history"]]
    result={k:identical(a[k],b[k]) for k in ("parameters","optimizer","sampler","steps","spec")}
    result["training_trace"]=identical(trace(a),trace(b))
    args.out.write_text(json.dumps(dict(matches=result,steps=a["steps"],tensors=len(a["parameters"]),
                                        gpu=a["metadata"]["gpu"]),indent=2)+"\n")
    print(result)
    if not all(result.values()):
        raise SystemExit("same-environment pilot differs")
