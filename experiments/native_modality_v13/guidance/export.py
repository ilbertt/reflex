"""Export the freestanding search policy as standard little-endian float32 SafeTensors."""
import argparse
from pathlib import Path
import re
import numpy as np
from safetensors.numpy import load_file,save_file

SHAPES={"guide_w1":(24,122),"guide_b1":(24,),"guide_w2":(24,),"guide_b2":(1,)}

def tensors(header):
    arrays={}
    for line in header.read_text().splitlines():
        if not line.startswith("static const float "):continue
        declaration,body=line.split("=",1)
        name=re.search(r"(guide_[a-z0-9]+)",declaration)[1]
        floats=re.findall(r"(-?0x[0-9a-f.]+p[+-]?\d+)f",body)
        arrays[name]=np.array([float.fromhex(v) for v in floats],dtype="<f4").reshape(SHAPES[name])
    assert arrays.keys()==SHAPES.keys()
    return arrays

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--header",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    weights=tensors(a.header)
    if not a.check:save_file(weights,a.out)
    restored=load_file(a.out)
    assert restored.keys()==weights.keys() and all(np.array_equal(v,restored[k]) for k,v in weights.items())
    print("Round-tripped",sum(v.size for v in weights.values()),"float32 policy parameters.")
