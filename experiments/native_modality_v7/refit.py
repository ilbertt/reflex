"""Check all tensors from a deterministic same-environment refit."""
import argparse
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from .learning.study import fit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("refit directory must be empty")
    a.out.mkdir(parents=True,exist_ok=True)
    fit(a.out,a.base)
    files=sorted(a.out.glob("*/adapter.safetensors"))
    assert len(files)==9
    for path in files:
        old=a.models/path.relative_to(a.out)
        fresh,original=load_file(str(path)),load_file(str(old))
        assert fresh.keys()==original.keys()
        if not all(np.array_equal(value,original[k]) for k,value in fresh.items()):
            raise ValueError(f"{path.parent.name} differs from the reference Mac tensor export")
    print("All nine refitted models matched every reference tensor.")
