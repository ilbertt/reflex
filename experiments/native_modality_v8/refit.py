"""Refit the six compact readouts using the reference BLAS environment and compare all tensors."""
import argparse
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from .intent.study import fit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("v7","reference","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("refit directory must be empty")
    fit(a.out,a.v7)
    models=sorted(a.out.glob("*/adapter.safetensors"))
    assert len(models)==6
    for f in models:
        x=load_file(str(f))
        y=load_file(str(a.reference/f.relative_to(a.out)))
        assert x.keys()==y.keys()
        for k in x: np.testing.assert_array_equal(x[k],y[k],err_msg=f"{f.parent.name} {k}")
    print("All six compact exports matched every reference tensor.")
