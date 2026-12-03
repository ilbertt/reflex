"""Refit every seed from the same pretrained activations and compare all learned coefficients."""
import argparse
from pathlib import Path
import tempfile
import numpy as np
from safetensors.numpy import load_file
import torch
from .study import fit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        fit(root,a.features)
        count=0
        for path in sorted(root.glob("*/head.safetensors")):
            new=load_file(str(path));old=load_file(str(a.reference/path.relative_to(root)))
            assert new.keys()==old.keys()
            for k in new:np.testing.assert_array_equal(new[k],old[k],err_msg=path.parent.name+"/"+k)
            count+=1
        assert count==9 and (root/"head.bin").read_bytes()==(a.reference/"head.bin").read_bytes()
        print("All nine refitted action models and the selected guest blob matched.")
