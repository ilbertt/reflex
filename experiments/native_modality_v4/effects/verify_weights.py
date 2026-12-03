"""Generate fresh native packets from exported weights and compare every stored decision."""
import argparse
import gzip
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from .study import Decoder, evaluate, learned_bank


def comparable(value):
    if isinstance(value,dict):
        return {k:comparable(v) for k,v in value.items() if k != "seconds"}
    if isinstance(value,(list,tuple)):
        return [comparable(v) for v in value]
    return value


def verify(folder,device):
    models = {}
    for arm in ("inline","memory"):
        model = Decoder()
        model.load_state_dict(load_file(str(folder/(arm+".safetensors"))))
        models[arm] = model.to(device).eval()
    with gzip.open(folder/"records.json.gz","rt") as source:
        expected = json.load(source)
    library, checks = learned_bank(models["inline"])
    assert comparable(expected["helpers"])==comparable(checks), "fresh helper generation differs"
    for arm,rows in expected["conditions"].items():
        fresh = evaluate(models["inline" if arm=="inline" else "memory"],arm!="inline",arm,library)
        assert comparable(fresh)==comparable(rows), f"fresh {arm} action/receipt stream differs"
    return len(checks),sum(len(rows) for rows in expected["conditions"].values())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,91,137])
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        print(seed,verify(args.out/str(seed),args.device),"fresh helper and policy generations matched",flush=True)
