"""Pack only learned numerical prediction coefficients, never any test text or streams."""
from pathlib import Path
import struct
import numpy as np
from safetensors.torch import load_file,save_file
import torch
from .model import Head
from .dataset import load_json


def load(folder):
    m=load_json(folder/"config.json")
    weights=load_file(str(folder/"head.safetensors"))
    model=Head(len(m["labels"]),m["mode"],m["dim"],weights["gain"].numpy())
    model.load_state_dict(weights)
    return model.eval(),[tuple(x) for x in m["labels"]]


def export(folder,out):
    model,_=load(folder)
    c=load_json(folder/"config.json")
    if c["mode"]=="closed":raise ValueError("the guest codec is pointer based")
    w=model.state_dict()
    with Path(out).open("wb") as f:
        f.write(struct.pack("<4I",0x39484544,int(model.mode=="lora"),model.dim,c["ffn_width"]))
        for key in ["wa","wb",*(name+"."+kind for name in ("context","operation","field","key","query") for kind in ("weight","bias"))]:
            f.write(w[key].numpy().astype("<f4").tobytes())
