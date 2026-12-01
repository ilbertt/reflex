"""Export inference-only adapter tensors without optimizer state, checkpoints or pickles."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file


def export(source, output):
    source, output = Path(source), Path(output)
    if source.is_dir():
        source = source / "adapter.pt"
    if output.suffix != ".safetensors":
        raise ValueError("use a .safetensors destination")
    saved = torch.load(source, map_location="cpu", weights_only=True)
    metadata = {"format":"reflex-native-modality-v1", "spec":json.dumps(saved["spec"],sort_keys=True)}
    tensors = {name:value.detach().cpu().contiguous() for name,value in saved["parameters"].items()}
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        name = temp.name
    try:
        # Preserve parameter dtype, shape and exact values, including FP32 LoRA weights.
        save_file(tensors, name, metadata=metadata)
        os.replace(name,output)
    finally:
        Path(name).unlink(missing_ok=True)
    return sum(t.numel() for t in tensors.values())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="trusted local training checkpoint or containing directory")
    p.add_argument("output",type=Path,help="portable inference-only .safetensors file")
    args=p.parse_args()
    count=export(args.source,args.output)
    print(f"{count} trainable parameters, {args.output.stat().st_size} bytes, {args.output}")
