"""Export inference-only adapter tensors without optimizer state, checkpoints or pickles."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file


def export(source, output, backbone=None):
    source, output = Path(source), Path(output)
    if source.is_dir():
        source = source / "adapter.pt"
    if output.suffix != ".safetensors":
        raise ValueError("use a .safetensors destination")
    from modeling import ANCHOR_NAMES, Engine, Settings, read_inference_adapter, validate_anchors
    saved = read_inference_adapter(source)
    metadata = {"format":"reflex-native-modality-v1", "spec":json.dumps(saved["spec"],sort_keys=True)}
    tensors = {name:value.detach().cpu().contiguous() for name,value in saved["parameters"].items()}
    trainable_count = sum(t.numel() for t in tensors.values())
    anchors = saved.get("anchors")
    if backbone is not None and anchors is None and saved["spec"]["settings"]["arm"] == "native":
        # Reproduce the original GPU BF16 initialization offline. Do not merge any LoRA
        # updates here: these anchors came from the frozen pretrained language tables.
        engine = Engine(backbone,Settings(**saved["spec"]["settings"]),dtype=torch.bfloat16)
        if engine.spec() != saved["spec"]:
            raise ValueError("anchor backbone configuration differs from trained adapter")
        anchors = dict(zip(ANCHOR_NAMES,(engine.native.inputs.cpu(),engine.native.outputs.cpu())))
        del engine
    if anchors is not None:
        validate_anchors(anchors,saved["spec"])
        metadata["anchors"] = "bf16-v1"
        tensors.update({k:v.contiguous() for k,v in anchors.items()})
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        name = temp.name
    try:
        # Preserve parameter dtype, shape and exact values, including FP32 LoRA weights.
        save_file(tensors, name, metadata=metadata)
        os.replace(name,output)
    finally:
        Path(name).unlink(missing_ok=True)
    return trainable_count


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="trusted local training checkpoint or containing directory")
    p.add_argument("output",type=Path,help="portable inference-only .safetensors file")
    p.add_argument("--backbone",type=Path,help="bundle frozen numerical anchors for tokenizer-free native loading")
    args=p.parse_args()
    count=export(args.source,args.output,args.backbone)
    print(f"{count} trainable parameters, {args.output.stat().st_size} bytes, {args.output}")
