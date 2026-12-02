"""Verify every export against its trained tensors and a fresh generation in the original environment."""
import argparse
from contextlib import ExitStack, nullcontext
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))
from evaluation.run import numeric_guard, read_rows, score
from modeling import ANCHOR_NAMES, load_for_inference, read_inference_adapter
import torch


def generate(engine,arm,row):
    guard=numeric_guard(engine) if arm=="native" else nullcontext()
    with guard:
        output,=engine.generate([row["prompt"]],384)
        verified=score(row,output,arm)
    return dict(ids=output["ids"],stop_reason=output["stop_reason"],passes=output["passes"],
                functional_pass=verified["functional_pass"],code_sha256=verified.get("code_sha256"))


def audit(base,root,out):
    plan=json.loads((V2/"results/selection.json").read_text())
    row=next(r for r in read_rows(V2/"data/verified.jsonl") if r["split"]=="validation")
    evidence={}
    for path in sorted((V2/"adapters").rglob("*.safetensors")):
        name=path.stem
        saved=read_inference_adapter(path)
        arm=saved["spec"]["settings"]["arm"]
        if name.startswith("v1-100-"):
            original=root/"historical/reference"/arm
        else:
            # Paths in the study manifest use the measured temporary root. Relocate if required.
            recorded=Path(plan["paths"][name])
            prefix=Path(plan["paths"][plan["promoted"]+"-42-1000"]).parent
            original=root/recorded.relative_to(prefix)
        source=read_inference_adapter(original)
        if saved["spec"]!=source["spec"] or saved["parameters"].keys()!=source["parameters"].keys():
            raise ValueError(f"{name}: adapter specification changed")
        for key,value in saved["parameters"].items():
            old=source["parameters"][key]
            if old.dtype!=value.dtype or not torch.equal(value,old):
                raise ValueError(f"{name}: learned tensor differs: {key}")
        tensor_count=len(saved["parameters"])
        del source
        engine=load_for_inference(base,original,arm)
        if arm=="native":
            for key,expected in zip(ANCHOR_NAMES,(engine.native.inputs,engine.native.outputs)):
                if not torch.equal(saved["anchors"][key],expected.cpu()):
                    raise ValueError(f"{name}: numerical anchors differ")
        baseline=generate(engine,arm,row)
        del engine,saved
        gc.collect()
        torch.cuda.empty_cache()
        with ExitStack() as loader:
            if arm=="native":
                loader.enter_context(patch("modeling.semantic_spelling",side_effect=AssertionError("mnemonic init")))
                loader.enter_context(patch("modeling.AutoTokenizer.from_pretrained",side_effect=AssertionError("tokenizer during init")))
            engine=load_for_inference(base,path,arm)
        bundled=generate(engine,arm,row)
        if baseline!=bundled:
            raise ValueError(f"{name}: original and export generate different responses")
        evidence[str(path.relative_to(V2))]=dict(task=row["id"],arm=arm,trainable_tensors=tensor_count,
                    bundled_anchor_tensors=2 if arm=="native" else 0,original_and_export_exact=True,output=bundled)
        print(name,"matched",tensor_count,"learned tensors and",len(bundled["ids"]),"output IDs",flush=True)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    out.write_text(json.dumps(evidence,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone",required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    audit(a.backbone,a.root,a.out)
