"""Reproduce deployment inputs, trained tensors and fresh output IDs on a clean GPU Git tree."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch

V3=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V3))
from study import judge, numeric_guard, rows, write
from modeling import ANCHOR_NAMES, load_for_inference, read_inference_adapter

def trial(engine,row):
    with numeric_guard(engine):
        g,=engine.generate([row["prompt"]],384,constrained=True)
        obs=judge(row,g,"native")
    return dict(ids=g["ids"],passes=g["passes"],stop=g["stop_reason"],passed=obs["passed"],code_sha256=obs.get("code_sha256"))
def main(args):
    chosen=next(r for r in rows(args.corpus) if r["split"]=="validation")
    results={}
    for path in sorted((V3/"adapters").glob("*.safetensors")):
        if path.stem=="binder":
            import hashlib
            from binding.selector import load
            from binding.dataset import generate,SCHEMA
            from binding.runtime import expose
            model=load(path)
            check=generate("validation")
            outputs=model.infer([expose(c.request,SCHEMA) for c in check])
            original=load(args.binder)
            if outputs!=original.infer([expose(c.request,SCHEMA) for c in check]):
                raise ValueError("portable binder and training export differ")
            if path.read_bytes()!=args.binder.read_bytes():raise ValueError("binder tensor serialization changed")
            results[path.stem]=dict(validation_outputs=len(outputs),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            continue
        source=args.work/"models"/path.stem
        saved,trained=read_inference_adapter(path),read_inference_adapter(source)
        params=saved["parameters"]
        if saved["spec"]!=trained["spec"] or params.keys()!=trained["parameters"].keys():raise ValueError("tensor schema changed")
        if not all(p.dtype==trained["parameters"][k].dtype and torch.equal(p,trained["parameters"][k]) for k,p in params.items()):
            raise ValueError("modified trained tensor")
        engine=load_for_inference(args.backbone,source,"native")
        if any(not torch.equal(saved["anchors"][k],v.cpu()) for k,v in zip(ANCHOR_NAMES,(engine.native.inputs,engine.native.outputs))):
            raise ValueError("fixed numerical rows differ")
        first=trial(engine,chosen);del trained,engine;gc.collect();torch.cuda.empty_cache()
        with ExitStack() as guard:
            guard.enter_context(patch("modeling.semantic_spelling",side_effect=AssertionError("mnemonic init")))
            guard.enter_context(patch("modeling.AutoTokenizer.from_pretrained",side_effect=AssertionError("loader invoked tokenizer")))
            engine=load_for_inference(args.backbone,path,"native")
        second=trial(engine,chosen)
        if first!=second:raise ValueError("generation differs")
        results[path.stem]=dict(learned_tensors=len(params),fixed_anchors=2,matched_generation=second,task=chosen["id"])
        del engine;gc.collect();torch.cuda.empty_cache()
    write(args.out,results)
    print("Matched exports and fresh outputs:",sorted(results))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","corpus","binder","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--backbone",required=True)
    main(p.parse_args())
