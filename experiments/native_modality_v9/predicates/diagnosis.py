"""Attribute predicate failures to wording, instruction structure and immediate operands."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from .study import IMM,labels,panel,predict,pool,probes,program,resolve,statement,truth,valid,execute
from ..abi.objects import extract
from ..infer.host import Features


def run(model,out,cache):
    train=panel("train");held=panel("held")
    seed=json.loads((out/"summary.json").read_bytes())["selected"]
    c=np.stack([labels(r["law"]) for r in train])
    classes=[sorted({int(v) for v in column}) for column in c.T]
    w=load_file(str(out/f"{seed}.safetensors"))
    with np.load(cache) as data:
        features=dict(zip(data["prompts"].tolist(),data["features"]))
    selected=Features(model)
    raw=[]
    for i,r in enumerate(held):
        law=r["law"]
        original=r["prompt"]
        canonical=statement(law,"train",i%2)
        objs=extract(original)
        pred=predict(features[original],w,classes,objs)
        alternate=predict(pool(selected.features(canonical)["hidden"]),w,classes,extract(canonical))
        gold=resolve(labels(law),objs)
        imm=[j for j,row in enumerate(gold) if row[0]==IMM]
        compatible=all(j<len(pred) and pred[j][0]==IMM for j in imm)
        # Each oracle alters a field only if its slot has the mechanically expected type.
        fixed_value=[gold[j][:] if j in imm else row[:] for j,row in enumerate(pred)] if compatible else None
        fixed_structure=[pred[j][:] if j in imm else row[:] for j,row in enumerate(gold)] if compatible else None
        fixes=dict(original=pred,canonical=alternate,gold_values=fixed_value,gold_structure=fixed_structure,both=gold)
        verdict={}
        for name,rows in fixes.items():
            verdict[name]=None if rows is None else bool(valid(rows) and all(execute(rows,f)==truth(law,f) for f in probes(law)))
        raw.append(dict(id=r["id"],canonical=canonical,law=law,held=r["held_combination"],verdict=verdict))
    return dict(n=len(raw),summary={k:dict(applicable=sum(r["verdict"][k] is not None for r in raw),exact=sum(r["verdict"][k] is True for r in raw)) for k in raw[0]["verdict"]},records=raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","out","cache"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    res=run(a.model,a.out,a.cache);path=a.out/"interventions.json"
    if a.replay:assert json.loads(path.read_bytes())==res
    else:path.write_text(json.dumps(res,sort_keys=True,indent=2)+"\n")
    print(res["summary"])
