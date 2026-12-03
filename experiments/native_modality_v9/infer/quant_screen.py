"""Reevaluate the preregistered output-order screen with the actual quantized C projections."""
import argparse
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from .native import Native,I32,F32


def run(source,lib,original,out):
    base=json.loads(original.read_text())
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    net=Native(lib)
    rows=[]
    for r in base["rows"]:
        rendered=tok.apply_chat_template([dict(role="user",content=r["prompt"])],tokenize=False,add_generation_prompt=True)
        ids=np.asarray(tok.encode(rendered,add_special_tokens=False),np.int32)
        assert len(ids)==r["length"]
        y=np.zeros(net.dim,np.float32)
        assert net.api.lm_forward(ids.ctypes.data_as(I32),len(ids),y.ctypes.data_as(F32),None)==0
        labels=[tok.encode(rendered+label,add_special_tokens=False)[-1] for label in "AB"]
        scores=[net.word_logit(y,label) for label in labels]
        pred=int(scores[1]>scores[0])
        rows.append(dict(name=r["name"],gold=r["correct_choice"],original_pred=r["predicted"],
                         quant_pred=pred,original_logits=r["logits"],quant_logits=scores,
                         label_ids=labels,tokens=len(ids),correct=pred==r["correct_choice"]))
    stats=dict(n=len(rows),original=base["stats"]["individual"],quant=sum(r["correct"] for r in rows),
               both_quant=sum(rows[i]["correct"] and rows[i+1]["correct"] for i in range(0,len(rows),2)),
               original_to_wrong=sum(r["original_pred"]==r["gold"] and not r["correct"] for r in rows),
               wrong_to_correct=sum(r["original_pred"]!=r["gold"] and r["correct"] for r in rows))
    out.write_text(json.dumps(dict(stats=stats,rows=rows),indent=2,sort_keys=True)+"\n")
    print(stats)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","lib","original","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();run(a.source,a.lib,a.original,a.out)
