"""Measure eight pretrained distinctions with answer-order reversal and no adapted parameters."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.native_modality_v8.transformer.reference import Decoder


def items():
    cases=json.loads(Path(__file__).with_name("screen_cases.json").read_text())
    for name,q,yes,no in cases:
        for correct in (0,1):
            a,b=(yes,no) if correct==0 else (no,yes)
            prompt=f"{q}\nA) {a}\nB) {b}\nAnswer:"
            yield name,correct,prompt


def tiny(model_dir):
    model=Decoder(model_dir)
    def score(prompt):
        ids=model.tokenizer.encode(prompt)
        a,b=[model.tokenizer.encode(prompt+t) for t in ("A","B")]
        assert a[:-1]==ids and b[:-1]==ids
        _,_,out=model.forward(prompt)
        return out[[a[-1],b[-1]]].tolist(),len(ids)
    return score


def foundation(path,device):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import torch
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation="eager").eval().to(device)
    def score(prompt):
        rendered=tok.apply_chat_template([dict(role="user",content=prompt)],tokenize=False,add_generation_prompt=True)
        ids=tok.encode(rendered,add_special_tokens=False)
        tok_ids=[tok.encode(rendered+t,add_special_tokens=False) for t in ("A","B")]
        assert all(row[:-1]==ids for row in tok_ids)
        with torch.inference_mode():
            out=net(input_ids=torch.tensor([ids],device=device),use_cache=False,logits_to_keep=1).logits[0,-1]
        return out[[row[-1] for row in tok_ids]].detach().float().cpu().tolist(),len(ids)
    return score


def run(which,src,out,device):
    scorer=tiny(src) if which=="tiny" else foundation(src,device)
    rows=[]
    for name,gold,prompt in items():
        logits,tokens=scorer(prompt)
        pred=int(logits[1]>logits[0])
        rows.append(dict(name=name,prompt=prompt,correct_choice=gold,length=tokens,logits=logits,
                         predicted=pred,correct=pred==gold))
        print(which,name,gold,pred,flush=True)
    stats=dict(individual=sum(r["correct"] for r in rows),both=sum(rows[i]["correct"] and rows[i+1]["correct"] for i in range(0,len(rows),2)))
    out.write_text(json.dumps(dict(model=which,device=device,stats=stats,rows=rows),indent=2,sort_keys=True)+"\n")
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["tiny","smol","qwen"],required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    run(a.model,a.source,a.out,a.device)
