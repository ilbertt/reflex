"""Offline stock-Qwen expression diagnostic. No parser or text sample enters the guest."""
import argparse
import ast
import json
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from .corpus import X,Y,ACC,LAST,IMM,ADD,SUB,MUL,LT,EQ,SELECT,CALL
from .oracle import evaluate
from .study import load,report,write

SYSTEM=("Given the user request, output one arithmetic Python expression and nothing else. "
        "Available numerical variables are x and y (the inputs), last (the previous saved result), "
        "and acc (the accumulator before the current x in a collection). Use integer literals, +, -, *, "
        "<, >, ==, an if/else expression, max, min, abs, or call0(x,y) for an earlier saved object. "
        "For a collection output the next accumulator expression. If no calculation is specified, output DECLINE.")


def parse(text):
    text=text.strip()
    if text=="DECLINE":return []
    fenced=re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```",text,flags=re.S|re.I)
    if fenced:text=fenced[1].strip()
    if len(text)>1200:raise ValueError("length")
    tree=ast.parse(text,mode="eval")
    rows=[]
    def add(op,a=0,b=0,c=0):
        if len(rows)>=16:raise ValueError("quota")
        rows.append([op,a,b,c]);return len(rows)-1
    def emit(n):
        if isinstance(n,ast.Constant) and type(n.value) is int:return add(IMM,n.value)
        if isinstance(n,ast.Name):return add({"x":X,"y":Y,"last":LAST,"acc":ACC}[n.id.lower()])
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            if isinstance(n.operand,ast.Constant) and type(n.operand.value) is int:return add(IMM,-n.operand.value)
            return add(SUB,add(IMM),emit(n.operand))
        if isinstance(n,ast.BinOp):
            left=emit(n.left)
            if isinstance(n.op,ast.Pow) and isinstance(n.right,ast.Constant) and n.right.value==2:return add(MUL,left,left)
            return add({ast.Add:ADD,ast.Sub:SUB,ast.Mult:MUL}[type(n.op)],left,emit(n.right))
        if isinstance(n,ast.Compare) and len(n.ops)==1:
            a,b=emit(n.left),emit(n.comparators[0])
            if isinstance(n.ops[0],ast.Gt):return add(LT,b,a)
            return add({ast.Lt:LT,ast.Eq:EQ}[type(n.ops[0])],a,b)
        if isinstance(n,ast.IfExp):
            return add(SELECT,emit(n.test),emit(n.body),emit(n.orelse))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords:
            ops=[emit(z) for z in n.args]
            if n.func.id in ("max","min") and len(ops)==2:
                a,b=ops;test=add(LT,a,b);return add(SELECT,test,b if n.func.id=="max" else a,a if n.func.id=="max" else b)
            if n.func.id=="abs" and len(ops)==1:
                a=ops[0];zero=add(IMM);test=add(LT,a,zero);return add(SELECT,test,add(SUB,zero,a),a)
            if n.func.id=="call0" and len(ops)==2:return add(CALL,0,*ops)
        raise ValueError(type(n).__name__)
    emit(tree.body)
    return rows


def run(source,held,out,device,verify):
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,dtype=torch.float16,attn_implementation="eager").to(device).eval()
    records=[]
    for r in load(held):
        chat=[dict(role="system",content=SYSTEM),dict(role="user",content=r["prompt"])]
        ids=tok.apply_chat_template(chat,add_generation_prompt=True,tokenize=False)
        inputs=tok(ids,return_tensors="pt",add_special_tokens=False).to(device)
        with torch.inference_mode():
            pred=model.generate(**inputs,do_sample=False,max_new_tokens=64,use_cache=True,pad_token_id=tok.eos_token_id)
        code=tok.decode(pred[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        try:rows=parse(code)
        except (ValueError,TypeError,SyntaxError,KeyError,RecursionError):rows=None
        records.append(dict(id=r["id"],group=r["group"],prompt=r["prompt"],text=code,rows=rows,**evaluate(rows,r)))
        print(r["id"],records[-1]["exact"],repr(code)[:140],flush=True)
    if verify: assert load(out)==json.loads(json.dumps(records))
    else:write(out,records)
    print(report(records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","held","out"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",default="mps");p.add_argument("--verify",action="store_true")
    a=p.parse_args();run(a.source,a.held,a.out,a.device,a.verify)
