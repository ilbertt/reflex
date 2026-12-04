"""Generate four offline stock Qwen proposals using the frozen v10 expression interface."""
import argparse
import hashlib
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.native_modality_v10.learn.text_baseline import parse,SYSTEM
from experiments.native_modality_v10.learn.oracle import typed
from ..bench.panel import cases
from .experiment import write,read

def generate(source,out,device,replay=False):
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,dtype=torch.float16,attn_implementation="eager").to(device).eval()
    records=[];times=[]
    for case in cases():
        text=case["prompt"]
        chat=[dict(role="system",content=SYSTEM),dict(role="user",content=text)]
        ids=tok.apply_chat_template(chat,add_generation_prompt=True,tokenize=False)
        inputs=tok(ids,return_tensors="pt",add_special_tokens=False).to(device)
        candidates=[];samples=[];start=time.monotonic()
        for rank in range(4):
            seed=int.from_bytes(hashlib.sha256(f"reflex11/text/{case['id']}/{rank}".encode()).digest()[:4],"little")
            torch.manual_seed(seed)
            if device=="mps":torch.mps.manual_seed(seed)
            kwargs=dict(do_sample=False) if not rank else dict(do_sample=True,temperature=0.7,top_p=0.9)
            with torch.inference_mode():
                out_ids=model.generate(**inputs,**kwargs,max_new_tokens=64,use_cache=True,pad_token_id=tok.eos_token_id)
            gen_ids=out_ids[0,inputs.input_ids.shape[1]:]
            code=tok.decode(gen_ids,skip_special_tokens=True)
            try:rows=parse(code)
            except (ValueError,TypeError,SyntaxError,KeyError,RecursionError):rows=None
            good=bool(rows) and typed(rows,case.get("prior_slot0"))
            if good:candidates.append(dict(rows=rows,source=6,rank=rank))
            samples.append(dict(rank=rank,seed=seed,text=code,generated_tokens=len(gen_ids),parsed=rows,executable=good))
        records.append(dict(id=case["id"],candidates=candidates,samples=samples,input_tokens=inputs.input_ids.shape[1]))
        times.append(dict(id=case["id"],seconds=time.monotonic()-start))
        print(case["id"],len(candidates),round(times[-1]["seconds"],2),flush=True)
        if not replay:write(out.with_name("text-partial.json.gz"),records)
    if replay:assert records==read(out)
    else:
        write(out,records)
        write(out.with_name("text-timing.json"),times)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="mps");p.add_argument("--replay",action="store_true")
    args=p.parse_args();generate(args.source,args.out,args.device,args.replay)
