"""Frozen backbone selection cases, independent of the supervised corpus and final tests."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

ROOT=Path(__file__).resolve().parent
ABI=ROOT.parent/'native_computational_abi'
sys.path.insert(0,str(ABI))
from reference import assemble
from frame import run_frame

SYSTEM=('You are Zero-App OS codegen. Emit ONLY pure compact x86-64 uasm (no comments, no prose, no <think>) '
        'for the 160x120 1-frame ABI: r15=fb_ptr(0x20400000), r14=640, r13d=input5(1L,2R,4U,8D,16A), '
        'r12d=ticks_ms, Arena=0x10100000(64KiB persistent), end with xor eax,eax; jmp exit.')
CASES=[
    ('clock_copy','Write ticks_ms as a 32-bit integer at offset 0 in the arena on every frame. Leave the image untouched.',
     'mov rbp,0x10100000\nmov [rbp],r12d'),
    ('key_xor','Compute input5 XOR 19 and store its 32-bit value at arena offset 0. Leave the image unchanged.',
     'mov rbp,0x10100000\nmov eax,r13d\nxor eax,19\nmov [rbp],eax'),
    ('counter','Increase the 32-bit persistent counter at arena offset 0 by seven every frame. Keep the image unchanged.',
     'mov rbp,0x10100000\nadd dword [rbp],7'),
    ('lamp','Color exactly the top left pixel solid red when Action is held, otherwise solid green. Leave the arena unchanged.',
     'mov edx,0x00ff00\ntest r13d,16\njz paint\nmov edx,0xff0000\npaint:\nmov [r15],edx'),
    ('clock_sum','Store the 32-bit sum of the millisecond clock and input5 into arena offset 0. Preserve the framebuffer.',
     'mov rbp,0x10100000\nmov eax,r12d\nadd eax,r13d\nmov [rbp],eax'),
]
def check(name,code):
    state=bytes(65536)
    pixels=bytes(76800)
    count=0
    for i,(tick,keys) in enumerate(((0,0),(16,16),(33,2),(0x7ffffff0,31))):
        f=run_frame(code,state,tick,keys,pixels)
        expected={'clock_copy':tick,'key_xor':keys^19,'counter':7*(i+1),'lamp':0,'clock_sum':(tick+keys)&0xffffffff}[name]
        rgb=(0xff0000 if keys&16 else 0x00ff00) if name=='lamp' else 0
        count+=1
        if f.status or f.state!=struct.pack('<I',expected)+bytes(65532) or f.pixels!=struct.pack('<I',rgb)+bytes(76796):
            return False,count
        state,pixels=f.state,f.pixels
    return True,count

def extract(raw):
    text=raw.strip()
    if '```' in text:
        if text.startswith('```'):
            text=text.partition('\n')[2]
        text=text.split('```')[0]
    return text.strip()+'\n'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backbone',required=True)
    p.add_argument('--name',choices=['qwen','zeroapp'],required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    for name,_,src in CASES:
        assert check(name,assemble(src+'\nxor eax,eax\njmp exit\n'))==(True,4)
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(args.backbone,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(args.backbone,dtype=torch.bfloat16).to('cuda').eval()
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    def prompt(req):
        if args.name=='qwen':
            return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':req}],
                                           tokenize=False,add_generation_prompt=True)
        return SYSTEM+'\n\nTask: '+req+'\n\n```uasm\n'
    texts=[prompt(req) for _,req,_ in CASES]
    x=tok(texts,return_tensors='pt',padding=True).to('cuda')
    start=time.perf_counter()
    with torch.inference_mode():
        out=model.generate(**x,max_new_tokens=192,do_sample=False,pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    rows=[]
    for (name,request,_),ids in zip(CASES,out[:,x.input_ids.shape[1]:].tolist()):
        stops=model.generation_config.eos_token_id
        stops=[stops] if isinstance(stops,int) else stops or []
        end=next((i+1 for i,t in enumerate(ids) if t in stops),len(ids))
        ids=ids[:end]
        raw=tok.decode(ids,skip_special_tokens=True)
        src=extract(raw)
        row=dict(id=name,request=request,prompt=prompt(request),output_ids=ids,raw=raw,assembly=src,passes=len(ids),
                 assembly_ok=False,functional_pass=False)
        try:
            code=assemble(src)
            if not code:
                raise ValueError('empty application')
            row.update(assembly_ok=True,code_sha256=hashlib.sha256(code).hexdigest())
            row['functional_pass'],row['frames']=check(name,code)
        except ValueError as e:
            row['error']=str(e)
        rows.append(row)
    result=dict(model=args.name,parameters=sum(p.numel() for p in model.parameters()),device=torch.cuda.get_device_name(),
                peak_vram=torch.cuda.max_memory_allocated(),batch_wall_s=elapsed,
                successful=sum(r['functional_pass'] for r in rows),assembled=sum(r['assembly_ok'] for r in rows),rows=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(args.name,result['successful'],result['assembled'],elapsed,flush=True)
if __name__=='__main__':
    main()
