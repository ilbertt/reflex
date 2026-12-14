"""Prompt-only native adapter reload. Output is a numerical research artifact."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM,AutoTokenizer
from .decoder import Native,adapt
from .run import cache,digest,selected,MODELS


def load(directory):
    meta=json.loads((directory/'metrics.json').read_text())
    path=directory/'adapter.safetensors'
    if digest(path)!=meta['adapter_sha256']:raise ValueError('bad adapter checksum')
    arm=meta['arm']
    if arm not in ('pilot','vocab','structured','lora','distill'):raise ValueError('native arms only')
    key=meta['model']
    if (key,meta['revision']) not in MODELS.values():raise ValueError('unknown model')
    args=dict(revision=meta['revision'],trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(key,**args)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(key,torch_dtype=torch.bfloat16,
                     attn_implementation='sdpa',device_map={'':0},use_safetensors=True,**args)
    model.requires_grad_(False)
    adapt(model,arm in ('pilot','lora','distill'))
    net=Native(model,arm!='vocab',arm=='distill').cuda()
    state=load_file(str(path))
    params=selected(net)
    if set(state)!=set(params):raise ValueError('unexpected parameter names')
    with torch.no_grad():
        for name,value in state.items():
            dest=params[name]
            if value.shape!=dest.shape or value.dtype!=dest.dtype:raise ValueError(name)
            dest.copy_(value)
    return net.eval().requires_grad_(False),tok,meta['scale']


@torch.no_grad()
def generate(net,tok,scale,prompt):
    tokens=tok.encode(prompt,add_special_tokens=False)
    if not 0<len(tokens)<=256:raise ValueError('expected 1..256 prompt tokens')
    def blocked(*_):
        raise AssertionError('unexpected text vocabulary invocation')
    hook=net.model.lm_head.register_forward_pre_hook(blocked)
    try:
        x=cache(net.model,tok,[tokens])[0][0].unsqueeze(0)
        valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
        result,_=net.rollout(x,valid,scale,1)
    finally:
        hook.remove()
    rows=result[0][0]
    for i,r in enumerate(rows):
        if r[0]==0:return rows[:i]
    raise ValueError('missing finalization')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('prompt')
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    rows=generate(*load(args.directory),args.prompt)
    if not rows:raise SystemExit('empty output')
    from struct import pack
    with args.out.open('xb') as f:
        f.write(pack('<i',len(rows)))
        for row in rows:f.write(pack('<4i',*row))
        f.write(bytes((96-len(rows))*16))
    print(len(rows),'unverified numerical rows')
