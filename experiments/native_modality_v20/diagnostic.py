"""RunPod diagnostic only. The proposals are scored by Boat after selection."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM,AutoTokenizer
from ..native_modality_v17.train import run
from ..native_modality_v19.learn import get_features,restore,rollout

MODELS = dict(run.MODELS,strong=('Qwen/Qwen2.5-Coder-14B-Instruct','aedcc2d42b622764e023cf882b6652e646b95671'))
CONTRACT = """Return only Python code for exactly one function def solve(xs, s): that returns the pair (result, new_state), both integers. xs is a list of zero to 64 signed integers. Do not modify xs. Preserve state s unless asked to save. All arithmetic including intermediate sums traps on signed 32-bit overflow automatically. Do not implement overflow checks. Use simple loops, break, continue, if, integer arithmetic and comparisons, len, range, enumerate, sum, min, max or abs. No imports, helpers, annotations, examples, comments or explanations."""


def load(which):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    name,rev = MODELS[which]
    tok = AutoTokenizer.from_pretrained(name,revision=rev,trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.bfloat16,
             device_map={'':0},attn_implementation='sdpa',trust_remote_code=False,
             use_safetensors=True).eval().requires_grad_(False)
    return model,tok


def request(row):
    return row['request']+'\n'+'\n'.join(f'xs={x}, s={s} gives ({y}, {t})'
              for x,s,y,t in row['public'])


def read(path):
    return json.loads(path.read_bytes())


def validate(root):
    for name,digest in read(root/'checksums.json').items():
        assert run.digest(root/name)==digest


def text(model,tok,rows):
    items = [dict(id=r['id'],prompt=request(r)) for r in rows]
    with patch.object(run,'CONTRACT',CONTRACT),torch.no_grad():
        return run.text_predict(model,tok,items,1)


@torch.no_grad()
def diagnose(root,out,which,split):
    validate(root)
    rows=read(root/(split+'.json'))
    assert all(set(r)=={'id','request','public'} for r in rows)
    out.mkdir(exist_ok=True,parents=True)
    model,tok=load(which)
    meta=dict(source=MODELS[which],torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    start=run.synchronize()
    records,stats=text(model,tok,rows)
    name={'small':'stock'}.get(which,which)
    run.save(out/(name+'.json'),records)
    meta[name]=stats
    if which=='small':
        # Reuse actual v19 readouts. No teacher forcing or reference features.
        x,valid=get_features(model,tok,[r['request'] for r in rows])
        for arm in ['pointer','combined']:
            head=restore(root/(arm+'.safetensors'),arm,x.size(-1),x.device)
            t=run.synchronize()
            native=rollout(head,x,valid,[r['id'] for r in rows],19,False)
            meta[arm]=run.synchronize()-t
            run.save(out/(arm+'.json'),native)
        run.adapt(model,True)
        state=load_file(str(root/'adapted.safetensors'))
        assert set(state)==set(run.selected(model))
        for k,w in run.selected(model).items():
            w.copy_(state[k])
        records,stats=text(model,tok,rows)
        run.save(out/'adapted.json',records)
        meta['adapted']=stats
    meta['seconds']=run.synchronize()-start
    run.save(out/(name+'-timing.json'),meta)
    print(split,name,meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('which',choices=tuple(MODELS))
    p.add_argument('split',choices=['calibration','public'])
    a=p.parse_args()
    diagnose(a.root,a.out,a.which,a.split)
