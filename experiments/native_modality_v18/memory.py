"""Exploratory graph edits on retrieved programs. CUDA inference, no execution."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
from ..native_modality_v17.evaluate import retrieve
from .learn import Decoder, MODELS, cache, skeleton, STOP, GROUPS, save


@torch.no_grad()
def proposals(path, models, model='small', seed=18):
    pairs = json.loads(path.read_bytes())
    train = [dict(p, prompt=p['request']) for p in pairs if p['split']=='train']
    dest = models / f'{model}-{seed}-full'
    name, revision = MODELS[model]
    tok = AutoTokenizer.from_pretrained(name,revision=revision,trust_remote_code=False)
    backbone = AutoModelForCausalLM.from_pretrained(name,revision=revision,torch_dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa',trust_remote_code=False,use_safetensors=True).eval()
    state = load_file(str(dest/'hierarchy.safetensors'))
    decoder = Decoder(backbone.config.hidden_size, state['alphabet'].tolist(), True)
    decoder.load_state_dict(state)
    decoder.eval().cuda()
    def forbidden(*args):
        raise AssertionError("unexpected text projection")
    hook = backbone.lm_head.register_forward_pre_hook(forbidden)
    results = []
    with patch.object(tok,'decode',side_effect=forbidden),patch.object(tok,'batch_decode',side_effect=forbidden), \
         patch.object(backbone,'generate',side_effect=forbidden):
        for item in pairs:
            if item['split'] != 'test':
                continue
            start = time.perf_counter()
            q = item['request']
            x = cache(backbone,tok,[tok.encode(q,add_special_tokens=False)])[0][1].float()
            ctx = decoder.context(torch.nn.functional.layer_norm(x,(x.size(-1),))[None],
                                  torch.ones(1,len(x),dtype=torch.bool,device=x.device))
            seeds = retrieve(dict(prompt=q),train)
            edits = []
            for index,code in enumerate(seeds):
                a = next(p['actions'] for p in train if p['rows']==code)
                plan = skeleton(a, True)
                logits = decoder.finish(ctx, torch.tensor([plan+[STOP]],device=x.device))
                probs = logits[0].log_softmax(-1).tolist()
                for i,row in enumerate(plan):
                    if row[0] != 26:
                        continue
                    for op in GROUPS[26]:
                        if op != a[i][0]:
                            edits.append([probs[i][op], index, [27,i,0,op,*a[i][1:]]])
            results.append(dict(id=item['id'], edits=sorted(edits,reverse=True)[:128],
                                seconds=time.perf_counter()-start, passes=1+len(seeds)))
    hook.remove()
    save(dest/'memory.json',results)


if __name__ == '__main__':
    proposals(Path(sys.argv[1]),Path(sys.argv[2]))
