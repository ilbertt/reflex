"""RunPod only. Frozen features and diagnostic text use separate contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

# Same original model family and revision as v9. This experiment uses BF16,
# not the deployed W8A8 quantization and not a v9 instruction readout.
MODELS = {
    'small': ('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775'),
    'coder': ('Qwen/Qwen2.5-Coder-7B-Instruct','c03e6d358207e414f1eca0bb1891e29f1db0e242')
}
CONTRACT = """Return only Python code for exactly one function def f(xs, state): that returns the pair (result, new_state), both integers. xs is a list of zero to 64 integers. Do not modify xs. Preserve integer state unless asked to update it. Use simple integer operations, loops, comparisons, indexing, comprehensions and builtins len, range, enumerate, sum, min, max, sorted, abs, int or list.count. No imports, helpers, annotations, examples, comments or explanations."""
TASKS = [s for goal in json.loads(Path(__file__).with_name('goals.json').read_text())
         for s in goal['prompts']]
SENSITIVE = re.compile(r'(?:gh[pousr]_|hf_|sk-|rpa_|AKIA)[A-Za-z0-9_-]{14,}|PRIVATE KEY|https?://|@\w+\.|password\s*=|bearer\s+\w+',re.I)

def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')

def run(args):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from transformers.generation import GenerationConfig

    if not torch.cuda.is_available():
        raise SystemExit('Expected CUDA on RunPod')
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    tag,revision=MODELS[args.model]
    extra=json.loads(args.extra.read_text()) if args.extra else []
    assert isinstance(extra,list) and all(type(s) is str and 0<len(s)<=512 for s in extra)
    prompts=TASKS+extra
    assert all(not SENSITIVE.search(s) for s in prompts)
    write(out/'prompts.json',prompts)
    torch.manual_seed(16)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    placement=dict(device_map={'':0},torch_dtype=dtype,attn_implementation='sdpa')
    source=str(args.local) if args.local else tag
    opts=dict(local_files_only=True) if args.local else dict(revision=revision)
    tic=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(source,trust_remote_code=False,**opts)
    tok.padding_side='left'
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(source,trust_remote_code=False,
                                              use_safetensors=True,**placement,**opts)
    model.eval()
    torch.cuda.synchronize()
    info=dict(model=tag,revision=revision,local_override=bool(args.local),
              download_load_seconds=time.perf_counter()-tic,torch=torch.__version__,
              transformers=transformers.__version__,cuda=torch.version.cuda,
              device=torch.cuda.get_device_name(),dtype=str(dtype),
              generation_limit=220,contract=CONTRACT,batch=args.batch,
              requests=len(TASKS),feature_rows=len(prompts),batches=[])
    print(tag,'ready',flush=True)

    def inputs(text):
        return tok(text,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')

    def batch(text):
        for i in range(0,len(text),args.batch):
            yield text[i:i+args.batch]

    def measured(kind,payload,fn):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        tic,cpu=time.perf_counter(),time.process_time()
        start.record()
        result=fn()
        end.record()
        torch.cuda.synchronize()
        info['batches'].append(dict(kind=kind,rows=len(payload.input_ids),
                                    input_tokens=int(payload.attention_mask.sum().item()),
                                    elapsed_ms=(time.perf_counter()-tic)*1000,
                                    device_interval_ms=start.elapsed_time(end),
                                    process_cpu_ms=(time.process_time()-cpu)*1000))
        return result

    with torch.inference_mode():
        vectors=[]
        for text in batch(prompts):
            x=inputs(text)
            def embed():
                h=model.model(**x,use_cache=False).last_hidden_state.float()
                mask=x.attention_mask.unsqueeze(-1)
                v=(h*mask).sum(dim=1)/mask.sum(dim=1)
                return torch.nn.functional.normalize(v,p=2,dim=1)
            vectors.append(measured('features',x,embed).cpu().numpy())
        features=np.concatenate(vectors)
        assert np.isfinite(features).all() and len(features)==len(prompts)
        np.save(out/'features.npy',features,allow_pickle=False)
        info['feature_shape']=list(features.shape)
        info['feature_sha256']=hashlib.sha256((out/'features.npy').read_bytes()).hexdigest()
        print('features',features.shape,flush=True)
        results=[]
        config=GenerationConfig(max_new_tokens=220,do_sample=False,num_beams=1,
                                pad_token_id=tok.pad_token_id,
                                eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,
                                use_cache=True)
        stops=config.eos_token_id
        if isinstance(stops,int): stops=[stops]
        for text in batch(TASKS):
            x=inputs([tok.apply_chat_template([dict(role='system',content=CONTRACT),
                                               dict(role='user',content=s)],
                                              tokenize=False,add_generation_prompt=True) for s in text])
            ids=measured('diagnostic',x,lambda: model.generate(**x,generation_config=config))
            for s,row in zip(text,ids[:,x.input_ids.shape[1]:].tolist(),strict=True):
                count=next((i+1 for i,v in enumerate(row) if v in stops),len(row))
                body=tok.decode(row[:count],skip_special_tokens=True)
                redacted=bool(SENSITIVE.search(body))
                results.append(dict(prompt=s,text='' if redacted else body,redacted=redacted,
                                    tokens=count,stopped=row[count-1] in stops))
            write(out/'generations.json',results)
            print('generated',len(results),'of',len(TASKS),flush=True)
    info['generated_tokens']=sum(r['tokens'] for r in results)
    info['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    info['redacted']=sum(r['redacted'] for r in results)
    write(out/'run.json',info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--batch',type=int,choices=(1,2,4,8,16),default=8)
    p.add_argument('--extra',type=Path)
    p.add_argument('--local',type=Path)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
