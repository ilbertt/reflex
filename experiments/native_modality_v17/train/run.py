"""Bounded paired pilots. Run only on a CUDA RunPod from the repository root."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.generation import GenerationConfig
from safetensors.torch import save_file,load_file
from ...native_modality_v16.study.infer import MODELS,CONTRACT,SENSITIVE
from ...native_modality_v16.native.atoms import EXAMPLES
from .decoder import Native, adapt, finish, LIMIT, OFFSET, WIDTH

ARMS=('vocab','structured','lora','distill','text','unadapted')
DEVICE='cuda'


def save(file,record):
    tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(record,allow_nan=False,sort_keys=True,indent=2)+'\n')
    tmp.replace(file)


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    data=json.loads(path.read_text())
    ids=set()
    for r in data:
        assert r['split'] in ('train','test','dev','wording')
        assert r['id'] not in ids,r['id']
        ids.add(r['id'])
        assert 0<len(r['rows'])<=LIMIT,r['id']
        for op,a,b,c in r['rows']:
            assert 0<op<=21 and all(-OFFSET<=x<WIDTH-OFFSET for x in (a,b,c)),r['id']
    return data


def chunks(values,size):
    for i in range(0,len(values),size):yield values[i:i+size]


def tensors(seqs,tokenizer,left=False):
    width=max(map(len,seqs))
    padding=tokenizer.pad_token_id
    rows=[([padding]*(width-len(v))+v if left else v+[padding]*(width-len(v))) for v in seqs]
    ids=torch.tensor(rows,device=DEVICE)
    lengths=torch.tensor(list(map(len,seqs)),device=DEVICE)
    k=torch.arange(width,device=DEVICE)[None,:]
    valid=k>=width-lengths[:,None] if left else k<lengths[:,None]
    return ids,valid


@torch.no_grad()
def cache(model,tokenizer,seqs,size=8,means=False):
    """Retain the true input of the last block and normalized output, batched."""
    results=[]
    buf=[]
    block=model.model.layers[-1]
    hook=block.register_forward_pre_hook(lambda module,args: buf.append(args[0]))
    try:
        for batch in chunks(seqs,size):
            ids,valid=tensors(batch,tokenizer,left=means)
            out=model.model(input_ids=ids,attention_mask=valid.long(),use_cache=False)
            last=out.last_hidden_state
            pre=buf.pop()
            if means:
                mask=valid.unsqueeze(-1)
                features=F.normalize((last.float()*mask).sum(1)/mask.sum(1),dim=-1)
                results.extend(features.detach().cpu().numpy())
            else:
                for i,seq in enumerate(batch):
                    results.append((pre[i,:len(seq)].clone(),last[i,:len(seq)].clone()))
    finally:
        hook.remove()
    return results


def prompt_ids(tok,rows):
    return [tok.encode(r['prompt'],add_special_tokens=False) for r in rows]


def chat(tok,prompt):
    return tok.apply_chat_template([dict(role='system',content=CONTRACT),dict(role='user',content=prompt)],
                                   tokenize=True,add_generation_prompt=True)


def pad(states):
    x=torch.nn.utils.rnn.pad_sequence(states,batch_first=True)
    lengths=torch.tensor(list(map(len,states)),device=x.device)
    return x,torch.arange(x.size(1),device=x.device)[None,:]<lengths[:,None]


def labels(items,device=DEVICE):
    states=[torch.tensor(r['rows']+[[0,0,0,0]],device=device) for r in items]
    return pad(states)


def paired_source(model,tok,rows):
    """Training only unless an explicit privileged post-generation probe."""
    starts=[chat(tok,r['prompt']) for r in rows]
    bodies=[tok.encode(r['text'].strip(),add_special_tokens=False)+[tok.eos_token_id] for r in rows]
    if max(map(len,bodies))>320:raise ValueError('oversize source')
    seqs=[a+b for a,b in zip(starts,bodies,strict=True)]
    source=cache(model,tok,seqs,size=4)
    aligned=[]; inputs=[]; targets=[]
    for r,(pre,post),a,b in zip(rows,source,starts,bodies,strict=True):
        # Multiple source tokens can map to a row, and rows can share source
        # tokens. Only the stop representation is paired to the chat EOS.
        parts=post[len(a):-1].float()
        bins=F.adaptive_avg_pool1d(parts.T[None],len(r['rows']))[0].T
        aligned.append(torch.cat([bins,post[-1:].float()]).to(post.dtype))
        inputs.append(pre[:-1])
        targets.append(torch.tensor([-100]*(len(a)-1)+b,device=DEVICE,dtype=torch.long))
    source_x,source_valid=pad(inputs)
    gold=torch.nn.utils.rnn.pad_sequence(targets,batch_first=True,padding_value=-100)
    return source_x,source_valid,gold,pad(aligned)[0]


def small_panel(train):
    # Predefined four distinct short programs. No held-out selection.
    choices=[]; seen=set()
    for r in sorted(train,key=lambda r:(len(r['rows']),r['id'])):
        key=tuple(tuple(row) for row in r['rows'])
        if key in seen or len(key)<3:continue
        seen.add(key);choices.append(r)
        if len(choices)==4:return choices
    raise ValueError('pilot needs four programs')


def selected(module):
    return {k:v for k,v in module.named_parameters() if v.requires_grad}


def checkpoint(module,out):
    state={k:v.detach().cpu().contiguous() for k,v in selected(module).items()}
    file=out/'adapter.safetensors'
    save_file(state,str(file))
    # Reload bytes and verify exact adapter round trip before publishing.
    restored=load_file(str(file))
    assert set(restored)==set(state) and all(torch.equal(restored[k],v) for k,v in state.items())
    return digest(file),file.stat().st_size


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def train(args,arm,module,runner,tensors_train,source,scale):
    x,valid,gold,supervised=tensors_train
    n=len(x)
    text=arm=='text'
    seed=args.seed
    rng=random.Random(seed)
    trainable=selected(module)
    delta={k:p for k,p in trainable.items() if k.endswith(('.left','.right'))}
    decoder={k:p for k,p in trainable.items() if k not in delta}
    before={k:p.detach().clone() for k,p in trainable.items()}
    groups=[]
    if delta:groups.append(dict(params=list(delta.values()),lr=0.0015))
    if decoder:groups.append(dict(params=list(decoder.values()),lr=0.003))
    opt=torch.optim.AdamW(groups,weight_decay=.01,fused=True)
    losses=[];tokens=0;sampled=0
    batch=min(args.batch,n)
    start=synchronize()
    for step in range(args.steps):
        ids=rng.sample(range(n),batch)
        idx=torch.tensor(ids,device=DEVICE)
        coefficient=0.15+0.85*(1+math.cos(math.pi*step/args.steps))/2
        for g in opt.param_groups:
            if 'base' not in g:g['base']=g['lr']
            g['lr']=coefficient*g['base']
        opt.zero_grad(set_to_none=True)
        if text:
            hidden=finish(runner,source[0][idx],source[1][idx])
            target=source[2][idx]
            active=target.ne(-100)
            logits=runner.lm_head(hidden[active])
            loss=F.cross_entropy(logits.float(),target[active])
            tokens+=int(active.sum())
        else:
            teacher=source[3][idx] if arm=='distill' else None
            loss=module.loss(x[idx],valid[idx],gold[idx],supervised[idx],scale,teacher)
            tokens+=int(supervised[idx].sum())
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(list(trainable.values()),1.,error_if_nonfinite=True)
        opt.step()
        sampled+=batch
        if step==0 or (step+1)%30==0 or step+1==args.steps:
            losses.append(dict(step=step+1,loss=loss.item(),grad_norm=norm.item()))
            print(arm,losses[-1],flush=True)
    elapsed=synchronize()-start
    changes={k:float((v.detach()-before[k]).norm()) for k,v in trainable.items()}
    if not all(math.isfinite(x) for x in changes.values()):raise ValueError('nonfinite parameter')
    if delta:assert any(changes[k]>0 for k in delta if k.endswith('.right'))
    if decoder:
        assert all(changes[k]>0 for k in ['op.weight','pointer.weight','operations.weight','incoming.weight'])
    return dict(losses=losses,gradient_rows=changes,steps=args.steps,samples=sampled,
                units='target_text_tokens' if text else 'native_rows_including_stop',
                supervised_units=tokens,train_seconds=elapsed,examples_per_second=sampled/elapsed,
                targets_per_second=tokens/elapsed,lora_parameters=sum(v.numel() for v in delta.values()),
                decoder_parameters=sum(v.numel() for v in decoder.values()))


def unpad(seq):
    rows=[]
    for row in seq:
        if row[0]==0:return rows,True
        if len(rows)<LIMIT:rows.append(row)
    return rows,False


@torch.no_grad()
def native_predict(module,x,valid,items,scale,alternatives,tok):
    """Free generation first, no reference rows in input or stop condition."""
    head_calls=[]
    def observe(*_):
        head_calls.append(1)
        raise AssertionError('unexpected text vocabulary projection')
    hook=module.model.lm_head.register_forward_pre_hook(observe)
    try:
        with patch.object(tok,'decode',side_effect=AssertionError('unexpected decode')) as decode, \
             patch.object(tok,'batch_decode',side_effect=AssertionError('unexpected batch decode')) as batch_decode, \
             patch.object(module.model,'generate',side_effect=AssertionError('text generate')) as generate:
            began=synchronize()
            generated,steps=module.rollout(x,valid,scale,alternatives)
            latency=synchronize()-began
    finally:
        hook.remove()
    out=[]
    for trajectory,item in zip(generated,items,strict=True):
        free,stopped=zip(*(unpad(c) for c in trajectory))
        out.append(dict(id=item['id'],free=list(free),stopped=list(stopped)))
    # Labels first enter here, in a disjoint diagnostic pass.
    gold,supervised=labels(items,x.device)
    z=module.decode_prefix(x,valid,gold[:,:-1],scale)
    pred=module.row(z)
    forced=module.row(z,gold[:,:,0])
    for r,item,p,f in zip(out,items,pred.tolist(),forced.tolist(),strict=True):
        n=len(item['rows'])+1
        r.update(teacher=p[:n],teacher_op=f[:n])
    row_exact=((pred==gold).all(-1)&supervised).sum().item()
    return out,dict(free_seconds=latency,batched_steps=steps,trajectories=len(items)*alternatives,
                    teacher_exact_including_stop=row_exact/supervised.sum().item(),
                    free_exact=sum(r['stopped'][0] and r['free'][0]==item['rows']
                                   for r,item in zip(out,items,strict=True)),
                    lm_head_calls=len(head_calls),text_decodes=decode.call_count+batch_decode.call_count,
                    generate_calls=generate.call_count)


@torch.no_grad()
def text_predict(model,tok,items,alternatives):
    """Offline comparator only. Never called by the native decoder."""
    rows=[];began=synchronize()
    for batch in chunks(items,8):
        ids,valid=tensors([chat(tok,r['prompt']) for r in batch],tok,left=True)
        texts=[[] for _ in batch]
        for k in (1,alternatives-1):
            if k<=0:continue
            sample=len(texts[0])>0
            params=dict(temperature=0.8,top_k=4,top_p=1.) if sample else {}
            config=GenerationConfig(do_sample=sample,num_return_sequences=k,max_new_tokens=220,
                       pad_token_id=tok.pad_token_id,num_beams=1,use_cache=True,
                       eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,**params)
            gen=model.generate(input_ids=ids,attention_mask=valid.long(),generation_config=config)
            for i,seq in enumerate(gen[:,ids.size(1):].tolist()):
                text=tok.decode(seq,skip_special_tokens=True)
                texts[i//k].append('' if SENSITIVE.search(text) else text)
        for r,t in zip(batch,texts,strict=True):
            rows.append(dict(id=r['id'],text=t))
    return rows,dict(free_seconds=synchronize()-began,trajectories=len(items)*alternatives,
                     max_new_tokens=220)


def run(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('RunPod BF16 CUDA GPU required')
    model_id,revision=MODELS[args.model]
    model_args=dict(local_files_only=True) if args.local else dict(revision=revision)
    name=str(args.local) if args.local else model_id
    tok=AutoTokenizer.from_pretrained(name,trust_remote_code=False,**model_args)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.bfloat16,
           device_map={'':0},attn_implementation='sdpa',trust_remote_code=False,
           use_safetensors=True,**model_args)
    model.requires_grad_(False)
    model.eval()
    data=read(args.pairs)
    train_set=[r for r in data if r['split']=='train']
    evaluation=[r for r in data if r['split']!='train']
    if args.stage=='pilot':
        train_set=small_panel(train_set)
        evaluation=train_set
        args.arms=['pilot']
    assert train_set and evaluation
    args.out.mkdir(exist_ok=True,parents=True)
    base=dict(seed=args.seed,checkpoint='final update',model=model_id,revision=revision,
              local_override=bool(args.local),device=torch.cuda.get_device_name(),
              transformers=transformers.__version__,torch=torch.__version__,cuda=torch.version.cuda,
              pairs_sha256=digest(args.pairs),train=[r['id'] for r in train_set],
              evaluation=[r['id'] for r in evaluation],batch=min(len(train_set),args.batch))
    # No training data in the test cache. The pilot intentionally replays
    # training examples to test the pipeline before larger model experiments.
    tic=synchronize()
    prompt_cache=cache(model,tok,prompt_ids(tok,train_set+evaluation))
    x,valid=pad([a for a,_ in prompt_cache])
    n=len(train_set)
    scale=x[:n][valid[:n]].float().square().mean(-1).sqrt().median()
    targets,supervised=labels(train_set)
    source=paired_source(model,tok,train_set) if set(args.arms)&{'distill','text'} else None
    base.update(cache_seconds=synchronize()-tic,scale=scale.item())
    if args.stage=='full':
        raw=[r['prompt'] for r in evaluation]+[s for _,_,s in EXAMPLES]
        means=cache(model,tok,[tok.encode(s,add_special_tokens=False) for s in raw],means=True)
        np.save(args.out/(args.model+'-means.npy'),np.asarray(means),allow_pickle=False)
        save(args.out/(args.model+'-means.json'),raw)
    for arm in args.arms:
        out=args.out/f'{args.model}-{args.seed}-{arm}'
        out.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        adapted=arm in ('pilot','lora','distill','text')
        adapt(model,adapted)
        torch.manual_seed(args.seed) # shared readout initialization
        numerical=arm not in ('text','unadapted')
        selection=Native(model,arm!='vocab',arm=='distill').to(DEVICE) if numerical else model
        metrics=dict(base,arm=arm)
        if arm!='unadapted':
            metrics.update(train(args,arm,selection,model,(x[:n],valid[:n],targets,supervised),source,scale))
            metrics['adapter_sha256'],metrics['adapter_bytes']=checkpoint(selection,out)
        torch.manual_seed(args.seed+1)
        if numerical:
            records,evals=native_predict(selection,x[n:],valid[n:],evaluation,scale,args.alternatives,tok)
            if arm=='distill':
                # Entire ordinary inference is complete. Obtain privileged
                # reference-solution features from the *unadapted* teacher.
                adapt(model,False)
                teacher=paired_source(model,tok,evaluation)[3]
                with torch.no_grad():
                    pred=selection.row(selection.privileged(teacher)).tolist()
                for r,item,rows in zip(records,evaluation,pred,strict=True):
                    r['privileged']=rows[:len(item['rows'])+1]
        else:
            records,evals=text_predict(model,tok,evaluation,1 if arm=='unadapted' else args.alternatives)
        metrics.update(evals,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if args.stage=='pilot':
            metrics['gate_pass']=metrics['free_exact']==len(train_set)
        save(out/'predictions.json',records)
        save(out/'metrics.json',metrics)
        print(out.name,'free_seconds',round(metrics['free_seconds'],2),
              'exact',metrics.get('free_exact'),'gate',metrics.get('gate_pass'),flush=True)
        if not metrics.get('gate_pass',True):raise SystemExit('pilot gate failed')
        del selection
        adapt(model,False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--model',choices=tuple(MODELS),default='small')
    p.add_argument('--stage',choices=('pilot','full'),default='pilot')
    p.add_argument('--local',type=Path)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int,default=180)
    p.add_argument('--arms',choices=ARMS,nargs='+',default=list(ARMS))
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--alternatives',type=int,choices=(1,2,4),default=4)
    args=p.parse_args()
    if args.steps<=0 or args.batch<1:p.error('steps and batch must be positive')
    run(args)
