"""Frozen Qwen request states -> executable numeric graph actions. RunPod only."""
import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from reflex.graph import inspect_graph, edit
from ..native_modality_v16.study.oracle import machine
from ..native_modality_v17.train.run import MODELS, SENSITIVE, cache, pad, chunks, tensors, save, digest, synchronize

CONTRACT = ('Return only Python code for exactly one function def solve(xs, s): that returns the pair '
            '(result, new_state), both integers. xs is a list of zero to 64 signed integers. Modify xs or '
            'change state s only if requested. No imports, helpers, annotations, examples, comments or explanations.')
# Structural holes are internal model tokens. Only completed numerical rows reach the VM.
GROUPS = {26: (6, 7, 8, 9, 10, 20, 21), 27: (1, 3), 28: (2, 11)}
HOLES = {op: k for k, members in GROUPS.items() for op in members}
ARITY = [0,1,2,1,1,2,3,3,3,3,3,2,3,1,1,3,3,1,3,3,3,3,2,1,2,2,3,1,2]
LIMIT = 96
BUDGET = 4
STOP = [0]*6


def skeleton(actions, hierarchical):
    return [[HOLES.get(op,op) if hierarchical else op, *args] for op,*args in actions]


def panel(pairs):
    seen = set()
    for r in sorted(pairs, key=lambda x:(len(x['actions']),x['id'])):
        key = tuple(a[0] for a in r['actions'])
        if key in seen:
            continue
        yield r
        seen.add(key)
        if len(seen)==4:
            return


class Decoder(nn.Module):
    """Shifted autoregressive graph policy with optional bidirectional hole filling."""
    def __init__(self, width, alphabet, hierarchical, d=128):
        super().__init__()
        self.hierarchical = hierarchical
        self.register_buffer('alphabet', torch.tensor(alphabet))
        self.prompt = nn.Linear(width,d)
        self.operation = nn.Embedding(30,d)
        self.operands = nn.ModuleList(nn.Embedding(len(alphabet),d) for _ in range(3))
        self.position = nn.Embedding(LIMIT+1,d)
        self.rnn = nn.GRU(2*d,d,batch_first=True)
        self.query = nn.Linear(d,d)
        self.merge = nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.LayerNorm(d))
        self.op = nn.Linear(d,29)
        self.fields = nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Linear(2*d,3*len(alphabet)))
        allowed = torch.tensor([i not in HOLES if hierarchical else i<26 for i in range(29)])
        self.register_buffer('mask',allowed)
        if hierarchical:
            self.plan = nn.GRU(2*d,d,bidirectional=True,batch_first=True)
            self.fill = nn.Linear(2*d,26)
            compat = torch.tensor([[j in GROUPS.get(i,(i,)) for j in range(26)] for i in range(29)])
            self.register_buffer('compat',compat)

    def context(self,x,valid):
        states = self.prompt(x)
        last = states[torch.arange(len(x),device=x.device),valid.sum(1)-1]
        return states,valid,last

    def embed(self,rows):
        # Inputs are encoded in a sorted numeric alphabet drawn from train only.
        ids = torch.searchsorted(self.alphabet,rows[...,1:4].contiguous()).clamp_max(len(self.alphabet)-1)
        return self.operation(rows[...,0])+sum(layer(ids[...,i]) for i,layer in enumerate(self.operands))

    def predict(self,ctx,prev,offset=0,state=None):
        keys,valid,last = ctx
        positions = torch.arange(prev.size(1),device=prev.device)+offset
        rows = self.embed(prev)+self.position(positions)
        x = last[:,None].expand_as(rows)
        h,state = self.rnn(torch.cat([rows,x],-1),state)
        scores = self.query(h) @ keys.transpose(1,2) / h.size(-1)**0.5
        focus = scores.masked_fill(~valid[:,None],-1e9).softmax(-1) @ keys
        z = self.merge(torch.cat([h,focus,x],-1))
        return self.op(z).masked_fill(~self.mask,-1e9),z,state

    def bindings(self,z,op):
        return self.fields(torch.cat([z,self.operation(op)],-1)).unflatten(-1,(3,len(self.alphabet)))

    def finish(self,ctx,plan):
        # Process the whole skeleton including all future edges, never target operations.
        rows = self.embed(plan)
        combined = torch.cat([rows,ctx[-1][:,None].expand_as(rows)],-1)
        # Ignore future right padding when traversing the plan in reverse.
        lengths = (plan[...,0]!=0).sum(1).cpu()+1
        packed = nn.utils.rnn.pack_padded_sequence(combined,lengths,batch_first=True,enforce_sorted=False)
        encoded = nn.utils.rnn.pad_packed_sequence(self.plan(packed)[0],batch_first=True,
                                                    total_length=plan.size(1))[0]
        logits = self.fill(encoded)
        return logits.masked_fill(~self.compat[plan[...,0]],-1e9)

    def loss(self,x,valid,plan,actual,live):
        ctx = self.context(x,valid)
        logits,z,_ = self.predict(ctx,shift(plan))
        loss = F.cross_entropy(logits[live],plan[...,0][live])
        roles = self.bindings(z,plan[...,0])
        values = torch.searchsorted(self.alphabet,plan[...,1:4].contiguous())
        loss = loss + 2*F.cross_entropy(roles[live].flatten(0,1),values[live].flatten())
        if self.hierarchical:
            holes = plan[...,0]>=26
            fill = self.finish(ctx,plan)
            loss = loss + F.cross_entropy(fill[holes],actual[...,0][holes],reduction='sum')/holes.sum().clamp_min(1)
        return loss


def shift(plan):
    prev = torch.zeros_like(plan)
    prev[:,0,0] = 29
    prev[:,1:] = plan[:,:-1]
    return prev


def fit(train,x,valid,out,hierarchical,args):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    alphabet = sorted(set(range(32)) | {v for r in train for a in r['actions'] for v in a[1:4]})
    decoder = Decoder(x.size(-1),alphabet,hierarchical).cuda()
    opt = torch.optim.AdamW(decoder.parameters(),lr=0.0025,fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=0.0004)
    gold,live = pad([torch.tensor(r['actions']+[STOP],device=x.device) for r in train])
    plan,_ = pad([torch.tensor(skeleton(r['actions'],hierarchical)+[STOP],device=x.device) for r in train])
    assert plan.size(1)<=LIMIT+1
    trace = []
    start = synchronize()
    for step in range(args.steps):
        ids = rng.sample(range(len(train)),min(16,len(train)))
        opt.zero_grad(set_to_none=True)
        loss = decoder.loss(x[ids],valid[ids],plan[ids],gold[ids],live[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(decoder.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step%50==0 or step+1==args.steps:
            trace.append([step+1,loss.item()])
            print(out.stem,trace[-1],flush=True)
    elapsed = synchronize()-start
    save_file({k:v.detach().contiguous().cpu() for k,v in decoder.state_dict().items()},str(out))
    restored = Decoder(x.size(-1),alphabet,hierarchical)
    restored.load_state_dict(load_file(str(out)))
    assert all(torch.equal(v.cpu(),restored.state_dict()[k]) for k,v in decoder.state_dict().items())
    return restored.eval().cuda(),dict(loss=trace,seconds=elapsed,sha256=digest(out),
                                     parameters=sum(p.numel() for p in decoder.parameters()))


def choose(logits,sample):
    if not sample:
        return logits.argmax(-1)
    v,k = logits.topk(4,dim=-1)
    draw = torch.multinomial((v.flatten(0,-2)/0.8).softmax(-1),1)
    return k.flatten(0,-2).gather(-1,draw).reshape(k.shape[:-1])


def materialize(decoder,z,op,sample=False):
    idx = choose(decoder.bindings(z,op),sample)
    values = decoder.alphabet[idx]
    rows = torch.cat([op[...,None],values,torch.zeros_like(values[...,:2])],-1)
    return [[row[:1+ARITY[row[0]]]+[0]*(5-ARITY[row[0]]) for row in seq] for seq in rows.tolist()]


def rollout(decoder,ctx,sample):
    prev = torch.tensor([[[29,0,0,0,0,0]]],device=ctx[0].device)
    actions = []
    state = None
    for i in range(LIMIT+1):
        logits,z,state = decoder.predict(ctx,prev,i,state)
        op = choose(logits,sample)
        row = materialize(decoder,z,op,sample)[0][0]
        if not row[0] or i==LIMIT:
            break
        actions.append(row)
        prev = torch.tensor([[row]],device=ctx[0].device)
    passes = i+1
    if actions and decoder.hierarchical:
        plan = torch.tensor([actions+[STOP]],device=ctx[0].device)
        fills = choose(decoder.finish(ctx,plan),sample)[0].tolist()
        actions = [[fills[j],*a[1:]] for j,a in enumerate(actions)]
        passes += 1
    return actions,not row[0],passes


def assess(actions,stopped,passes,run,public,start):
    info = inspect_graph(actions)
    rows = info['rows'] if not info['errors'] and stopped else None
    tests = []
    if rows:
        for xs,s,*truth in public:
            got = list(run(rows,xs,s))
            tests.append(dict(ok=got[:4]==truth,observed=got))
    return dict(actions=actions,stopped=stopped,rows=rows,public=bool(tests) and all(t['ok'] for t in tests),
                tests=tests,passes=passes,elapsed=synchronize()-start,errors=info['errors'],
                open=len(info['open']),values=len(info['values']),unresolved=len(info['unresolved']))


def propose(decoder,ctx,anchor,seen):
    """Propose point edits conditioned on the generated graph, never a reference."""
    actions = anchor['actions']
    if not actions:
        return None
    plan = torch.tensor([skeleton(actions,True)+[STOP]],device=ctx[0].device)
    _,z,_ = decoder.predict(ctx,shift(plan))
    fields = decoder.bindings(z,plan[...,0]).log_softmax(-1)[0].tolist()
    operations = decoder.finish(ctx,plan).log_softmax(-1)[0].tolist()
    vocab = decoder.alphabet.tolist()
    candidates = []
    available = set()
    for i,(op,*args) in enumerate(actions):
        if op == 23:
            available.clear()
        for other,score in enumerate(operations[i]):
            if score > -1e8 and other!=op:
                candidates.append((score,[27,i,0,other,*args]))
        for j in range(ARITY[op]):
            # Only constrain data pointers to names already produced inside this block.
            pointer = ((j==0 and op in (4,13,15,17,19)) or
                       (j==1 and op in (2,6,7,8,9,10,11,16,18,19,20,21,25)) or
                       (j==2 and op in (6,7,8,9,10,12,18,19,20,21)))
            broken = bool(anchor['errors']) and pointer and args[j] not in available
            for k,score in enumerate(fields[i][j]):
                if vocab[k]!=args[j] and (not pointer or vocab[k] in available):
                    candidates.append((score+100*broken,[29,i,j+1,vocab[k]]))
        if op in (1,2,3,5,6,7,8,9,10,11,12,16,18,20,21,24):
            available.add(args[0])
    for _,command in sorted(candidates,reverse=True)[:64]:
        if tuple(command) in seen:
            continue
        revised = edit(actions,command)
        if anchor['errors'] or not inspect_graph(revised)['errors']:
            seen.add(tuple(command))
            return revised,command
    return None


@torch.no_grad()
def generate(decoder,x,valid,public,run,interactive):
    start = synchronize()
    ctx = decoder.context(x,valid)
    candidates = []
    best = None
    seen = set()
    for k in range(BUDGET):
        if k:
            start = synchronize()
        revision = propose(decoder,ctx,best,seen) if interactive and best and best['stopped'] else None
        if revision is None:
            actions,stopped,passes = rollout(decoder,ctx,k>0)
            if interactive and best and best['stopped'] and best['actions']:
                passes += 2
        else:
            actions,command = revision
            stopped,passes = True,2
        candidate = assess(actions,stopped,passes,run,public,start)
        if revision:
            candidate.update(edit=command,parent=candidates.index(best))
        candidates.append(candidate)
        def quality(c):
            return (int(bool(c['rows'])),sum(t['ok'] for t in c['tests']),-c['unresolved']-c['open'])
        if best is None or quality(candidate)>quality(best):
            best = candidate
        if interactive and candidate['public']:
            break
    return candidates


@torch.no_grad()
def diagnostic(decoder,x,valid,actions):
    """One-step labels under aligned reference prefixes, plus privileged structure."""
    plan = torch.tensor([skeleton(actions,decoder.hierarchical)+[STOP]],device=x.device)
    ctx = decoder.context(x,valid)
    logits,z,_ = decoder.predict(ctx,shift(plan))
    op = logits.argmax(-1)
    predicted = materialize(decoder,z,op)[0]
    given = materialize(decoder,z,plan[...,0])[0]
    if decoder.hierarchical:
        # Keep future reference rows out of predicted: fill only each prefix.
        for i,row in enumerate(predicted):
            if row[0] in GROUPS:
                candidate = torch.cat([plan[:,:i],torch.tensor([[row,STOP]],device=x.device)],1)
                row[0] = decoder.finish(ctx,candidate)[0,i].argmax().item()
        oracle = decoder.finish(ctx,plan).argmax(-1)[0].tolist()
    else:
        oracle = plan[0,:,0].tolist()
    for row,code in zip(given,oracle,strict=True):
        row[0] = code
    return predicted,given


@torch.no_grad()
def text(model,tok,requests):
    results = []
    elapsed = []
    config = GenerationConfig(max_new_tokens=220,do_sample=False,num_beams=1,use_cache=True,
                              pad_token_id=tok.pad_token_id,
                              eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id)
    for batch in chunks(requests,8):
        start = synchronize()
        seqs = [tok.apply_chat_template([dict(role='system',content=CONTRACT),dict(role='user',content=q)],
                                        tokenize=True,add_generation_prompt=True) for q in batch]
        ids,valid = tensors(seqs,tok,left=True)
        generated = model.generate(input_ids=ids,attention_mask=valid.long(),generation_config=config)
        for row in generated[:,ids.size(1):].tolist():
            source = tok.decode(row,skip_special_tokens=True)
            if SENSITIVE.search(source):
                raise ValueError('review text offline before publishing')
            results.append(source)
        elapsed.extend([(synchronize()-start)/len(batch)]*len(batch))
    return results,elapsed


def main(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('RunPod BF16 CUDA required')
    model_id,revision = MODELS[args.model]
    target = str(args.local) if args.local else model_id
    opts = dict(local_files_only=True) if args.local else dict(revision=revision)
    tok = AutoTokenizer.from_pretrained(target,trust_remote_code=False,**opts)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(target,torch_dtype=torch.bfloat16,
           device_map={'':0},attn_implementation='sdpa',trust_remote_code=False,
           use_safetensors=True,**opts).eval().requires_grad_(False)
    out = args.out/f'{args.model}-{args.seed}-{args.stage}'
    out.mkdir(parents=True,exist_ok=False)
    pairs = json.loads(args.pairs.read_text())
    train = [r for r in pairs if r['split']=='train']
    evaluation = [r for r in pairs if r['split'] in ('dev','test')]
    pilot = args.stage=='pilot'
    if pilot:
        train = list(panel(train))
        assert len(train)==4
        evaluation = train
    requests = [r['request'] for r in evaluation]
    records = [dict(id=r['id']) for r in evaluation]
    metrics = dict(seed=args.seed,stage=args.stage,steps=args.steps,model=model_id,revision=revision,
                   local_override=bool(args.local),device=torch.cuda.get_device_name(),
                   train=[r['id'] for r in train],pairs_sha256=digest(args.pairs),
                   torch=torch.__version__,cuda=torch.version.cuda,contract=CONTRACT)
    before,durations = text(model,tok,requests)
    for r,answer,seconds in zip(records,before,durations,strict=True):
        r.update(before=answer,before_seconds=seconds)

    def forbidden(*args):
        raise AssertionError('unexpected text path')
    hook = model.lm_head.register_forward_pre_hook(forbidden)
    try:
        with patch.object(tok,'decode',side_effect=forbidden),patch.object(tok,'batch_decode',side_effect=forbidden), \
             patch.object(model,'generate',side_effect=forbidden):
            run = machine(args.vm)
            start = synchronize()
            features = cache(model,tok,[tok.encode(r['request'],add_special_tokens=False) for r in train+evaluation])
            states,valid = pad([b for _,b in features])
            x = F.layer_norm(states.float(),(states.size(-1),))
            metrics.update(prefill_seconds=synchronize()-start,feature_width=x.size(-1))
            n = len(train)
            models = {}
            for name in ('symbolic','hierarchy'):
                models[name],metrics[name] = fit(train,x[:n],valid[:n],out/(name+'.safetensors'),
                                                 name=='hierarchy',args)
            for name in ('symbolic','hierarchy','interactive'):
                torch.manual_seed(args.seed+1)
                decoder = models['symbolic' if name=='symbolic' else 'hierarchy']
                for i,(item,record) in enumerate(zip(evaluation,records,strict=True),start=n):
                    record[name] = generate(decoder,x[i:i+1],valid[i:i+1],item['public'],run,name=='interactive')
                print(name,'public first',sum(r[name][0]['public'] for r in records),flush=True)
                save(out/'partial.json',records)
            for name,decoder in models.items():
                for i,(item,record) in enumerate(zip(evaluation,records,strict=True),start=n):
                    pred,given = diagnostic(decoder,x[i:i+1],valid[i:i+1],item['actions'])
                    record['teacher_'+name] = pred
                    record['structure_'+name] = given
    finally:
        hook.remove()
    metrics.update(lm_head_calls_native=0,generate_calls_native=0,text_decodes_native=0)
    after,durations = text(model,tok,requests)
    for r,answer,seconds in zip(records,after,durations,strict=True):
        r.update(after=answer,after_seconds=seconds)
    metrics.update(unchanged=sum(a==b for a,b in zip(before,after,strict=True)),requests=len(records),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
    metrics['gate_pass'] = before==after and (not pilot or all(
        r[name][0]['public'] for name in models for r in records))
    save(out/'predictions.json',records)
    save(out/'metrics.json',metrics)
    (out/'partial.json').unlink()
    print('gate',metrics['gate_pass'],'unchanged',metrics['unchanged'],flush=True)
    if not metrics['gate_pass']:
        raise SystemExit('check stock preservation / pilot before scaling')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pairs',required=True,type=Path)
    p.add_argument('--vm',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--model',choices=tuple(MODELS),default='small')
    p.add_argument('--stage',choices=('pilot','full'),default='pilot')
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--local',type=Path)
    main(p.parse_args())
