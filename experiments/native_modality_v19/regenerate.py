"""Supplementary RunPod experiment. Regenerate entire G18 graphs after failure."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random
import re
import time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from .correct import feedback, graph_features, outcomes, passes, predictions
from .judge import read, save
from ..native_modality_v16.study.oracle import machine
from reflex.graph import _ROLES

SEED, STEPS, LIMIT = 19, 200, 96


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(request, previous, public, tests, blind):
    bag = [0]*256
    for word in re.findall('[a-z0-9]+', request.lower()):
        bag[hashlib.sha256(word.encode()).digest()[0]] = 1
    signal = feedback(public, tests)
    return bag + graph_features(previous) + ([0]*len(signal) if blind else signal)


class Regenerator(nn.Module):
    def __init__(self, width, alphabet):
        super().__init__()
        self.register_buffer('alphabet', torch.tensor(alphabet))
        self.cond = nn.Sequential(nn.Linear(width,128), nn.Tanh())
        self.action = nn.Embedding(27,128)
        self.args = nn.ModuleList(nn.Embedding(len(alphabet),128) for _ in range(3))
        self.position = nn.Embedding(LIMIT+1,128)
        self.rnn = nn.GRU(256,128,batch_first=True)
        self.readout = nn.Linear(128,26+3*len(alphabet))

    def forward(self, context, previous, offset=0, state=None):
        # Input is shifted by one numerical action. Token 26 is the start marker.
        x = self.action(previous[...,0])
        for i,layer in enumerate(self.args,1):
            x = x + layer(previous[...,i])
        x = x + self.position(torch.arange(x.size(1),device=x.device)+offset)
        h,state = self.rnn(torch.cat((x,self.cond(context)[:,None].expand_as(x)),2),state)
        y = self.readout(h)
        return y[...,:26],y[...,26:].unflatten(-1,(3,len(self.alphabet))),state


def fit(rows,train,blind,dest):
    torch.manual_seed(SEED)
    gen = random.Random(SEED)
    contexts,graphs = [],[]
    for row in rows:
        t = train[row['id']]
        assert t['split']=='train' and row['verified_cases']==43
        prev = dict(actions=row['before'],stopped=row['stopped'])
        x = features(t['request'],prev,t['public'],row['observed'],blind)
        for proposal in row['positive']:
            assert proposal['stopped'] and 0<len(proposal['actions'])<=LIMIT
            contexts.append(x)
            graphs.append(proposal['actions'])
    vocab = sorted(set(range(32)) | {v for a in graphs for r in a for v in r[1:4]})
    idx = {v:k for k,v in enumerate(vocab)}
    encoded = [torch.tensor([[r[0],*(idx[x] for x in r[1:4])] for r in a]+[[0,idx[0],idx[0],idx[0]]])
               for a in graphs]
    gold = nn.utils.rnn.pad_sequence(encoded,batch_first=True).cuda()
    mask = torch.arange(gold.size(1),device='cuda')[None,:] < torch.tensor(
        [len(a) for a in encoded],device='cuda')[:,None]
    previous = torch.zeros_like(gold)
    previous[:,0,0] = 26
    previous[:,1:] = gold[:,:-1]
    ctx = torch.tensor(contexts,dtype=torch.float32,device='cuda')
    model = Regenerator(ctx.size(1),vocab).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0004)
    logs = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1,STEPS+1):
        ids = gen.sample(range(len(ctx)),min(32,len(ctx)))
        op,fields,_ = model(ctx[ids],previous[ids])
        active = mask[ids]
        truth = gold[ids][active]
        loss = F.cross_entropy(op[active],truth[:,0])
        loss += 2*F.cross_entropy(fields[active].flatten(0,1),truth[:,1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step==1 or step%50==0:
            logs.append([step,loss.item()])
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    save_file({k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()},str(dest))
    restored = Regenerator(ctx.size(1),vocab)
    restored.load_state_dict(load_file(str(dest)))
    assert all(torch.equal(v.cpu(),restored.state_dict()[k]) for k,v in model.state_dict().items())
    return restored.eval().cuda(),dict(steps=STEPS,seed=SEED,loss=logs,seconds=elapsed,
        width=ctx.size(1),parameters=sum(p.numel() for p in model.parameters()),
        examples=len(graphs),origins=dict(Counter(r['origin'] for r in rows)),sha256=digest(dest))


def draw(logits,sample):
    if not sample:
        return logits.argmax(-1)
    score,ix = logits.topk(4,dim=-1)
    draw = torch.multinomial((score/.8).softmax(-1),1)
    return ix.gather(1,draw).squeeze(1)


@torch.no_grad()
def regenerate(model,context,sample,deadline):
    x = torch.tensor([context],dtype=torch.float32,device='cuda')
    prev = torch.tensor([[[26,0,0,0]]],device='cuda')
    state,actions = None,[]
    for i in range(LIMIT+1):
        if time.perf_counter()>=deadline:
            return dict(actions=actions,stopped=False,passes=i)
        op,fields,state = model(x,prev,i,state)
        token = draw(op[0],sample)
        args = draw(fields[0,0],sample)
        prev = torch.cat((token,args)).view(1,1,4)
        code,*values = torch.cat((token,model.alphabet[args])).tolist()
        if not code or i==LIMIT:
            return dict(actions=actions,stopped=not code,passes=i+1)
        n = len(_ROLES[code])
        actions.append([code,*values[:n],*([0]*(5-n))])


def infer(model,request,seed,public,run,blind):
    start = time.perf_counter()
    deadline = start+2.-seed['seconds']
    result = []
    done = 'proposal_limit'
    forward = 0
    for i in range(4):
        t = time.perf_counter()
        if not i:
            row = dict(seed,origin='greedy')
        else:
            signal = features(request,result[-1],public,result[-1]['public_tests'],blind)
            row = regenerate(model,signal,i>1,deadline)
            row.update(origin='blind_regen' if blind else 'feedback_regen',
                       parent=i-1,seconds=time.perf_counter()-t)
        forward += row['passes']
        if i and time.perf_counter()>=deadline:
            done = 'deadline'
            break
        t = time.perf_counter()
        row['public_tests'] = tests = outcomes(row,public,run)
        row['screen_seconds'] = time.perf_counter()-t
        result.append(row)
        if passes(tests):
            done = 'public_pass'
            break
        if time.perf_counter()>=deadline:
            done = 'deadline'
            break
    return dict(candidates=result,stop_reason=done,total_passes=forward,
                elapsed=seed['seconds']+time.perf_counter()-start,
                public_calls=sum(len(r['public_tests']) for r in result))


def main(args):
    assert torch.cuda.is_available()
    root = args.out
    rows = read(root/'trajectories.json')['rows']
    assert read(root/'metrics.json')['pairs_sha256']==digest(args.pairs)
    pairs = read(args.pairs)
    train = {r['id']:r for r in pairs if r['split']=='train'}
    tasks = [(r['id'],r['request'],r['public']) for r in pairs if r['split'] in ('dev','test')]
    greedy = predictions(args.models/'combined-19'/'predictions.json')
    assert set(greedy)=={i for i,_,_ in tasks} and len(tasks)==56
    run = machine(args.vm)
    metrics = {}
    for name in ('feedback_regen','blind_regen'):
        blind = name=='blind_regen'
        model,stats = fit(rows,train,blind,root/(name+'.safetensors'))
        counters = Counter()
        def numeric(module, inputs, outputs):
            assert inputs[0].shape==(1,stats['width']) and inputs[1].shape==(1,1,4)
            assert outputs[0].shape==(1,1,26) and outputs[1].shape[2]==3
            counters['native_calls']+=1
        hook = model.register_forward_hook(numeric)
        outputs = []
        for j,(pid,request,public) in enumerate(tasks):
            torch.manual_seed(SEED+j)
            result = infer(model,request,greedy[pid][0],public,run,blind)
            assert result['public_calls']<=12 and 1<=len(result['candidates'])<=4
            outputs.append(dict(id=pid,**result))
        hook.remove()
        save(root/(name+'.json'),outputs)
        stats.update(counters,stops=dict(Counter(r['stop_reason'] for r in outputs)),
                     elapsed=sum(r['elapsed'] for r in outputs),
                     public_calls=sum(r['public_calls'] for r in outputs))
        metrics[name] = stats
        save(root/'regeneration.json',metrics)
        print(name,stats,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('pairs','models','vm','out'):
        p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
