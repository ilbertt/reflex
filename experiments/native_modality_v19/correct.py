"""Learn numerical edits and feedback-based choice from train-only failures."""
import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from reflex.graph import edit, lower, _ROLES
from ..native_modality_v16.study.oracle import machine
from .controls import distance, visible
from .judge import nearest, read, save
from .mutations import edits, invert

ARMS = ("learned", "feedback", "hybrid", "memory")
SEED = 19
STEPS = 400
MAX_CHOICES = 32


def candidate(actions, **metadata):
    return dict(actions=actions, stopped=True, passes=0, seconds=0., **metadata)


def executable(c):
    if not c['stopped'] or len(c['actions'])>96:
        return None
    try:
        return lower(c['actions'])
    except ValueError:
        return None


def outcomes(c, public, run):
    assert len(public)==3
    rows = executable(c)
    return visible(rows,public,run) if rows else []


def passes(tests):
    return bool(tests) and all(t['ok'] for t in tests)


def success(c, train, run):
    assert train["split"]=="train"
    rows = executable(c)
    return bool(rows) and all(list(run(rows,x,s)[:4])==want
                              for x,s,*want in train["public"]+train["hidden"])


def key(c):
    return c['stopped'], tuple(map(tuple,c['actions']))


def menu(base, cap=MAX_CHOICES):
    """Same structural edit generator as the blind search. No trial executions."""
    if not base['stopped']:
        return []
    found = {}
    for family, cmd in islice(edits(base['actions']),cap):
        a = edit(base['actions'],cmd)
        if len(a)<=96:
            c = candidate(a,command=cmd,category=family)
            found.setdefault(key(c),c)
    return list(found.values())


def norm(x):
    return math.copysign(math.log1p(abs(x))/8,x)


def one(i,n):
    return [int(i==k) for k in range(n)]


def feedback(public, tests):
    """Observed and expected signed effects plus counterexample shape."""
    assert len(public)==3 and len(tests) in (0,3)
    out = [int(bool(tests))]
    for j,(xs,s,rc,target,next_state,after) in enumerate(public):
        actual = tests[j]['observed'] if tests else [-1,0,s,xs,0]
        code,y,st,array,fuel = actual
        assert len(xs)==len(array)==len(after)
        out.extend(one(code+1,12))
        out.extend([int(code==rc),int(y==target),int(st==next_state),int(array==after),
                    int(after!=xs),int(next_state!=s),int(st!=s),int(array!=xs)])
        out.extend(map(norm,[len(xs),s,sum(xs),min(xs,default=0),max(xs,default=0),
                             target,next_state,rc,y,st,target-y,next_state-st,
                             sum(after)-sum(array),fuel]))
    return out


def graph_features(c):
    a = c['actions']
    counts = Counter(row[0] for row in a)
    return [int(c['stopped']),len(a)/96]+[counts[i]/8 for i in range(1,26)]


def encode(request,base,public,tests,proposals):
    """Never use reference labels or the mutation generator's category."""
    words = [0]*64
    for word in re.findall('[a-z0-9]+',request.lower()):
        words[hashlib.sha256(word.encode()).digest()[0]%64] = 1
    common = words + feedback(public, tests) + graph_features(base)
    a = base['actions']
    out = []
    for c in proposals:
        b = c['actions']
        cmd = c.get("command", [0,0,0])
        op,i,col = cmd[:3]
        if not op:
            i = next((k for k,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        old = a[i] if i<len(a) else [0]*6
        new = b[i] if i<len(b) else [0]*6
        features = [i/max(len(a),1),sum(x!=y for x,y in zip(a,b))/96,
                    (len(a)-len(b))/96,sum(row[0]==23 for row in a[:i])/8]
        features += one(op-26,4)+one(col,4)
        for row in (old,new):
            features += one(row[0],26)+list(map(norm,row[1:4]))
        features += one(a[i-1][0] if i else 0,26)
        features += one(a[i+1][0] if i+1<len(a) else 0,26)
        features += [int(l==r) for l,r in zip(old,new)]
        out.append(common + graph_features(c) + features)
    return out


def direct_command(a,b):
    """Training-only inverse for a single observed difference, never a continuation."""
    if a==b:
        return None
    k = next((i for i,(l,r) in enumerate(zip(a,b)) if l!=r),min(len(a),len(b)))
    if len(a)==len(b) and a[k+1:]==b[k+1:]:
        diff = [j for j in range(6) if a[k][j]!=b[k][j]]
        if len(diff)==1 and 1<=diff[0]<=3 and 1<=a[k][0]<=25 and diff[0]<=len(_ROLES[a[k][0]]):
            return [29,k,diff[0],b[k][diff[0]]]
        return [27,k,0,*b[k]]
    if len(a)==len(b)+1 and a[k+1:]==b[k:]:
        return [28,k,0]
    if len(a)+1==len(b) and a[k:]==b[k+1:]:
        return [26,k,0,*b[k]]


def training_rows(train, generated, run):
    """Generate supervised option lists. All corrections undergo full train replay."""
    assert all(t['split']=='train' for t in train)
    assert {t['id'] for t in train}==set(generated)
    rng = random.Random(SEED)
    groups = []
    records, failures = [], []
    counts = Counter()
    category_counts = Counter()

    def add(task, base, observed, proposals, source, kind, evidence):
        positives, negatives = [], []
        # Correct alternatives share a target. Wrong public survivors are negatives.
        for c in {key(x):x for x in reversed(proposals)}.values():
            (positives if success(c,task,run) else negatives).append(c)
        if not positives or not negatives:
            counts[source+'_unusable'] += 1
            return False
        options = positives+negatives
        rng.shuffle(options)
        labels = [int(p in positives) for p in options]
        groups.append((encode(task['request'],base,task['public'],observed,options),labels))
        records.append(dict(id=task['id'],origin=source,category=kind,before=base['actions'],
                            stopped=base['stopped'],observed=observed,positive=positives,
                            verified_cases=43,after=outcomes(positives[0],task['public'],run),
                            negatives=len(negatives),evidence=evidence))
        counts[source+'_groups'] += 1
        return True

    # Reuse the producer decoder's canonical numbering for training only.
    # Otherwise alpha-equivalent handles look like dozens of wrong edits.
    from .live import number
    for j,task in enumerate(train):
        t = dict(task,actions=number(task['actions'])[0])
        reference = candidate(t['actions'])
        assert success(reference,t,run)
        changes = list(islice(edits(t['actions']),24))
        rng.shuffle(changes)
        changes.sort(key=lambda p: category_counts[p[0]])
        seen = set()
        for kind, cmd in changes:
            if len(seen)>=4:
                break
            if kind in seen:
                continue
            counts['synthetic_attempts'] += 1
            bad = candidate(edit(t['actions'],cmd))
            observed = outcomes(bad,t['public'],run)
            if not observed or passes(observed):
                failures.append(dict(id=t['id'],origin='synthetic',command=cmd,category=kind,
                                     reason='no_visible_witness',observed=observed))
                continue
            inverse = invert(t['actions'],cmd)
            assert edit(bad['actions'],inverse)==t['actions']
            restored = candidate(t['actions'],command=inverse,category=kind)
            if add(t,bad,observed,[restored,*menu(bad,12)],'synthetic',kind,cmd):
                seen.add(kind)
                category_counts[kind]+=1
        raw = generated[t['id']]
        valid = [success(c,t,run) for c in raw]
        counts['real_candidates']+=len(raw)
        counts['real_initial_correct']+=sum(valid)
        attempts = 0
        for index,c in enumerate(raw):
            if valid[index]:
                continue
            observed = outcomes(c,t['public'],run)
            if passes(observed):
                failures.append(dict(id=t['id'],origin='model',index=index,
                                     reason='no_visible_witness',observed=observed))
                continue
            if attempts==0:
                add(t,c,observed,[reference,*raw],'model_regeneration','replacement',index)
            attempts+=1
            counts['model_attempts']+=1
            repair = direct_command(c['actions'],t['actions']) if c['stopped'] else None
            if repair is None and attempts>1:
                failures.append(dict(id=t['id'],origin='model',index=index,
                                     reason='bounded_search_skipped',observed=observed))
                continue
            proposals = menu(c)
            if repair:
                proposals.insert(0,candidate(edit(c['actions'],repair),command=repair,category='observed'))
            if not proposals or not add(t,c,observed,[*proposals,c],'model_edit',
                                        'one_site' if repair else 'semantic_search',index):
                failures.append(dict(id=t['id'],origin='model',index=index,
                                     reason='no_verified_repair',observed=observed,
                                     commands=[p['command'] for p in proposals]))
        if (j+1)%30==0:
            print('correction trajectories',j+1,dict(counts),flush=True)
    stats = dict(counts=dict(counts),issues=dict(category_counts),failed_attempts=len(failures))
    return groups, dict(rows=records,failures=failures,stats=stats)


def network(width):
    return nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))


def fit(groups, dest):
    if not groups:
        raise ValueError('no verified corrections')
    torch.manual_seed(SEED)
    gen = random.Random(SEED)
    x = nn.utils.rnn.pad_sequence([torch.tensor(xs,dtype=torch.float32)
                                   for xs,_ in groups],batch_first=True).cuda()
    y = nn.utils.rnn.pad_sequence([torch.tensor(ys,dtype=torch.long)
                                   for _,ys in groups],batch_first=True,padding_value=-1).cuda()
    model = network(x.size(2)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.0004)
    logs = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1,STEPS+1):
        ids = gen.sample(range(len(x)),min(16,len(x)))
        logits = model(x[ids]).squeeze(-1)
        good = y[ids].eq(1)
        normalizer = logits.masked_fill(y[ids]<0,-torch.inf).logsumexp(-1)
        positive = logits.masked_fill(~good,-torch.inf).logsumexp(-1)
        loss = (normalizer-positive).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step==1 or step%50==0:
            logs.append([step,loss.item()])
    torch.cuda.synchronize()
    duration = time.perf_counter()-start
    save_file({k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()},str(dest))
    restored = network(x.size(2))
    restored.load_state_dict(load_file(str(dest)))
    assert all(torch.equal(v.cpu(),restored.state_dict()[k]) for k,v in model.state_dict().items())
    return restored.eval().cuda(),dict(seconds=duration, width=x.size(2), steps=STEPS, seed=SEED,
        loss=logs,groups=len(groups),parameters=sum(p.numel() for p in model.parameters()),
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


@torch.no_grad()
def choose(model, request, base, public, observed, options):
    values = encode(request,base,public,observed,options)
    x = torch.tensor(values,dtype=torch.float32,device=next(model.parameters()).device)
    ranks = model(x).flatten().tolist()
    assert all(math.isfinite(x) for x in ranks)
    best = max(range(len(ranks)),key=ranks.__getitem__)
    return dict(options[best],rank_score=ranks[best],menu_size=len(ranks))


def inference(arm, model, request, seeds, training, public, run, budget=2.):
    """No ID, source, gold actions, hidden examples or simulator passed to choose."""
    assert arm in ARMS and len(public)==3 and 1<=len(seeds)<=4
    started = time.perf_counter()
    traces = []
    seen = set()
    quality = []
    menus = {}
    charged = 0.
    done = 'proposal_limit'
    attempted_passes = 0
    for i in range(4):
        t = time.perf_counter()
        if i==0:
            row = dict(seeds[0],origin='greedy')
            charged += row['seconds']
        else:
            parents = sorted(range(i),key=lambda j:(quality[j],j))
            base = parents[0]
            options = []
            rank = True
            passes_used = 0
            extra_seconds = 0.
            if arm=='feedback':
                # All three alternative model samples must already exist to rank
                # them. Charge their entire generation at the first rerank.
                if i==1:
                    passes_used = sum(c['passes'] for c in seeds[1:])
                    extra_seconds = sum(c['seconds'] for c in seeds[1:])
                options = [c for c in seeds[1:] if key(c) not in seen]
                origin = 'sample_rerank'
                base = i-1
            elif arm=='memory' and i==1:
                bank = [candidate(a) for a in nearest(request,training)]
                options = [c for c in bank if key(c) not in seen]
                origin = 'retrieval_rerank'
            else:
                rank = not (arm=='hybrid' and i>=2)
                origin = 'neural_edit' if rank else 'ordered_search'
                for base in parents:
                    if base not in menus:
                        menus[base] = menu(traces[base])
                    options = [c for c in menus[base] if key(c) not in seen]
                    if options:
                        break
            if not options:
                done = 'no_option'
                break
            if rank:
                row = choose(model,request,traces[base],public,traces[base]['public_tests'],options)
                passes_used += 1
            else:
                row = dict(options[0])
            charged += extra_seconds
            row.update(seconds=extra_seconds+time.perf_counter()-t,passes=passes_used,
                       origin=origin,parent=base)
        attempted_passes += row['passes']
        if i>0 and charged+time.perf_counter()-started>budget:
            done = 'deadline'
            break
        t = time.perf_counter()
        row['public_tests'] = checks = outcomes(row,public,run)
        row['screen_seconds'] = time.perf_counter()-t
        quality.append(distance(checks,public) if checks else (4,0))
        seen.add(key(row))
        traces.append(row)
        if passes(checks):
            done = 'public_pass'
            break
        if charged+time.perf_counter()-started>budget:
            done = 'deadline'
            break
    return dict(candidates=traces,stop_reason=done,total_passes=attempted_passes,
                elapsed=charged+time.perf_counter()-started,
                public_calls=sum(len(r['public_tests']) for r in traces))


def predictions(path):
    records = read(path)
    assert len({p['id'] for p in records})==len(records)
    return {p['id']:[{k:c[k] for k in ('actions','stopped','passes','seconds')}
                     for c in p['candidates']] for p in records}


def evaluate(pairs, generated, run, model, out):
    memory = [dict(id=t['id'],request=t['request'],actions=t['actions'])
              for t in pairs if t['split']=='train']
    tasks = [(t['id'],t['request'],t['public']) for t in pairs if t['split'] in ('dev','test')]
    assert len(tasks)==56 and set(generated)=={k for k,_,_ in tasks}
    metrics = {}
    for arm in ARMS:
        outputs = []
        for pid,request,visible_cases in tasks:
            result = inference(arm,model,request,generated[pid],memory,visible_cases,run)
            assert result['public_calls']<=12 and 1<=len(result['candidates'])<=4
            outputs.append(dict(id=pid,**result))
        metrics[arm] = dict(stops=dict(Counter(r['stop_reason'] for r in outputs)),
                            elapsed=sum(r['elapsed'] for r in outputs),
                            public_calls=sum(r['public_calls'] for r in outputs))
        save(out/(arm+'.json'),outputs)
        print(arm,metrics[arm],flush=True)
    return metrics


def main(args):
    if not torch.cuda.is_available():
        raise SystemExit('RunPod CUDA required for correction')
    out = args.out
    out.mkdir(exist_ok=False,parents=True)
    pairs = read(args.pairs)
    run = machine(args.vm)
    bank = args.models/'combined-19'
    t = time.perf_counter()
    if args.reload:
        meta = read(args.reload/'metrics.json')
        info = meta['training']
        dest = args.reload/'correction.safetensors'
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==info['sha256']
        model = network(info['width'])
        model.load_state_dict(load_file(str(dest)))
        model = model.eval().cuda()
        metrics = dict(reloaded=True,training=info)
        assert meta['pairs_sha256']==hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    else:
        train = [t for t in pairs if t['split']=='train']
        groups,record = training_rows(train,predictions(bank/'train_predictions.json'),run)
        (out/'trajectories.json').write_text(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
        metrics = dict(reloaded=False,trajectory_seconds=time.perf_counter()-t,stats=record['stats'])
        print('trajectories',metrics,flush=True)
        model,metrics['training'] = fit(groups,out/'correction.safetensors')
    counters = Counter()
    def probe(module, inputs, outputs):
        x, = inputs
        assert x.ndim==2 and outputs.shape==(len(x),1)
        counters['numerical_forward_calls']+=1
        counters['options_scored']+=len(x)
    hook = model.register_forward_hook(probe)
    try:
        metrics['evaluation'] = evaluate(pairs,predictions(bank/'predictions.json'),run,model,out)
    finally:
        hook.remove()
    metrics['inference'] = dict(counters)
    metrics['pairs_sha256'] = hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    save(out/'metrics.json',metrics)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for option in ('pairs','models','vm','out'):
        p.add_argument('--'+option,type=Path,required=True)
    p.add_argument('--reload',type=Path)
    main(p.parse_args())
