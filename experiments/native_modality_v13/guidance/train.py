"""Fit three fixed numeric rankers using historical guest actions and independently scored outcomes."""
import argparse
import ctypes
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from experiments.native_modality_v10.bench.panel import cases as cases10
from experiments.native_modality_v11.bench.panel import cases as cases11
from experiments.native_modality_v12.study.cohorts import all_cases as cases12

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
I = ctypes.c_int
F = ctypes.c_float

def read(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)

def structure(rows):
    nodes = []
    for op, a, b, c in rows:
        args = [] if op <= 5 else [nodes[j] for j in ([a,b,c] if op==11 else [b,c] if op==12 else [a,b])]
        if op in (6,8,10):
            args.sort()
        nodes.append('L' if op <= 5 else str(op)+'('+','.join(args)+')')
    return nodes[-1]

def examples(base):
    e10,e11,e12 = [base/f'native_modality_v{version}'/'.runs/evidence' for version in (10,11,12)]
    meta = {r['id']:r for r in cases10()}
    for record in read(e10/'final-panel/records.json.gz'):
        c=meta[record['id']]
        if c['rows'] and record['program']:
            yield 10,c,record['program'],None,[],float(record['verdict']['exact'])
    meta = {r['id']:r for r in cases11()}
    for record in read(e11/'study/comparisons.json.gz'):
        c=meta[record['id']]
        if not c['rows']:continue
        for name,arm in record['arms'].items():
            if name.startswith('text') or not arm.get('rows'):continue
            yield 11,c,arm['rows'],None,[],float(arm['exact'])
    meta={r['id']:r for r in cases12()}
    for file in sorted((e12/'study').glob('[0-6]/*.gz')):
        record=read(file)
        c=meta[record['id']]
        if not c['rows']:continue
        origins={}; feedback=[]; queries=record['tx']['questions']
        for event in record['serial']:
            line=event['line']
            if event['direction']=='human':
                if line.startswith('/answer ') and len(feedback)<len(queries):
                    q=queries[len(feedback)]
                    if q['answer'] is not None:feedback.append(q['probe']+q['answer'])
                continue
            if line.startswith('ORIGIN '):
                fields=list(map(int,line.split()[1:]));origins[fields[0]]=fields[3:]
            if not line.startswith('CANDIDATE '):continue
            _,idx,src,rank,n=line.split()
            entry=record['tx']['candidates'].get(idx)
            score=record['candidate_scores'].get(idx)
            if not entry or not score:continue
            error=sum(score['errors'].values())
            utility=float(score['exact'])+0.5*(1-error/max(1,score['test_count']))
            yield 12,c,entry['rows'],origins.get(int(idx)),list(feedback),utility

def dataset(base,library,topology_screen=None):
    rows=[]; seen=set(); sources=Counter(); groups={}
    blocked=set(json.loads((HERE/'blocked-rows.json').read_text())); removed=Counter()
    inventory=defaultdict(set)
    def digest(rows):
        return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    extract=ctypes.CDLL(str(library)).v13_features
    extract.argtypes=[ctypes.c_char_p,*([ctypes.POINTER(I)]*3),I,I,ctypes.POINTER(F)]
    for version,case,graph,origin,feedback,y in examples(base):
        if not graph or len(graph)>16:continue
        target=digest(case['rows']); candidate=digest(graph)
        if target in blocked or candidate in blocked:
            removed[version]+=1;continue
        group=structure(case['rows'])
        if topology_screen:
            candidate_group=structure(graph)
            if topology_screen.rejected(version,group,candidate_group):continue
        key=(case['prompt'],str(graph),str(origin),str(feedback),y)
        if key in seen:continue
        seen.add(key); sources[version]+=1
        part='dev' if dev_group(group) else 'train'
        if topology_screen:topology_screen.retain(part,group,candidate_group)
        inventory[part+'_graph'].add(candidate); inventory[part+'_target'].add(target)
        g=(I*65)(len(graph),*[v for row in graph for v in row])
        feat=(F*122)()
        extract(case['prompt'].encode(),g,(I*7)(*origin) if origin else None,
                (I*24)(*[v for row in feedback for v in row]),len(feedback),0,feat)
        rows.append((np.array(feat),y,group,case['prompt']));groups.setdefault(group,[]).append(case['group'])
    assert not any(blocked & hashes for hashes in inventory.values())
    return rows,dict(sources),{k:sorted(set(v)) for k,v in groups.items()},dict(removed),{k:sorted(v) for k,v in inventory.items()}

def dev_group(group):
    return int.from_bytes(hashlib.sha256(group.encode()).digest(),'big')%4==0

def train(seed,X,Y,groups,split):
    rng=np.random.default_rng(seed)
    W=rng.normal(0,.1,(122,24)).astype('f');b=np.zeros(24,'f')
    w=rng.normal(0,.15,24).astype('f');d=np.zeros(1,'f')
    params=[W,b,w,d];m=[np.zeros_like(p) for p in params];v=[p.copy() for p in m];step=0
    ix=np.nonzero(~split)[0];buckets=defaultdict(list)
    for i in np.flatnonzero(split):buckets[groups[i]].append(i)
    for _ in range(80):
        idx=rng.permutation(ix)
        for start in range(0,len(ix),128):
            ids=idx[start:start+128];x=X[ids];a=np.maximum(x@W+b,0);dy=(a@w+d-Y[ids])*(2/len(ids))
            dh=dy[:,None]*w*(a>0)
            grads=[x.T@dh,dh.sum(0),a.T@dy,dy.sum(keepdims=True)]
            step+=1
            for p,g,mm,vv in zip(params,grads,m,v,strict=True):
                mm*=.9;mm+=.1*g;vv*=.999;vv+=.001*g*g
                p-=.001*(mm/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1.e-8)
    pred=np.maximum(X@W+b,0)@w+d
    pairwise=[]
    for ids in buckets.values():
        u=Y[ids];s=pred[ids];mask=u[:,None]>u
        if mask.any():
            pairwise.append(((s[:,None]>s)[mask]+.5*(s[:,None]==s)[mask]).mean())
    return float(np.mean(pairwise)),[W.T,b,w,d]

def array(value):
    if np.ndim(value)==0:return float(value).hex()+'f'
    return '{'+','.join(array(a) for a in value)+'}'

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--historical',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--blocked-topologies',type=Path,help='Supplemental coarse exclusion for both targets and candidate actions')
    args=parser.parse_args()
    screen=None
    if args.blocked_topologies:
        from .strict.screen import TopologyScreen
        if args.out.resolve()==HERE:parser.error('choose a separate --out directory for the supplemental fit')
        screen=TopologyScreen(args.blocked_topologies)
    args.out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as work:
        lib=Path(work)/'features.so'
        subprocess.run(['clang','-fPIC',*(['-dynamiclib','-fuse-ld=lld'] if sys.platform=='darwin' else ['-shared']),'-O2','-DREFLEX13_FEATURES_ONLY',
                        '-I',EXP/'native_modality_v10/machine','-I',EXP/'native_modality_v11',
                        '-I',EXP/'native_modality_v12/discovery',HERE/'policy.c','-o',lib],check=True)
        data,versions,families,removed,inventory=dataset(args.historical,lib,screen)
    X,Y,struct,requests=zip(*data,strict=True);X=np.stack(X);Y=np.array(Y,'f')
    dev=np.array([dev_group(key) for key in struct]);assert dev.any() and (~dev).any()
    scores={};runs={}
    for seed in [13,37,73]:
        scores[seed],runs[seed]=train(seed,X,Y,requests,dev);print(seed,scores[seed],flush=True)
    if not all(np.isfinite(v) for v in scores.values()):raise ValueError('no comparable structural development pairs')
    seed=max(scores,key=scores.get);arrays=runs[seed];out=args.out/'weights.h'
    out.write_text('/* Generated by train.py from pre-v13 measured trajectories. */\n'+
                   '\n'.join('static const float '+name+'='+array(val)+';' for name,val in zip(
                   ['guide_w1[24][122]','guide_b1[24]','guide_w2[24]','guide_b2'],[*arrays[:3],arrays[3][0]],strict=True))+'\n')
    metrics=dict(seeds=scores,selected=seed,epochs=80,features=122,hidden=24,rows=versions,
                 filtered_historical_rows=removed,blocked_overlap=0,train=int(sum(~dev)),dev=int(sum(dev)),exact_or_perfect_train=int(sum(Y[~dev]>=1)),
                 train_structures={k:v for k,v in families.items() if not dev_group(k)},
                 dev_structures={k:v for k,v in families.items() if dev_group(k)},
                 weights_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    (args.out/'row-digests.json').write_text(json.dumps(inventory,indent=2,sort_keys=True)+'\n')
    if screen:(args.out/'topology-report.json').write_text(json.dumps(screen.report(),indent=2,sort_keys=True)+'\n')
    (args.out/'training.json').write_text(json.dumps(metrics,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':main()
