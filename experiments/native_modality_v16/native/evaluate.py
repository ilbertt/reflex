"""Boat evaluator. Numeric predictions are frozen before hidden verification."""
import argparse
import ctypes as C
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np

from .atoms import GROUPS, EXAMPLES
from ..study.infer import MODELS
from ..study.oracle import GOALS, Program, cases, machine, reference, verify

ROOT = Path(__file__).resolve().parents[1]
REQUESTS = [(g["id"], i, s) for g in GOALS for i, s in enumerate(g["prompts"])]
WIDTHS = tuple(map(len, GROUPS[:4]))
SPACE = list(product(*(range(n) for n in WIDTHS)))
EXAMPLES16 = [([2,-3,4,0],5), ([9,0,-12,7],-4), ([6,10,3,-8,2],11)]
Int = C.c_int
Ptr = C.POINTER(Int)
PP = C.POINTER(Program)


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")


def build(path):
    subprocess.run([os.environ.get("CC","cc"), "-std=c11", "-O2", "-fPIC",
                    "-shared", "-I", ROOT, ROOT/"abi/vm.c", ROOT/"native/bridge.c",
                    "-o", path], check=True)
    lib = C.CDLL(str(path))
    for fn, args, restype in (
        (lib.eval_prior, [C.c_char_p, Ptr], None),
        (lib.eval_compact, [C.c_char_p, Ptr, Ptr], None),
        (lib.eval_lower, [PP, Ptr, PP], Int),
        (lib.eval_leaf, [PP, Int], Int),
    ):
        fn.argtypes, fn.restype = args, restype
    return lib


def rows(p):
    assert 0 < p.n <= 96
    return [list(p.rows[i]) for i in range(p.n)]


def acquire(lib, execute):
    # A finite, explicit test of each helper before it can enter the library.
    helpers=(Program*3)()
    costs={"calls":0, "steps":0}
    for kind in range(3):
        assert not lib.eval_leaf(C.byref(helpers[kind]),kind)
        for x in (-46340,-3,0,1,7,46340):
            program=[[5,1,x,0],[12,2,3,1],[13,2,0,0]]+rows(helpers[kind])
            status,y,s,data,used=execute(program, [], 41)
            assert (status,y,s,data)==(0,(x,x*x,-x)[kind],41,[])
            costs["calls"]+=1
            costs["steps"]+=used
    return helpers,costs


def compile_all(lib, helpers):
    table={}
    for d in SPACE:
        p=Program()
        assert lib.eval_lower(C.byref(p),(Int*4)(*d),helpers)==0
        table[d]=rows(p)
        assert any(row[0]==12 for row in table[d])==(helpers is not None)
    return table


def prior_program(plan):
    # Preserve the old scalar projection: X=item, Y=0, KEY=1. The old
    # accumulator starts at zero and the separately supplied state is inert.
    inner,outer,x,y,gate=plan
    assert inner in range(3) and outer in range(2) and sorted((x,y))==[0,1]
    assert gate in range(3)
    if gate==2:
        return [[13,4,0,0]]
    operands=(6,8)
    return [[2,1,0,0], [5,2,1,0], [9,5,3,1], [15,5,9,0], [18,6,0,3],
            [6+inner,7,operands[x],operands[y]], [6+outer,4,4,7], [6,3,3,2],
            [14,2,0,0], [13,4,0,0]]


def lexical(text):
    # Literal matches only, one vote per known whole cue. Same vocabulary as
    # the compact readout, without convolution, embeddings or a learned bias.
    phrase = " " + " ".join(re.findall(r"[a-z0-9]+",text.lower())) + " "
    scores=[[0]*width for width in WIDTHS]
    for axis,label,cue in EXAMPLES:
        if axis<len(WIDTHS) and (" "+cue+" ") in phrase:
            scores[axis][label]+=1
    return scores


def pretrained(key, folder):
    records=json.loads((folder/"run.json").read_text())
    path=folder/"features.npy"
    assert (records["model"],records["revision"])==MODELS[key]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==records["feature_sha256"]
    prompts=json.loads((folder/"prompts.json").read_text())
    assert prompts==[r[2] for r in REQUESTS]+[e[2] for e in EXAMPLES]
    features=np.load(path,allow_pickle=False).astype(np.float64)
    assert features.ndim==2 and features.shape[0]==len(prompts)
    assert list(features.shape)==records["feature_shape"] and np.isfinite(features).all()
    assert np.allclose((features*features).sum(axis=1),1.0,atol=1e-5)
    requests=features[:len(REQUESTS)]
    atoms=features[len(REQUESTS):]
    scores=[[] for _ in REQUESTS]
    for axis,width in enumerate(WIDTHS):
        ids=[i for i,(a,_,_) in enumerate(EXAMPLES) if a==axis]
        center=atoms[ids].mean(axis=0)
        prototypes=np.stack([atoms[[i for i in ids if EXAMPLES[i][1]==j]].mean(axis=0)-center
                             for j in range(width)])
        norms=np.linalg.norm(prototypes,axis=1)
        assert (norms>0).all()
        prototypes=prototypes/norms[:,None]
        for vote,q in zip(scores,requests,strict=True):
            vector=q-center
            norm=np.linalg.norm(vector)
            assert norm>0
            cos=(prototypes*(vector/norm)).sum(axis=1)
            vote.append(np.rint(1_000_000*cos).astype(np.int64).tolist())
    batches=[b for b in records["batches"] if b["kind"]=="features"]
    assert sum(b["rows"] for b in batches)==len(prompts)
    cost=dict(model=records["model"],revision=records["revision"],
              atom_rows=len(atoms),request_rows=len(requests),feature_batches=len(batches),
              feature_tokens=sum(b["input_tokens"] for b in batches),
              feature_sha256=records["feature_sha256"])
    return scores,cost,sum(b["elapsed_ms"] for b in batches)


def rank(scores):
    def score(d):
        return sum(axis[j] for axis,j in zip(scores,d,strict=True))
    return sorted(SPACE,key=lambda d:(-score(d),d))


def predictions(lib, folder):
    methods={"v15":[],"lexical":[],"compact":[]}
    costs,timings={},{}
    for key in MODELS:
        methods[key],costs[key],timings[key]=pretrained(key,folder/key)
    for i,(_,_,request) in enumerate(REQUESTS):
        text=request.encode("utf-8")
        prior=(Int*5)()
        lib.eval_prior(text,prior)
        methods["v15"].append(tuple(prior))
        methods["lexical"].append(lexical(request))
        flat,decision=(Int*17)(),(Int*5)()
        lib.eval_compact(text,flat,decision)
        pos=0
        axes=[]
        for n in WIDTHS:
            axes.append(flat[pos:pos+n])
            pos+=n
        assert rank(axes)[0]==tuple(decision[:4])
        methods["compact"].append(axes)
    return methods,costs,timings


def examples(goal):
    # Only the byte domain needs an unsigned variant. Neither operand values
    # nor states are selected by observing the private stream.
    result=[]
    for xs,state in EXAMPLES16:
        if goal=="lines":
            xs=list(map(abs,xs))
        result.append((xs,state,reference(goal,xs,state)))
    return result


def check(execute,program,xs,state,expected):
    rc,val,after,values,cost=execute(program,xs,state)
    return (rc==0 and (val,after)==expected and values==xs),cost,rc


def choose(execute,programs,probes,limit):
    if not limit:
        return dict(rank=1,calls=0,steps=0,answers=0,admitted=1)
    pool=list(range(limit))
    calls=steps=answers=0
    for xs,state,expected in probes:
        if not pool:
            break
        answers+=1
        passed=[]
        for candidate in pool:
            match,used,_=check(execute,programs[candidate],xs,state,expected)
            calls+=1
            steps+=used
            if match:
                passed.append(candidate)
        pool=passed
    return dict(rank=pool[0]+1 if pool else None,calls=calls,steps=steps,
                answers=answers,admitted=len(pool))


def propose(execute,methods,inline,reuse):
    all_runs={}
    for key,pred in methods.items():
        runs=[]
        for (goal,wording,request),scores in zip(REQUESTS,pred,strict=True):
            if key=="v15":
                ranked=[scores]
                candidates=[prior_program(scores)]
            else:
                ranked=rank(scores)[:8]
                candidates=[inline[d] for d in ranked]
            probes=examples(goal)
            choices={"top1":choose(execute,candidates,probes,0),
                     "guarded":choose(execute,candidates,probes,1)}
            if key!="v15":
                choices["top8"]=choose(execute,candidates,probes,8)
                choices["top8_reuse"]=choose(execute,[reuse[d] for d in ranked],probes,8)
            runs.append(dict(goal=goal,wording=wording,request=request,ranked=ranked,
                             logits=None if key=="v15" else scores, choices=choices))
        all_runs[key]=runs
    return all_runs


def hidden(execute,program,tests):
    passed=steps=errors=0
    first=None
    for i,(xs,state,expected) in enumerate(tests):
        match,cost,rc=check(execute,program,xs,state,expected)
        passed+=int(match)
        errors+=int(rc!=0)
        steps+=cost
        if not match and first is None:
            first=i
    return dict(correct=passed==64,passed=passed,errors=errors,steps=steps,first_miss=first)


def audit(execute,runs,inline,reuse):
    # Offline exhaustive semantic screen only after ALL selections are frozen.
    lookup={}
    reachable={}
    for g in GOALS:
        goal=g["id"]
        tests=[(xs,state,reference(goal,xs,state)) for xs,state in cases(goal)]
        assert len(tests)==64
        assert all((xs,state) not in [(a,b) for a,b,_ in tests]
                   for xs,state,_ in examples(goal))
        reachable[goal]=[]
        for d,program in inline.items():
            detail=hidden(execute,program,tests)
            lookup[goal,d]=detail
            if detail["correct"]:
                reachable[goal].append(d)
        for key,records in runs.items():
            for record in records:
                if record["goal"]!=goal:
                    continue
                ds=record["ranked"]
                scores=([hidden(execute,prior_program(ds[0]),tests)] if key=="v15"
                        else [lookup[goal,d] for d in ds])
                record["candidates"]=scores
                for name,choice in record["choices"].items():
                    r=choice["rank"]
                    if r is None:
                        choice["status"]="abstain"
                        continue
                    assessment=scores[r-1]
                    if name=="top8_reuse":
                        assessment=hidden(execute,reuse[ds[r-1]],tests)
                        for field in ("passed","first_miss","errors"):
                            assert assessment[field]==scores[r-1][field]
                        assert r==record["choices"]["top8"]["rank"]
                    choice["selected"]=ds[r-1]
                    choice["status"]="correct" if assessment["correct"] else "wrong"
                    choice["hidden"]=assessment
    return reachable


def summarize(records,reachable):
    groups={}
    for name in records[0]["choices"]:
        choices=[r["choices"][name] for r in records]
        ok=[c["status"]=="correct" for c in choices]
        accepted=[c["status"]!="abstain" for c in choices]
        cap=8 if name.startswith("top8") else 1
        coverage=[any(t["correct"] for t in r["candidates"][:cap]) for r in records]
        attainable=[bool(reachable[r["goal"]]) for r in records]
        initial=[r["candidates"][0]["correct"] for r in records]
        groups[name]=dict(
            n=len(records),correct=sum(ok),wrong=sum(accepted)-sum(ok),
            abstain=len(records)-sum(accepted),coverage=sum(accepted)/len(records),
            precision=sum(ok)/sum(accepted) if any(accepted) else None,
            correct_by_wording=[sum(hit for hit,r in zip(ok,records) if r["wording"]==i)
                                for i in range(2)],
            candidate_coverage=sum(coverage),
            corrected=sum(hit and not was for hit,was in zip(ok,initial)),
            reachable_but_unproposed=sum(a and not b for a,b in zip(attainable,coverage))
                                      if len(records[0]["ranked"])>1 else None,
            proposed_but_missed=sum(a and not b for a,b in zip(coverage,ok)),
            probe_calls=sum(c["calls"] for c in choices),probe_steps=sum(c["steps"] for c in choices),
            answers=sum(c["answers"] for c in choices),
            hidden_checks=64*sum(accepted),hidden_steps=sum(c.get("hidden",{}).get("steps",0)
                                                          for c in choices),
            execution_errors=sum(c.get("hidden",{}).get("errors",0) for c in choices))
    return groups


def evaluate(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/"bridge.so"
        lib=build(path)
        witnesses=verify(path)
        execute=machine(path)
        library,cost=acquire(lib,execute)
        inline,reuse=compile_all(lib,None),compile_all(lib,library)
        assert len(inline)==len(reuse)==120
        start=time.perf_counter()
        methods,model_cost,feature_ms=predictions(lib,folder)
        scored=time.perf_counter()
        runs=propose(execute,methods,inline,reuse)
        frozen=time.perf_counter()
        reachable=audit(execute,runs,inline,reuse)
        end=time.perf_counter()
    grammar=dict(scans=len(SPACE),witnesses=witnesses,
                 executable_goals=sum(bool(v) for v in reachable.values()),
                 executable_requests=2*sum(bool(v) for v in reachable.values()),
                 matches={k:len(v) for k,v in reachable.items()})
    result=dict(grammar=grammar,arms={key:summarize(rows_,reachable) for key,rows_ in runs.items()},
                costs=dict(helpers=cost,models=model_cost,request_passes_per_neural_arm=len(REQUESTS)),
                timing=dict(feature_batches_ms=feature_ms,load_and_predict_ms=1000*(scored-start),
                            rank_and_choose_ms=1000*(frozen-scored),hidden_audit_ms=1000*(end-frozen)))
    detail=dict(runs=runs, semantic_matches=reachable, probes={g["id"]:examples(g["id"]) for g in GOALS},
                helpers=[rows(p) for p in library],
                programs=[dict(attributes=d,inline=inline[d],linked=reuse[d]) for d in SPACE])
    write(out/"native.json",result)
    write(out/"native-detail.json",detail)
    print("R16 grammar",grammar["executable_requests"],"of",len(REQUESTS),"requests")
    for key,arm in result["arms"].items():
        print(key, {name:(r["correct"],r["wrong"],r["abstain"]) for name,r in arm.items()})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("features",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    evaluate(args.features,args.out)
