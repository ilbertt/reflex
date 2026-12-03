"""Fit edit readouts, test paired prior states, archive outcomes and replay."""
import argparse
from contextlib import ExitStack
from unittest.mock import patch
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import save_file
from experiments.native_modality_v7.guest import Guest, build
from experiments.native_modality_v7.learning.model import Emitter, hidden, language, observed_numbers, read_base
from experiments.native_modality_v7.learning.study import reference, probes
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from . import corpus
from .model import Editor, END, SET_CONST, START, materialize, node_features

SEEDS = (42,91,137)


def store(path,value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw,mtime=0) if path.suffix==".gz" else raw+b"\n")


def restore(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def initial(row,leg):
    law=corpus.priors(row)[leg]
    ordinal=int(row["id"].split("-")[1])
    packets,ids=corpus.install_packets(law,None if leg==0 else 1024*row["mask"]+ordinal)
    device,replies=LifecycleDevice().transaction(packets)
    assert device and all(r[0]==0 for r in replies)
    return law,packets,ids,device


def ridge(x,y,dual=False):
    if dual:
        m=x@x.T
        m.flat[::len(m)+1]+=.04
        return x.T @ np.linalg.solve(m,y)
    m=x.T@x
    m.flat[::len(m)+1]+=.04
    return np.linalg.solve(m,x.T@y)


def fit(out,models):
    training=corpus.records(True)
    store(out/"corpus.json.gz",dict(train=training,test=corpus.records(False)))
    base=read_base(models/"typed-42")
    sentence=np.stack([language(r["prompt"],1,base) for r in training])
    presence=np.asarray([[bool(r["mask"] & 1<<k) for k in range(3)] for r in training],np.float32)
    class_targets=np.eye(3,dtype=np.float32)[[r["values"][0]-1 for r in training]]
    literals=[]
    wanted=[]
    graph=[]
    locations=[]
    for r in training:
        for value,vector in observed_numbers(r["prompt"]):
            literals.append(vector)
            wanted.append([float(bool(r["mask"]&1<<i) and r["values"][i]==value) for i in (1,2)])
        for leg in (0,1):
            _,_,ids,dev=initial(r,leg)
            handles,features=node_features(dev.program)
            graph.extend(features)
            locations.extend([[float(h==addr) for addr in ids] for h in handles])
    g_head=ridge(np.array(graph),np.asarray(locations,np.float32))
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        projection=rng.standard_normal((sentence.shape[1],256),dtype=np.float32)
        feature=hidden(sentence,projection)
        role_head=ridge(feature,presence,True)
        preferred=presence[:,0]>0
        class_head=ridge(feature[preferred],class_targets[preferred],True)
        literal_proj=rng.standard_normal((len(literals[0]),192),dtype=np.float32)/2
        l=np.maximum(0.,np.stack(literals)@literal_proj)
        l_head=ridge(np.c_[l,np.ones(len(l),np.float32)],np.asarray(wanted,np.float32))
        path=out/f"editor-{seed}"
        path.mkdir(exist_ok=True)
        weights=dict(**base,projection=projection,intent=np.c_[role_head,class_head],
                     literal_proj=literal_proj,literal=l_head,nodes=g_head)
        save_file({k:np.ascontiguousarray(v) for k,v in weights.items()},str(path/"editor.safetensors"))


def result(row,leg,method,model):
    law,prior,roles,current=initial(row,leg)
    gold=corpus.wanted(row,law)
    oracle=[[START,1],*[[SET_CONST,int(handle),row["values"][r]] for r,handle in enumerate(roles)
                        if row["mask"] & 1<<r],[END]]
    if method=="editor":
        emitted=model(row["prompt"],current)
        transaction=materialize(current,emitted)
    else:
        transaction,_=model(row["prompt"],current.program.revision,current.catalog())
        emitted=None
    candidate,receipts=current.transaction(transaction)
    evaluated=candidate or current
    expected,_=current.transaction(materialize(current,oracle))
    assert expected
    preserved=bool(candidate and candidate.program.nodes==expected.program.nodes
                   and candidate.program.events==expected.program.events
                   and candidate.program.returns==expected.program.returns)
    selected={h for _,h,_ in oracle[1:-1]}
    untouched=bool(candidate and len(candidate.program.nodes)==len(current.program.nodes)
                   and candidate.program.events==current.program.events
                   and candidate.program.returns==current.program.returns
                   and all(x==y for i,(x,y) in enumerate(zip(candidate.program.nodes,current.program.nodes),1)
                           if i not in selected))
    first=None
    count=0
    for obs in probes(gold):
        wanted=reference(gold,obs)
        assert expected.decide(obs)==wanted
        got=evaluated.decide(obs)
        count+=1
        if first is None and got!=wanted:
            first=dict(fields=obs,wanted=wanted,observed=got)
    return dict(id=row["id"],wording=row["wording"],leg=leg,prompt=row["prompt"],prior=prior,
                prior_law=asdict(law),expected_law=asdict(gold),oracle_edits=oracle,
                emitted=emitted,transaction=transaction,receipts=receipts,
                valid=candidate is not None,exact=bool(candidate and first is None),
                exact_graph=preserved,untouched=untouched,
                structural_hits=(sum(x==y for x,y in zip(model.addresses(current.program),roles,strict=True))
                                 if method=="editor" else None),
                addressed=(set(p[1] for p in (emitted or [])[1:-1])==selected if method=="editor" else None),
                decisions_checked=count,first_error=first)


def summary(rows):
    pairs={}
    for r in rows:
        pairs.setdefault(r["id"],[]).append(r)
    return dict(requests=len(pairs),pairs_exact=sum(len(v)==2 and all(r["exact"] for r in v) for v in pairs.values()),
                individual=len(rows),valid=sum(r["valid"] for r in rows),exact=sum(r["exact"] for r in rows),
                untouched=sum(r["untouched"] for r in rows),exact_graph=sum(r["exact_graph"] for r in rows),
                selected_handles=sum(r["addressed"] is True for r in rows) if rows[0]["addressed"] is not None else None,
                structural_hits=sum(r["structural_hits"] for r in rows) if rows[0]["addressed"] is not None else None,
                decisions_checked=sum(r["decisions_checked"] for r in rows))


def guest_test(out,image):
    # First supported all-role request, reversed node order, fixed seed.
    row=next(r for r in corpus.records(False) if r["id"]=="7-0")
    law,prior,_,mirror=initial(row,1)
    oracle=corpus.wanted(row,law)
    model=Editor(out/"editor-42")
    with Guest(image,abi=7) as g:
        receipt=[g.step(p) for p in prior]
        assert all(r[0]==0 for r in receipt)
        def forbidden(*args,**kwargs):
            raise AssertionError("offline labels, textual codec, or a subprocess entered the edit path")
        with ExitStack() as guard:
            for name in ("json.dumps","json.loads","subprocess.Popen",
                         "experiments.native_modality_v7.learning.corpus.teacher",
                         "experiments.native_modality_v7.edits.corpus.teacher",
                         "experiments.native_modality_v7.edits.corpus.install_packets",
                         "experiments.native_modality_v7.edits.corpus.wanted"):
                guard.enter_context(patch(name,forbidden))
            edits=model(row["prompt"],mirror)
            packets=materialize(mirror,edits)
            observed=[g.step(p) for p in packets]
        for invalid in ([[START,0],[SET_CONST,1,1],[END]], [[START,1],[SET_CONST,999,1],[END]],
                        [[START,1],[SET_CONST,5,70000],[END]], [[START,1],[SET_CONST,5,1],[SET_CONST,5,2],[END]]):
            assert materialize(mirror,invalid)==[]

        changed,expected_receipts=mirror.transaction(packets)
        assert observed==expected_receipts
        dev=changed or mirror
        probes_=[]
        for kind in (1,2,3):
            for event in (1,2,4,7):
                for age in (0,oracle.batch,oracle.deadline):
                    f=(kind,1,1,0,0,0,age,0,event,0,2)
                    actual=g.decide(f)
                    assert actual==dev.decide(f)
                    probes_.append(dict(fields=f,actual=actual,target=reference(oracle,f)))
        return dict(provenance="fresh numerical edit on offline-initialized graph; controller mirrors acknowledged state",
                    prompt=row["prompt"],initial=prior,initial_receipts=receipt,edits=edits,transaction=packets,
                    edit_receipts=observed,probes=probes_,correct=sum(p["actual"]==p["target"] for p in probes_),
                    revision=g.step([6])[-1],live=g.inspect())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","evaluate","replay"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--image",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.stage=="fit":
        fit(args.out,args.models)
        return
    corpus_copy=restore(args.out/"corpus.json.gz")
    assert corpus_copy==json.loads(json.dumps(dict(train=corpus.records(True),test=corpus.records(False))))
    stats={}
    for seed in SEEDS:
        for method,model in [("editor",Editor(args.out/f"editor-{seed}")),
                             ("whole",Emitter(args.models/f"typed-{seed}"))]:
            rows=[result(r,leg,method,model) for r in corpus_copy["test"] for leg in (0,1)]
            key=f"{method}-{seed}"
            stats[key]={part:summary(group) for part,group in [
                ("all",rows),("supported",[r for r in rows if r["wording"]=="supported"]),
                ("independent",[r for r in rows if r["wording"]=="independent"])]}
            stats[key]["canonical_prior_exact"]=sum(r["exact"] and r["leg"]==0 for r in rows)
            stats[key]["permuted_prior_exact"]=sum(r["exact"] and r["leg"]==1 for r in rows)
            target=args.out/f"{key}.json.gz"
            if args.stage=="evaluate":
                store(target,rows)
            else:
                assert restore(target)==json.loads(json.dumps(rows)),key
            print(key,stats[key]["all"],flush=True)
    with tempfile.TemporaryDirectory() as d:
        q=guest_test(args.out,args.image or build(d))
    stats["guest"]=dict(n=len(q["probes"]),correct=q["correct"],revision=q["revision"])
    if args.stage=="evaluate":
        store(args.out/"guest.json.gz",q)
        store(args.out/"summary.json",stats)
    else:
        assert stats==restore(args.out/"summary.json")
        old=restore(args.out/"guest.json.gz")
        for r in (old,q):
            r.pop("live") # IRQ counts vary with UART timing.
        assert old==json.loads(json.dumps(q))
    print("QEMU",stats["guest"])


if __name__=="__main__":
    main()
