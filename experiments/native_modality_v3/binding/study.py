"""Train, evaluate or replay the preregistered request-scoped binding comparison."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import time

import torch
from torch.nn import functional as F
from .dataset import BASE, DIRECT, SCHEMA, generate, split_hash
from .runtime import Action, COMMIT, DECLINE, FIELD, INTEGER, Packet, RequestScope, apply, expose, read_span
from .selector import OPS, Selector, batch, load, save, vocabulary

HERE=Path(__file__).resolve().parent
V2=HERE.parents[1]/"native_modality_v2"
V1=HERE.parents[1]/"native_modality_v1"
sys.path.insert(0,str(V1))
from kernel import Op

def targets(case, inp):
    """Labels only; inference never receives case annotations."""
    words=[]
    labels=[0]*len(inp.values)
    for field,operation,value in case.changes:
        handle=next(i for i,v in enumerate(inp.values) if v.value==value)
        mention=next(i for i,(_,slot) in enumerate(inp.mentions) if slot==field)
        labels[handle]=1+mention*len(OPS)+OPS.index(operation)
        words.append((handle,(operation,FIELD+field,INTEGER+handle)))
    return labels,tuple([w for _,group in sorted(words) for w in group]+[COMMIT]) if words else (DECLINE,COMMIT)

def train(args):
    device=torch.device(args.device)
    torch.manual_seed(427)
    trainrows,validation=generate("train"),generate("validation")
    inputs=[expose(r.request,SCHEMA) for r in trainrows]
    val=[expose(r.request,SCHEMA) for r in validation]
    model=Selector(vocabulary(inputs)).to(device)
    data=batch(inputs,model.vocab,device)
    labels=torch.full(data[1].shape,-100,dtype=torch.long)
    for i,(r,item) in enumerate(zip(trainrows,inputs)):
        pointers,_=targets(r,item)
        labels[i,:len(pointers)]=torch.tensor(pointers)
    labels=labels.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=.01)
    generator=torch.Generator().manual_seed(427)
    log=[]
    best=(-1,float("-inf"))
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats()
    for step in range(1,601):
        ids=torch.randint(len(inputs),(64,),generator=generator).to(device)
        scores=model(*(part.index_select(0,ids) for part in data))
        loss=F.cross_entropy(scores.flatten(0,1),labels.index_select(0,ids).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (100,250,450,600):
            model.eval()
            outputs=model.infer(val)
            correct=sum(words==targets(row,inp)[1] for row,inp,words in zip(validation,val,outputs))
            log.append(dict(step=step,training_loss=loss.item(),validation_correct=correct,
                            validation_n=len(val),elapsed_s=time.monotonic()-start))
            print(log[-1],flush=True)
            rank=(correct,-step)
            if rank>best:
                best=rank;save(model,args.out/"binder.safetensors")
            model.train()
    elapsed=time.monotonic()-start
    result=dict(seed=427,train_rows=len(inputs),validation_rows=len(val),steps=600,batch_size=64,
                train_sha256=split_hash(trainrows),validation_sha256=split_hash(validation),
                selected_step=-best[1],trainable_parameters=sum(p.numel() for p in model.parameters()),
                device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                training_s=elapsed,examples_per_s=600*64/elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
                torch=str(torch.__version__),validation=log,model_sha256=file_sha(args.out/"binder.safetensors"))
    (args.out/"training.json").write_text(json.dumps(result,indent=2)+"\n")

def file_sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def initial_image(case):
    buf=bytearray(bytes(range(64)))
    for f,v in zip(SCHEMA,case.initial):
        buf[f.offset:f.offset+f.width]=f.pack(v)
    return bytes(buf)

def expected_image(case):
    before=initial_image(case)
    out=bytearray(before)
    # Independent reference semantics from case specifications, not emitted IDs.
    for index,op,operand in case.changes:
        field=SCHEMA[index]
        prior=int.from_bytes(before[field.offset:field.offset+field.width],"little",signed=field.signed)
        result={int(Action.SET):operand,int(Action.ADD):prior+operand,int(Action.SUB):prior-operand}[op]
        out[field.offset:field.offset+field.width]=result.to_bytes(field.width,"little",signed=field.signed)
    return bytes(out)

def reset(session,case):
    rev=session.request(Op.OBSERVE).version
    return session.request(Op.WRITE,struct.pack("<HI",1,0)+initial_image(case),rev).version

def evaluate_one(session,case,arm,generator,record=None):
    from edit_control import apply_words
    version=reset(session,case)
    # Shuffle the catalog without moving objects in memory. Pointer IDs depend on request scope.
    order=list(range(len(SCHEMA)))
    random.Random(case.id+"/fields").shuffle(order)
    fields=tuple(SCHEMA[j] for j in order)
    start=time.perf_counter()
    scope=RequestScope(session,case.request,fields)
    grounded_s=time.perf_counter()-start
    if record is None:
        start=time.perf_counter()
        if arm=="pointer":
            packet=generator.generate(scope)
            numeric_ids=list(packet.words)
            stop="commit";passes=1
        else:
            raise RuntimeError("baseline generations must be supplied")
        generation_s=time.perf_counter()-start
    else:
        numeric_ids=record["ids"];stop=record["stop_reason"];passes=record["passes"]
        generation_s=record["generation_s"]
    start=time.perf_counter()
    if arm=="pointer":
        receipt=apply(session,scope,Packet(scope.nonce,tuple(numeric_ids)))
        dests=[];handles=[];operations=[]
        if numeric_ids!=[DECLINE,COMMIT]:
            for op,slot,handle in zip(numeric_ids[0:-1:3],numeric_ids[1:-1:3],numeric_ids[2:-1:3]):
                dests.append(order[slot-FIELD] if 0<=slot-FIELD<len(order) else -1)
                handles.append(handle-INTEGER)
                operations.append(op)
    else:
        receipt=apply_words(session,numeric_ids,version) if stop=="commit" else dict(ok=False,applied=False,status="refused")
        action=receipt.get("decoded",{})
        dests=[next((i for i,f in enumerate(SCHEMA) if f.offset==action.get("offset")),-1)] if action.get("operation")=="write" else []
        operations=[int(Action.SET)] if dests else []
        handles=None
    apply_s=time.perf_counter()-start
    now=session.request(Op.OBSERVE).version
    image=read_span(session,0,64,now)
    exact=(receipt["ok"] and image==expected_image(case) and
           (receipt["applied"] and now==version+1 if case.changes else receipt["status"]=="declined" and now==version))
    wanted=sorted((f,op,v) for f,op,v in case.changes)
    selected=sorted(zip(dests,operations))
    correct_handles=None
    if handles is not None and wanted:
        correct_handles=sorted(h for h in handles)==sorted(next(i for i,obj in enumerate(scope.values) if obj.value==value) for _,_,value in wanted)
    return dict(id=case.id,cohort=case.cohort,request=case.request,arm=arm,ids=numeric_ids,
                stop_reason=stop,passes=passes,schema_order=order,typed_values=[v.value for v in scope.values],
                expected=[list(c) for c in case.changes],receipt=receipt,exact=bool(exact),unchanged=image==initial_image(case),
                destination_correct=sorted(dests)==sorted(x[0] for x in wanted),
                operation_destination_correct=selected==[(x[0],x[1]) for x in wanted],handle_correct=correct_handles,
                state_sha256=hashlib.sha256(image).hexdigest(),input_observation_s=grounded_s,generation_s=generation_s,dispatch_s=apply_s)

def summarize(records):
    import statistics
    stats={}
    for cohort in ["all","unambiguous_direct",*sorted({r["cohort"] for r in records})]:
        rows=[r for r in records if cohort=="all" or r["cohort"]==cohort or
              (cohort=="unambiguous_direct" and r["cohort"] in DIRECT)]
        dest=[r for r in rows if r["expected"]]
        handles=[r for r in rows if r["handle_correct"] is not None]
        stats[cohort]=dict(n=len(rows),exact=sum(r["exact"] for r in rows),
                           destination_n=len(dest),destination_correct=sum(r["destination_correct"] for r in dest),
                           handle_n=len(handles),handle_correct=sum(r["handle_correct"] for r in handles),
                           no_mutation=sum(r["unchanged"] for r in rows),forward_passes=sum(r["passes"] for r in rows),
                           median_generation_s=statistics.median(r["generation_s"] for r in rows),
                           median_dispatch_s=statistics.median(r["dispatch_s"] for r in rows))
    return stats

def evaluation(args):
    from edit_control import Fixture, PREFIX
    cases=generate("test")
    args.out.mkdir(parents=True,exist_ok=False)
    reports={}
    with tempfile.TemporaryDirectory() as d:
        for arm in (("pointer",) if args.pointer_only else ("pointer","v1_direct")):
            session=Fixture(Path(d)/(arm+".sqlite"))
            if arm=="pointer":
                generator=load(args.model,args.device)
                raw=[None]*len(cases)
            else:
                from modeling import load_for_inference
                sys.path.insert(0,str(V2/"evaluation"))
                from run import numeric_guard
                adapter=V1/"adapters/edit.safetensors"
                generator=load_for_inference(args.backbone,adapter,"native")
                raw=[]
                with numeric_guard(generator):
                    for i in range(0,len(cases),12):
                        raw.extend(generator.generate([PREFIX+r.request for r in cases[i:i+12]],24,constrained=False))
            rec=[evaluate_one(session,r,arm,generator,event) for r,event in zip(cases,raw,strict=True)]
            with (args.out/(arm+".jsonl")).open("w") as f:
                for r in rec:f.write(json.dumps(r,separators=(",",":"))+"\n")
            reports[arm]=summarize(rec)
            print(arm,reports[arm]["unambiguous_direct"],flush=True)
            del generator
    (args.out/"metrics.json").write_text(json.dumps(dict(test_sha256=split_hash(cases),model_sha256=file_sha(args.model),arms=reports),indent=2)+"\n")

def replay(args):
    from edit_control import Fixture
    cases=generate("test")
    summary=json.loads((args.records/"metrics.json").read_text())
    if summary["test_sha256"]!=split_hash(cases):raise ValueError("test cohort changed")
    with tempfile.TemporaryDirectory() as d:
        for arm in summary["arms"]:
            records=[json.loads(line) for line in (args.records/(arm+".jsonl")).read_text().splitlines()]
            session=Fixture(Path(d)/(arm+".sqlite"))
            for case,r in zip(cases,records,strict=True):
                fresh=evaluate_one(session,case,arm,None,r)
                for key in ("id","exact","state_sha256","destination_correct","handle_correct","operation_destination_correct","receipt"):
                    if r[key]!=fresh[key]:raise ValueError(f"{r['id']}: {key} mismatch")
            if summarize(records)!=summary["arms"][arm]:raise ValueError("aggregation mismatch")
    print("Replayed",len(cases)*len(summary["arms"]),"typed and legacy transactions")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    t=sub.add_parser("train")
    t.add_argument("--out",type=Path,required=True); t.add_argument("--device",default="cuda")
    e=sub.add_parser("evaluate")
    e.add_argument("--model",type=Path,required=True);e.add_argument("--out",type=Path,required=True)
    e.add_argument("--device",default="cuda");e.add_argument("--backbone",default="/tmp/reflex-v1/qwen")
    e.add_argument("--pointer-only",action="store_true")
    r=sub.add_parser("replay");r.add_argument("--records",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.mode=="train":train(args)
    elif args.mode=="evaluate":evaluation(args)
    else:replay(args)
