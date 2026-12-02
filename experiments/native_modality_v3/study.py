"""Freeze the shared corpus and evaluate native and assembly responses on identical cases."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

V3=Path(__file__).resolve().parent
V2=V3.parent/"native_modality_v2"
V1=V3.parent/"native_modality_v1"
sys.path.insert(0,str(V2))
from evaluation.run import construct, forward_counter, numeric_guard, wilson
# V1 also has a corpus.py module. Load the v3 verifier by its qualified package.
sys.path.insert(0,str(V3.parent))

def rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def freeze(a):
    old=rows(V2/"data/verified.jsonl")
    inherited=[dict(r,cohort="v2_training") for r in old if r["split"]=="train"]
    new=rows(a.new)+rows(a.workbench)
    combined=inherited+new
    ids=set()
    partitions=defaultdict(set)
    protected={row[key] for row in old for key in ("code_sha256","prompt")}
    for row in combined:
        for key in ("id","prompt","native","assembly","family","split","cohort","template_group","code_sha256"):
            if not row.get(key):raise ValueError(f"{row.get('id')} missing {key}")
        if row["id"] in ids: raise ValueError(f"duplicate id {row['id']}")
        ids.add(row["id"])
        for key in ("code_sha256","prompt","template_group"):
            partitions[(key,row[key])].add(row["split"])
    if any(len(s)>1 for s in partitions.values()):raise ValueError("cross-split program, prompt or template collision")
    if any(r["code_sha256"] in protected or r["prompt"] in protected for r in new if r["split"]!="train"):
        raise ValueError("fresh development/test row collides with v2")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w") as f:
        for r in combined:print(json.dumps(r,separators=(",",":")),file=f)
    design=dict(corpus_sha256=digest(a.out),inputs={p.name:digest(p) for p in (a.new,a.workbench)},
                splits=dict(Counter(r["split"] for r in combined)),
                cohorts={s:dict(Counter(r["cohort"] for r in combined if r["split"]==s)) for s in ("train","validation","test")},
                rows=[{k:r[k] for k in ("id","split","cohort","template_group","code_sha256")} for r in combined])
    if a.check:
        if json.loads(a.manifest.read_text())!=design:raise ValueError("frozen corpus changed")
    else:write(a.manifest,design)
    print(design["splits"],design["corpus_sha256"])

def judge(row, emission, arm):
    if row["id"].startswith("wb."):
        from native_modality_v3.workbench.bench import verify
    else:
        from native_modality_v3.corpus.bench import verify
    start=time.perf_counter_ns()
    try:
        code,stats,ns=construct(emission,arm)
    except (ValueError, KeyError, IndexError,UnicodeError) as e:
        return dict(linked=False, passed=False, linking_ns=time.perf_counter_ns()-start,
                    execution_ns=0,frames=0,error=str(e),category="invalid_program")
    started=time.perf_counter_ns()
    result=verify(row,code,hidden=True)
    good=result.get("functional_pass",result.get("functional"))
    if not isinstance(good,bool):raise ValueError("verifier must return boolean functionality")
    complete=emission["stop_reason"]==("commit" if arm=="native" else "eos")
    passed=bool(good and complete)
    return dict(linked=True,passed=passed,linking_ns=ns,execution_ns=time.perf_counter_ns()-started,
                frames=result.get("frames",0),error=result.get("error"),category="pass" if passed else
                "incomplete" if not complete else "wrong_behavior_or_fault",code_sha256=hashlib.sha256(code).hexdigest(),
                code_bytes=len(code),link=stats)

def summarize(records):
    def group(rs):
        return dict(tasks=len(rs),passed=sum(r["passed"] for r in rs),linked=sum(r["linked"] for r in rs),
                    mean_ids=statistics.mean(len(r["ids"]) for r in rs),
                    mean_active_forwards=statistics.mean(r["passes"] for r in rs),
                    transformer_calls=sum(r["batch_forwards"] for r in rs if r["batch_index"]==0),
                    median_generation_s=statistics.median(r["generation_s"] for r in rs),
                    median_construction_ms=statistics.median(r["linking_ns"]/1e6 for r in rs if r["linked"]) if any(r["linked"] for r in rs) else None,
                    median_execution_ms=statistics.median(r["execution_ns"]/1e6 for r in rs if r["linked"]) if any(r["linked"] for r in rs) else None,
                    median_prompt_to_executable_s=statistics.median(r["prompt_to_executable_s"] for r in rs if r["linked"]) if any(r["linked"] for r in rs) else None)
    all_stats=group(records)
    return dict(overall=all_stats,cohorts={c:{k:v for k,v in group([r for r in records if r["cohort"]==c]).items()
                                             if k!="transformer_calls"} for c in sorted({r["cohort"] for r in records})})

def evaluate(a):
    from modeling import load_for_inference
    corpus=rows(a.corpus)
    suite=sorted((r for r in corpus if r["split"]==a.split),key=lambda r:(r["cohort"],r["id"]))
    if a.limit:
        # Fixed singleton panel takes one request per cohort before taking a second.
        queues=defaultdict(list)
        for r in suite:queues[r["cohort"]].append(r)
        suite=[q[i] for i in range(max(map(len,queues.values()))) for q in queues.values() if len(q)>i][:a.limit]
    engine=load_for_inference(a.backbone,a.adapter,a.arm)
    all_rows=[]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as log, (numeric_guard(engine) if a.arm=="native" else nullcontext([])) as blocked:
        for start in range(0,len(suite),a.batch):
            batch=suite[start:start+a.batch]
            with forward_counter(engine) as calls:
                tic=time.perf_counter()
                generated=engine.generate([r["prompt"] for r in batch],a.cap,constrained=True,temperature=0,seed=7123)
                wall=time.perf_counter()-tic
            for i,(r,g) in enumerate(zip(batch,generated,strict=True)):
                if g["batch_passes"]!=calls[0]:raise ValueError("transformer calls disagree")
                obs=judge(r,g,a.arm)
                rec={k:r[k] for k in ("id","family","cohort","split","template_group","prompt")}
                rec.update(g,**obs,arm=a.arm,batch_index=i,batch_size=len(batch),batch_forwards=calls[0],
                           batch_wall_s=wall,prompt_to_executable_s=wall+obs["linking_ns"]/1e9 if obs["linked"] else None,
                           disabled_text_interfaces=blocked)
                print(json.dumps(rec,separators=(",",":")),file=log);all_rows.append(rec)
            log.flush()
    info=summarize(all_rows)
    info.update(adapter_sha256=digest(a.adapter/"adapter.pt" if a.adapter.is_dir() else a.adapter),
                corpus_sha256=digest(a.corpus),raw_sha256=digest(a.out),cap=a.cap)
    write(a.out.with_suffix(".summary.json"),info)
    print(a.out.name,info["overall"])

def replay(a):
    by_id={r["id"]:r for r in rows(a.corpus)}
    n=0
    for path in a.logs:
        rs=rows(path)
        summary=json.loads(path.with_suffix(".summary.json").read_text())
        if summary["raw_sha256"]!=digest(path):raise ValueError(f"raw digest differs: {path}")
        for r in rs:
            obs=judge(by_id[r["id"]],r,r["arm"])
            for key in ("linked","passed","code_sha256","category"):
                if obs.get(key)!=r.get(key):raise ValueError(f"{path}:{r['id']} differs on {key}")
        if summarize(rs)["overall"]!=summary["overall"]:raise ValueError("summary mismatch")
        n+=len(rs)
    print("Replayed",n,"native/assembly attempts across",len(a.logs),"cohorts")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);cmd=p.add_subparsers(dest="cmd",required=True)
    f=cmd.add_parser("freeze")
    for k in ("new","workbench","out","manifest"):f.add_argument("--"+k,type=Path,required=True)
    f.add_argument("--check",action="store_true");f.set_defaults(func=freeze)
    e=cmd.add_parser("evaluate")
    e.add_argument("--corpus",type=Path,required=True);e.add_argument("--adapter",type=Path,required=True)
    e.add_argument("--backbone",required=True);e.add_argument("--arm",choices=("native","assembly"),required=True)
    e.add_argument("--split",choices=("validation","test"),required=True);e.add_argument("--out",type=Path,required=True)
    e.add_argument("--cap",type=int,default=384);e.add_argument("--batch",type=int,default=12);e.add_argument("--limit",type=int,default=0);e.set_defaults(func=evaluate)
    v=cmd.add_parser("replay");v.add_argument("--corpus",type=Path,required=True);v.add_argument("logs",nargs="+",type=Path);v.set_defaults(func=replay)
    a=p.parse_args();a.func(a)
