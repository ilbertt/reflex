"""Validation-selected study. All final test commands follow the selection write."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

V2=Path(__file__).resolve().parents[1]
V1=V2.parent/"native_modality_v1"
os.chdir(V2)
RESULT=Path("results")
WORK=Path(os.environ.get("REFLEX_V2_WORK","/tmp/reflex-v2"))
BASE=os.environ.get("REFLEX_V2_BACKBONE","/tmp/reflex-v1/qwen")
PY=sys.executable
NATIVE=("direct","progressive","progressive-random")


def call(script,*args):
    print("RUN",script,*args,flush=True)
    subprocess.run([PY,str(script),*map(str,args)],check=True)


def obj(path):
    return json.loads(path.read_text())


def evaluate(label, adapter, arm, folder, *extra):
    path=RESULT/folder/f"{label}.jsonl"
    summary=path.with_suffix(".summary.json")
    if not summary.exists():
        cmd=["--backbone",BASE,"--arm",arm,"--out",path,"--max-tokens","384"]
        if adapter:
            cmd+=["--adapter",adapter]
        call("evaluation/run.py",*cmd,*extra)
    return obj(summary)["cohorts"]


def train(method,seed,steps,label,*,resume=None,replay=None,transfer=None,save=()):
    out=WORK/label
    if not (out/"adapter.pt").exists():
        cmd=["--method",method,"--seed",seed,"--until",steps,"--out",out,"--backbone",BASE]
        if resume:
            cmd+=["--resume",resume]
        if replay:
            cmd+=["--replay",replay]
        if transfer:
            cmd+=["--transfer",transfer]
        if save:
            cmd+=["--save-at",*save]
        call("train.py",*cmd)
    return out


def ranking(item):
    label,cohort=item
    return -cohort["greedy_passed"],cohort["mean_output_ids"],label


def shortlist():
    scores={}
    for path in sorted((RESULT/"validation").glob("*-42-300-*.jsonl")):
        dest=RESULT/"validation-frozen"/path.name
        if not dest.with_suffix(".summary.json").exists():
            call("evaluation/regrade.py","--source",path,"--out",dest)
        if path.stem.endswith("-final"):
            scores[path.stem.removesuffix("-42-300-final")]=obj(dest.with_suffix(".summary.json"))["cohorts"]["validation"]
    if set(scores)!={*NATIVE,"assembly"}:
        raise ValueError(f"incomplete screening: {list(scores)}")
    name,_=min(((k,v) for k,v in scores.items() if k in NATIVE),key=ranking)
    return name,scores


def primary():
    promoted,scores=shortlist()
    paths={}
    validation={}
    for method in (promoted,"assembly"):
        for seed in (42,91):
            label=f"{method}-{seed}-1000"
            resume=WORK/f"{method}-42-300" if seed==42 else None
            out=train(method,seed,1000,label,resume=resume,save=(300,600) if seed==91 else (600,))
            for step in (300,600,1000):
                name=f"{method}-{seed}-{step}"
                path=out if step==1000 else (resume if step==300 and resume else out/f"step-{step}")
                paths[name]=str(path)
                if seed==42 and step==300:
                    validation[name]=scores[method]
                else:
                    validation[name]=evaluate(name,path,"assembly" if method=="assembly" else "native",
                                              "validation","--splits","validation")["validation"]
    candidates=[(label,stats) for label,stats in validation.items() if label.startswith(promoted+"-42-")]
    base_label=min(candidates,key=ranking)[0]
    state=dict(promoted=promoted,paths=paths,validation=validation,base_label=base_label)
    (RESULT/"primary-selection.json").write_text(json.dumps(state,indent=2)+"\n")
    return state


def extensions(state):
    method,source=state["promoted"],state["base_label"]
    seed=42
    step=int(source.split("-")[-1])
    paths=state["paths"]
    validation=state["validation"]
    samples=RESULT/"feedback"/"train-samples.jsonl"
    evaluate("train-samples",paths[source],"native","feedback","--splits","train","--limit",72,"--samples",3)
    replay=samples.parent/"replay.jsonl"
    if not replay.exists():
        call("evaluation/feedback.py","--attempts",samples,"--out",replay,"--include-corrections")
    for label,extra in (("continued-42",None),("feedback-42",replay)):
        out=train(method,seed,step+100,label,resume=Path(paths[source]),replay=extra)
        paths[label]=str(out)
        validation[label]=evaluate(label,out,"native","validation","--splits","validation")["validation"]
    # Transfer is an auxiliary train-only dataset; no development or evaluation requests enter training.
    for seed in (42,91):
        label=f"transfer-{seed}"
        out=train(method,seed,1000,label,transfer=Path("transfer/practice.jsonl"))
        paths[label]=str(out)
        validation[label]=evaluate(label,out,"native","validation","--splits","validation")["validation"]
    # Exploratory schedule controls after the original migration lost the 300-update screen.
    for variant in ("direct-random","interleaved"):
        label=f"{variant}-42-300"
        out=train(variant,42,300,label)
        paths[label]=str(out)
        validation[label]=evaluate(label,out,"native","validation","--splits","validation")["validation"]
    for seed in (42,91):
        label=f"assembly-transfer-{seed}"
        out=train("assembly",seed,1000,label,transfer=Path("transfer/practice.jsonl"))
        paths[label]=str(out)
        validation[label]=evaluate(label,out,"assembly","validation","--splits","validation")["validation"]
    # Test whether fully native training after the scaffold catches up at the longer budget.
    progressive="progressive-42-1000"
    if progressive not in paths:
        paths[progressive]=str(train("progressive",42,1000,progressive,resume=WORK/"progressive-42-300"))
        validation[progressive]=evaluate(progressive,paths[progressive],"native","validation",
                                         "--splits","validation")["validation"]
    candidates=[source,"continued-42","feedback-42","transfer-42","interleaved-42-300",progressive]
    winner=min(((name,validation[name]) for name in candidates),key=ranking)[0]
    if winner==progressive and "progressive-91-1000" not in paths:
        label="progressive-91-1000"
        paths[label]=str(train("progressive",91,1000,label))
        validation[label]=evaluate(label,paths[label],"native","validation","--splits","validation")["validation"]
    if winner=="interleaved-42-300":
        label="interleaved-91-300"
        paths[label]=str(train("interleaved",91,300,label))
        validation[label]=evaluate(label,paths[label],"native","validation","--splits","validation")["validation"]
    if winner in ("continued-42","feedback-42"):
        label=winner.replace("42","91")
        start=paths[source.replace("-42-","-91-")]
        extra=None
        if winner=="feedback-42":
            evaluate("train-samples-91",start,"native","feedback","--splits","train","--limit",72,"--samples",3)
            extra=RESULT/"feedback"/"replay-91.jsonl"
            if not extra.exists():
                call("evaluation/feedback.py","--attempts",extra.parent/"train-samples-91.jsonl",
                     "--out",extra,"--include-corrections")
        paths[label]=str(train(method,91,step+100,label,resume=Path(start),replay=extra))
        validation[label]=evaluate(label,paths[label],"native","validation","--splits","validation")["validation"]
    matched_step=300 if winner.startswith("interleaved") else 1000 if winner==progressive else step
    if winner.startswith(("feedback","continued")):
        for seed in (42,91):
            name=f"assembly-{seed}-{step+100}"
            paths[name]=str(train("assembly",seed,step+100,name,resume=Path(paths[f"assembly-{seed}-{step}"])))
        matched_step=step+100
    if winner in ("feedback-42","continued-42"):
        native_control="continued-42"
        paths["continued-91"]=str(train(method,91,step+100,"continued-91",resume=Path(paths[source.replace("-42-","-91-")])))
    else:
        control_step=1000 if winner=="transfer-42" else matched_step
        native_control=f"{method}-42-{control_step}"
    state.update(winner=winner,matched_native=native_control,matched_assembly="assembly-transfer-42" if winner=="transfer-42" else f"assembly-42-{matched_step}",
                 candidates=candidates,validation=validation,paths=paths)
    (RESULT/"selection.json").write_text(json.dumps(state,indent=2)+"\n")
    return state


def focused_feedback(s):
    """Secondary mechanism control; hold the primary selection fixed."""
    method=s["promoted"]
    source=s["base_label"]
    until=int(source.split("-")[-1])+100
    for seed in (42,91):
        start=s["paths"][source.replace("-42-",f"-{seed}-")]
        sampled="train-samples" if seed==42 else "train-samples-91"
        evaluate(sampled,start,"native","feedback","--splits","train","--limit",72,"--samples",3)
        folder=RESULT/"feedback"/f"hard-cases-{seed}"
        if not (folder/"selection.json").exists():
            call("evaluation/hard_cases.py","--attempts",RESULT/"feedback"/(sampled+".jsonl"),"--out-dir",folder)
        for group in ("hard","random"):
            name=f"correction-{group}-{seed}"
            out=train(method,seed,until,name,resume=Path(start),replay=folder/(group+".jsonl"))
            s["paths"][name]=str(out)
            s["validation"][name]=evaluate(name,out,"native","validation","--splits","validation")["validation"]


def final(s):
    focused_feedback(s)
    method,paths=s["promoted"],s["paths"]
    winner=s["winner"]
    names={f"{m}-42-300":(WORK/f"{m}-42-300","assembly" if m=="assembly" else "native") for m in (*NATIVE,"assembly")}
    for label,path in paths.items():
        names[label]=(Path(path),"assembly" if label.startswith("assembly") else "native")
    for arm in ("assembly","native"):
        names[f"v1-400-{arm}"]=(V1/f"adapters/{arm}.safetensors",arm)
        historical=V2/f"adapters/historical/v1-100-{arm}.safetensors"
        if not historical.exists():
            call(V1/"export_adapter.py",WORK/f"historical/reference/{arm}",historical,"--backbone",BASE)
        names[f"v1-100-{arm}"]=(historical,arm)
    names["pretrained"]=(None,"assembly")
    # Freeze an independently validation-selected assembly comparator before opening final tasks.
    matched_assembly=s["matched_assembly"]
    if matched_assembly not in s["validation"]:
        s["validation"][matched_assembly]=evaluate(matched_assembly,names[matched_assembly][0],"assembly",
                                                    "validation","--splits","validation")["validation"]
    choices=[(name,stats) for name,stats in s["validation"].items()
             if name.startswith("assembly") and "42" in name.split("-")]
    s["best_assembly_validation"]=min(choices,key=ranking)[0]
    (RESULT/"selection.json").write_text(json.dumps(s,indent=2)+"\n")
    (RESULT/"demos").mkdir(exist_ok=True)
    (V2/"adapters").mkdir(exist_ok=True)
    for name in sorted({winner,winner.replace("42","91"),s["matched_assembly"],s["matched_native"],s["best_assembly_validation"],"feedback-42"}):
        path=V2/"adapters"/f"{name}.safetensors"
        if not path.exists():
            call(V1/"export_adapter.py",names[name][0],path,"--backbone",BASE)
        names[name]=(path,names[name][1])
    for name,(path,arm) in names.items():
        samples=3 if name in {winner,s["matched_native"],s["matched_assembly"],s["best_assembly_validation"]} else 0
        evaluate(name,path,arm,"final","--splits","test","held_out_family","--samples",samples)
    for name in sorted({winner,s["matched_assembly"],s["best_assembly_validation"]}):
        path,arm=names[name]
        evaluate(name,path,arm,"latency","--splits","test","--batch-size",1,"--limit",6)
    for name in sorted({winner,s["matched_assembly"],s["best_assembly_validation"],
                        "direct-42-300","progressive-42-300","progressive-random-42-300","interleaved-42-300"}):
        path,arm=names[name]
        field_dir=RESULT/"fields"/name
        if not (field_dir/f"{arm}.json").exists():
            call("diagnosis/teacher_forced.py","--backbone",BASE,"--corpus","data/verified.jsonl","--arm",arm,
                 "--adapter",path,"--out",field_dir)
    if not (RESULT/"modifications.jsonl").exists():
        call("evaluation/modify.py","--backbone",BASE,"--out",RESULT/"modifications.jsonl")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("primary","extensions","final"))
    phase=p.parse_args().phase
    if phase=="primary":
        primary()
    elif phase=="extensions":
        extensions(obj(RESULT/"primary-selection.json"))
    else:
        final(obj(RESULT/"selection.json"))
