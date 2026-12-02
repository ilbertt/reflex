"""Rebuild descriptive metrics from recorded v2 attempts, without loading model weights."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import tempfile

from evaluation.run import summary

ROOT = Path(__file__).resolve().parent
HELD = ("test","held_out_family")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def coarse(records, corpus, key):
    groups = defaultdict(list)
    for r in records:
        groups[corpus[r["id"]][key]].append(r["functional_pass"])
    rates = {name:dict(passed=sum(values),tasks=len(values),rate=sum(values)/len(values))
             for name,values in sorted(groups.items())}
    return dict(groups=rates,macro_rate=statistics.mean(r["rate"] for r in rates.values()) if rates else None,
                groups_with_any_pass=sum(r["passed"]>0 for r in rates.values()),
                groups_with_all_pass=sum(r["passed"]==r["tasks"] for r in rates.values()))


def check_panel(path, records, corpus):
    seen = set()
    arms = set()
    for rec in records:
        row = corpus[rec["id"]]
        if any(rec[k]!=row[k] for k in ("split","family","prompt")):
            raise ValueError(f"{path}: corpus metadata differs on {row['id']}")
        ident = (rec["id"],rec["trial"])
        if ident in seen or type(rec["functional_pass"]) is not bool:
            raise ValueError(f"{path}: duplicate trial or missing Boolean score for {ident}")
        seen.add(ident)
        arms.add(rec["arm"])
    if len(arms)>1:
        raise ValueError(f"{path}: mixed model arms")
    all_ids = {k[0] for k in seen}
    for task in all_ids:
        trials = sorted(i for k,i in seen if k==task)
        if trials!=list(range(len(trials))):
            raise ValueError(f"{path}: missing greedy or stochastic trial on {task}")


def program_panel(path, corpus):
    records = lines(path)
    check_panel(path,records,corpus)
    greedy = {r["id"]:r for r in records if r["trial"]==0}
    measurements = summary(records) if records else {}
    for split,m in measurements.items():
        cohort = [r for r in greedy.values() if r["split"]==split]
        expected = [r["id"] for r in corpus.values() if r["split"]==split]
        m.update(coverage=dict(expected_tasks=len(expected),missing_ids=sorted(set(expected)-greedy.keys())),
                 by_family=coarse(cohort,corpus,"family"),by_template=coarse(cohort,corpus,"template"),
                 by_split_group=coarse(cohort,corpus,"template_group"))
    return dict(file=path.name,sha256=digest(path),attempts=len(records),
                arm=records[0]["arm"] if records else None,cohorts=measurements),greedy


def pairs(left,right,panels,corpus):
    result = dict(left=left,right=right)
    if left not in panels or right not in panels:
        return result | dict(status="missing_cohort",missing=[n for n in (left,right) if n not in panels])
    splits = {}
    for split in HELD:
        a = {i:r for i,r in panels[left].items() if r["split"]==split}
        b = {i:r for i,r in panels[right].items() if r["split"]==split}
        shared = sorted(a.keys() & b.keys())
        counts = Counter()
        groups = defaultdict(list)
        for task in shared:
            x,y = int(a[task]["functional_pass"]),int(b[task]["functional_pass"])
            counts[(x,y)]+=1
            groups[corpus[task]["template_group"]].append(x-y)
        joint=[k for k in shared if a[k]["functional_pass"] and b[k]["functional_pass"]]
        joint_passes={label:statistics.mean(side[k]["passes"] for k in joint) if joint else None
                     for label,side in (("left",a),("right",b))}
        deltas = {key:sum(values)/len(values) for key,values in sorted(groups.items())}
        splits[split] = dict(paired_tasks=len(shared),left_only_ids=sorted(a.keys()-b.keys()),
                             right_only_ids=sorted(b.keys()-a.keys()),both_pass=counts[1,1],
                             left_pass_right_fail=counts[1,0],left_fail_right_pass=counts[0,1],
                             both_fail=counts[0,0],delta_fraction=(counts[1,0]-counts[0,1])/len(shared) if shared else None,
                             joint_success_mean_forward_passes=joint_passes,group_delta_fractions=deltas,
                             macro_group_delta=statistics.mean(deltas.values()) if deltas else None)
    return result | dict(status="observed",cohorts=splits)


def selected_pairs(selection,panels,corpus):
    lhs = selection.get("winner")
    expected = [selection.get("matched_assembly"),selection.get("matched_native"),selection.get("best_assembly_validation"),
                "v1-100-native","v1-400-native","v1-100-assembly","v1-400-assembly","pretrained",
                "feedback-42","continued-42","transfer-42"]
    expected.extend(sorted(k for k in panels if k.startswith("direct-")))
    comparisons = [(lhs,b) for b in expected if lhs and b and lhs!=b]
    if selection.get("matched_native") and selection.get("matched_assembly"):
        comparisons.append((selection["matched_native"],selection["matched_assembly"]))
    if lhs and selection.get("matched_assembly"):
        comparisons.append((lhs.replace("42","91"),selection["matched_assembly"].replace("42","91")))
    if lhs and selection.get("best_assembly_validation"):
        comparisons.append((lhs.replace("42","91"),selection["best_assembly_validation"].replace("42","91")))
    comparisons.append(("feedback-42","continued-42"))
    for seed in (42,91):
        if f"correction-hard-{seed}" in panels:
            comparisons.append((f"correction-hard-{seed}",f"correction-random-{seed}"))
    # Repeat the matched comparison separately for every other recorded seed
    # when cohort filenames encode method, seed and optimizer step count.
    n = re.fullmatch(r"(.+)-(\d+)-(\d+)",selection.get("matched_native","") or "")
    a = re.fullmatch(r"assembly-(\d+)-(\d+)",selection.get("matched_assembly","") or "")
    if n and a:
        for stem in sorted(panels):
            m = re.fullmatch(re.escape(n[1])+r"-(\d+)-"+re.escape(n[3]),stem)
            if m:
                comparisons.append((stem,f"assembly-{m[1]}-{a[2]}"))
    return [pairs(l,r,panels,corpus) for l,r in dict.fromkeys(comparisons) if l!=r]


def training_curve(path):
    data = load(path)
    if not isinstance(data,dict) or not isinstance(data.get("history"),list):
        return None
    history = data["history"]
    losses = {}
    for i in range(0,len(history),100):
        window=history[i:i+100]
        # Training objectives differ during migration; validation always uses the
        # final arm's output representation. Keep stage totals explicit.
        n = sum(r["target_tokens"] for r in window)
        losses[str(window[-1]["step"])] = dict(first_step=window[0]["step"],target_tokens=n,
                mean_token_loss=sum(r["loss"]*r["target_tokens"] for r in window)/n if n else None,
                stages=dict(Counter(r.get("stage","unspecified") for r in window)))
    keys = ("method","seed","steps","batch_size","training_rows","transfer_rows","transfer_sha256","replay_rows","replay_sha256","resume_step",
            "target_tokens_total","target_tokens_per_s","trainable_parameters","peak_cuda_bytes","gpu",
            "training_s","validation_losses","corpus_sha256")
    return {k:data[k] for k in keys if k in data} | dict(sha256=digest(path),
            padded_input_tokens_total=(sum(r["padded_input_tokens"] for r in history)
                                      if history and all("padded_input_tokens" in r for r in history) else None),
            training_loss_by_step=losses)


def aggregate(results,corpus_path):
    rows = lines(corpus_path)
    corpus = {r["id"]:r for r in rows}
    if len(corpus)!=len(rows):
        raise ValueError("duplicate IDs in corpus")
    missing = []
    def optional(relative):
        path = results/relative
        if path.is_file():
            return load(path)
        missing.append(relative)
        return None
    data = dict(schema_version=1,corpus_sha256=digest(corpus_path),
                corpus_splits=dict(Counter(r["split"] for r in corpus.values())),
                interpretation={
                    "task_intervals":"Wilson 95% intervals treat tasks as independent Bernoulli draws. Variants share templates; intervals are descriptive and cannot establish generalization across families or seeds.",
                    "group_rates":"Each template, family or split group gets equal weight in its macro rate. Paired differences use exactly the shared greedy task IDs; unmatched IDs are shown.",
                    "sampling":"sampled_any_passed uses the stochastic trials alone. The count is separate from greedy success. All tasks, including failures, contribute to the denominator.",
                    "latency":"Prompt-to-image is observed for linked outputs only. Batched timings include batch padding and waiting for peers; dedicated singleton cohorts use batch_size 1.",
                    "training":"Resumed runs record segment training seconds and token throughput, cumulative target/padded-token counts and per-step histories."})
    selection = optional("selection.json")
    data["selection"] = selection
    validation={}
    for folder in ("validation","validation-frozen"):
        for path in sorted((results/folder).glob("*.summary.json")):
            name = path.name.removesuffix(".summary.json")
            source = load(path)
            validation[name] = dict(source=str(path.relative_to(results)),sha256=digest(path),cohorts=source["cohorts"],
                                    corpus_sha256=source.get("corpus_sha256"),verifier_sha256=source.get("verifier_sha256"),
                                    adapter_sha256=source.get("adapter_sha256"))
            raw=path.with_name(name+".jsonl")
            if raw.is_file():
                details,_=program_panel(raw,corpus)
                for split,panel in details["cohorts"].items():
                    recorded=validation[name]["cohorts"][split]
                    if any(recorded[k]!=panel[k] for k in ("tasks","greedy_passed","greedy_linked")):
                        raise ValueError(f"{path}: summary differs from recorded attempts")
                    recorded.update({k:panel[k] for k in ("coverage","by_family","by_template","by_split_group")})
                validation[name]["records_sha256"]=details["sha256"]
    if not validation:
        missing.append("validation/*.summary.json or validation-frozen/*.summary.json")
    data["validation"]=validation
    final_panels={}
    for folder in ("final","latency"):
        totals={}
        for path in sorted((results/folder).glob("*.jsonl")):
            info,greedy=program_panel(path,corpus)
            totals[path.stem]=info
            if folder=="final":
                final_panels[path.stem]=greedy
            else:
                info["singleton"]=bool(greedy) and all(r["batch_size"]==1 for r in greedy.values())
        if not totals:
            missing.append(folder+"/*.jsonl")
        data[folder]=totals
    data["paired_greedy"]=selected_pairs(selection or {},final_panels,corpus)
    expected_models={"pretrained","v1-100-native","v1-400-native","v1-100-assembly","v1-400-assembly",
                     "feedback-42","continued-42","transfer-42"}
    expected_models.update(v for k,v in (selection or {}).items() if k in ("winner","matched_native","matched_assembly") and v)
    data["missing_expected_final_models"]=sorted(expected_models-final_panels.keys())
    data["feedback"]={p.name.removesuffix(".summary.json"):load(p)
                      for p in sorted((results/"feedback").glob("*.summary.json"))}
    data["focused_feedback"]={p.parent.name:load(p) for p in sorted((results/"feedback").glob("hard-cases-*/selection.json"))}
    if not data["feedback"]:
        missing.append("feedback/*.summary.json")
    data["modifications"]=optional("modifications.summary.json")
    data["demos"]={}
    for p in sorted((results/"demos").glob("*/verification.json")):
        d=load(p)
        data["demos"][p.parent.name]={k:d.get(k) for k in ("id","split","fresh_generation","functional_pass",
                                      "error","resumed_frames_verified","counterfactual_visual_change","adapter","edit_adapter")}
        for key in ("inspection","modification","stale_retry"):
            event=d.get(key)
            if event:
                data["demos"][p.parent.name][key]={k:event.get(k) for k in ("status","ok","applied","before","after")}
    if not data["demos"]:
        missing.append("demos/*/verification.json")
    data["training"]={}
    for p in sorted((results/"training").rglob("*.json")):
        curve=training_curve(p)
        if curve:
            data["training"][str(p.relative_to(results/"training"))]=curve
    if not data["training"]:
        missing.append("training/**/*.json with training history")
    data["teacher_forced_validation"]={
        str(p.relative_to(results/"fields")):load(p) for p in sorted((results/"fields").glob("*/*.json"))}
    for key,filename in (("image_novelty","image-novelty.json"),("additional_hidden_tapes","stress.json"),
                         ("deterministic_retraining","reproduction/determinism.json")):
        path=results/filename
        if path.exists():
            record=load(path)
            data[key]={k:v for k,v in record.items() if k!="checks"} if key=="additional_hidden_tapes" else record
    data["infrastructure"]=optional("infrastructure.json")
    data["missing_artifacts"]=missing
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--corpus",type=Path,default=ROOT/"data/verified.jsonl")
    p.add_argument("--out",type=Path,help="defaults to RESULTS/metrics.json")
    p.add_argument("--check",action="store_true",help="verify the committed report is byte-reproducible")
    a=p.parse_args()
    out=a.out or a.results/"metrics.json"
    data=aggregate(a.results,a.corpus)
    content=json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if a.check:
        if not out.is_file() or out.read_text()!=content:
            raise SystemExit("metrics.json differs from the available evidence")
    else:
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile("w",dir=out.parent,delete=False) as handle:
            handle.write(content)
        Path(handle.name).replace(out)
    print(f"{len(data['validation'])} validation, {len(data['final'])} final and {len(data['latency'])} latency cohorts;"
          f" {len(data['missing_artifacts'])} missing artifact categories")


if __name__=="__main__":
    main()
