"""Summarize every v1 generation, paired outcomes, replay static first-field interventions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
from statistics import mean, median

from fields import V1, compatible, field, first_difference, legal_trace
from evaluate import read_corpus, execute
from native_path import wire
from convert import convert


def structure(target, pred):
    a = [w for w in target if w in range(1,45)]
    b = [w for w in pred if w in range(1,45)]
    edits = Counter()
    for kind, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if kind == "equal":
            continue
        replacements = min(j-i, l-k)
        edits["original_ops_replaced"] += replacements
        edits["original_ops_omitted"] += j-i-replacements
        edits["extra_ops_emitted"] += l-k-replacements
    return {k:v for k,v in edits.items() if v}


def adjacent_duplicate_commands(words):
    starts = [i for i,w in enumerate(words) if w in range(1,45) or w in (64,65)]
    commands = [words[i:j] for i,j in zip(starts, starts[1:]+[len(words)])]
    return sum(a == b and a[0] in range(1,45) for a,b in zip(commands, commands[1:]))


def record(task, r, name):
    gold = task["native"]
    info = {k:r[k] for k in ("id","arm","category","split","family","encoded","functional_pass","stop_reason","passes")}
    info["cohort"] = name
    if r["arm"] == "assembly":
        try:
            trial = wire.symbols(convert(r["source"]))
        except (ValueError, KeyError, IndexError, UnicodeError):
            info["comparison"] = "assembly_unconvertible"
            return info
    else:
        trial = r["ids"]
    first = first_difference(gold, trial)
    info.update(reference_symbols=len(gold), emitted_wire_symbols=len(trial),
                excess_adjacent_duplicate_commands=max(0, adjacent_duplicate_commands(trial)-adjacent_duplicate_commands(gold)))
    if first is None:
        info["comparison"] = "exact"
        return info
    reference, generated = field(gold, first), field(trial, first)
    info.update(comparison="different", first_index=first, expected=reference, emitted=generated,
                first_fraction=first/len(gold), op_edits=structure(gold,trial))
    if r["arm"] != "native" or not r["encoded"] or r["functional_pass"]:
        return info
    if not compatible(gold,trial,first):
        return info
    changed = trial.copy()
    changed[first] = gold[first]
    if not legal_trace(changed):
        info["intervention"] = "invalid_after_change"
        return info
    # One edit at the original first differing position. Every other generated ID
    # remains unchanged. Execute modification through the independent v1 checker.
    result = execute(task, dict(ids=changed,stop_reason=r["stop_reason"]), "native",
                     hidden=not name.startswith("train-sample"))
    info.update(intervention=result["category"], original_symbol=trial[first], oracle_symbol=gold[first])
    return info


def summary(rows):
    failures = [r for r in rows if not r["functional_pass"]]
    first = [r for r in failures if "first_index" in r]
    interventions = [r for r in rows if "intervention" in r]
    return dict(n=len(rows), passed=len(rows)-len(failures), encoded=sum(r["encoded"] for r in rows),
                truncation_stop=sum(r["stop_reason"]=="length" for r in rows),
                early_commit_at_first_difference=sum(r.get("emitted")=="commit" and r["expected"]!="missing" for r in failures),
                failures_with_excess_adjacent_duplicate_commands=sum(r.get("excess_adjacent_duplicate_commands",0)>0 for r in failures),
                modes=dict(Counter(r["category"] for r in rows)),
                comparison=dict(Counter(r["comparison"] for r in rows)),
                first_failed_field=dict(Counter(r["expected"] for r in first)),
                first_failed_transition=dict(Counter(r["expected"]+"->"+r["emitted"] for r in first)),
                first_failed_symbol_median=median([r["first_index"] for r in first]) if first else None,
                median_reference_fraction_before_failed_divergence=median(r["first_fraction"] for r in first) if first else None,
                failed_opcode_edits=dict(sum((Counter(r["op_edits"]) for r in first), Counter())),
                intervention=dict(Counter(r["intervention"] for r in interventions)),
                rescued_first_field=dict(Counter(r["expected"] for r in interventions if r["intervention"]=="pass")))


def trajectory(path):
    row=json.loads(path.read_text())
    history=row["history"]
    return dict(steps=row["steps"], trainable=row["trainable_parameters"], init=row["settings"]["init"],
                seed=row["settings"]["seed"], train_rows=row["training_rows"],
                loss_first_10=mean(t["loss"] for t in history[:10]),
                loss_last_10=mean(t["loss"] for t in history[-10:]),
                target_tokens=sum(t["target_tokens"] for t in history),
                peak_bytes=row.get("peak_cuda_bytes"),optimizer_steps_in_trace=len(history))


def anchor_analysis(corpus):
    import torch
    from safetensors.torch import load_file
    counts=Counter(w for r in corpus if r["split"]=="train" for w in r["native"])
    result={}
    for name in ("native","native-views"):
        weights=load_file(V1/f"adapters/{name}.safetensors")
        # Match inference's casting and addition of the shared low-rank delta.
        delta=weights["native.coefficients"] @ weights["native.basis"]
        active=sorted(counts)
        obs={}
        for side in ("inputs","outputs"):
            anchors=weights["anchor."+side]
            merged=anchors+delta.to(anchors.dtype)
            # Quantized BF16 rows compared bytewise without unreliable float tolerance.
            raw, corrected = {}, {}
            for idx in active:
                for mat, groups in ((anchors,raw),(merged,corrected)):
                    key=mat[idx].view(torch.uint8).numpy().tobytes()
                    groups.setdefault(key,[]).append(idx)
            norm=delta[active].norm(dim=1)/anchors[active].float().norm(dim=1)
            obs[side]=dict(shape=list(anchors.shape), active_train_symbols=len(active),
                           coincident_anchor_rows=[v for v in raw.values() if len(v)>1],
                           coincident_adapted_rows=[v for v in corrected.values() if len(v)>1],
                           median_delta_to_anchor_norm=float(norm.median()))
        result[name]=obs
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    main_rows=read_corpus(V1/"dataset/verified.jsonl")
    tasks={r["id"]:r for f in ("verified","challenge","blind") for r in read_corpus(V1/f"dataset/{f}.jsonl")}
    cohorts={}
    results=V1/"results"
    for path in sorted([*results.glob("*.jsonl"), *(results/"reproduction/deterministic").glob("*.jsonl")]):
        samples=read_corpus(path)
        if not samples or not {"category","encoded"} <= set(samples[0]):
            continue
        cohorts[path.stem]=[record(tasks[r["id"]],r,path.stem) for r in samples]
    attempts=[r for rows in cohorts.values() for r in rows]
    paired={}
    for name,rows in cohorts.items():
        if not name.endswith("-native") or name[:-6]+"assembly" not in cohorts:
            continue
        control={r["id"]:r for r in cohorts[name[:-6]+"assembly"]}
        if {r["id"] for r in rows}!=set(control):
            raise RuntimeError("paired task IDs differ for "+name)
        paired[name[:-7]]=dict(Counter(("both" if control[r["id"]]["functional_pass"] else "native_only")
                                      if r["functional_pass"] else ("assembly_only" if control[r["id"]]["functional_pass"] else "neither")
                                      for r in rows))
    checkpoints=[*sorted((results/"training").glob("*.json")),
                 *sorted((results/"reproduction/deterministic").glob("*-training.json"))]
    stats=dict(total_attempts=len(attempts), cohorts={k:summary(v) for k,v in cohorts.items()},
               split_by_cohort={k:{s:summary([r for r in rows if r["split"]==s])
                                       for s in sorted({r["split"] for r in rows})} for k,rows in cohorts.items()},
               pairs=paired, training={x.stem:trajectory(x) for x in checkpoints},
               native_anchors=anchor_analysis(main_rows))
    (a.out/"v1-summary.json").write_text(json.dumps(stats,indent=2,sort_keys=True)+"\n")
    (a.out/"v1-attempts.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in attempts))
    print(len(attempts), "attempts",len(cohorts),"cohorts")


if __name__=="__main__":
    main()
