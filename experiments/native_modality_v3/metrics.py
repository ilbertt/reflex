"""Recompute v3 metrics from frozen task manifests and archived generation records."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from native_modality_v3.study import summarize
from evaluation.run import summary as summarize_v2

METHODS = ("direct", "progressive", "assembly")
SEEDS = (42, 91, 137)
PRIMARY = {f"{method}-{seed}" for method in METHODS for seed in SEEDS}
RESTORE = "Restore the recorded v3 JSONL files from the research artifact archive first."


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    if not path.is_file():
        raise ValueError(f"{path}: missing raw generation records. {RESTORE}")
    with path.open() as stream:
        return [json.loads(s) for s in stream if s.strip()]


def rate(passed, tasks):
    return dict(passed=passed, tasks=tasks, fraction=passed/tasks if tasks else None)


def group_outcomes(records, key):
    groups = defaultdict(list)
    for row in records:
        groups[key(row)].append(row)
    result = {}
    for name, members in sorted(groups.items()):
        result[name] = dict(**rate(sum(r["passed"] for r in members), len(members)),
                            linked=sum(r["linked"] for r in members),
                            ids=sorted(r["id"] for r in members))
    return dict(groups=result, distinct=len(result),
                any_pass=sum(g["passed"] > 0 for g in result.values()),
                all_pass=sum(g["passed"] == g["tasks"] for g in result.values()),
                macro_pass_fraction=statistics.mean(g["fraction"] for g in result.values()) if result else None)


def expected_ids(manifest, split, singleton):
    suite = sorted((r for r in manifest.values() if r["split"] == split),
                   key=lambda r: (r["cohort"], r["id"]))
    if singleton and suite:
        queues = defaultdict(list)
        for row in suite:
            queues[row["cohort"]].append(row)
        suite = [q[i] for i in range(max(map(len, queues.values()))) for q in queues.values() if i < len(q)][:6]
    return {r["id"] for r in suite}


def panel(meta_path, phase, manifest, corpus_sha):
    meta = read(meta_path)
    raw = meta_path.with_name(meta_path.name.removesuffix(".summary.json") + ".jsonl")
    records = jsonl(raw)
    if meta["raw_sha256"] != sha(raw) or meta["corpus_sha256"] != corpus_sha:
        raise ValueError(f"{meta_path}: corpus or raw record digest differs")
    split = "validation" if phase == "validation" else "test"
    ids = {r["id"] for r in records}
    expected = expected_ids(manifest, split, phase == "latency")
    if len(ids) != len(records) or ids != expected:
        raise ValueError(f"{raw}: incomplete or duplicate {split} task IDs; missing {sorted(expected-ids)}, extra {sorted(ids-expected)}")
    name = meta_path.name.removesuffix(".summary.json")
    arm = "assembly" if name.startswith("assembly-") else "native"
    for row in records:
        ref = manifest[row["id"]]
        if row["arm"] != arm or any(row[k] != ref[k] for k in ("split", "cohort", "template_group")):
            raise ValueError(f"{raw}: mismatched cohort or arm for {row['id']}")
        if type(row["passed"]) != bool or type(row["linked"]) != bool or (row["passed"] and not row["linked"]):
            raise ValueError(f"{raw}: invalid functional result on {row['id']}")
        if phase == "latency" and (row["batch_size"] != 1 or row["batch_index"] != 0):
            raise ValueError(f"{raw}: latency panel did not use singleton batches")
        if arm == "native" and ("raw" in row or "source" in row or not row["disabled_text_interfaces"]):
            raise ValueError(f"{raw}: native channel instrumentation differs")
    result = summarize(records)
    for k in ("overall", "cohorts"):
        if result[k] != meta[k]:
            raise ValueError(f"{meta_path}: {k} differs from raw generation records")
    result.update(cap=meta["cap"], adapter_sha256=meta["adapter_sha256"], raw_sha256=meta["raw_sha256"],
                  raw_file=f"{phase}/{raw.name}", summary_sha256=sha(meta_path),
                  categories=dict(sorted(Counter(r["category"] for r in records).items())),
                  by_family=group_outcomes(records, lambda r:r["family"]),
                  by_template_group=group_outcomes(records, lambda r:r["template_group"]),
                  by_reference_image=group_outcomes(records, lambda r:manifest[r["id"]]["code_sha256"]))
    return result, {r["id"]:r for r in records}


def paired(left, right):
    if left.keys() != right.keys():
        raise ValueError("paired task IDs differ")
    def score(ids):
        a = {i for i in ids if left[i]["passed"]}
        b = {i for i in ids if right[i]["passed"]}
        n = len(ids)
        return dict(tasks=n, task_ids=sorted(ids), left_passed=len(a), right_passed=len(b),
                    both_passed=len(a & b), both_failed=n-len(a | b), left_only=sorted(a-b),
                    right_only=sorted(b-a), delta_fraction=(len(a)-len(b))/n if n else None,
                    joint_success_mean_active_forwards={
                        k:statistics.mean(side[i]["passes"] for i in sorted(a & b)) if a & b else None
                        for k, side in (("left",left),("right",right))})
    split_ids = defaultdict(set)
    for i, row in left.items():
        split_ids[row["cohort"]].add(i)
    return dict(overall=score(set(left)), cohorts={c:score(ids) for c,ids in sorted(split_ids.items())})


def conclusions(pairs):
    """Apply the preregistered seed counts without tuning a method on final scores."""
    conclusions = {}
    for method in METHODS[:2]:
        comparison = pairs.get(f"{method}_vs_assembly", {})
        result = comparison.get("overall", {})
        if result.get("seeds") == len(SEEDS):
            conclusions[method + "_over_assembly"] = dict(
                positive_seeds=result["positive"], seeds=len(SEEDS), meets_rule=result["positive"]>=2)
    comparison = pairs.get("progressive_vs_direct", {})
    by_seed = comparison.get("seeds", {})
    if len(by_seed)==len(SEEDS) and all(
            "composition" in r["cohorts"] and "unfamiliar" in r["cohorts"] for r in by_seed.values()):
        positive = {
            c: [int(seed) for seed, item in by_seed.items() if item["cohorts"][c]["delta_fraction"]>0]
            for c in ("composition","unfamiliar")}
        union = sorted(set(positive["composition"]) | set(positive["unfamiliar"]))
        conclusions["progressive_transfer"] = dict(positive_seeds_by_endpoint=positive,
            positive_on_either_endpoint=union,seeds=len(SEEDS),meets_either_endpoint_seed_rule=len(union)>=2,
            same_endpoint_positive_in_two_seeds=any(len(v)>=2 for v in positive.values()))
    return conclusions


def median_range(values):
    return dict(median=statistics.median(values), minimum=min(values), maximum=max(values))


def comparisons(final):
    tables = {}
    for left,right in (("direct","assembly"),("progressive","assembly"),("progressive","direct")):
        name = f"{left}_vs_{right}"
        by_seed = {}
        for seed in SEEDS:
            a,b = (f"{m}-{seed}" for m in (left,right))
            if a in final and b in final:
                by_seed[str(seed)] = paired(final[a],final[b])
        if not by_seed:
            continue
        def outcomes(items):
            ds = [x["delta_fraction"] for x in items]
            return dict(seeds=len(ds), positive=sum(v>0 for v in ds), tied=sum(v==0 for v in ds),
                        negative=sum(v<0 for v in ds), delta_fraction=median_range(ds))
        cohorts = next(iter(by_seed.values()))["cohorts"]
        tables[name] = dict(seeds=by_seed, overall=outcomes(r["overall"] for r in by_seed.values()),
                            cohorts={c:outcomes(r["cohorts"][c] for r in by_seed.values()) for c in cohorts})
    return tables


def seed_summary(panels):
    result = {}
    for method in METHODS:
        seeds = {s:panels[f"{method}-{s}"] for s in SEEDS if f"{method}-{s}" in panels}
        if not seeds:
            continue
        def counts(stats):
            return dict(tasks_per_seed={s:x["tasks"] for s,x in stats.items()},
                        passes_per_seed={s:x["passed"] for s,x in stats.items()},
                        passed=median_range([x["passed"] for x in stats.values()]),
                        fraction=median_range([x["passed"]/x["tasks"] for x in stats.values()]))
        cohorts = next(iter(seeds.values()))["cohorts"]
        result[method] = dict(overall=counts({s:x["overall"] for s,x in seeds.items()}),
                              cohorts={c:counts({s:x["cohorts"][c] for s,x in seeds.items()}) for c in cohorts})
    return result


def historical(results, prior):
    """The retrospective v2 target uses different task IDs and denominators from v3."""
    paths = [(42, prior/"validation/progressive-42-1000.summary.json"),(42,prior/"final/progressive-42-1000.summary.json")]
    paths += [(s,results/"historical"/f"progressive-{s}.summary.json") for s in SEEDS[1:]]
    entries = defaultdict(dict)
    controls = {}
    corpus_hash = None
    for seed, path in paths:
        if not path.is_file():
            continue
        meta = read(path)
        if corpus_hash is not None and meta["corpus_sha256"] != corpus_hash:
            raise ValueError(f"{path}: historical benchmark digest changed")
        corpus_hash = meta["corpus_sha256"]
        raw = path.with_name(path.name.removesuffix(".summary.json")+".jsonl")
        records = jsonl(raw)
        if any(r["trial"] != 0 or r["arm"] != "native" for r in records):
            raise ValueError(f"{raw}: expected one greedy native trial")
        actual = summarize_v2(records)
        if actual != meta["cohorts"]:
            raise ValueError(f"{path}: historical summary differs from raw records")
        for split, m in actual.items():
            ordered = sorted(r["id"] for r in records if r["split"] == split)
            if len(ordered) != len(set(ordered)) or controls.setdefault(split,ordered) != ordered:
                raise ValueError(f"{raw}: historical task set changed")
            entries[str(seed)][split] = dict(tasks=m["tasks"], passed=m["greedy_passed"],linked=m["greedy_linked"],
                                             raw_sha256=sha(raw),summary_sha256=sha(path))
    scores = [entries[str(s)]["test"]["passed"] for s in SEEDS if "test" in entries.get(str(s),{})]
    return dict(corpus_sha256=corpus_hash,progressive=dict(entries),task_ids=controls,
                seeds_at_or_above_18_of_19=sum(p>=18 for p in scores),
                test_counts=median_range(scores) if scores else None,
                complete=all(set(entries.get(str(s),{}))=={"validation","test","held_out_family"} for s in SEEDS))


def demos(results):
    output = {}
    for phase,directory in (("primary",results/"demos/primary"),("enriched",results/"demos/enriched"),
                            ("fresh_wording",results/"wording-demo")):
        summary=next((directory/file for file in ("summary.json","report.json") if (directory/file).exists()),None)
        if summary is None:
            continue
        base=read(summary)
        attempts=[]
        for item in base["attempts"]:
            details=dict(item)
            case=directory/item["id"]
            for filename in ("verification.json","generation.json"):
                path=case/filename
                if path.is_file():
                    details[filename.removesuffix(".json")+"_sha256"]=sha(path)
                    measured=read(path)
                    for key in ("stale_retry","canvas_preserved","unchanged_outside_word","resumed_model_free",
                                "final_frame_verified","volume_persisted_after_restart","executable_modification","generation_wall_ns","install_ns","forward_calls"):
                        if key in measured:
                            details[key]=measured[key]
                    frames=[f["step_ns"]/1e6 for f in measured.get("frames",[]) if "step_ns" in f]
                    if frames:
                        details["measured_frame_events"]=len(frames)
                        details["median_bounded_frame_ms"]=statistics.median(frames)
            # Older indexes used null for a rejected generated patch, and ignored
            # rollback when checking its behavior. Always derive success from
            # the full receipt. Retain the original index value for traceability.
            patch = details.get("executable_modification")
            attempted = (isinstance(patch,dict) or item.get("executable_attempted") is True
                         or isinstance(item.get("executable"),bool))
            details["indexed_executable"] = item.get("executable")
            details["executable_attempted"] = attempted
            details["executable"] = (isinstance(patch,dict) and patch.get("applied") is True
                                     and patch.get("state_preserved") is True
                                     and patch.get("rolled_back") is not True
                                     and patch.get("success", True) is True
                                     and (patch.get("behavior") or {}).get("functional_pass") is True
                                    ) if attempted else None
            attempts.append(details)
        def counted(key):
            outcomes=[r[key] for r in attempts if isinstance(r.get(key),bool)]
            return dict(**rate(sum(outcomes),len(outcomes)),unmeasured=len(attempts)-len(outcomes))
        output[phase]=dict(source=base.get("source"),initial_apps=base.get("initial_apps"),attempts=attempts,
                           totals={k:counted(k) for k in ("creation","personalization","model_free","executable")},
                           end_to_end_per_requested_app={
                               k:rate(sum(r.get(k) is True for r in attempts),len(attempts))
                               for k in ("creation","personalization","model_free","executable")},
                           denominator_note=("totals excludes unmeasured stages; executable counts every attempted "
                                             "patch, including refusals and rollbacks. end_to_end_per_requested_app "
                                             "includes every original creation request."),
                           summary_sha256=sha(summary))
    return output


def optional(results, path):
    return read(results/path) if (results/path).is_file() else None


def aggregate(results, prior=None, strict=False):
    results = Path(results)
    prior = Path(prior) if prior is not None else ROOT.parent/"native_modality_v2/results"
    spec = read(results/"corpus-manifest.json")
    manifest = {r["id"]:r for r in spec["rows"]}
    if len(manifest)!=len(spec["rows"]):
        raise ValueError("duplicate IDs in frozen manifest")
    counts = dict(Counter(r["split"] for r in manifest.values()))
    if counts!=spec["splits"]:
        raise ValueError("inconsistent frozen split counts")
    primary_files = {p.name.removesuffix(".summary.json") for p in (results/"final").glob("*.summary.json")}
    if primary_files-PRIMARY or (strict and primary_files!=PRIMARY):
        raise ValueError(f"expected all nine fixed primary final cohorts; missing {sorted(PRIMARY-primary_files)}, extra {sorted(primary_files-PRIMARY)}")
    analysis = dict(corpus_sha256=spec["corpus_sha256"],splits=spec["splits"],
                    primary_complete=primary_files==PRIMARY,missing_primary=sorted(PRIMARY-primary_files),
                    raw_records="Restore the v3 attempt archive before rebuilding these metrics. Every summary is checked against its raw JSONL.",
                    timing_unit="Active forward steps are per prompt. Transformer calls count each batch once. End-to-end and construction medians condition on linked outputs. Execution time includes the independent verifier and bounded guest frames. The latency cohorts use singleton requests.",
                    aggregate_unit="A task is one request per seed. Unique-image and template scores give each group equal weight. Paraphrases can share one reference image.")
    final_raw = {}
    for phase in ("validation","final","latency","secondary"):
        output={}
        for path in sorted((results/phase).glob("*.summary.json")):
            name=path.name.removesuffix(".summary.json")
            output[name],rs=panel(path,phase,manifest,spec["corpus_sha256"])
            if phase=="final":
                final_raw[name]=rs
        analysis[phase]=output
    analysis["primary_by_method"]=seed_summary(analysis["final"])
    analysis["paired"]=comparisons(final_raw)
    analysis["preregistered_seed_comparisons"]=conclusions(analysis["paired"])
    analysis["historical_v2"]=historical(results,prior)
    training={}
    for path in sorted((results/"training").glob("*.json")):
        t=read(path)
        historical_name=f"historical-progressive-{t.get('seed')}"
        historical_run=path.stem==historical_name and t.get("seed") in (91,137) and t.get("method")=="progressive"
        expected_corpus=analysis["historical_v2"]["corpus_sha256"] if historical_run else spec["corpus_sha256"]
        if not expected_corpus or t.get("corpus_sha256")!=expected_corpus:
            raise ValueError(f"{path}: training corpus differs")
        training[path.stem]={**t,"source_sha256":sha(path),"study":"historical_v2" if historical_run else "primary_v3"}
    analysis["training"]=training
    selection=optional(results,"selection.json")
    if selection:
        # Reconstruct the frozen native choice using only the two seed-42 development panels.
        ranks=[]
        for method in METHODS[:2]:
            m=analysis["validation"][f"{method}-42-1000"]["overall"]
            ranks.append((-m["passed"],m["mean_active_forwards"],method))
        if (selection["live_method"]!=min(ranks)[2] or selection["primary_checkpoint"]!=1000
                or selection.get("live_model")!=min(ranks)[2]+"-42"):
            raise ValueError("live selection differs from the frozen validation rule")
    analysis["selection"]=selection
    analysis["response_budget"]=optional(results,"response-budget.json")
    analysis["binding"]=optional(results,"binding/metrics.json")
    bind=analysis["binding"]
    if bind and {"pointer","v1_direct"} <= bind["arms"].keys():
        new,old=(bind["arms"][arm]["unambiguous_direct"] for arm in ("pointer","v1_direct"))
        if new["n"]!=old["n"] or new["destination_n"]!=old["destination_n"] or new["n"]<1 or new["destination_n"]<1:
            raise ValueError("unmatched binding target denominators")
        analysis["binding_target"]=dict(primary_exact=rate(new["exact"],new["n"]),
            legacy_exact=rate(old["exact"],old["n"]),pointer_destination=rate(new["destination_correct"],new["destination_n"]),
            legacy_destination=rate(old["destination_correct"],old["destination_n"]),
            meets_exact_and_destination_rule=100*new["exact"]>=95*new["n"] and new["destination_correct"]>=old["destination_correct"])
    analysis["binding_training"]=optional(results,"binding/training.json")
    analysis["demos"]=demos(results)
    analysis["binding_handwritten"]=optional(results,"binding-challenge/metrics.json")
    analysis["binding_cpu_repeat"]=optional(results,"reproduction/cpu-binding.json")
    analysis["block_edit_study"]=optional(results,"patch-study/summary.json")
    analysis["coverage_diagnostic"]=optional(results,"coverage/metrics.json")
    analysis["coverage_eligibility"]=optional(results,"coverage/eligibility.json")
    stress=optional(results,"generalization-audit.json")
    if stress:analysis["generalization_audit"]={k:v for k,v in stress.items() if k!="checks"}
    analysis["export_verification"]=optional(results,"reproduction/exports.json")
    analysis["deterministic_repeat"]=optional(results,"reproduction/determinism.json")
    analysis["infrastructure"]=optional(results,"infrastructure.json")
    return analysis


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--prior-results",type=Path,default=ROOT.parent/"native_modality_v2/results")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true",help="require all nine primary cohorts and byte-identical published metrics")
    args=parser.parse_args()
    output=args.out or args.results/"metrics.json"
    values=aggregate(args.results,args.prior_results,strict=args.check)
    content=json.dumps(values,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.check:
        if not output.is_file() or output.read_text()!=content:
            raise SystemExit(f"{output} differs from the recorded measurements")
    else:
        with tempfile.NamedTemporaryFile(mode="w",dir=output.parent,delete=False) as handle:
            handle.write(content)
            temp=Path(handle.name)
        temp.replace(output)
    print(f"{len(values['final'])}/9 primary cohorts; {len(values['validation'])} validation, {len(values['latency'])} latency, {len(values['secondary'])} secondary")


if __name__=="__main__":
    main()
