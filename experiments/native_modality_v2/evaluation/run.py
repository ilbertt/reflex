"""Paired greedy and sampled generation in the bounded Reflex frame runtime."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

V2 = Path(__file__).resolve().parents[1]
V1 = V2.parent / "native_modality_v1"
ABI = V2.parent / "native_computational_abi"
sys.path[:0] = [str(V2), str(V1), str(ABI)]
SPLITS = ("train", "validation", "test", "held_out_family")


def read_rows(path):
    with Path(path).open() as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"duplicate corpus identifiers in {path}")
    return rows


def select(rows, splits, limit=0, ids=None):
    from evaluate import panel
    if ids:
        by_id = {r["id"]:r for r in rows if r["split"] in splits}
        if limit or len(set(ids))!=len(ids) or set(ids)-by_id.keys():
            raise ValueError("explicit IDs must be unique, in the requested splits, and used without --limit")
        selected = [by_id[i] for i in ids]
        if set(splits)!={r["split"] for r in selected}:
            raise ValueError("each requested split requires at least one selected ID")
        return selected
    result = []
    for split in splits:
        cohort = panel(rows, split, limit)
        if not cohort:
            raise ValueError(f"empty {split} cohort")
        result.extend(cohort)
    return result


def sha(content):
    return hashlib.sha256(content).hexdigest()


def verifier_hashes():
    return {str(path.relative_to(V2.parent)):sha(path.read_bytes())
            for path in (V2/"data/benchmark.py",V1/"corpus.py",ABI/"frame.py")}


@contextmanager
def numeric_guard(engine):
    """Disable text decoding/conversion throughout generation and numerical linking."""
    import convert
    import modeling
    import reference
    def forbidden(*args, **kwargs):
        raise AssertionError("textual program operation in the numerical path")
    interfaces = [(engine.tokenizer, "decode"), (engine.tokenizer, "batch_decode"),
                  (modeling, "semantic_spelling"), (convert, "convert"), (reference, "assemble"),
                  (reference, "assemble_measured")]
    with ExitStack() as stack:
        for owner, name in interfaces:
            stack.enter_context(patch.object(owner, name, forbidden))
        yield [name for _, name in interfaces]


@contextmanager
def forward_counter(engine):
    observed = [0]
    def count(_module,_inputs):
        observed[0] += 1
    with engine.lm.model.register_forward_pre_hook(count):
        yield observed


def construct(output, arm):
    """Dispatch numerical model outputs in process. Timing excludes post-hoc syntax auditing."""
    if arm == "native":
        from native_path import metrics_link
        words = output["ids"]
        if ("source" in output or "raw" in output or not isinstance(words, list)
                or any(type(word) is not int for word in words)):
            raise ValueError("native output must be a list of integer IDs")
        code, stats = metrics_link(words)
        return code, stats, stats["dispatch_ns"]
    from reference import assemble_measured
    start = time.perf_counter_ns()
    result = assemble_measured(output["source"])
    duration = time.perf_counter_ns() - start
    if not result.code:
        raise ValueError("empty assembly program")
    return result.code, {"parse_encode_link_ns": result.parse_encode_relocate_ns,
                         "guest_setup_ns": result.guest_setup_ns, "instructions": result.instructions}, duration


def score(row, output, arm, *, hidden=True, seed=None):
    from data.benchmark import verify
    outcome = dict(encoded=False, functional_pass=False, valid_abi=None, frames=0, error=None)
    if arm == "native":
        from grammar import Grammar
        state = Grammar()
        try:
            for word in output["ids"]:
                state.push(word)
            outcome["valid_abi"] = state.done
        except ValueError:
            outcome["valid_abi"] = False
    start = time.perf_counter_ns()
    try:
        code, stats, duration = construct(output, arm)
    except (ValueError, KeyError, IndexError, UnicodeError) as error:
        outcome.update(category="length" if output["stop_reason"] == "length" else "invalid_program",
                       error=str(error), construction_ns=time.perf_counter_ns() - start)
        return outcome
    verify_start = time.perf_counter_ns()
    observed = verify(row, code, hidden=hidden, seed=seed)
    correct = bool(observed["functional_pass"])
    complete = output["stop_reason"] == ("commit" if arm == "native" else "eos")
    outcome.update(encoded=True, code_sha256=sha(code), code_bytes=len(code), link=stats,
                   construction_ns=duration, execution_ns=time.perf_counter_ns() - verify_start,
                   behavior_pass=correct, functional_pass=correct and complete,
                   frames=observed["frames"], error=observed.get("error"), verifier=observed,
                   category=(output["stop_reason"] if not complete else "pass" if correct else "execution_failure"))
    return outcome


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z*z/n
    middle = (p + z*z/(2*n)) / denominator
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0., middle-radius), min(1., middle+radius)]


def summary(records):
    reports = {}
    for split in sorted({r["split"] for r in records}):
        cohort = [r for r in records if r["split"] == split]
        greedy = [r for r in cohort if r["trial"] == 0]
        passed = sum(r["functional_pass"] for r in greedy)
        latencies = [r["prompt_to_image_s"] for r in greedy if r["encoded"]]
        sampled = defaultdict(list)
        for rec in cohort:
            if rec["trial"]:
                sampled[rec["id"]].append(rec)
        item = dict(tasks=len(greedy), greedy_passed=passed, greedy_wilson_95=wilson(passed,len(greedy)),
                    greedy_linked=sum(r["encoded"] for r in greedy),
                    greedy_valid_abi=sum(r["valid_abi"] for r in greedy) if greedy[0]["arm"]=="native" else None,
                    greedy_failure_categories=dict(Counter(r["category"] for r in greedy)),
                    mean_output_ids=statistics.mean(len(r["ids"]) for r in greedy),
                    mean_neural_passes=statistics.mean(r["passes"] for r in greedy),
                    actual_batch_neural_calls=sum(r.get("measured_batch_forward_calls",r["batch_passes"])
                                                  for r in greedy if r["batch_index"]==0),
                    forward_calls_source=("transformer_hook" if all("measured_batch_forward_calls" in r for r in greedy)
                                          else "decoder_steps"),
                    median_generation_s=statistics.median(r["generation_s"] for r in greedy),
                    median_linked_construction_ns=statistics.median(r["construction_ns"] for r in greedy if r["encoded"]) if latencies else None,
                    median_linked_prompt_to_image_s=statistics.median(latencies) if latencies else None)
        if sampled:
            counts = {len(attempts) for attempts in sampled.values()}
            if len(counts) != 1 or len(sampled) != len(greedy):
                raise ValueError("incomplete sampling panel")
            wins = sum(any(r["functional_pass"] for r in rows) for rows in sampled.values())
            item.update(k=counts.pop(), sampled_any_passed= wins, sampled_any_wilson_95=wilson(wins,len(greedy)),
                        first_sample_passed=sum(rows[0]["functional_pass"] for rows in sampled.values()))
        reports[split] = item
    return reports


def evaluate(engine, rows, args):
    records = []
    guard = numeric_guard(engine) if args.arm == "native" else nullcontext([])
    with args.out.open("x") as log, guard as forbidden:
        # Keep split boundaries at batch boundaries for comparable latency and call counts.
        for split in args.splits:
            cohort = [r for r in rows if r["split"] == split]
            for trial in range(1+args.samples):
                for start in range(0,len(cohort),args.batch_size):
                    batch = cohort[start:start+args.batch_size]
                    seed = args.seed + 100000 * trial + start
                    with forward_counter(engine) as calls:
                        tic = time.perf_counter()
                        outputs = engine.generate([r["prompt"] for r in batch], args.max_tokens,
                                                  constrained=True, temperature=args.temperature if trial else 0.,
                                                  top_k=args.top_k if trial else 0, seed=seed)
                        wall = time.perf_counter()-tic
                    if any(r["batch_passes"]!=calls[0] for r in outputs):
                        raise RuntimeError("decoder step count and observed transformer forward calls differ")
                    for index, (row, output) in enumerate(zip(batch, outputs, strict=True)):
                        metrics = score(row, output, args.arm, hidden=split != "train")
                        saved = {k:row[k] for k in ("id","prompt","family","split")}
                        saved.update(output, **metrics, arm=args.arm, trial=trial, sampling_seed=seed,
                                     temperature=args.temperature if trial else 0., top_k=args.top_k if trial else 0,
                                     batch_index=index, batch_size=len(batch), batch_wall_s=wall,
                                     measured_batch_forward_calls=calls[0],
                                     disabled_text_interfaces=forbidden, max_tokens=args.max_tokens)
                        # The engine's decoder timing excludes prompt tokenization. Wall includes
                        # tokenizer, padding, generation and output collection for the actual batch.
                        saved["prompt_to_image_s"] = wall + metrics["construction_ns"]/1e9 if metrics["encoded"] else None
                        log.write(json.dumps(saved,separators=(",",":"))+"\n")
                        records.append(saved)
                    log.flush()
                    print(split, "trial", trial, start+len(batch), "/", len(cohort), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone",required=True)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--arm",choices=("assembly","native"),required=True)
    parser.add_argument("--corpus",type=Path,default=V2/"data/verified.jsonl")
    parser.add_argument("--splits",nargs="+",choices=SPLITS,default=["validation"])
    parser.add_argument("--limit",type=int,default=0,help="tasks per split, 0 means all")
    parser.add_argument("--ids",nargs="+",help="exact paired task IDs, in requested order, without --limit")
    parser.add_argument("--samples",type=int,default=0,help="stochastic attempts per task in addition to greedy")
    parser.add_argument("--temperature",type=float,default=.7)
    parser.add_argument("--top-k",type=int,default=20)
    parser.add_argument("--seed",type=int,default=7123)
    parser.add_argument("--max-tokens",type=int,default=256)
    parser.add_argument("--batch-size",type=int,default=12)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if (args.batch_size < 1 or args.samples < 0 or args.max_tokens < 1 or args.limit < 0
            or args.temperature <= 0 or args.top_k < 0 or len(set(args.splits)) != len(args.splits)):
        parser.error("invalid panel or generation settings")
    if args.arm=="native" and not args.adapter:
        parser.error("native evaluation requires an adapter")
    if args.out.exists() or args.out.with_suffix(".summary.json").exists():
        parser.error("output already exists")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows = select(read_rows(args.corpus),args.splits,args.limit,args.ids)
    from modeling import load_for_inference
    engine = load_for_inference(args.backbone,args.adapter,args.arm)
    if args.arm=="assembly" and not args.adapter:
        from calibration import SYSTEM
        engine.prompt_ids = lambda prompt: engine.tokenizer.apply_chat_template(
            [{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
            tokenize=True,add_generation_prompt=True,return_dict=False)
    records = evaluate(engine, rows, args)
    adapter_file = (args.adapter/"adapter.pt" if args.adapter and args.adapter.is_dir() else args.adapter)
    result = dict(cohorts=summary(records),corpus_sha256=sha(args.corpus.read_bytes()),verifier_sha256=verifier_hashes(),
                  adapter_sha256=sha(adapter_file.read_bytes()) if adapter_file else None,
                  config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    args.out.with_suffix(".summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["cohorts"]),flush=True)


if __name__=="__main__":
    main()
