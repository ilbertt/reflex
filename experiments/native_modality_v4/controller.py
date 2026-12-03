"""Fit, export and evaluate bounded storage controllers. Invoke as a Python module."""
import argparse
from contextlib import nullcontext
from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from . import corpus
from .controller_codec import request_features
from .controller_data import Batches, make_dataset
from .controller_model import Controller
from .controller_run import learned_library, live_demo, panel, synchronize


ARMS = ("direct", "progressive", "assembly", "memory", "interactive", "interactive_memory")


def save_json(path, obj):
    with path.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def write_records(path, obj):
    with path.open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
            zipped.write(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())


def digest(path):
    with path.open("rb") as source:
        h = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024*1024), b""):
            h.update(chunk)
        return h.hexdigest()


def training_cases(coverage):
    cases = corpus.cases("train")
    if coverage == "full":
        return cases
    alternatives = [case for case in cases if case.law == "type"]
    it = iter(alternatives)
    # Keep the matched sampler slots and input layout seeds. Their labels and
    # requests change to an equally frequent simple file-type grouping task.
    return [replace(case, law="type", prompt=next(it).prompt) if case.law == "date" else case
            for case in cases]


def fit(args, root, *, encoder=None):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cudnn.benchmark = False
    memory = args.arm in ("memory", "interactive_memory")
    feedback = args.arm in ("interactive", "interactive_memory")
    cases = training_cases(args.coverage)
    examples = make_dataset(cases, memory, feedback)
    features = request_features if encoder is None else encoder.features
    native = Batches(examples, False, device, features) if args.arm != "assembly" else None
    lexical = Batches(examples, True, device, features) if args.arm in ("assembly", "progressive") else None
    config = dict(arm=args.arm, seed=args.seed, coverage=args.coverage,
                  hidden=args.hidden, memory=memory, feedback=feedback, steps=args.steps,
                  batch=args.batch, lr=args.lr, selection="fixed final update")
    if encoder is not None:
        config["request_encoder"] = encoder.spec
    model = Controller(args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    rng = np.random.default_rng(args.seed)
    history = []
    positions = 0
    synchronize(device)
    start = time.perf_counter()
    for update in range(1, args.steps+1):
        use_text = args.arm == "assembly" or (args.arm == "progressive" and update <= args.steps//3)
        source = lexical if use_text else native
        indices = rng.integers(0, len(examples), size=args.batch)
        requests, prev, obs, catalog, targets = source.get(indices)
        loss = model.loss(model.language(requests), prev, obs, catalog, targets, use_text)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        positions += int(source.lengths[indices].sum())
        if update == 1 or update % 100 == 0 or update == args.steps:
            sample = dict(update=update, loss=round(float(loss.detach()), 6),
                          lexical=use_text, positions=positions)
            history.append(sample)
            print(json.dumps(sample), flush=True)
    synchronize(device)
    elapsed = time.perf_counter() - start
    root.mkdir(exist_ok=True, parents=True)
    model.save(root / "adapter.safetensors", config)
    save_json(root/"training.json", dict(**config, config=config, history=history,
              trainable=sum(p.numel() for p in model.parameters()), optimization_seconds=elapsed,
              targets=positions, targets_per_second=positions / elapsed,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
              software=dict(python=platform.python_version(), torch=torch.__version__, device=str(device)),
              gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
              examples=len(examples), distinct_requests=len(cases), laws=dict(Counter(c.law for c in cases)),
              adapter_sha256=digest(root/"adapter.safetensors")))


def compact(trials):
    def totals(rows):
        return dict(n=len(rows), passed=sum(r["execution"]["success"] for r in rows),
                    initial=sum(r["execution"]["initial"] for r in rows),
                    future=sum(r["execution"]["future"] for r in rows),
                    preserved=sum(r["execution"]["preservation"] for r in rows),
                    model_free_events=sum(r["execution"]["events"] for r in rows),
                    correct_future_events=sum(sum(state["success"] for state in r["execution"]["future_states"])
                                              for r in rows),
                    passes=sum(r["generation"]["forward_passes"] for r in rows),
                    generation_seconds=round(sum(r["generation"]["seconds"] for r in rows), 6),
                    fully_emitted=sum(r["generation"]["completed"] for r in rows),
                    observed_refusals=sum(sum(p[0]!=0 for p in r["generation"]["receipts"]) for r in rows))
    summary = totals(trials)
    summary["cohorts"] = {name: totals([r for r in trials if r["cohort"]==name])
                          for name in sorted({r["cohort"] for r in trials})}
    selections = [r["selection"] for r in trials if r.get("selection", {}).get("expected")]
    summary["selection"] = dict(exact=sum(x["exact"] for x in selections), n=len(selections))
    return summary


def evaluate(args, root, *, encoder=None):
    model, config = Controller.load(root/"adapter.safetensors", args.device)
    if config.get("request_encoder") != (None if encoder is None else encoder.spec):
        raise ValueError("evaluation needs the same request encoder as fitting")
    model.request_encoder = encoder
    library, checks = learned_library(model, config)
    conditions = ["primary"]
    if config["seed"] == 42 and config["coverage"] == "full":
        if config["memory"]:
            conditions += ["reference_library", "oracle_selection"]
        if config["feedback"]:
            conditions += ["no_feedback", "fault_feedback", "fault_no_feedback"]
    trials = {}
    splits = ("validation",) if args.validation_only else ("validation", "test")
    for split in splits:
        cases = corpus.cases(split)
        for condition in (["primary"] if split == "validation" else conditions):
            key = split+"/"+condition
            trials[key] = panel(model, config, cases, condition, library)
            result = compact(trials[key])
            print(f"{key} passed={result['passed']}/{result['n']}", flush=True)
    with encoder.fresh_requests() if encoder is not None else nullcontext():
        demo = None if args.validation_only else live_demo(model, config, library)
    records = dict(config=config, library=library, helper_generation=checks, trials=trials, demo=demo)
    basename = "validation" if args.validation_only else "evaluation"
    archive = root/(basename+".json.gz")
    write_records(archive, records)
    summaries = {key:compact(attempts) for key, attempts in trials.items()}
    save_json(root/(basename+"-summary.json"), dict(config=config, helper_slots=sorted(library),
              panels=summaries, sha256=digest(archive), demo=None if demo is None else dict(
              constructed=demo["first"]["execution"]["success"], modified=demo["second"]["execution"]["success"],
              preserved=demo["preserved"], rejected=demo["invalid_candidate"]["rejected"],
              first_arrivals=sum(r["state"]["success"] for r in demo["first_arrivals"]),
              second_arrivals=sum(r["state"]["success"] for r in demo["second_arrivals"]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate", "both"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, default="direct")
    parser.add_argument("--coverage", choices=("full","without_date"), default="full")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage in ("fit", "both"):
        fit(args, args.output)
    if args.stage in ("evaluate", "both"):
        evaluate(args, args.output)


if __name__ == "__main__":
    main()
