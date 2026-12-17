"""Bounded provider pilot. Synthetic microbenchmarks, never the scored panel."""
import argparse
import json
import math
import resource
import threading
import time
from pathlib import Path

from .gs1_provider import GS1Provider, MODELS
from .service import Scorer, load


def quantile(values, q):
    return sorted(values)[math.ceil(q*len(values))-1]


def bench(provider, device=None):
    cancel = threading.Event()
    for size in (2, 8, 16):
        for padding in (0, 40):
            for batch in (1, 4):
                values = []
                labels = [str(x) for x in range(size)]
                for step in range(11):
                    target = (step*5+1) % size
                    choices = labels if step % 2 else labels[::-1]
                    messages = [{"role": "user", "content":
                                 "An unrelated register is idle. "*padding+f"Select value {target}."}]
                    if device is not None:
                        device.synchronize()
                    start = time.perf_counter()
                    if isinstance(provider, GS1Provider):
                        replies = list(provider.choose_questions(messages, [
                            {"id": str(i), "instructions": "Select the requested value.", "choices": choices}
                            for i in range(batch)
                        ], cancel).values())
                    else:
                        replies = [provider.choose(messages, choices, cancel) for _ in range(batch)]
                    if device is not None:
                        device.synchronize()
                    elapsed = (time.perf_counter()-start)*1000
                    if step == 0:
                        continue
                    answers = []
                    for answer in replies:
                        scores = answer["scores"]
                        confidence = 1/sum(math.exp(x-max(scores)) for x in scores)
                        correct = choices[answer["index"]] == str(target)
                        answers.append(dict(correct=correct, confidence=confidence,
                                            squared_error=(confidence-int(correct))**2, scores=scores))
                    joint = isinstance(provider, GS1Provider)
                    totals = replies[:1] if joint else replies
                    values.append(dict(ms=elapsed, service_ms=sum(r["ms"] for r in totals),
                                       target=target, reversed=not step % 2,
                                       input_tokens=sum(r["prefill"]+r["reused"] for r in totals),
                                       reused=sum(r["reused"] for r in totals), answers=answers))
                times = [v["ms"] for v in values]
                yield dict(candidates=size, padding=padding, batch=batch,
                           submission="joint" if isinstance(provider, GS1Provider) and batch > 1 else "serial",
                           p50_ms=quantile(times, .5), p95_ms=quantile(times, .95), samples=values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--model", choices=["14b", *MODELS])
    sources.add_argument("--port", type=int)
    sources.add_argument("--boat-cpu", type=Path, help="Verified GS1-0.8B snapshot on a Boat host")
    opts = parser.parse_args()
    device = None
    if opts.model:
        import torch
        device = torch.cuda
        provider, metadata = load(opts.model)
    elif opts.boat_cpu:
        from .local import load as load_cpu
        provider, metadata = load_cpu(opts.boat_cpu)
        metadata.update(device="Boat CPU", precision="fp32", threads=2)
    else:
        provider = Scorer(opts.port)
        metadata = {"remote": True}
    try:
        with opts.out.open("x") as stream:
            print(json.dumps(metadata), file=stream, flush=True)
            for trial in bench(provider, device):
                print(json.dumps(trial), file=stream, flush=True)
            if device is not None:
                print(json.dumps({"peak_bytes": device.max_memory_allocated()}), file=stream)
            if opts.boat_cpu:
                print(json.dumps({"linux_max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),
                      file=stream, flush=True)
    finally:
        if isinstance(provider, GS1Provider):
            provider.close()
        elif isinstance(provider, Scorer):
            provider.cancel()


if __name__ == "__main__":
    main()
