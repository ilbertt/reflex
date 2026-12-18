"""Summarize bounded native scaling results; incomplete grids cannot pass."""
import argparse
import json
import math
from pathlib import Path

from .benchmark import quantile


def summarize(source, *, partial_gpu=False):
    metadata, *grid = map(json.loads, source.read_text().splitlines())
    if partial_gpu:
        if "gpu" not in metadata or not grid or "samples" not in grid[-1]:
            raise ValueError("Expected a GPU trace ending at a completed measurement cell")
        peak = {}
    else:
        peak = grid.pop()
    if "gpu" in metadata:
        from .gs1_provider import MODELS
        from ..native_modality_v24.service import MODELS as QWEN

        revisions = {repo: revision for repo, revision, *_ in (*MODELS.values(), *QWEN.values())}
        if (not metadata["gpu"] or revisions.get(metadata["model"]) != metadata["revision"]
                or metadata["peak_bytes"] <= 0 or metadata["load_seconds"] <= 0
                or not partial_gpu and metadata["peak_bytes"] > peak["peak_bytes"]):
            raise ValueError("Missing or inconsistent GPU model identity, load time or allocation")
        identity = dict(model=metadata["model"], checkpoint=metadata["revision"],
                        device=metadata["gpu"], loading_s=metadata["load_seconds"],
                        load_peak_bytes=metadata["peak_bytes"])
    else:
        if metadata["device"] != "Boat CPU" or peak["linux_max_rss_kib"] <= 0:
            raise ValueError("Missing CPU load or peak memory")
        identity = dict(model=metadata["model"], checkpoint=metadata["identity"]["checkpoint_id"],
                        device=metadata["device"], threads=metadata["threads"], precision=metadata["precision"],
                        loading_s=metadata["loading_s"])
    required = {(n,p,b) for n in (2,8,16) for p in (0,40) for b in (1,4)}
    cells = []
    for record in grid:
        n,p,b = (record[k] for k in ("candidates","padding","batch"))
        required.remove((n,p,b))
        samples = record["samples"]
        if len(samples) != 10:
            raise ValueError("Not ten retained measurements")
        errors, times, tokens = [], [], []
        correct = 0
        for i,sample in enumerate(samples,1):
            if (sample["target"] != (i*5+1)%n or sample["reversed"] != (i%2 == 0)
                    or len(sample["answers"]) != b or not 0 < sample["ms"] < math.inf):
                raise ValueError("Unexpected microbenchmark sample")
            times.append(sample["ms"])
            tokens.append(sample["input_tokens"])
            for reply in sample["answers"]:
                scores = reply["scores"]
                if len(scores) != n or not all(map(math.isfinite,scores)):
                    raise ValueError("Invalid scores")
                best = scores.index(max(scores))
                prediction = n-1-best if sample["reversed"] else best
                hit = prediction == sample["target"]
                confidence = 1/sum(math.exp(x-scores[best]) for x in scores)
                error = (confidence-int(hit))**2
                if hit != reply["correct"] or not math.isclose(error,reply["squared_error"]):
                    raise ValueError("Confidence grade disagrees")
                errors.append(error)
                correct += hit
        cells.append(dict(candidates=n, padding=p, batch=b, token_range=[min(tokens),max(tokens)],
                          latency_ms=[round(quantile(times,q),2) for q in (.5,.95)],
                          reused_tokens=sum(s["reused"] for s in samples), correct=correct,
                          answers=len(errors), mse=round(sum(errors)/len(errors),8)))
    if partial_gpu:
        identity.update(complete=False, missing_cells=sorted(required))
    elif required:
        raise ValueError("Missing measurement cells")
    return dict(**identity, **peak, cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--partial-gpu", action="store_true", help="Report completed cells, never a full-grid pass")
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace, partial_gpu=args.partial_gpu), sort_keys=True))
