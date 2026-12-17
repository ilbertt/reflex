"""Summarize bounded native scaling results; incomplete grids cannot pass."""
import json
import math
import sys
from pathlib import Path

from .benchmark import quantile


def summarize(source):
    metadata, *grid, peak = map(json.loads, source.read_text().splitlines())
    if metadata["device"] != "Boat CPU" or peak["linux_max_rss_kib"] <= 0:
        raise ValueError("Missing CPU load or peak memory")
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
    if required:
        raise ValueError("Missing measurement cells")
    return dict(model=metadata["model"], checkpoint=metadata["identity"]["checkpoint_id"],
                device=metadata["device"], threads=metadata["threads"], precision=metadata["precision"],
                loading_s=metadata["loading_s"], **peak, cells=cells)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),sort_keys=True))
