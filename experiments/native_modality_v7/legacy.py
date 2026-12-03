"""Regenerate the original v6 literal scheduling policy for the host comparison."""
import argparse
import gzip
import json
from pathlib import Path

from experiments.native_modality_v6 import scheduler, suite


def baseline(models):
    label = json.loads((models/"selection.json").read_text())["selected"]
    case = suite.cases("live")[0]
    catalog = suite.catalog(case)
    packets, _ = scheduler.load_emitter(models/label)(case.prompt, catalog, 0)
    with gzip.open(models/label/"records.json.gz","rt") as source:
        archived = next(row for row in json.load(source) if row["id"] == case.id)
    assert packets == archived["packets"]
    return dict(adapter=label, prompt=case.prompt, catalog=catalog, packets=packets,
                original_semantics=archived["score"]["success"])


if __name__ == "__main__":
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.write_text(json.dumps(baseline(a.models),indent=2,sort_keys=True)+"\n")
