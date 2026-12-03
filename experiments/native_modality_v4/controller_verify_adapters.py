"""Fresh neural predictions from exported compact controllers, compared to recorded outputs."""
import argparse
import gzip
import json
from pathlib import Path

import torch

from . import corpus
from .controller_model import Controller
from .controller_run import learned_library, panel


def verify(root, device):
    with gzip.open(root/"evaluation.json.gz", "rt") as source:
        recorded = json.load(source)
    model, config = Controller.load(root/"adapter.safetensors", device)
    if config.get("input_encoder") not in (None, "hashed", "hashed_lexical"):
        raise ValueError("This verifier requires the standalone lexical-feature controller.")
    if config != recorded["config"]:
        raise ValueError("adapter configuration differs from the evaluation record")
    bank, helpers = learned_library(model, config)
    differences = []
    def compare(key, old, new, fields):
        mismatches = [name for name in fields if old.get(name) != new.get(name)]
        if mismatches:
            differences.append(dict(case=key, fields=mismatches))
        return not mismatches
    fields = ("packets", "receipts", "native_packets", "parser_calls", "completed",
              "forward_passes", "lexical_tokens", "final_image_sha256")
    matching_helpers = sum(compare(row["prompt"], old, row, (*fields, "accepted"))
                           for row, old in zip(helpers, recorded["helper_generation"]))
    total = matched = functional = 0
    for split in ("validation","test"):
        fresh = panel(model, config, corpus.cases(split), "primary", bank)
        old_rows = recorded["trials"][split+"/primary"]
        if len(fresh) != len(old_rows):
            raise ValueError("wrong number of stored primary trials")
        for row, old in zip(fresh, old_rows):
            if old["case"] != row["case"]:
                raise ValueError("recorded and regenerated case IDs differ")
            matched += compare(row["case"], old["generation"], row["generation"], fields)
            functional += compare(row["case"], old, row, ("execution",))
            total += 1
    return dict(model=root.name, examples=total, exact_predictions=matched,
                identical_functional_records=functional, exact_helper_predictions=matching_helpers,
                exported_helper_count=len(bank), differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reports = []
    for path in args.paths:
        report = verify(path, args.device)
        reports.append(report)
        print(json.dumps(report), flush=True)
    if args.output:
        args.output.write_text(json.dumps(reports, indent=2)+"\n")
    if args.require_exact and any(r["differences"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
