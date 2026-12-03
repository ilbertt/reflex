"""Independently reload all five exported policies and regenerate fixed cold storage requests."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch

from . import corpus
from .controller import digest, save_json
from .controller_model import Controller
from .controller_run import learned_library, live_demo, panel
from .request_encoder import DESIGN, RequestEncoder


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def compare(observed, original):
    enc = observed["request_encoder"]
    fields = ("completed", "error", "lexical_tokens", "forward_passes", "parser_calls", "native_packets",
              "packets", "receipts", "interventions", "final_image_sha256")
    same = {key: observed.get(key) == original.get(key) for key in fields}
    same["feature_sha256"] = enc["feature_sha256"] == original["request_encoder"]["feature_sha256"]
    return dict(matched=all(same.values()), equivalent=same,
                actual_packets_sha256=sha(observed["packets"]), archived_packets_sha256=sha(original["packets"]),
                actual_receipts_sha256=sha(observed["receipts"]), image_sha256=observed["final_image_sha256"],
                forward_calls=observed["forward_passes"], controller_seconds=observed["controller_seconds"],
                seconds=observed["seconds"], actual_encoder=enc,
                cold=enc["mode"]=="live_fresh" and enc["forward_calls"]==1 and not enc["cache_hit"])


def cold_run(model_dir, output, device):
    torch.set_num_threads(1)
    encoder = RequestEncoder(model_dir, device)
    test = min((c for c in corpus.cases("test") if c.cohort=="independent_wording"), key=lambda c:c.key)
    result = dict(encoder=encoder.spec, fixed_test_case=test.key, model_loads=1, runs={})
    for arm, seed in DESIGN:
        name = f"{arm}-{seed}"
        folder = output/name
        with gzip.open(folder/"evaluation.json.gz","rt") as f:
            original=json.load(f)
        model, config = Controller.load(folder/"adapter.safetensors", device)
        if config["request_encoder"] != encoder.spec or config != original["config"]:
            raise ValueError(f"{name} source mismatches")
        model.request_encoder = encoder
        encoder.new_stage("evaluation", None)
        with encoder.fresh_requests():
            bank, helpers = learned_library(model, config)
            actual = panel(model, config, [test], "primary", bank)[0]
            demo = live_demo(model, config, bank)
        old = next(r for r in original["trials"]["test/primary"] if r["case"] == test.key)
        old_helpers = {x["slot"]:x for x in original["helper_generation"]}
        checks = {"helper_"+str(x["slot"]):compare(x,old_helpers[x["slot"]]) for x in helpers}
        checks[test.key]=compare(actual["generation"], old["generation"])
        for phase in ("first","second"):
            checks["live_"+phase]=compare(demo[phase]["generation"],original["demo"][phase]["generation"])
        same_demo = {field:demo[field]==original["demo"][field]
                     for field in ("first_arrivals","second_arrivals","preserved","invalid_candidate",
                                   "event_worker_neural_modules","independent_event_processes")}
        for phase in ("first","second"):
            same_demo[phase+"_execution"]=demo[phase]["execution"]==original["demo"][phase]["execution"]
        library_matches = sha(bank)==sha({int(k):v for k,v in original["library"].items()})
        case_matches=actual["execution"]==old["execution"]
        matched=all(x["matched"] and x["cold"] for x in checks.values()) and all(same_demo.values())
        row = dict(matches=matched and library_matches and case_matches, library_matches=library_matches,
                   case_execution_matches=case_matches, live_state_matches=same_demo, requests=checks,
                   adapter_sha256=digest(folder/"adapter.safetensors"), archive_sha256=digest(folder/"evaluation.json.gz"))
        result["runs"][name]=row
        save_json(output/"cold-verification.json", result)
        print(f"Cold independent check {name}: {row['matches']}", flush=True)
    if not all(row["matches"] for row in result["runs"].values()):
        raise RuntimeError("cold verification differences recorded for inspection")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    cold_run(a.model,a.output,a.device)
