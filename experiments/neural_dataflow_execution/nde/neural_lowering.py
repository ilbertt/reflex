"""Lower successful neural-generated execution traces and verify on RV32I."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataflow import DFAction
from .evaluate import rollout
from .lower import differential, trace_to_program
from .model import load_checkpoint
from .tasks import load_split


def run(checkpoint, data, out, split="test", limit=192, device="cpu"):
    model, metadata = load_checkpoint(checkpoint, device)
    scenarios = load_split(data, split)[:limit]
    rows = []
    for scenario in scenarios:
        rollout_result = rollout(model, scenario, device, capture=True)
        if not rollout_result["success"]: continue
        actions = [DFAction.from_dict(r["predicted"]) for r in rollout_result["records"]]
        try:
            program = trace_to_program(actions, scenario.initial_machine())
            matched = differential(program, scenario.initial_machine())
            rows.append({"scenario_id": scenario.scenario_id, "neural_steps": len(actions),
                         "unrolled_static_actions": len(program.instructions),
                         "rv32_matched": matched,
                         "components": scenario.components})
        except Exception as exc:
            rows.append({"scenario_id": scenario.scenario_id, "rv32_matched": False,
                         "error": f"{type(exc).__name__}: {exc}"})
    result = {"checkpoint": checkpoint, "split": split, "evaluated_scenarios": len(scenarios),
              "successful_neural_traces": len(rows),
              "matched": sum(r["rv32_matched"] for r in rows),
              "scope": "Same-input unrolled neural traces; resolved branches omitted. Static loop programs are tested separately.",
              "traces": rows}
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="experiments/neural_dataflow_execution/results/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=192)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.data, args.out, args.split, args.limit,
                         args.device), indent=2))


if __name__ == "__main__": main()
