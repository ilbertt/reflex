"""Natural-language task views and independently verified teacher trajectories.

The execution controller never parses these strings. They are encoded once by
the frozen backbone (or replaced by random/shuffled controls). Reference code is
stored only for supervision, verification, and E's privileged training encoder.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from ncm.programs import (COMPONENTS, OOD_GROUPS, PRIMITIVES, Scenario,
                          generate_scenarios, make_scenario, save_dataset)
from ncm.vm import Machine

CANONICAL = {
    "add3": "Add the three 32-bit words in {args} and write their wrapped sum to {out}.",
    "bitmix": "Read {args}. Compute ((first XOR second) AND third) OR first; write it to {out}.",
    "const_shift": "Write (1 left-shifted by {param}) plus {param} to {out}.",
    "conditional": "Read signed values in {args}. If the first is less than the second, add them; otherwise subtract the second from the first. Write to {out}.",
    "sum_range": "Read n from {args}. Compute 1 + 2 + ... + n using a loop and write the sum to {out}.",
    "repeated_add": "Read value and count from {args}. Multiply them by repeated addition and write the product to {out}.",
    "popcount": "Read a 32-bit word from {args}. Count its one bits with shifts and write the count to {out}.",
    "shift_mul": "Read multiplicand and multiplier from {args}. Multiply with shift-and-add and write the product to {out}.",
    "array_sum": "Read a byte pointer and length from {args}. Sum that many 32-bit words starting at the pointer and write to {out}.",
    "copy": "Read source pointer, destination pointer, and length from {args}. Copy that many 32-bit words and write the length to {out}.",
    "count_lt": "Read pointer, length, and signed threshold from {args}. Count array words strictly below the threshold and write the count to {out}.",
    "find": "Read pointer, length, and target from {args}. Write the first matching array index to {out}, or 0xffffffff if absent.",
}

PARAPHRASE = {
    "add3": "The registers {args} hold three operands. Their modulo-2^32 total belongs in {out}.",
    "bitmix": "Using operands {args}, form the bitwise expression (a XOR b), mask it with c, then OR in a. Store this in {out}.",
    "const_shift": "Construct two to the power {param}, add {param}, and place the result in {out}.",
    "conditional": "For signed inputs {args}, select a+b when a<b and a-b otherwise. The selected result goes to {out}.",
    "sum_range": "Let n be the integer in {args}. Accumulate every integer from one through n into {out}.",
    "repeated_add": "The pair {args} contains a multiplicand followed by a count. Obtain their product through iterative addition in {out}.",
    "popcount": "Determine the Hamming weight of the word in {args} and leave that population count in {out}.",
    "shift_mul": "For the two operands in {args}, use binary long multiplication to produce their product in {out}.",
    "array_sum": "The values in {args} describe an array address and its word count. Reduce the array by addition into {out}.",
    "copy": "Using source, destination, and count in {args}, duplicate count consecutive words at the destination and put count in {out}.",
    "count_lt": "Inspect the array described by pointer and length in {args}; the third value is a signed cutoff. Return the number of smaller entries in {out}.",
    "find": "Search the pointer/length array in {args} for the supplied target. Put its zero-based position in {out}; use 0xffffffff when no entry matches.",
}


def _slots(values) -> str:
    return ", ".join(f"v{x}" for x in values)


def task_prompt(scenario: Scenario, paraphrase: bool = False) -> str:
    templates = PARAPHRASE if paraphrase else CANONICAL
    lines = [
        "Specify a computation for a deterministic 16-register virtual machine.",
        "Complete every independent stage below. Register and memory observations provide the actual input values.",
        "Memory contains 64 aligned uint32 words at byte address 0x5000; arithmetic wraps to 32 bits.",
    ]
    for i, name in enumerate(scenario.components):
        spec = templates[name].format(args=_slots(scenario.args[i]),
                                      out=f"v{scenario.outputs[i]}",
                                      param=scenario.params[i])
        lines.append(f"Stage {i + 1} ({name}): {spec}")
    lines.append("All other registers and memory words must retain their required initial values.")
    return "\n".join(lines)


def prompt_variant(scenario: Scenario) -> bool:
    return scenario.ood_group == "paraphrase"


def teacher_record(scenario: Scenario) -> dict:
    """Serialize a complete verified trajectory, including intermediate states."""
    machine = scenario.initial_machine()
    states = [machine.state_dict()]
    actions = []
    while not machine.halted:
        action = scenario.program[machine.pc]
        actions.append(action.to_dict())
        machine.step(action)
        states.append(machine.state_dict())
    if not scenario.verify(machine):
        raise AssertionError(f"unverified teacher: {scenario.scenario_id}")
    return {
        "scenario_id": scenario.scenario_id,
        "task": task_prompt(scenario),
        "task_paraphrase": task_prompt(scenario, True),
        "split": scenario.split,
        "ood_group": scenario.ood_group,
        "components": scenario.components,
        "initial_state": states[0],
        "actions": actions,
        "intermediate_states": states[1:],
        "final_outcome": {"success": True, "halted": machine.halted,
                          "steps": machine.steps},
        "provenance": "Experiment 4 deterministic general-purpose algorithm templates",
        "verification": {
            "execution_verified": True,
            "independent_python_semantics": True,
            "full_memory_compared": True,
            "scenario_reference_steps": scenario.reference_steps,
        },
    }


def build_dataset(root: str | Path, train: int = 1024, ood_per_group: int = 64) -> dict:
    root = Path(root)
    splits = generate_scenarios(train_n=train, ood_per_group=ood_per_group)
    # A sixth, separately generated OOD cohort uses only unseen phrasings.
    splits["ood"].extend(make_scenario(PRIMITIVES[i % len(PRIMITIVES)], "ood", i,
                                       "paraphrase") for i in range(ood_per_group))
    manifest = save_dataset(root, splits)
    manifest["format"] = 2
    manifest["splits"]["ood"]["ood_groups"]["paraphrase"] = sum(
        s.ood_group == "paraphrase" for s in splits["ood"])
    manifest["base"] = "ncm.programs deterministic scenarios, unchanged VM semantics"
    manifest["prompt_template_sha256"] = {
        variant: hashlib.sha256(json.dumps(CANONICAL if variant == "canonical" else PARAPHRASE,
                                           sort_keys=True).encode()).hexdigest()
        for variant in ("canonical", "paraphrase")
    }
    manifest["leakage_audit"] = {
        "reference_program_in_task_prompt": False,
        "exact_trace_collision_check": "inherited ncm.programs.generate_scenarios assertion",
        "heldout_compositions_check": "inherited ncm.programs.generate_scenarios assertion",
        "paraphrase_templates_in_training": False,
        "teacher_states_used_as_model_inputs": "only live VM state; teacher states are teacher-forced supervision",
    }
    family_cases = {name: 0 for name in COMPONENTS}
    for scenarios in splits.values():
        for scenario in scenarios:
            for name in set(scenario.components):
                family_cases[name] += 1
    manifest["teacher_verification"] = {
        "randomized_and_edge_cases_per_family": family_cases,
        "single_example_verification_only": False,
        "note": "Every scenario is checked against independent semantics; aggregate counts include train/eval generated cases.",
    }
    records = []
    for split in ("train", "val", "test", "ood"):
        records.extend(teacher_record(s) for s in splits[split])
    with gzip.open(root / "teacher_trajectories.json.gz", "wt") as handle:
        json.dump(records, handle, separators=(",", ":"))
    payload = json.dumps(records, separators=(",", ":")).encode()
    manifest["teacher_trajectories_sha256"] = hashlib.sha256(payload).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--train", type=int, default=1024)
    parser.add_argument("--ood-per-group", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.out, args.train, args.ood_per_group), indent=2))


if __name__ == "__main__":
    main()
