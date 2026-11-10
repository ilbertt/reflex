"""Verified dataflow counterparts of the Experiment 4/5 task scenarios."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

from ncm.programs import Scenario as NCMScenario, load_split as load_ncm_split
from .dataflow import (DFProgram, DataflowMachine, compile_ncm)


@dataclass
class DataflowScenario:
    base: NCMScenario
    program: DFProgram

    @property
    def scenario_id(self): return self.base.scenario_id
    @property
    def components(self): return self.base.components
    @property
    def ood_group(self): return self.base.ood_group
    @property
    def reference_steps(self): return self.base.reference_steps
    @property
    def args(self): return self.base.args
    @property
    def outputs(self): return self.base.outputs
    @property
    def params(self): return self.base.params

    def initial_machine(self) -> DataflowMachine:
        return DataflowMachine(self.base.initial_regs, self.base.initial_memory)

    @property
    def expected_outputs(self) -> tuple[int, ...]:
        return tuple(self.base.expected_regs[x] for x in self.base.outputs)

    def verify(self, machine: DataflowMachine) -> bool:
        return (machine.halted and tuple(machine.outputs) == self.expected_outputs
                and machine.memory_words() == self.base.expected_memory)

    def to_dict(self) -> dict:
        return {"base": self.base.to_dict(), "dataflow_program": self.program.to_dict()}

    @classmethod
    def from_dict(cls, value: dict) -> "DataflowScenario":
        return cls(NCMScenario.from_dict(value["base"]),
                   DFProgram.from_dict(value["dataflow_program"]))


def convert_scenario(scenario: NCMScenario) -> DataflowScenario:
    program = compile_ncm(scenario.program, scenario.outputs)
    result = DataflowScenario(scenario, program)
    machine = program.run(result.initial_machine())
    if not result.verify(machine):
        raise AssertionError(f"dataflow conversion failed {scenario.scenario_id}")
    return result


def save_dataset(root: str | Path, source: str | Path) -> dict:
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    manifest = {"format": 1, "source": str(source), "splits": {}}
    train_signatures = set()
    train_components = set()
    for split in ("train", "val", "test", "ood", "critical"):
        if split == "critical":
            from .critical import make_critical
            scenarios = [convert_scenario(make_critical(i)) for i in range(64)]
        else:
            scenarios = [convert_scenario(s) for s in load_ncm_split(source, split)]
        payload = json.dumps([s.to_dict() for s in scenarios], separators=(",", ":")).encode()
        digest = hashlib.sha256(payload).hexdigest()
        with gzip.open(root / f"{split}.json.gz", "wb") as handle:
            handle.write(payload)
        if split == "train":
            train_components = {s.components for s in scenarios}
            train_signatures = {(s.base.initial_regs, s.base.initial_memory,
                                 s.program.to_dict().__str__()) for s in scenarios}
        else:
            for scenario in scenarios:
                if split == "critical" and scenario.components in train_components:
                    raise AssertionError("critical composition template leaked into training")
                signature = (scenario.base.initial_regs, scenario.base.initial_memory,
                             scenario.program.to_dict().__str__())
                if signature in train_signatures:
                    raise AssertionError(f"trace leakage: {scenario.scenario_id}")
        manifest["splits"][split] = {
            "scenarios": len(scenarios),
            "dynamic_reference_steps": sum(reference_trace(s)[1].steps for s in scenarios),
            "static_dataflow_actions": sum(len(s.program) for s in scenarios),
            "sha256_uncompressed": digest,
            "phi_sites": sum(sum(i.op == "PHI" for i in s.program.instructions) for s in scenarios),
        }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_split(root: str | Path, split: str) -> list[DataflowScenario]:
    with gzip.open(Path(root) / f"{split}.json.gz", "rt") as handle:
        return [DataflowScenario.from_dict(x) for x in json.load(handle)]


def reference_trace(scenario: DataflowScenario) -> tuple[list[dict], dict]:
    """Execute the static program and return pre-action observations/outcome."""
    machine = scenario.initial_machine()
    records = []
    current_block = machine.current_block
    while not machine.halted:
        instruction = scenario.program.instructions[machine.pc]
        if instruction.block != current_block:
            machine.predecessor = current_block
            machine.current_block = current_block = instruction.block
        action = scenario.program.action(machine)
        records.append({"observation": machine.clone(), "action": action, "site": machine.pc,
                        "block": instruction.block})
        machine.step(action, site=machine.pc)
    if not scenario.verify(machine):
        raise AssertionError(scenario.scenario_id)
    return records, machine


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--out", default="experiments/neural_dataflow_execution/results/data")
    args = parser.parse_args()
    print(json.dumps(save_dataset(args.out, args.source), indent=2))


if __name__ == "__main__":
    main()
