"""Verified algorithmic scenarios and reference-program generation.

Reference builders are used only to create supervision and deterministic-control
baselines. Neural inference receives component names and an argument/output ABI,
never the reference program or its next action.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .vm import Action, Machine, MEM_BASE, MEM_WORDS, N_REGS, s32, u32

COMPONENTS = (
    "add3", "bitmix", "const_shift", "conditional", "sum_range",
    "repeated_add", "popcount", "shift_mul", "array_sum", "copy",
    "count_lt", "find",
)
COMPONENT_INDEX = {name: i + 1 for i, name in enumerate(COMPONENTS)}  # 0 = padding
N_ARGS = {"add3": 3, "bitmix": 3, "const_shift": 0, "conditional": 2,
          "sum_range": 1, "repeated_add": 2, "popcount": 1, "shift_mul": 2,
          "array_sum": 2, "copy": 3, "count_lt": 3, "find": 3}
TRAIN_COMPOSITIONS = (
    ("add3", "bitmix"), ("sum_range", "repeated_add"),
    ("array_sum", "copy"), ("conditional", "popcount"),
    ("count_lt", "array_sum"), ("shift_mul", "const_shift"),
)
HELDOUT_COMPOSITIONS = (
    ("add3", "conditional"), ("bitmix", "popcount"),
    ("repeated_add", "shift_mul"), ("copy", "count_lt"),
    ("find", "array_sum"), ("sum_range", "const_shift"),
    ("add3", "bitmix", "conditional"),
    ("sum_range", "popcount", "const_shift"),
    ("repeated_add", "add3", "shift_mul"),
)
PRIMITIVES = tuple((name,) for name in COMPONENTS)
TRAIN_FAMILIES = PRIMITIVES + TRAIN_COMPOSITIONS
OOD_GROUPS = ("registers", "values", "long", "memory", "composition")


@dataclass
class Scenario:
    scenario_id: str
    split: str
    ood_group: str
    components: tuple[str, ...]
    args: tuple[tuple[int, ...], ...]
    outputs: tuple[int, ...]
    params: tuple[int, ...]
    initial_regs: tuple[int, ...]
    initial_memory: tuple[int, ...]
    program: tuple[Action, ...]
    expected_regs: dict[int, int]
    expected_memory: tuple[int, ...]
    reference_steps: int
    register_signature: str

    def initial_machine(self) -> Machine:
        return Machine(self.initial_regs, self.initial_memory)

    def verify(self, machine: Machine) -> bool:
        if not machine.halted:
            return False
        if any(int(machine.regs[r]) != u32(v) for r, v in self.expected_regs.items()):
            return False
        return all(int(a) == u32(b) for a, b in zip(machine.memory, self.expected_memory))

    def to_dict(self) -> dict:
        return {"scenario_id": self.scenario_id, "split": self.split,
                "ood_group": self.ood_group, "components": self.components,
                "args": self.args, "outputs": self.outputs, "params": self.params,
                "initial_regs": self.initial_regs, "initial_memory": self.initial_memory,
                "program": [a.to_dict() for a in self.program],
                "expected_regs": self.expected_regs, "expected_memory": self.expected_memory,
                "reference_steps": self.reference_steps,
                "register_signature": self.register_signature}

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        return cls(d["scenario_id"], d["split"], d["ood_group"],
                   tuple(d["components"]), tuple(tuple(x) for x in d["args"]),
                   tuple(d["outputs"]), tuple(d["params"]),
                   tuple(d["initial_regs"]), tuple(d["initial_memory"]),
                   tuple(Action.from_dict(a) for a in d["program"]),
                   {int(k): int(v) for k, v in d["expected_regs"].items()},
                   tuple(d["expected_memory"]), d["reference_steps"],
                   d["register_signature"])


class Builder:
    def __init__(self):
        self.code: list[Action] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str]] = []

    def emit(self, op: str, dst: int = 0, src1: int = 0, src2: int = 0,
             imm: int = 0) -> None:
        self.code.append(Action(op, dst, src1, src2, imm))

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"duplicate label {name}")
        self.labels[name] = len(self.code)

    def branch(self, condition: int, label: str) -> None:
        self.fixups.append((len(self.code), label))
        self.emit("BRANCH", src1=condition)

    def finish(self) -> list[Action]:
        code = list(self.code)
        for index, label in self.fixups:
            old = code[index]
            code[index] = Action(old.op, old.dst, old.src1, old.src2,
                                 self.labels[label] - index)
        return code


def _memory_result(name: str, inputs: list[int], param: int, memory: np.ndarray) -> int:
    """Independent task semantics, intentionally not expressed as VM actions."""
    if name == "add3":
        return u32(inputs[0] + inputs[1] + inputs[2])
    if name == "bitmix":
        return u32(((inputs[0] ^ inputs[1]) & inputs[2]) | inputs[0])
    if name == "const_shift":
        return u32((1 << param) + param)
    if name == "conditional":
        return u32(inputs[0] + inputs[1] if s32(inputs[0]) < s32(inputs[1])
                   else inputs[0] - inputs[1])
    if name == "sum_range":
        return u32(sum(range(1, inputs[0] + 1)))
    if name == "repeated_add":
        return u32(inputs[0] * inputs[1])
    if name == "popcount":
        return int(inputs[0]).bit_count()
    if name == "shift_mul":
        return u32(inputs[0] * inputs[1])
    if name == "array_sum":
        pointer, length = inputs
        start = (pointer - MEM_BASE) // 4
        return u32(sum(int(x) for x in memory[start:start + length]))
    if name == "copy":
        source, destination, length = inputs
        src, dst = (source - MEM_BASE) // 4, (destination - MEM_BASE) // 4
        memory[dst:dst + length] = memory[src:src + length].copy()
        return length
    if name == "count_lt":
        pointer, length, threshold = inputs
        start = (pointer - MEM_BASE) // 4
        return sum(s32(x) < s32(threshold) for x in memory[start:start + length])
    if name == "find":
        pointer, length, target = inputs
        start = (pointer - MEM_BASE) // 4
        for i, value in enumerate(memory[start:start + length]):
            if u32(value) == u32(target):
                return i
        return UINT32_MAX
    raise ValueError(name)


UINT32_MAX = 0xFFFFFFFF


def _build_component(b: Builder, stage: str, name: str, args: tuple[int, ...],
                     out: int, scratch: list[int], param: int) -> None:
    """Append one general-purpose algorithm, composed only from VM primitives."""
    if name == "add3":
        a, c, d = args
        b.emit("ADD", out, a, c); b.emit("ADD", out, out, d)
        return
    if name == "bitmix":
        a, c, mask = args
        b.emit("XOR", out, a, c); b.emit("AND", out, out, mask); b.emit("OR", out, out, a)
        return
    if name == "const_shift":
        shift = scratch[0]
        b.emit("CONST", shift, imm=param); b.emit("CONST", out, imm=1)
        b.emit("SHL", out, out, shift); b.emit("ADD", out, out, shift)
        return
    if name == "conditional":
        a, c = args; condition, one = scratch[:2]
        b.emit("CONST", one, imm=1); b.emit("LT", condition, a, c)
        b.branch(condition, stage + "true")
        b.emit("SUB", out, a, c); b.branch(one, stage + "end")
        b.label(stage + "true"); b.emit("ADD", out, a, c)
        b.label(stage + "end")
        return
    if name in ("sum_range", "repeated_add"):
        if name == "sum_range":
            n = args[0]; value = None
        else:
            value, n = args
        i, one = scratch[:2]
        b.emit("CONST", out, imm=0); b.emit("CONST", one, imm=1)
        b.emit("ADD", i, n, one)  # i=n+1; pre-decrement makes n=0 work.
        b.label(stage + "loop"); b.emit("SUB", i, i, one); b.branch(i, stage + "body")
        b.branch(one, stage + "end")
        b.label(stage + "body")
        if name == "sum_range": b.emit("ADD", out, out, i)
        else: b.emit("ADD", out, out, value)
        b.branch(one, stage + "loop"); b.label(stage + "end")
        return
    if name == "popcount":
        work, one, bit = scratch[:3]
        b.emit("CONST", out, imm=0); b.emit("CONST", one, imm=1)
        b.emit("ADD", work, args[0], one); b.emit("SUB", work, work, one)
        b.label(stage + "loop"); b.branch(work, stage + "body"); b.branch(one, stage + "end")
        b.label(stage + "body"); b.emit("AND", bit, work, one)
        b.emit("ADD", out, out, bit); b.emit("SHR", work, work, one)
        b.branch(one, stage + "loop"); b.label(stage + "end")
        return
    if name == "shift_mul":
        multiplicand, multiplier = args
        work, mc, one, bit = scratch[:4]
        b.emit("CONST", out, imm=0); b.emit("CONST", one, imm=1)
        b.emit("ADD", work, multiplier, one); b.emit("SUB", work, work, one)
        b.emit("ADD", mc, multiplicand, one); b.emit("SUB", mc, mc, one)
        b.label(stage + "loop"); b.branch(work, stage + "body"); b.branch(one, stage + "end")
        b.label(stage + "body"); b.emit("AND", bit, work, one)
        b.branch(bit, stage + "add"); b.branch(one, stage + "after")
        b.label(stage + "add"); b.emit("ADD", out, out, mc)
        b.label(stage + "after"); b.emit("SHL", mc, mc, one); b.emit("SHR", work, work, one)
        b.branch(one, stage + "loop"); b.label(stage + "end")
        return

    # Memory algorithms share a conventional counted-loop structure.
    if name == "array_sum":
        pointer, length = args; i, one, four, condition, value, current = scratch[:6]
        b.emit("CONST", out, imm=0)
    elif name == "copy":
        source, destination, length = args
        i, one, four, zero, condition, value, src, dst = scratch[:8]
        b.emit("CONST", zero, imm=0); b.emit("ADD", src, source, zero)
        b.emit("ADD", dst, destination, zero); b.emit("ADD", out, length, zero)
        current = None
    elif name == "count_lt":
        pointer, length, threshold = args
        i, one, four, condition, value, current, predicate = scratch[:7]
        b.emit("CONST", out, imm=0)
    elif name == "find":
        pointer, length, target = args
        i, one, four, zero, condition, value, current, difference = scratch[:8]
        b.emit("CONST", zero, imm=0); b.emit("CONST", out, imm=-1)
    else:
        raise ValueError(name)
    b.emit("CONST", i, imm=0); b.emit("CONST", one, imm=1); b.emit("CONST", four, imm=4)
    if name in ("array_sum", "count_lt", "find"):
        b.emit("ADD", current, pointer, four); b.emit("SUB", current, current, four)
    b.label(stage + "loop"); b.emit("LT", condition, i, length)
    b.branch(condition, stage + "body"); b.branch(one, stage + "end")
    b.label(stage + "body")
    if name == "copy":
        b.emit("LOAD", value, src1=src); b.emit("STORE", src1=dst, src2=value)
    else:
        b.emit("LOAD", value, src1=current)
    if name == "array_sum":
        b.emit("ADD", out, out, value)
    elif name == "count_lt":
        b.emit("LT", predicate, value, threshold); b.emit("ADD", out, out, predicate)
    elif name == "find":
        b.emit("SUB", difference, value, target); b.branch(difference, stage + "next")
        b.emit("ADD", out, i, zero); b.branch(one, stage + "end")
        b.label(stage + "next")
    if name == "copy":
        b.emit("ADD", src, src, four); b.emit("ADD", dst, dst, four)
    else:
        b.emit("ADD", current, current, four)
    b.emit("ADD", i, i, one); b.branch(one, stage + "loop")
    b.label(stage + "end")


def _generic_value(rng: np.random.Generator, group: str) -> int:
    if group == "values":
        return int(rng.choice([0x7fffffff, 0x80000000, 0xffffffff, 0x10000,
                               0xffffff00, 1000, 4095, 32767]))
    return int(rng.integers(0, 32))


def _input_values(name: str, rng: np.random.Generator, group: str) -> list[int]:
    if name in ("add3", "bitmix", "conditional"):
        return [_generic_value(rng, group) for _ in range(N_ARGS[name])]
    if name == "const_shift": return []
    if name == "sum_range":
        return [int(rng.integers(8, 17)) if group == "long" else int(rng.integers(1, 6))]
    if name == "repeated_add":
        a = _generic_value(rng, group) if group == "values" else int(rng.integers(1, 9))
        b = int(rng.integers(8, 13)) if group == "long" else int(rng.integers(1, 6))
        return [a, b]
    if name == "popcount":
        if group == "values": return [_generic_value(rng, group)]
        if group == "long": return [int(rng.integers(256, 65536))]
        return [int(rng.integers(0, 256))]
    if name == "shift_mul":
        a = _generic_value(rng, group) if group == "values" else int(rng.integers(1, 16))
        b = int(rng.integers(8, 16)) if group == "long" else int(rng.integers(1, 8))
        return [a, b]
    length = int(rng.integers(8, 13)) if group == "long" else int(rng.integers(1, 6))
    if name == "array_sum": return [-1, length]  # pointer filled by allocator
    if name == "copy": return [-1, -1, length]
    if name == "count_lt":
        threshold = _generic_value(rng, group) if group == "values" else int(rng.integers(-4, 20))
        return [-1, length, u32(threshold)]
    if name == "find": return [-1, length, 0]  # target may be replaced below
    raise ValueError(name)


def make_scenario(components: tuple[str, ...], split: str, index: int,
                  group: str = "") -> Scenario:
    identity = f"{split}:{group}:{'+'.join(components)}:{index}"
    digest = hashlib.sha256(identity.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    # Input/output slots are randomized and disclosed as the task ABI. Scratch
    # slots are the sorted complement, so their allocation is inferable.
    while True:
        permutation = rng.permutation(N_REGS).tolist()
        cursor = 0; args_slots = []
        for name in components:
            args_slots.append(tuple(permutation[cursor:cursor + N_ARGS[name]]))
            cursor += N_ARGS[name]
        outputs = tuple(permutation[cursor:cursor + len(components)])
        cursor += len(components)
        scratch = sorted(set(range(N_REGS)) - set(permutation[:cursor]))
        signature = "-".join(map(str, args_slots + [outputs]))
        parity = (sum(sum(x) for x in args_slots) + sum(outputs)) & 1
        # Every non-register-OOD scenario (including all training scenarios)
        # uses parity zero. Register OOD uses the strictly disjoint parity one.
        desired_parity = 1 if group == "registers" else 0
        if parity == desired_parity:
            break
    max_scratch = {"add3": 0, "bitmix": 0, "const_shift": 1, "conditional": 2,
                   "sum_range": 2, "repeated_add": 2, "popcount": 3,
                   "shift_mul": 4, "array_sum": 6, "copy": 8,
                   "count_lt": 7, "find": 8}
    if len(scratch) < max(max_scratch[x] for x in components):
        raise ValueError(f"not enough scratch slots for {components}: {len(scratch)}")

    regs = np.asarray([_generic_value(rng, group) for _ in range(N_REGS)], dtype=np.uint32)
    memory = np.zeros(MEM_WORDS, dtype=np.uint32)
    for i in range(MEM_WORDS):
        memory[i] = _generic_value(rng, group) if group == "values" else int(rng.integers(0, 32))
    params = tuple(int(rng.integers(8, 16)) if group in ("values", "long") and x == "const_shift"
                   else int(rng.integers(1, 8)) for x in components)
    mem_cursor = int(rng.integers(8, 15)) if group == "memory" else int(rng.integers(0, 5))
    component_inputs: list[list[int]] = []
    arrays: dict[int, list[int]] = {}
    for stage, name in enumerate(components):
        values = _input_values(name, rng, group)
        if name in ("array_sum", "copy", "count_lt", "find"):
            length = values[2] if name == "copy" else values[1]
            if mem_cursor + length > MEM_WORDS:
                raise ValueError("memory layout overflow")
            pointer = MEM_BASE + 4 * mem_cursor
            values[0] = pointer
            array = [u32(_generic_value(rng, group) if group == "values" else rng.integers(-8, 24))
                     for _ in range(length)]
            arrays[pointer] = array
            memory[mem_cursor:mem_cursor + length] = array
            mem_cursor += length + int(rng.integers(0, 2))
            if name == "copy":
                if mem_cursor + length > MEM_WORDS: raise ValueError("copy destination overflow")
                values[1] = MEM_BASE + 4 * mem_cursor
                mem_cursor += length + int(rng.integers(0, 2))
            elif name == "find":
                # Roughly half found, half absent; target is data, not a label.
                values[2] = array[int(rng.integers(length))] if index % 2 == 0 else u32(1000 + index)
        for slot, value in zip(args_slots[stage], values):
            regs[slot] = u32(value)
        component_inputs.append([int(regs[slot]) for slot in args_slots[stage]])

    expected_memory = memory.copy(); expected = {}
    for stage, name in enumerate(components):
        expected[outputs[stage]] = _memory_result(
            name, component_inputs[stage], params[stage], expected_memory)

    builder = Builder()
    for stage, (name, args, out) in enumerate(zip(components, args_slots, outputs)):
        _build_component(builder, f"s{stage}_", name, args, out, scratch, params[stage])
    builder.emit("HALT")
    program = tuple(builder.finish())
    machine = Machine(regs, memory)
    machine.run(list(program))
    scenario = Scenario(identity, split, group, components, args_slots, outputs,
                        params, tuple(int(x) for x in regs), tuple(int(x) for x in memory),
                        program, expected, tuple(int(x) for x in expected_memory),
                        machine.steps, signature)
    if not scenario.verify(machine):
        raise AssertionError(f"reference program failed independent verification: {identity}")
    return scenario


def generate_scenarios(train_n: int = 1024, val_n: int = 128,
                       test_n: int = 192, ood_per_group: int = 64) -> dict[str, list[Scenario]]:
    splits: dict[str, list[Scenario]] = {}
    for split, count in (("train", train_n), ("val", val_n), ("test", test_n)):
        splits[split] = [make_scenario(TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)], split, i)
                         for i in range(count)]
    ood: list[Scenario] = []
    for group in OOD_GROUPS:
        families = HELDOUT_COMPOSITIONS if group == "composition" else PRIMITIVES
        for i in range(ood_per_group):
            ood.append(make_scenario(families[i % len(families)], "ood", i, group))
    splits["ood"] = ood
    # Exact scenario/trace/assignment leakage checks.
    ids = [s.scenario_id for values in splits.values() for s in values]
    assert len(ids) == len(set(ids))
    def trace_signature(s: Scenario):
        return (s.initial_regs, s.initial_memory,
                tuple(tuple(a.to_dict().items()) for a in s.program))
    train_traces = {trace_signature(s) for s in splits["train"]}
    for split in ("val", "test", "ood"):
        for scenario in splits[split]:
            if trace_signature(scenario) in train_traces:
                raise AssertionError(f"exact execution trace leaked into {split}: {scenario.scenario_id}")
    def slot_parity(s: Scenario) -> int:
        return (sum(sum(x) for x in s.args) + sum(s.outputs)) & 1
    assert all(slot_parity(s) == 0 for s in splits["train"])
    train_comps = {s.components for s in splits["train"]}
    for scenario in splits["ood"]:
        if scenario.ood_group == "composition":
            assert scenario.components not in train_comps
        if scenario.ood_group == "registers":
            assert slot_parity(scenario) == 1
    return splits


def save_dataset(root: str | Path, splits: dict[str, list[Scenario]]) -> dict:
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    manifest = {"format": 1, "splits": {}, "components": COMPONENTS,
                "train_compositions": TRAIN_COMPOSITIONS,
                "heldout_compositions": HELDOUT_COMPOSITIONS}
    for split, scenarios in splits.items():
        payload = json.dumps([s.to_dict() for s in scenarios], separators=(",", ":")).encode()
        digest = hashlib.sha256(payload).hexdigest()
        path = root / f"{split}.json.gz"
        with gzip.open(path, "wb") as handle:
            handle.write(payload)
        manifest["splits"][split] = {
            "scenarios": len(scenarios), "reference_steps": sum(s.reference_steps for s in scenarios),
            "sha256_uncompressed": digest, "max_steps": max(s.reference_steps for s in scenarios),
            "ood_groups": {g: sum(s.ood_group == g for s in scenarios) for g in OOD_GROUPS},
        }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_split(root: str | Path, split: str) -> list[Scenario]:
    with gzip.open(Path(root) / f"{split}.json.gz", "rt") as handle:
        return [Scenario.from_dict(d) for d in json.load(handle)]


def load_dataset(root: str | Path) -> dict[str, list[Scenario]]:
    return {split: load_split(root, split) for split in ("train", "val", "test", "ood")}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/neural_compute_machine/results/data")
    parser.add_argument("--train", type=int, default=1024)
    parser.add_argument("--ood-per-group", type=int, default=64)
    args = parser.parse_args()
    splits = generate_scenarios(args.train, ood_per_group=args.ood_per_group)
    manifest = save_dataset(args.out, splits)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
