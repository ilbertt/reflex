"""Live dataflow observations, packed trajectories, and structured targets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from ncm.observations import task_arrays
from .dataflow import (DFAction, DataflowMachine, MAX_VALUES, OP_INDEX, OPS,
                       BINARY)
from .tasks import DataflowScenario, reference_trace

N_METADATA = 8
N_FEEDBACK = len(OPS) + 2


def observation(machine: DataflowMachine,
                permutation: Iterable[int] | None = None) -> dict[str, np.ndarray]:
    handles = machine.ordered_handles(permutation)
    n = len(handles)
    contents = np.zeros(n, dtype=np.int64)
    ops = np.full(n, len(OPS), dtype=np.int64)  # INPUT embedding
    dependencies = np.full((n, 2), len(OPS), dtype=np.int64)
    dependency_handles = np.full((n, 2), -1, dtype=np.int64)
    dependency_contents = np.zeros((n, 2), dtype=np.int64)
    metadata = np.zeros((n, N_METADATA), dtype=np.float32)
    for i, handle in enumerate(handles):
        value = machine.values[handle]
        contents[i] = value.content
        if value.creation_op != "INPUT": ops[i] = OP_INDEX[value.creation_op]
        metadata[i] = (value.creation_step / 256, value.creation_index / 256,
                       (value.input_index + 1) / 16, value.input_index >= 0,
                       machine.uses.get(handle, 0) / 16, len(value.dependencies) / 3,
                       1.0, value.creation_index == 0)
        for j, dependency in enumerate(value.dependencies[:2]):
            other = machine.values[dependency]
            dependencies[i, j] = (len(OPS) if other.creation_op == "INPUT"
                                  else OP_INDEX[other.creation_op])
            dependency_handles[i, j] = dependency
            dependency_contents[i, j] = other.content
    memory = np.frombuffer(bytes(machine.memory), dtype="<u4").astype(np.int64)
    feedback = np.zeros(N_FEEDBACK, dtype=np.float32)
    if machine.last_op >= 0: feedback[machine.last_op] = 1
    feedback[-2] = machine.halted
    feedback[-1] = machine.last_fault
    return {"contents": contents, "ops": ops, "dependencies": dependencies,
            "dependency_handles": dependency_handles,
            "dependency_contents": dependency_contents, "metadata": metadata,
            "handles": np.asarray(handles, dtype=np.int64),
            "mask": np.ones(n, dtype=np.bool_), "memory": memory,
            "pc": np.asarray(machine.pc, dtype=np.int64), "feedback": feedback}


def action_target(action: DFAction, obs: dict[str, np.ndarray], kind: str) -> np.ndarray:
    def source(handle: int) -> int:
        if handle < 0: return 0
        if kind == "df_categorical": return handle
        matches = np.flatnonzero(obs["handles"] == handle)
        if not len(matches): raise AssertionError(f"target handle {handle} not observed")
        return int(matches[0])
    return np.asarray([OP_INDEX[action.op], source(action.src1), source(action.src2),
                       source(action.src3), action.imm & 0xFFF if action.op == "CONST" else 0,
                       action.imm if action.op == "BRANCH" else 0], dtype=np.int64)


@dataclass
class TraceItem:
    scenario: DataflowScenario
    observations: list[dict[str, np.ndarray]]
    targets: np.ndarray


def prepare(scenarios: list[DataflowScenario], kind: str) -> list[TraceItem]:
    result = []
    for scenario in scenarios:
        records, _ = reference_trace(scenario)
        observations = []
        targets = []
        for record in records:
            obs = observation(record["observation"])
            observations.append(obs)
            targets.append(action_target(record["action"], obs, kind))
        result.append(TraceItem(scenario, observations, np.stack(targets)))
    return result


def task_tensors(scenario: DataflowScenario, device: str = "cpu") -> dict[str, torch.Tensor]:
    arrays = task_arrays(scenario.base, False)
    return {name: torch.from_numpy(value[None]).to(device) for name, value in arrays.items()}


def batch(items: list[TraceItem], indices: list[int], device: str = "cpu") -> dict[str, torch.Tensor]:
    selected = [items[i] for i in indices]
    batch_size = len(selected)
    time = max(len(item.observations) for item in selected)
    values = max(max(len(obs["contents"]) for obs in item.observations) for item in selected)
    arrays = {
        "contents": np.zeros((batch_size, time, values), dtype=np.int64),
        "ops": np.full((batch_size, time, values), len(OPS), dtype=np.int64),
        "dependencies": np.full((batch_size, time, values, 2), len(OPS), dtype=np.int64),
        "dependency_handles": np.full((batch_size, time, values, 2), -1, dtype=np.int64),
        "dependency_contents": np.zeros((batch_size, time, values, 2), dtype=np.int64),
        "metadata": np.zeros((batch_size, time, values, N_METADATA), dtype=np.float32),
        "handles": np.zeros((batch_size, time, values), dtype=np.int64),
        "value_mask": np.zeros((batch_size, time, values), dtype=np.bool_),
        "memory": np.zeros((batch_size, time, 64), dtype=np.int64),
        "pc": np.zeros((batch_size, time), dtype=np.int64),
        "feedback": np.zeros((batch_size, time, N_FEEDBACK), dtype=np.float32),
        "targets": np.zeros((batch_size, time, 6), dtype=np.int64),
        "mask": np.zeros((batch_size, time), dtype=np.bool_),
    }
    for b, item in enumerate(selected):
        for t, obs in enumerate(item.observations):
            n = len(obs["contents"])
            for name in ("contents", "ops", "dependencies", "dependency_handles",
                         "dependency_contents", "metadata", "handles"):
                arrays[name][b, t, :n] = obs[name]
            arrays["value_mask"][b, t, :n] = True
            for name in ("memory", "pc", "feedback"):
                arrays[name][b, t] = obs[name]
            arrays["targets"][b, t] = item.targets[t]
            arrays["mask"][b, t] = True
    return {name: torch.from_numpy(value).to(device) for name, value in arrays.items()}


def one_step(obs: dict[str, np.ndarray], device: str = "cpu") -> dict[str, torch.Tensor]:
    result = {}
    for name, value in obs.items():
        if name == "mask": continue
        array = np.asarray(value)
        if name in ("pc",): array = array[None]
        else: array = array[None]
        result[name] = torch.from_numpy(array).to(device)
    result["value_mask"] = torch.from_numpy(obs["mask"][None]).to(device)
    return result


def field_masks(ops: torch.Tensor) -> dict[str, torch.Tensor]:
    masks = {name: torch.zeros_like(ops, dtype=torch.bool)
             for name in ("src1", "src2", "src3", "const", "branch")}
    for op in BINARY | {"STORE"}:
        masks["src1"] |= ops == OP_INDEX[op]
    for op in BINARY:
        masks["src2"] |= ops == OP_INDEX[op]
    masks["src2"] |= ops == OP_INDEX["STORE"]
    for op in ("LOAD", "PHI", "BRANCH", "RETURN"):
        masks["src1"] |= ops == OP_INDEX[op]
    for name in ("src1", "src2", "src3"):
        masks[name] |= ops == OP_INDEX["SELECT"]
    masks["const"] = ops == OP_INDEX["CONST"]
    masks["branch"] = ops == OP_INDEX["BRANCH"]
    return masks
