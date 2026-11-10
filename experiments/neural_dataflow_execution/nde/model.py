"""Compact dataflow controllers with categorical or pointer-attention sources."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ncm.model import TaskEncoder, value_features
from ncm.vm import signed
from .dataflow import DFAction, MAX_VALUES, OP_INDEX, OPS
from .observations import N_FEEDBACK, N_METADATA, field_masks

KINDS = ("df_pointer", "df_categorical")
CONSTANTS = ("compositional", "legacy", "bitwise")


class BitwiseConstant(nn.Module):
    """Autoregressive exact 12-bit construction, least-significant bit first."""
    def __init__(self, hidden: int):
        super().__init__()
        self.previous = nn.Embedding(2, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.bit = nn.Linear(hidden, 1)

    def forward(self, action_state: torch.Tensor,
                teacher_bits: torch.Tensor | None = None) -> torch.Tensor:
        state = action_state
        previous = torch.zeros(len(state), dtype=torch.long, device=state.device)
        logits = []
        for index in range(12):
            state = self.cell(self.previous(previous), state)
            output = self.bit(state).squeeze(-1)
            logits.append(output)
            previous = (teacher_bits[:, index].long() if teacher_bits is not None
                        else (output > 0).long())
        return torch.stack(logits, dim=1)


class DataflowController(nn.Module):
    def __init__(self, kind: str = "df_pointer", hidden: int = 96,
                 recurrent: int = 128, provenance: bool = True,
                 immediate: str = "compositional", persistent: bool = True):
        super().__init__()
        if kind not in KINDS or immediate not in CONSTANTS:
            raise ValueError((kind, immediate))
        self.kind = kind
        self.hidden_size = hidden
        self.recurrent_size = recurrent
        self.provenance = provenance
        self.immediate = immediate
        self.persistent = persistent
        self.content = nn.Linear(34, hidden)
        self.dependency_content = nn.Linear(34, hidden)
        self.creation_op = nn.Embedding(len(OPS) + 1, hidden)
        self.dependency_op = nn.Embedding(len(OPS) + 1, hidden)
        self.metadata = nn.Linear(N_METADATA, hidden)
        self.value_output = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                          nn.Linear(hidden, hidden))
        self.memory = nn.Linear(34, hidden)
        self.memory_position = nn.Embedding(65, hidden)
        self.feedback = nn.Linear(N_FEEDBACK, hidden)
        self.task = TaskEncoder(hidden)
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.recurrent_cell = nn.GRUCell(hidden, recurrent)
        self.state_output = nn.Linear(hidden, recurrent)
        self.op = nn.Linear(recurrent, len(OPS))
        if kind == "df_pointer":
            self.pointer_key = nn.Linear(hidden, hidden)
            self.pointer_queries = nn.ModuleList(nn.Linear(recurrent, hidden) for _ in range(3))
            self.conditional_source = nn.Linear(hidden, hidden)
        else:
            self.source_heads = nn.ModuleList(nn.Linear(recurrent, MAX_VALUES) for _ in range(3))
        if immediate == "bitwise":
            self.bitwise = BitwiseConstant(recurrent)
        elif immediate == "legacy":
            self.const_bits = nn.Linear(recurrent, 12)
        else:
            self.const_digits = nn.ModuleList(nn.Linear(recurrent, 16) for _ in range(3))
        self.branch_bits = nn.Linear(recurrent, 8)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.recurrent_size,
                           device=device or self.op.weight.device)

    def encode_task(self, task: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.task(task)

    def value_tokens(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        contents = self.content(value_features(obs["contents"]))
        if not self.provenance:
            return self.value_output(contents)
        creation = self.creation_op(obs["ops"])
        dep_op = self.dependency_op(obs["dependencies"]).sum(-2)
        dep_content = self.dependency_content(
            value_features(obs["dependency_contents"])).sum(-2)
        metadata = self.metadata(obs["metadata"])
        return self.value_output(contents + creation + dep_op + dep_content + metadata)

    def step(self, obs: dict[str, torch.Tensor], task_context: torch.Tensor,
             hidden: torch.Tensor, teacher_src1: torch.Tensor | None = None,
             teacher_src2: torch.Tensor | None = None,
             teacher_const_bits: torch.Tensor | None = None):
        values = self.value_tokens(obs)
        memory = self.memory(value_features(obs["memory"]))
        positions = torch.arange(64, device=memory.device)
        memory = memory + self.memory_position(positions)[None]
        pc = self.content(value_features(obs["pc"])).unsqueeze(1)
        pc = pc + self.memory_position(torch.tensor([64], device=pc.device))[None]
        tokens = torch.cat((values, memory, pc), dim=1)
        query = (hidden[:, :self.hidden_size] + task_context).unsqueeze(1)
        context, _ = self.attention(query, tokens, tokens, need_weights=False)
        x = context[:, 0] + task_context + self.feedback(obs["feedback"])
        updated = self.recurrent_cell(x, hidden) if self.persistent else torch.zeros_like(hidden)
        action_state = updated if self.persistent else self.state_output(x)
        out = {"op": self.op(action_state)}
        masks = obs["value_mask"]
        if self.kind == "df_pointer":
            keys = self.pointer_key(values)
            for index, name in enumerate(("src1", "src2", "src3")):
                source_query = self.pointer_queries[index](action_state)
                if index == 1:
                    selected = self._selected_values(values, out["src1"], teacher_src1)
                    source_query = source_query + self.conditional_source(selected)
                elif index == 2:
                    selected = self._selected_values(values, out["src2"], teacher_src2)
                    source_query = source_query + self.conditional_source(selected)
                logits = torch.einsum("bh,bnh->bn", source_query, keys) / math.sqrt(self.hidden_size)
                out[name] = logits.masked_fill(~masks, -1e4)
        else:
            live = torch.zeros(len(masks), MAX_VALUES, dtype=torch.bool, device=masks.device)
            live.scatter_(1, obs["handles"].clamp(min=0), masks)
            for name, head in zip(("src1", "src2", "src3"), self.source_heads):
                out[name] = head(action_state).masked_fill(~live, -1e4)
        if self.immediate == "bitwise":
            out["const"] = self.bitwise(action_state, teacher_const_bits)
        elif self.immediate == "legacy":
            out["const"] = self.const_bits(action_state)
        else:
            out["const"] = torch.stack([head(action_state) for head in self.const_digits], dim=1)
        out["branch"] = self.branch_bits(action_state)
        return updated, out

    @staticmethod
    def _selected_values(values: torch.Tensor, logits: torch.Tensor,
                         teacher: torch.Tensor | None) -> torch.Tensor:
        indices = teacher.long() if teacher is not None else logits.argmax(-1)
        return values[torch.arange(len(values), device=values.device), indices.clamp(min=0)]

    def forward_sequence(self, batch: dict[str, torch.Tensor],
                         task: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        context = self.encode_task(task)
        hidden = self.initial_state(len(context), context.device)
        steps = []
        target_bits = None
        if self.immediate == "bitwise":
            raw = batch["targets"][..., 4]
            target_bits = torch.stack([torch.div(raw, 1 << i, rounding_mode="floor") & 1 for i in range(12)], dim=-1)
        for t in range(batch["contents"].shape[1]):
            obs = {name: batch[name][:, t] for name in (
                "contents", "ops", "dependencies", "dependency_contents", "metadata",
                "handles", "value_mask", "memory", "pc", "feedback")}
            hidden, out = self.step(
                obs, context, hidden, batch["targets"][:, t, 1], batch["targets"][:, t, 2],
                target_bits[:, t] if target_bits is not None else None)
            steps.append(out)
        return {name: torch.stack([step[name] for step in steps], dim=1)
                for name in steps[0]}


def sequence_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
                  kind: str, immediate: str) -> torch.Tensor:
    targets, mask = batch["targets"], batch["mask"]
    losses = [F.cross_entropy(outputs["op"].flatten(0, -2), targets[..., 0].flatten(),
                              reduction="none").reshape(mask.shape)]
    masks = field_masks(targets[..., 0])
    for index, name in enumerate(("src1", "src2", "src3"), start=1):
        losses.append(F.cross_entropy(outputs[name].flatten(0, -2), targets[..., index].flatten(),
                                      reduction="none").reshape(mask.shape))
    raw = targets[..., 4]
    target_bits = torch.stack([(torch.div(raw, 1 << i, rounding_mode="floor") & 1).float() for i in range(12)], dim=-1)
    if immediate == "compositional":
        digits = torch.stack([torch.div(raw, 1 << (4 * i), rounding_mode="floor") & 15 for i in range(3)], dim=-1)
        const_loss = torch.stack([
            F.cross_entropy(outputs["const"][..., i, :].flatten(0, -2), digits[..., i].flatten(),
                            reduction="none").reshape(mask.shape) for i in range(3)], dim=-1).mean(-1)
    else:
        const_loss = F.binary_cross_entropy_with_logits(
            outputs["const"], target_bits, reduction="none").mean(-1)
    losses.append(const_loss)
    branch = targets[..., 5]
    branch_bits = torch.stack([(torch.div(branch, 1 << i, rounding_mode="floor") & 1).float() for i in range(8)], dim=-1)
    losses.append(F.binary_cross_entropy_with_logits(
        outputs["branch"], branch_bits, reduction="none").mean(-1))
    total = outputs["op"].sum() * 0
    for name, loss in zip(("op", "src1", "src2", "src3", "const", "branch"), losses):
        active = mask if name == "op" else mask & masks[name]
        if active.any(): total = total + (loss * active).sum() / active.sum()
    return total / len(losses)


def _bits_value(logits: torch.Tensor, bits: int) -> int:
    return signed(sum((int(logits[i].item() > 0) << i) for i in range(bits)), bits)


def constant_value(logits: torch.Tensor, immediate: str) -> int:
    if immediate == "compositional":
        raw = sum(int(logits[i].argmax(-1).item()) << (4 * i) for i in range(3))
        return signed(raw, 12)
    return _bits_value(logits, 12)


@torch.no_grad()
def decode(outputs: dict[str, torch.Tensor], obs: dict[str, np.ndarray],
           kind: str, immediate: str) -> DFAction:
    op = OPS[int(outputs["op"][0].argmax(-1).item())]
    sources = []
    for name in ("src1", "src2", "src3"):
        index = int(outputs[name][0].argmax(-1).item())
        sources.append(int(obs["handles"][index]) if kind == "df_pointer" else index)
    imm = 0
    if op == "CONST": imm = constant_value(outputs["const"][0], immediate)
    elif op == "BRANCH": imm = _bits_value(outputs["branch"][0], 8)
    return DFAction(op, *sources, imm)


def prediction_matches(outputs: dict[str, torch.Tensor], targets: torch.Tensor,
                       immediate: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    op = outputs["op"].argmax(-1) == targets[..., 0]
    exact = op.clone()
    masks = field_masks(targets[..., 0])
    matches = {"op": op}
    for index, name in enumerate(("src1", "src2", "src3"), start=1):
        match = outputs[name].argmax(-1) == targets[..., index]
        matches[name] = match
        exact &= match | ~masks[name]
    raw = targets[..., 4]
    target_bits = torch.stack([(torch.div(raw, 1 << i, rounding_mode="floor") & 1).bool() for i in range(12)], dim=-1)
    if immediate == "compositional":
        digits = torch.stack([torch.div(raw, 1 << (4 * i), rounding_mode="floor") & 15 for i in range(3)], dim=-1)
        const = (outputs["const"].argmax(-1) == digits).all(-1)
    else:
        const = ((outputs["const"] > 0) == target_bits).all(-1)
    matches["const"] = const
    exact &= const | ~masks["const"]
    branch = targets[..., 5]
    bits = torch.stack([(torch.div(branch, 1 << i, rounding_mode="floor") & 1).bool() for i in range(8)], dim=-1)
    branch_match = ((outputs["branch"] > 0) == bits).all(-1)
    matches["branch"] = branch_match
    exact &= branch_match | ~masks["branch"]
    return exact, matches


def save_checkpoint(model: DataflowController, path: str | Path, **metadata) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 1, "kind": model.kind, "hidden": model.hidden_size,
                "recurrent": model.recurrent_size, "provenance": model.provenance,
                "immediate": model.immediate, "persistent": model.persistent,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[DataflowController, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = DataflowController(checkpoint["kind"], checkpoint["hidden"], checkpoint["recurrent"],
                               checkpoint.get("provenance", True), checkpoint.get("immediate", "compositional"),
                               checkpoint.get("persistent", True))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
