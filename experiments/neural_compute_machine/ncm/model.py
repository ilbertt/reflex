"""Small recurrent state/task controllers with structured executable heads."""
from __future__ import annotations

from pathlib import Path
import math

import torch
import torch.nn.functional as F
from torch import nn

from reflex.riscv import add, addi, and_, bne, jal, lw, or_, sub, sw, xor_
from .observations import RV_OPS, RV_OP_INDEX, RVFields
from .rv32 import sll, srl
from .vm import Action, OPS, signed

KINDS = ("ncm_attention", "ncm_categorical", "rv32")


def value_features(values: torch.Tensor) -> torch.Tensor:
    values = values.long()
    bits = [(torch.div(values, 1 << i, rounding_mode="floor") % 2).float()
            for i in range(32)]
    unsigned = values.float() / 2**32
    signed_value = torch.where(values % 2**32 >= 2**31,
                               values.float() - 2**32, values.float()) / 2**31
    return torch.stack(bits + [unsigned, signed_value], dim=-1)


class TaskEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.component = nn.Embedding(13, hidden)
        self.slot = nn.Embedding(33, hidden)
        self.position = nn.Embedding(3, hidden)
        self.param = nn.Linear(10, hidden)
        self.out = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden))

    def forward(self, task: dict[str, torch.Tensor]) -> torch.Tensor:
        components = task["components"].long()
        slots = self.slot(task["args"].long())
        slots = slots * (task["args"] != 32).unsqueeze(-1)
        output = self.slot(task["outputs"].long())
        output = output * (task["outputs"] != 32).unsqueeze(-1)
        params = task["params"].long()
        pbits = [(torch.div(params, 1 << i, rounding_mode="floor") % 2).float()
                 for i in range(8)]
        pfeatures = torch.stack(pbits + [params.float() / 16,
                                        (params != 0).float()], dim=-1)
        pos = self.position(torch.arange(3, device=components.device))[None]
        tokens = (self.component(components) + slots.sum(dim=2) + output +
                  self.param(pfeatures) + pos)
        tokens = tokens * task["mask"].unsqueeze(-1)
        return self.out(tokens.flatten(1))


class Controller(nn.Module):
    def __init__(self, kind: str = "ncm_attention", hidden: int = 96,
                 recurrent: int = 128):
        super().__init__()
        if kind not in KINDS: raise ValueError(kind)
        self.kind = kind
        self.hidden_size = hidden
        self.recurrent_size = recurrent
        self.n_regs = 32 if kind == "rv32" else 16
        self.n_values = self.n_regs + 64 + 1
        self.n_ops = len(RV_OPS) if kind == "rv32" else len(OPS)
        self.value = nn.Linear(34, hidden)
        self.role = nn.Embedding(self.n_values, hidden)
        self.task = TaskEncoder(hidden)
        self.feedback = nn.Linear(18, hidden)
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.recurrent_cell = nn.GRUCell(hidden, recurrent)
        self.op = nn.Linear(recurrent, self.n_ops)
        if kind == "ncm_attention":
            self.register_key = nn.Linear(hidden, hidden)
            self.register_queries = nn.ModuleList(
                [nn.Linear(recurrent, hidden) for _ in range(3)])
        else:
            self.register_heads = nn.ModuleList(
                [nn.Linear(recurrent, self.n_regs) for _ in range(3)])
        self.const_bits = nn.Linear(recurrent, 12)
        self.branch_bits = nn.Linear(recurrent, 8)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.recurrent_size,
                           device=device or self.op.weight.device)

    def encode_task(self, task: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.task(task)

    def step(self, values: torch.Tensor, feedback: torch.Tensor,
             task_context: torch.Tensor, hidden: torch.Tensor):
        tokens = self.value(value_features(values))
        roles = torch.arange(self.n_values, device=values.device)
        tokens = tokens + self.role(roles)[None]
        query = (hidden[:, :self.hidden_size] + task_context).unsqueeze(1)
        context, _ = self.attention(query, tokens, tokens, need_weights=False)
        x = context[:, 0] + task_context + self.feedback(feedback)
        hidden = self.recurrent_cell(x, hidden)
        out = {"op": self.op(hidden)}
        if self.kind == "ncm_attention":
            keys = self.register_key(tokens[:, :16])
            for name, query_head in zip(("dst", "src1", "src2"), self.register_queries):
                query_value = query_head(hidden)
                out[name] = torch.einsum("bh,bnh->bn", query_value, keys) / math.sqrt(self.hidden_size)
        else:
            for name, head in zip(("dst", "src1", "src2"), self.register_heads):
                out[name] = head(hidden)
        out["const"] = self.const_bits(hidden)
        out["branch"] = self.branch_bits(hidden)
        return hidden, out

    def forward_sequence(self, values: torch.Tensor, feedback: torch.Tensor,
                         task: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        task_context = self.encode_task(task)
        hidden = self.initial_state(values.shape[0], values.device)
        steps = []
        for t in range(values.shape[1]):
            hidden, out = self.step(values[:, t], feedback[:, t], task_context, hidden)
            steps.append(out)
        return {name: torch.stack([step[name] for step in steps], dim=1)
                for name in steps[0]}


def field_masks(ops: torch.Tensor, kind: str) -> dict[str, torch.Tensor]:
    if kind == "rv32":
        names = RV_OPS
        binary = {RV_OP_INDEX[x] for x in ("ADD", "SUB", "AND", "OR", "XOR", "SLL", "SRL", "SLT")}
        const, branch = RV_OP_INDEX["ADDI"], RV_OP_INDEX["BNE"]
        load, store = RV_OP_INDEX["LW"], RV_OP_INDEX["SW"]
    else:
        names = OPS
        binary = set(range(1, 10))  # ADD through LT, including EQ.
        const, branch = 0, 12
        load, store = 10, 11
    masks = {"dst": torch.zeros_like(ops, dtype=torch.bool),
             "src1": torch.zeros_like(ops, dtype=torch.bool),
             "src2": torch.zeros_like(ops, dtype=torch.bool),
             "const": ops == const, "branch": ops == branch}
    for op in binary:
        for name in ("dst", "src1", "src2"): masks[name] |= ops == op
    masks["dst"] |= (ops == const) | (ops == load)
    masks["src1"] |= (ops == load) | (ops == store) | (ops == branch)
    masks["src2"] |= ops == store
    return masks


def sequence_loss(outputs: dict[str, torch.Tensor], targets: torch.Tensor,
                  mask: torch.Tensor, kind: str) -> torch.Tensor:
    losses = []
    losses.append(F.cross_entropy(outputs["op"].reshape(-1, outputs["op"].shape[-1]),
                                  targets[..., 0].reshape(-1), reduction="none").reshape(mask.shape))
    masks = field_masks(targets[..., 0], kind)
    for j, name in enumerate(("dst", "src1", "src2"), start=1):
        losses.append(F.cross_entropy(outputs[name].reshape(-1, outputs[name].shape[-1]),
                                      targets[..., j].reshape(-1), reduction="none").reshape(mask.shape))
    for j, name, bits in ((4, "const", 12), (5, "branch", 8)):
        target_bits = torch.stack([(torch.div(targets[..., j], 1 << i, rounding_mode="floor") % 2).float()
                                   for i in range(bits)], dim=-1)
        bit_loss = F.binary_cross_entropy_with_logits(outputs[name], target_bits,
                                                       reduction="none").mean(-1)
        losses.append(bit_loss)
    total = outputs["op"].sum() * 0
    for name, loss in zip(("op", "dst", "src1", "src2", "const", "branch"), losses):
        active = mask if name == "op" else mask & masks[name]
        if active.any():
            total = total + (loss * active).sum() / active.sum()
    return total / 6


def bits_value(logits: torch.Tensor, bits: int) -> int:
    value = sum((int(logits[i].item() > 0) << i) for i in range(bits))
    return signed(value, bits)


@torch.no_grad()
def decode(outputs: dict[str, torch.Tensor], kind: str) -> Action | RVFields:
    op_index = int(outputs["op"][0].argmax(-1).item())
    regs = [int(outputs[name][0].argmax(-1).item()) for name in ("dst", "src1", "src2")]
    dst, src1, src2 = regs
    if kind == "rv32":
        op = RV_OPS[op_index]
        imm = bits_value(outputs["const"][0], 12) if op == "ADDI" else 0
        if op == "BNE": imm = bits_value(outputs["branch"][0], 8) & ~3
        if op in ("ADDI", "LW"): return RVFields(op, dst, src1 if op == "LW" else 0, 0, imm)
        if op in ("ADD", "SUB", "AND", "OR", "XOR", "SLL", "SRL", "SLT"):
            return RVFields(op, dst, src1, src2)
        if op == "SW": return RVFields(op, 0, src1, src2)
        if op == "BNE": return RVFields(op, 0, src1, 0, imm)
        return RVFields("JAL")
    op = OPS[op_index]
    if op == "CONST": return Action(op, dst, imm=bits_value(outputs["const"][0], 12))
    if 1 <= op_index <= 9: return Action(op, dst, src1, src2)
    if op == "LOAD": return Action(op, dst, src1)
    if op == "STORE": return Action(op, src1=src1, src2=src2)
    if op == "BRANCH": return Action(op, src1=src1, imm=bits_value(outputs["branch"][0], 8))
    return Action("HALT")


def encode_rv(fields: RVFields) -> int:
    op = fields.op
    if op == "ADDI": return addi(fields.dst, 0, fields.imm)
    if op == "ADD": return add(fields.dst, fields.src1, fields.src2)
    if op == "SUB": return sub(fields.dst, fields.src1, fields.src2)
    if op == "AND": return and_(fields.dst, fields.src1, fields.src2)
    if op == "OR": return or_(fields.dst, fields.src1, fields.src2)
    if op == "XOR": return xor_(fields.dst, fields.src1, fields.src2)
    if op == "SLL": return sll(fields.dst, fields.src1, fields.src2)
    if op == "SRL": return srl(fields.dst, fields.src1, fields.src2)
    if op == "SLT":
        from reflex.riscv import slt
        return slt(fields.dst, fields.src1, fields.src2)
    if op == "LW": return lw(fields.dst, fields.src1, 0)
    if op == "SW": return sw(fields.src2, fields.src1, 0)
    if op == "BNE": return bne(fields.src1, 0, fields.imm)
    if op == "JAL": return jal(0, 0)
    raise ValueError(op)


def exact_actions(outputs: dict[str, torch.Tensor], targets: torch.Tensor,
                  mask: torch.Tensor, kind: str) -> tuple[int, int, int]:
    op_match = outputs["op"].argmax(-1) == targets[..., 0]
    exact = op_match.clone()
    masks = field_masks(targets[..., 0], kind)
    for j, name in enumerate(("dst", "src1", "src2"), start=1):
        match = outputs[name].argmax(-1) == targets[..., j]
        exact &= match | ~masks[name]
    for j, name, bits in ((4, "const", 12), (5, "branch", 8)):
        target_bits = torch.stack([(torch.div(targets[..., j], 1 << i, rounding_mode="floor") % 2)
                                   for i in range(bits)], dim=-1)
        match = ((outputs[name] > 0) == target_bits.bool()).all(-1)
        exact &= match | ~masks[name]
    return int((exact & mask).sum()), int((op_match & mask).sum()), int(mask.sum())


def save_checkpoint(model: Controller, path: str | Path, **metadata) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 1, "kind": model.kind, "hidden": model.hidden_size,
                "recurrent": model.recurrent_size,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[Controller, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = Controller(checkpoint["kind"], checkpoint["hidden"], checkpoint["recurrent"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
