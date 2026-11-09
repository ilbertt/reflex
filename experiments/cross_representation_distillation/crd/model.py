"""Task-conditioned register-attention controller and latent-plan distillation."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ncm.model import Controller, value_features
from ncm.observations import action_target
from ncm.vm import OPS
from . import CONDITIONS


class ProgramPlanEncoder(nn.Module):
    """Privileged training-only encoder over verified static action programs."""
    def __init__(self, hidden: int, plans: int):
        super().__init__()
        self.op = nn.Embedding(len(OPS) + 1, hidden)
        self.fields = nn.Linear(5, hidden)
        self.position = nn.Embedding(256, hidden)
        self.recurrent = nn.GRU(hidden, hidden, batch_first=True)
        self.queries = nn.Parameter(torch.randn(plans, hidden) * 0.02)
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, programs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # program fields: op, dst, src1, src2, const, branch
        ops = programs[..., 0].long().clamp(0, len(OPS))
        fields = programs[..., 1:].float()
        fields = torch.stack((fields[..., 0] / 16, fields[..., 1] / 16,
                              fields[..., 2] / 16, fields[..., 3] / 4096,
                              fields[..., 4] / 256), dim=-1)
        positions = torch.arange(programs.shape[1], device=programs.device).clamp(max=255)
        tokens = self.op(ops) + self.fields(fields) + self.position(positions)[None]
        tokens = tokens * mask.unsqueeze(-1)
        encoded, _ = self.recurrent(tokens)
        query = self.queries[None].expand(programs.shape[0], -1, -1)
        attended, _ = self.attention(query, encoded, encoded,
                                     key_padding_mask=~mask, need_weights=False)
        return self.norm(query + attended)


class ConditionedController(Controller):
    """Experiment 4 NCM attention trunk with interchangeable task memory.

    `kind` remains ncm_attention so the original structured loss, masks, and
    decoder are reused without modification. No method in this class tokenizes,
    generates, or parses text.
    """
    def __init__(self, condition: str = "scratch", hidden: int = 96,
                 recurrent: int = 128, backbone_hidden: int = 896, plans: int = 8):
        super().__init__("ncm_attention", hidden, recurrent)
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.condition = condition
        self.backbone_hidden = backbone_hidden
        self.n_plans = plans
        if condition != "scratch":
            self.rep_projection = nn.Linear(backbone_hidden, hidden)
        if condition.startswith("static"):
            self.static_mix = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                            nn.Linear(hidden, hidden))
        if condition.startswith("token"):
            self.task_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
            self.task_norm = nn.LayerNorm(hidden)
        if condition.startswith("latent"):
            self.plan_queries = nn.Parameter(torch.randn(plans, hidden) * 0.02)
            self.planner_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
            self.planner_norm = nn.LayerNorm(hidden)
            self.planner_ff = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                            nn.Linear(2 * hidden, hidden))
            self.task_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
            self.task_norm = nn.LayerNorm(hidden)
            self.plan_output = nn.Linear(hidden, hidden)
        if condition == "latent_distill":
            self.program_encoder = ProgramPlanEncoder(hidden, plans)
            self.distill_projection = nn.Linear(hidden, hidden)

    def inference_parameters(self) -> int:
        excluded = {"program_encoder", "distill_projection"}
        return sum(p.numel() for name, p in self.named_parameters()
                   if not any(name.startswith(prefix + ".") for prefix in excluded))

    def prepare_condition(self, task: dict[str, torch.Tensor], reps: dict | None,
                          initial_values: torch.Tensor) -> tuple[torch.Tensor, dict]:
        base = self.task(task)
        if self.condition == "scratch":
            return base, {"memory": None, "mask": None, "plan": None}
        projected = self.rep_projection(reps["hidden"].float())
        if self.condition.startswith("static"):
            static = self.static_mix(self.rep_projection(reps["pooled"].float()))
            return base + static, {"memory": None, "mask": None, "plan": None}
        if self.condition.startswith("token"):
            return base, {"memory": projected, "mask": reps["mask"], "plan": None}
        # The plan depends only on task representations and the permitted initial
        # machine state. It is persistent for the complete execution.
        state_tokens = self.value(value_features(initial_values))
        state_roles = self.role(torch.arange(self.n_values, device=initial_values.device))[None]
        state_summary = (state_tokens + state_roles).mean(1, keepdim=True)
        query = self.plan_queries[None].expand(projected.shape[0], -1, -1) + state_summary
        plan, _ = self.planner_attention(query, projected, projected,
                                         key_padding_mask=~reps["mask"], need_weights=False)
        plan = self.planner_norm(query + plan)
        plan = self.planner_norm(plan + self.planner_ff(plan))
        plan = self.plan_output(plan)
        return base, {"memory": plan, "mask": None, "plan": plan}

    def step(self, values: torch.Tensor, feedback: torch.Tensor,
             task_context: torch.Tensor, hidden: torch.Tensor, condition: dict | None = None):
        tokens = self.value(value_features(values))
        roles = torch.arange(self.n_values, device=values.device)
        tokens = tokens + self.role(roles)[None]
        query = (hidden[:, :self.hidden_size] + task_context).unsqueeze(1)
        context, _ = self.attention(query, tokens, tokens, need_weights=False)
        x = context[:, 0] + task_context + self.feedback(feedback)
        if condition is not None and condition.get("memory") is not None:
            task_context_step, _ = self.task_attention(
                query, condition["memory"], condition["memory"],
                key_padding_mask=(~condition["mask"] if condition.get("mask") is not None else None),
                need_weights=False)
            x = x + self.task_norm(task_context_step[:, 0])
        hidden = self.recurrent_cell(x, hidden)
        out = {"op": self.op(hidden)}
        keys = self.register_key(tokens[:, :16])
        for name, query_head in zip(("dst", "src1", "src2"), self.register_queries):
            query_value = query_head(hidden)
            out[name] = torch.einsum("bh,bnh->bn", query_value, keys) / math.sqrt(self.hidden_size)
        out["const"] = self.const_bits(hidden)
        out["branch"] = self.branch_bits(hidden)
        return hidden, out

    def forward_sequence(self, values: torch.Tensor, feedback: torch.Tensor,
                         task: dict[str, torch.Tensor], reps: dict | None = None):
        task_context, condition = self.prepare_condition(task, reps, values[:, 0])
        hidden = self.initial_state(values.shape[0], values.device)
        steps = []
        for t in range(values.shape[1]):
            hidden, out = self.step(values[:, t], feedback[:, t], task_context, hidden, condition)
            steps.append(out)
        outputs = {name: torch.stack([step[name] for step in steps], dim=1)
                   for name in steps[0]}
        outputs["plan"] = condition["plan"]
        return outputs


def distillation_loss(model: ConditionedController, student_plan: torch.Tensor,
                      programs: torch.Tensor, program_mask: torch.Tensor,
                      temperature: float = 0.1) -> tuple[torch.Tensor, dict]:
    """Paired contrastive plan matching with anti-collapse variance regularization."""
    teacher_plan = model.program_encoder(programs, program_mask)
    student = model.distill_projection(student_plan.mean(1))
    teacher = model.distill_projection(teacher_plan.mean(1))
    student_n = F.normalize(student, dim=-1)
    teacher_n = F.normalize(teacher, dim=-1)
    logits = student_n @ teacher_n.T / temperature
    labels = torch.arange(len(logits), device=logits.device)
    contrastive = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    cosine = 1 - F.cosine_similarity(student_n, teacher_n, dim=-1).mean()
    # Keep per-dimension standard deviation near one. Unlike pure MSE, paired
    # in-batch negatives and this penalty prevent a constant-plan shortcut.
    std = torch.sqrt(student.var(0, unbiased=False) + 1e-4)
    variance = F.relu(0.25 - std).mean()
    loss = contrastive + cosine + 0.1 * variance
    with torch.no_grad():
        paired = (student_n * teacher_n).sum(-1).mean()
        similarity = student_n @ teacher_n.T
        negative = similarity.sum() / similarity.numel()
        plan_std = student.std(0, unbiased=False).mean()
    return loss, {"contrastive": float(contrastive.detach()), "cosine": float(cosine.detach()),
                  "paired_similarity": float(paired), "mean_similarity": float(negative),
                  "plan_std": float(plan_std)}


def save_conditioned(model: ConditionedController, path: str | Path, **metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 2, "condition": model.condition,
                "hidden": model.hidden_size, "recurrent": model.recurrent_size,
                "backbone_hidden": model.backbone_hidden, "plans": model.n_plans,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, path)


def load_conditioned(path: str | Path, device: str = "cpu") -> tuple[ConditionedController, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ConditionedController(checkpoint["condition"], checkpoint["hidden"],
                                  checkpoint["recurrent"], checkpoint.get("backbone_hidden", 896),
                                  checkpoint.get("plans", 8))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
