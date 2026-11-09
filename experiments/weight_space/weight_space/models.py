"""Comparable neural controllers and direct weight construction."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .actions import ACTION_INDEX, N_ACTIONS, OPERATIONS
from .features import N_FEATURES
from .protocol import programming_rules
from .sandbox import STATUS_INDEX

HIDDEN = 96


class StructuredController(nn.Module):
    """A small ReLU network over generic live machine-state features."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.hidden_size = hidden
        self.input = nn.Linear(N_FEATURES, hidden)
        self.output = nn.Linear(hidden, N_ACTIONS)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.input.weight, a=5**0.5)
        nn.init.zeros_(self.input.bias)
        nn.init.kaiming_uniform_(self.output.weight, a=5**0.5)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        h = torch.relu(self.input(x))
        logits = self.output(h)
        return (logits, h) if return_hidden else logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)


def construct_programmed(model: StructuredController | None = None) -> StructuredController:
    """Directly encode protocol conjunctions; no data, loss, or optimizer.

    Each hidden ReLU computes ``max(0, sum(active one-hot features) - n + 1)``.
    It is exactly 1 when all of a rule's PC/op/status conditions hold and 0 if
    any condition is absent. Output weights of +8 route the detector to its
    structured action. All other tensor entries are explicitly zero.
    """
    model = model or StructuredController()
    with torch.no_grad():
        model.input.weight.zero_()
        model.input.bias.zero_()
        model.output.weight.zero_()
        model.output.bias.fill_(-1.0)
        for unit, rule in enumerate(programming_rules()):
            model.input.weight[unit, rule.pc] = 1.0
            model.input.weight[unit, 16 + OPERATIONS.index(rule.op)] = 1.0
            n_conditions = 2
            if rule.status is not None:
                model.input.weight[unit, 20 + STATUS_INDEX[rule.status]] = 1.0
                n_conditions += 1
            model.input.bias[unit] = -float(n_conditions - 1)
            model.output.weight[ACTION_INDEX[rule.action], unit] = 8.0
    return model


def save_checkpoint(model: StructuredController, path: str | Path, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 1, "architecture": "relu_structured_controller",
                "input_dim": N_FEATURES, "hidden_dim": model.hidden_size,
                "output_dim": N_ACTIONS, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[StructuredController, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = StructuredController(ckpt["hidden_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
