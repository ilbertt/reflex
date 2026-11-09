"""Immediate decoder ablation with executed RV32I outcomes and no word codebook."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from weight_space.track_b import OPS, Spec, encode, execute_spec, feature, make_specs


class Decoder(nn.Module):
    def __init__(self, kind, imm_values=()):
        super().__init__(); self.kind = kind
        self.trunk = nn.Linear(157, 128)
        self.op = nn.Linear(128, 8); self.regs = nn.ModuleList([nn.Linear(128, 32) for _ in range(3)])
        if kind == "bitwise": self.imm = nn.Linear(128, 20)
        elif kind == "hierarchical":
            self.sign = nn.Linear(128, 2); self.imm = nn.Linear(128, 20)
        elif kind == "field":
            self.imm = nn.Linear(128, len(imm_values)); self.register_buffer("values", torch.asarray(imm_values, dtype=torch.int64))
        else: raise ValueError(kind)

    def common(self, x):
        h = torch.relu(self.trunk(x)); return self.op(h), [r(h) for r in self.regs], h


def bits_of(values):
    values = torch.as_tensor(values)
    return torch.as_tensor([[(int(v) >> i) & 1 for i in range(20)] for v in values], dtype=torch.float32)


def train_one(kind, train, val, seed, epochs, device):
    torch.manual_seed(seed); values = sorted({s.imm for s in train})
    model = Decoder(kind, values).to(device); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    x = torch.from_numpy(np.stack([feature(s) for s in train])).to(device)
    op = torch.asarray([OPS.index(s.op) for s in train], device=device)
    regs = torch.asarray([[s.rd, s.rs1, s.rs2] for s in train], device=device)
    raw = [s.imm for s in train]
    bits = bits_of(raw).to(device); sign = torch.asarray([int(v < 0) for v in raw], device=device)
    magnitude = bits_of([abs(v) for v in raw]).to(device)
    value_index = {v: i for i, v in enumerate(values)}
    field = torch.asarray([value_index[v] for v in raw], device=device)
    history = []
    for epoch in range(epochs + 1):
        if epoch % 5 == 0 or epoch == epochs:
            acc = evaluate(model, val, device)["word_accuracy"]; history.append({"epoch": epoch, "val_word_accuracy": acc})
        if epoch == epochs: break
        model.train()
        for start in range(0, len(x), 64):
            sl = slice(start, start + 64); oh, rh, h = model.common(x[sl]); opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(oh, op[sl]) + sum(F.cross_entropy(rh[j], regs[sl, j]) for j in range(3))
            if kind == "bitwise": loss += F.binary_cross_entropy_with_logits(model.imm(h), bits[sl])
            elif kind == "hierarchical":
                loss += F.cross_entropy(model.sign(h), sign[sl]) + F.binary_cross_entropy_with_logits(model.imm(h), magnitude[sl])
            else: loss += F.cross_entropy(model.imm(h), field[sl])
            loss.backward(); opt.step()
    return model, history


@torch.no_grad()
def predict(model, specs, device):
    x = torch.from_numpy(np.stack([feature(s) for s in specs])).to(device)
    oh, rh, h = model.common(x); ops = oh.argmax(-1).cpu().numpy(); regs = [r.argmax(-1).cpu().numpy() for r in rh]
    if model.kind == "field": imms = model.imm(h).argmax(-1).cpu().numpy(); imms = model.values[imms].cpu().numpy()
    else:
        raw = model.imm(h); b = (raw > 0).cpu().numpy().astype(np.int64)
        vals = np.asarray([sum(int(b[row, i]) << i for i in range(20)) for row in range(len(specs))])
        if model.kind == "bitwise": imms = np.where(vals & 0x80000, vals - 2**20, vals)
        else:
            sign = model.sign(h).argmax(-1).cpu().numpy(); imms = np.where(sign, -vals, vals)
    words = []
    for i, op_idx in enumerate(ops):
        op = OPS[int(op_idx)]; imm = int(imms[i])
        if op in ("addi", "lw", "sw"):
            imm &= 4095; imm = imm - 4096 if imm & 2048 else imm
        elif op in ("beq", "bne"):
            imm &= 8191; imm = imm - 8192 if imm & 4096 else imm; imm &= ~1
        elif op in ("add", "sub"): imm = 0
        elif op == "lui":
            imm &= 0xFFFFF; imm = imm - 2**20 if imm & 0x80000 else imm
        words.append(encode(Spec(op, int(regs[0][i]), int(regs[1][i]), int(regs[2][i]), imm)))
    return np.asarray(words, dtype=np.uint32).astype(np.int64)


def evaluate(model, specs, device):
    pred = predict(model, specs, device); truth = np.asarray([encode(s) for s in specs], dtype=np.uint32).astype(np.int64)
    semantic = []; valid = []
    for s, p, t in zip(specs, pred, truth):
        try:
            actual = execute_spec(s, int(p)); valid.append(True)
            semantic.append(actual == execute_spec(s, int(t)))
        except Exception: valid.append(False); semantic.append(False)
    return {"examples": len(specs), "word_accuracy": float(np.mean(pred == truth)),
            "execution_success": float(np.mean(semantic)), "illegal_or_fault_rate": 1 - float(np.mean(valid)),
            "parameters": sum(p.numel() for p in model.parameters()),
            "by_operation": {op: float(np.mean((pred == truth)[[s.op == op for s in specs]])) for op in OPS}}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--root", default="experiments/weight_space/experiment_2")
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu"); a = p.parse_args()
    root = Path(a.root); t0 = time.perf_counter()
    splits = {"train": make_specs("train", 512), "val": make_specs("val", 128), "ood": make_specs("ood", 256)}
    out = {"runs": [], "decoders": ["bitwise", "hierarchical", "field"], "whole_word_codebook": False}
    for kind in out["decoders"]:
        for seed in a.seeds:
            model, history = train_one(kind, splits["train"], splits["val"], seed, a.epochs, a.device)
            run = {"kind": kind, "seed": seed, "history": history,
                   "train_seen": evaluate(model, splits["train"], a.device),
                   "val": evaluate(model, splits["val"], a.device), "ood": evaluate(model, splits["ood"], a.device)}
            out["runs"].append(run); torch.save({"kind": kind, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                                                  root / f"checkpoints/immediate_{kind}_seed{seed}.pt")
            print(kind, seed, "val", run["val"]["word_accuracy"], "ood", run["ood"]["word_accuracy"], flush=True)
    out["runtime_seconds"] = time.perf_counter() - t0; out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    (root / "results/immediate.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__": main()
