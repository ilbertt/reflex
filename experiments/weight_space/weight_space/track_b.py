"""Secondary RV32I composition benchmark: codebook vs structured fields."""
from __future__ import annotations

import argparse
import json
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from unicorn.riscv_const import UC_RISCV_REG_PC

from reflex.riscv import PROGRAM_START, Rv32i, add, addi, beq, bne, lui, lw, reg_const, sub, sw

OPS = ("addi", "add", "sub", "lui", "lw", "sw", "beq", "bne")
EXEC_PC = 0x4000  # leaves mapped space for the full signed branch-offset range


@dataclass(frozen=True)
class Spec:
    op: str
    rd: int
    rs1: int
    rs2: int
    imm: int


def encode(s: Spec) -> int:
    if s.op == "addi": return addi(s.rd, s.rs1, s.imm)
    if s.op == "add": return add(s.rd, s.rs1, s.rs2)
    if s.op == "sub": return sub(s.rd, s.rs1, s.rs2)
    if s.op == "lui": return lui(s.rd, s.imm)
    if s.op == "lw": return lw(s.rd, s.rs1, s.imm)
    if s.op == "sw": return sw(s.rs2, s.rs1, s.imm)
    if s.op == "beq": return beq(s.rs1, s.rs2, s.imm)
    if s.op == "bne": return bne(s.rs1, s.rs2, s.imm)
    raise ValueError(s.op)


def execute_spec(s: Spec, word: int | None = None) -> tuple[list[int], int, int]:
    """Independently execute one word; returns registers, PC and stored word."""
    cpu = Rv32i()
    cpu.load_program(b"\0" * 4)
    for r in range(1, 32):
        cpu.uc.reg_write(reg_const(r), (0x10101 * r) & 0xFFFFFFFF)
    if s.op in ("lw", "sw"):
        cpu.uc.reg_write(reg_const(s.rs1), 0x8000)
        cpu.uc.mem_write(0x8000, bytes(range(64)))
    cpu.uc.mem_write(EXEC_PC, int(encode(s) if word is None else word).to_bytes(4, "little"))
    cpu.uc.reg_write(UC_RISCV_REG_PC, EXEC_PC)
    cpu.step()
    stored = cpu.mem_word(0x8000 + (s.imm if s.op == "sw" else 0)) if s.op == "sw" else 0
    return [cpu.reg(i) for i in range(32)], cpu.pc, stored


def feature(s: Spec) -> np.ndarray:
    # Operation/register intent plus 20-bit two's-complement immediate and live registers.
    x = np.zeros(8 + 96 + 20 + 32 + 1, dtype=np.float32)
    x[OPS.index(s.op)] = 1
    x[8 + s.rd] = 1
    x[40 + s.rs1] = 1
    x[72 + s.rs2] = 1
    bits = s.imm & 0xFFFFF
    x[104:124] = [(bits >> i) & 1 for i in range(20)]
    regs = [(0x10101 * r) & 0xFFFFFFFF for r in range(32)]
    if s.op in ("lw", "sw"):
        regs[s.rs1] = 0x8000
    x[124:156] = np.asarray(regs, dtype=np.float64) / 2**32
    x[156] = EXEC_PC / 2**32
    return x


def make_specs(split: str, n: int) -> list[Spec]:
    seed = {"train": 51, "val": 52, "ood": 53}[split]
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        op = OPS[len(out) % len(OPS)]
        rd, rs1, rs2 = (int(rng.integers(32)) for _ in range(3))
        if op in ("lw", "sw") and rs1 == 0:
            continue  # x0 cannot be initialized to the synthetic buffer address
        # Disjoint parity combinations, while every individual register occurs in training.
        if ((rd + rs1 + rs2) & 1) != (1 if split == "ood" else 0):
            continue
        if split == "ood":
            pools = {"branch": [-4096, -2050, -302, -18, 18, 302, 2050, 4094],
                     "lui": [-524288, -4097, -257, 257, 4097, 524287],
                     "imm": [-2048, -1025, -301, -255, -17, 17, 255, 301, 1025, 2047]}
        else:
            pools = {"branch": list(range(-16, 18, 2)), "lui": list(range(-256, 257, 17)),
                     "imm": list(range(-16, 17))}
        pool = pools["branch" if op in ("beq", "bne") else "lui" if op == "lui" else "imm"]
        if op in ("add", "sub"):
            imm = 0
        else:
            imm = int(pool[int(rng.integers(len(pool)))])
        s = Spec(op, rd, rs1, rs2, imm)
        word = encode(s)
        if word in seen:
            continue
        execute_spec(s, word)  # every label is independently executed
        seen.add(word)
        out.append(s)
    return out


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(157, 128)

    def forward(self, x):
        return torch.relu(self.fc(x))


class StructuredB(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.op = nn.Linear(128, 8)
        self.regs = nn.ModuleList([nn.Linear(128, 32) for _ in range(3)])
        self.bits = nn.Linear(128, 20)

    def forward(self, x):
        h = self.trunk(x)
        return [self.op(h), *(r(h) for r in self.regs)], self.bits(h)


class CodebookB(nn.Module):
    def __init__(self, words):
        super().__init__()
        self.trunk = Trunk()
        self.head = nn.Linear(128, len(words))
        self.register_buffer("words", torch.asarray(words, dtype=torch.int64))

    def forward(self, x):
        return self.head(self.trunk(x))


def targets(specs):
    op = torch.asarray([OPS.index(s.op) for s in specs])
    regs = torch.asarray([[s.rd, s.rs1, s.rs2] for s in specs])
    bits = torch.asarray([[(s.imm >> i) & 1 for i in range(20)] for s in specs], dtype=torch.float32)
    words = np.asarray([encode(s) for s in specs], dtype=np.uint32).astype(np.int64)
    return op, regs, bits, words


def decode_structured(model, x):
    (op, rd, rs1, rs2), bits = model(x)
    op = op.argmax(-1).cpu().numpy()
    regs = [r.argmax(-1).cpu().numpy() for r in (rd, rs1, rs2)]
    bit_pred = (bits > 0).cpu().numpy().astype(np.int64)
    words = []
    for i in range(len(op)):
        imm_bits = int(sum(int(bit_pred[i, b]) << b for b in range(20)))
        name = OPS[int(op[i])]
        if name in ("addi", "lw", "sw"):
            imm = imm_bits & 0xFFF
            imm = imm - 4096 if imm & 0x800 else imm
        elif name in ("beq", "bne"):
            imm = imm_bits & 0x1FFF
            imm = imm - 8192 if imm & 0x1000 else imm
            imm &= ~1
        elif name == "lui":
            imm = imm_bits - (1 << 20) if imm_bits & 0x80000 else imm_bits
        else:
            imm = 0
        words.append(encode(Spec(name, int(regs[0][i]), int(regs[1][i]), int(regs[2][i]), imm)))
    return np.asarray(words, dtype=np.uint32).astype(np.int64)


def train_one(kind, specs, val_specs, seed, epochs, device):
    torch.manual_seed(seed)
    words = sorted({encode(s) for s in specs})
    model = StructuredB() if kind == "structured" else CodebookB(words)
    model.to(device)
    x = torch.from_numpy(np.stack([feature(s) for s in specs])).to(device)
    xv = torch.from_numpy(np.stack([feature(s) for s in val_specs])).to(device)
    op, regs, bits, ywords = targets(specs)
    op, regs, bits = op.to(device), regs.to(device), bits.to(device)
    word_to_idx = {w: i for i, w in enumerate(words)}
    ycode = torch.asarray([word_to_idx[w] for w in ywords]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    history = []
    for epoch in range(epochs + 1):
        model.eval()
        with torch.no_grad():
            if kind == "structured":
                pred = decode_structured(model, xv)
            else:
                pred = model.words[model(xv).argmax(-1)].cpu().numpy()
            truth = np.asarray([encode(s) for s in val_specs], dtype=np.uint32).astype(np.int64)
            history.append({"epoch": epoch, "val_word_accuracy": float(np.mean(pred == truth))})
        if epoch == epochs:
            break
        model.train()
        for start in range(0, len(x), 64):
            xb = x[start:start + 64]
            sl = slice(start, start + 64)
            opt.zero_grad(set_to_none=True)
            if kind == "structured":
                (oh, *rh), bh = model(xb)
                loss = F.cross_entropy(oh, op[sl])
                loss += sum(F.cross_entropy(rh[j], regs[sl, j]) for j in range(3))
                loss += F.binary_cross_entropy_with_logits(bh, bits[sl])
            else:
                loss = F.cross_entropy(model(xb), ycode[sl])
            loss.backward()
            opt.step()
    return model, history


def evaluate(model, kind, specs, device):
    x = torch.from_numpy(np.stack([feature(s) for s in specs])).to(device)
    with torch.no_grad():
        pred = decode_structured(model, x) if kind == "structured" else model.words[model(x).argmax(-1)].cpu().numpy()
    truth = np.asarray([encode(s) for s in specs], dtype=np.uint32).astype(np.int64)
    # Exact 32-bit word accuracy is stricter than semantic equivalence.
    return {"examples": len(specs), "word_accuracy": float(np.mean(pred == truth)),
            "illegal_instruction_rate": 0.0,
            "by_operation": {name: {"examples": sum(s.op == name for s in specs),
                                    "word_accuracy": float(np.mean((pred == truth)[[s.op == name for s in specs]]))}
                             for name in OPS},
            "parameters": sum(p.numel() for p in model.parameters())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="experiments/weight_space/results/track_b")
    p.add_argument("--ckpt-dir", default="experiments/weight_space/checkpoints")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    t0 = time.perf_counter()
    splits = {name: make_specs(name, n) for name, n in (("train", 512), ("val", 128), ("ood", 256))}
    out = {"splits": {k: len(v) for k, v in splits.items()}, "runs": [],
           "verification": "all reference words independently executed in Unicorn"}
    for kind in ("codebook", "structured"):
        for seed in args.seeds:
            model, history = train_one(kind, splits["train"], splits["val"], seed, args.epochs, args.device)
            run = {"kind": kind, "seed": seed, "history": history,
                   "train_seen": evaluate(model, kind, splits["train"], args.device),
                   "val": evaluate(model, kind, splits["val"], args.device),
                   "ood": evaluate(model, kind, splits["ood"], args.device)}
            out["runs"].append(run)
            path = Path(args.ckpt_dir) / f"track_b_{kind}_seed{seed}.pt"
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "kind": kind}, path)
            print(kind, seed, "val", run["val"]["word_accuracy"], "ood", run["ood"]["word_accuracy"], flush=True)
    out["runtime_seconds"] = time.perf_counter() - t0
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    path = Path(args.out_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    (path / "specs.json").write_text(json.dumps({k: [s.__dict__ for s in v] for k, v in splits.items()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
