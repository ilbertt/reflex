"""Compact clamped recurrent controller and direct neural FSM construction."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .fields import (FIELD_OPS, Fields, advance, copy_buf, copy_fd, copy_len,
                     ecall, exit_code, exit_set, noop, reduce_len, set_nr)
from .machine import OPS
from .observations import GOAL1, GOAL2, N_OBS, RESULT

E_DIM, H_DIM = 16, 128
POS, NEG, LESS, RETRY = 0, 1, 2, 3
G1 = {op: 4 + i for i, op in enumerate(OPS)}
G2 = {op: 7 + i for i, op in enumerate(OPS)}


class RawRecurrentController(nn.Module):
    def __init__(self, hidden=H_DIM):
        super().__init__(); self.hidden_size = hidden
        self.event = nn.Linear(N_OBS, E_DIM)
        self.transition = nn.Linear(E_DIM + hidden, hidden)
        self.op = nn.Linear(hidden, 4)
        self.regs = nn.ModuleList([nn.Linear(hidden, 32) for _ in range(3)])
        self.bits = nn.Linear(hidden, 12)

    def initial_state(self, batch=1, device=None):
        return torch.zeros(batch, self.hidden_size, device=device or self.event.weight.device)

    def step(self, x, h):
        e = torch.clamp(self.event(x), 0, 1)
        h = torch.clamp(self.transition(torch.cat((e, h), dim=-1)), 0, 1)
        return h, self.heads(h)

    def heads(self, h):
        return (self.op(h), *[r(h) for r in self.regs], self.bits(h))

    def forward(self, xs):
        # xs [B,T,60], returns [B,T,...] and final hidden state.
        h = self.initial_state(xs.shape[0], xs.device)
        seq = []
        for t in range(xs.shape[1]):
            h, out = self.step(xs[:, t], h); seq.append(out)
        return [torch.stack([s[j] for s in seq], dim=1) for j in range(5)], h


def state_name(pos, op, stage): return f"p{pos}_{op}_{stage}"


def stage_fields(op, stage):
    table = {"copy": copy_fd(), "buf": copy_buf(), "len": copy_len(), "nr": set_nr(op),
             "call": ecall(), "retry_copy": copy_fd(), "retry_nr": set_nr(op), "retry_call": ecall(),
             "advance": advance(), "reduce": reduce_len(), "p_copy": copy_fd(),
             "p_buf": copy_buf(), "p_len": copy_len(), "p_call": ecall()}
    return table[stage]


def construct_programmed(model=None):
    """Construct raw-result event detectors and a recurrent FSM directly.

    Event units compute POS=max(0,result), NEG=max(0,-result),
    LESS=clamp(remaining-result), RETRY=clamp(result+5), and goal pass-throughs.
    Recurrent rows implement clamped Boolean transitions over these events and
    previous hidden states. No observation contains those computed predicates.
    """
    model = model or RawRecurrentController()
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
        model.event.weight[POS, RESULT] = 1
        model.event.weight[NEG, RESULT] = -1
        model.event.weight[LESS, 22] = 512
        model.event.weight[LESS, RESULT] = -1
        model.event.weight[RETRY, RESULT] = 1; model.event.bias[RETRY] = 5
        for base, dest in ((GOAL1, 4), (GOAL2, 7)):
            for i in range(3): model.event.weight[dest + i, base + i] = 1
        names = []
        def state(pos, op, stage):
            name = state_name(pos, op, stage)
            if name not in names: names.append(name)
            return names.index(name)
        # Allocate every state before wiring transitions.
        for pos in (0, 1):
            for op in OPS:
                stages = ["copy", "nr", "call"] if op == "close" else ["copy", "buf", "len", "nr", "call"]
                if op != "close": stages += ["retry_copy", "retry_nr", "retry_call"]
                if op == "write": stages += ["advance", "reduce", "p_copy", "p_buf", "p_len", "p_call"]
                for stage in stages: state(pos, op, stage)
                if pos == 0: state(pos, op, "ok_gate")
                for kind in ("ok", "bad"):
                    for stage in ("exit_nr", "exit_code", "exit_call"): state(pos, op, f"{kind}_{stage}")
        assert len(names) <= H_DIM, len(names)
        def transition(target, sources=(), positive=(), negative=()):
            t = state(*target)
            for source in sources: model.transition.weight[t, E_DIM + state(*source)] = 1
            for e in positive: model.transition.weight[t, e] = 1
            for e in negative: model.transition.weight[t, e] = -1
            # A source group counts as one positive conjunction condition.
            k = (1 if sources else 0) + len(positive)
            model.transition.bias[t] = -float(k - 1)
        # Initial goal selects the first operation without using PC or a phase input.
        for op in OPS:
            transition((0, op, "copy"), positive=(G1[op],))
            # Goal tokens persist, so initial transitions must be inhibited after
            # any recurrent state becomes active.
            target = state(0, op, "copy")
            model.transition.weight[target, E_DIM:] = -1
        for pos in (0, 1):
            for op in OPS:
                stages = ["copy", "nr", "call"] if op == "close" else ["copy", "buf", "len", "nr", "call"]
                for a, b in zip(stages, stages[1:]): transition((pos, op, b), sources=((pos, op, a),))
                calls = [(pos, op, "call")]
                if op != "close":
                    transition((pos, op, "retry_nr"), sources=((pos, op, "retry_copy"),))
                    transition((pos, op, "retry_call"), sources=((pos, op, "retry_nr"),))
                    calls.append((pos, op, "retry_call"))
                if op == "write":
                    partial = ["advance", "reduce", "p_copy", "p_buf", "p_len", "p_call"]
                    for a, b in zip(partial, partial[1:]): transition((pos, op, b), sources=((pos, op, a),))
                    calls.append((pos, op, "p_call"))
                # Outcome transitions computed from raw result and x22, never a status label.
                if op == "close":
                    success_pos, success_neg = (), (POS, NEG)
                elif op == "read": success_pos, success_neg = (POS,), ()
                else: success_pos, success_neg = (POS,), (LESS,)
                if pos == 0:
                    transition((pos, op, "ok_gate"), sources=calls,
                               positive=success_pos, negative=success_neg)
                    for next_op in OPS:
                        transition((1, next_op, "copy"), sources=((pos, op, "ok_gate"),),
                                   positive=(G2[next_op],))
                else:
                    transition((pos, op, "ok_exit_nr"), sources=calls,
                               positive=success_pos, negative=success_neg)
                transition((pos, op, "bad_exit_nr"), sources=calls,
                           positive=(NEG,), negative=(RETRY,) if op != "close" else ())
                if op != "close":
                    transition((pos, op, "retry_copy"), sources=calls, positive=(NEG, RETRY))
                if op == "write":
                    transition((pos, op, "advance"), sources=calls, positive=(POS, LESS))
                for kind, code in (("ok", 0), ("bad", 1)):
                    transition((pos, op, f"{kind}_exit_code"), sources=((pos, op, f"{kind}_exit_nr"),))
                    transition((pos, op, f"{kind}_exit_call"), sources=((pos, op, f"{kind}_exit_code"),))
        # Output circuits decode fields, not whole-word vocabulary entries.
        for head in (model.op, *model.regs): head.bias.fill_(-1)
        model.bits.bias.fill_(-4)
        for pos in (0, 1):
            for op in OPS:
                stages = ["copy", "nr", "call"] if op == "close" else ["copy", "buf", "len", "nr", "call"]
                if op != "close": stages += ["retry_copy", "retry_nr", "retry_call"]
                if op == "write": stages += ["advance", "reduce", "p_copy", "p_buf", "p_len", "p_call"]
                pairs = [(stage, stage_fields(op, stage)) for stage in stages]
                if pos == 0: pairs.append(("ok_gate", noop()))
                pairs += [(f"ok_exit_nr", exit_set()), ("ok_exit_code", exit_code(0)), ("ok_exit_call", ecall()),
                          ("bad_exit_nr", exit_set()), ("bad_exit_code", exit_code(1)), ("bad_exit_call", ecall())]
                for stage, f in pairs:
                    unit = state(pos, op, stage)
                    model.op.weight[FIELD_OPS.index(f.op), unit] = 8
                    for head, value in zip(model.regs, (f.rd, f.rs1, f.rs2)): head.weight[value, unit] = 8
                    if f.op == "addi":
                        for bit in range(12):
                            if (f.imm & 0xFFF) & (1 << bit): model.bits.weight[bit, unit] = 8
    model.programmed_states = names
    return model


@torch.no_grad()
def decode(out):
    # out is a tuple of batched tensors for one step.
    op = int(out[0][0].argmax(-1)); regs = [int(out[i + 1][0].argmax(-1)) for i in range(3)]
    bits = (out[4][0] > 0).to(torch.int64).cpu().tolist()
    imm = sum(int(b) << i for i, b in enumerate(bits)); imm = imm - 4096 if imm & 2048 else imm
    return Fields(FIELD_OPS[op], *regs, imm)


def save(model, path, **metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 2, "hidden": model.hidden_size,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "metadata": metadata}, path)


def load(path, device="cpu"):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = RawRecurrentController(c["hidden"]); m.load_state_dict(c["state_dict"]); m.to(device).eval()
    return m, c
