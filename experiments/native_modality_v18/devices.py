#!/usr/bin/env python3
"""v18 bounded numerical symbolic controller graph. v17 synthetic devices only.

No host devices, ports, or OS control. Device physics, split, audit, and
invalid_suite stay in v17. The learned controller predicts symbolic action
nodes and descriptor edges; it does not call build_actions or copy reference
actions when a prediction fails.

Constants below are fixed before fit and must not be edited from scores.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load_v17():
    try:
        from experiments.native_modality_v17 import devices as mod
        return mod
    except ImportError:
        path = Path(__file__).resolve().parents[1] / "native_modality_v17" / "devices.py"
        spec = importlib.util.spec_from_file_location("nm_v17_devices", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


v17 = load_v17()

# Fixed before fit. Do not retune from scores.
SEED = 17
HIDDEN = 32
EPOCHS = 500
LR = 0.2
REPAIR_HIDDEN = 16
REPAIR_EPOCHS = 400
REPAIR_LR = 0.2
REPAIR_REPEAT = 8
POS_N = 15
TRACE_LEN = 14
STOP = 7
REPAIR_MAX = 2
OBS_MAX = 4
AUX_MAX = 16
READY_LO, READY_HI = 1, 5
R_NONE, R_WAIT, R_MASK = 0, 1, 2
# Policy inputs are position, IO role, and protocol fields whose symbols
# change the program. Slot permutation, ready_bit, owner, bases, and raw
# payload bytes are descriptor operands of the binder, not policy features.
EXTRA = 4
IN_N = POS_N + EXTRA
REPAIR_IN = 19
HEADS = ("op", "addr", "val", "aux", "width", "owner")
N_OUT = (8, 9, 13, 6, 2, 2)
VAL_NAME = (
    "zero", "one", "owner", "ready_at", "init", "nbytes", "req", "ready_mask",
    "wait_src", "pay0", "pay1", "pay2", "pay3",
)
OP_NAME = ("disc", "claim", "write", "wait", "consume", "output", "read", "stop")
AUX_NAME = ("zero", "deadline", "i0", "i1", "i2", "i3")
METHODS = ("reference", "deterministic", "v17_neural", "neural_graph", "interactive_graph")


def features(words, pos):
    x = np.zeros(IN_N, dtype=np.float64)
    x[int(pos)] = 1.0
    x[POS_N] = float(words[2])
    x[POS_N + 1] = 0.0 if words[2] else 1.0
    x[POS_N + 2] = float(words[5]) / 4.0
    x[POS_N + 3] = float(words[4]) / 2.0
    return x


def sem_src(words, addr):
    if addr == 0:
        return 0
    base = words[13] if words[12] == 0 else words[15]
    for s in range(v17.N_SEM):
        if base + words[18 + 4 * s + 1] == addr:
            return int(words[18 + 4 * s]) + 1
    return None


def align_action(words, act):
    if type(act) not in (tuple, list) or len(act) != 6:
        return None
    op, addr, width, value, owner, aux = (int(x) for x in act)
    if not 0 <= op <= 6:
        return None
    addr_src = sem_src(words, addr)
    if addr_src is None:
        return None
    sem = None if addr_src == 0 else addr_src - 1
    if op == v17.OP_DISC:
        width_src = 0
    else:
        width_src = 1
    if width_src == 0 and width != 1:
        return None
    if width_src == 1 and width != int(words[5]):
        return None
    if owner == 0:
        owner_src = 0
    elif owner == int(words[6]):
        owner_src = 1
    else:
        return None
    if op in (v17.OP_DISC, v17.OP_READ):
        val_src = 0 if value == 0 else None
    elif op == v17.OP_CLAIM:
        val_src = 2 if value == int(words[6]) else None
    elif op == v17.OP_WAIT:
        val_src = 8 if value == int(words[4]) else None
    elif op == v17.OP_CONSUME:
        val_src = 7 if value == (1 << int(words[3])) else None
    elif op == v17.OP_OUTPUT:
        if int(words[2]) == 1:
            val_src = 0 if value == 0 else None
        elif aux in (0, 1, 2, 3) and len(words) > 50 + aux and value == int(words[50 + aux]):
            val_src = 9 + int(aux)
        else:
            val_src = None
    elif op == v17.OP_WRITE:
        if sem == v17.SEM_IE and value == 1:
            val_src = 1
        elif sem == v17.SEM_DEAD and value == int(words[9]):
            val_src = 3
        elif sem == v17.SEM_CTRL and value == int(words[7]):
            val_src = 4
        elif sem == v17.SEM_CTRL and value == int(words[8]):
            val_src = 6
        elif sem == v17.SEM_SRC and value == int(words[11]):
            val_src = 5
        else:
            val_src = None
    else:
        val_src = None
    if val_src is None:
        return None
    if op == v17.OP_WAIT:
        aux_src = 1 if aux == int(words[10]) else None
    elif op == v17.OP_OUTPUT:
        aux_src = 2 + int(aux) if aux in (0, 1, 2, 3) else None
    else:
        aux_src = 0 if aux == 0 else None
    if aux_src is None:
        return None
    return (op, addr_src, val_src, aux_src, width_src, owner_src)


def align_trace(words, actions):
    nodes = []
    for act in actions:
        node = align_action(words, act)
        if node is None:
            return None
        nodes.append(node)
    if len(nodes) + 1 > POS_N:
        return None
    nodes.append((STOP, 0, 0, 0, 0, 0))
    return nodes


def resolve_val(words, src):
    if src == 0:
        return 0
    if src == 1:
        return 1
    if src == 2:
        return int(words[6])
    if src == 3:
        return int(words[9])
    if src == 4:
        return int(words[7])
    if src == 5:
        return int(words[11])
    if src == 6:
        return int(words[8])
    if src == 7:
        bit = int(words[3])
        if not READY_LO <= bit <= READY_HI:
            return None
        return 1 << bit
    if src == 8:
        return int(words[4])
    if 9 <= src <= 12:
        k = src - 9
        if len(words) <= 50 + k:
            return None
        return int(words[50 + k])
    return None


def resolve_aux(words, src):
    if src == 0:
        return 0
    if src == 1:
        dead = int(words[10])
        if 1 <= dead <= AUX_MAX:
            return dead
        return None
    if 2 <= src <= 5:
        return src - 2
    return None


def bind_node(words, node):
    op, addr_src, val_src, aux_src, width_src, owner_src = (int(v) for v in node)
    if op == STOP or not 0 <= op <= 6:
        return None
    if addr_src == 0:
        addr = 0
    elif 1 <= addr_src <= v17.N_SEM:
        sem = addr_src - 1
        base = words[13] if words[12] == 0 else words[15]
        addr = None
        for s in range(v17.N_SEM):
            if int(words[18 + 4 * s]) == sem:
                addr = int(base + words[18 + 4 * s + 1])
                break
        if addr is None:
            return None
    else:
        return None
    width = 1 if width_src == 0 else int(words[5])
    owner = 0 if owner_src == 0 else int(words[6])
    value = resolve_val(words, val_src)
    aux = resolve_aux(words, aux_src)
    if value is None or aux is None:
        return None
    act = (op, addr, width, value, owner, aux)
    if any(v < 0 or v >= 2 ** 32 for v in act):
        return None
    return act


def node_view(node, pos):
    op, addr_src, val_src, aux_src, width_src, owner_src = (int(v) for v in node)
    edges = []
    if addr_src:
        edges.append({"field": "addr", "desc": "sem:%d" % (addr_src - 1)})
    edges.append({"field": "val", "desc": VAL_NAME[val_src] if val_src < len(VAL_NAME) else str(val_src)})
    edges.append({"field": "aux", "desc": AUX_NAME[aux_src] if aux_src < len(AUX_NAME) else str(aux_src)})
    edges.append({"field": "width", "desc": "lit1" if width_src == 0 else "width"})
    edges.append({"field": "owner", "desc": "lit0" if owner_src == 0 else "owner"})
    return {
        "pos": int(pos),
        "op": op,
        "op_name": OP_NAME[op] if op < len(OP_NAME) else str(op),
        "addr": addr_src,
        "val": val_src,
        "aux": aux_src,
        "width": width_src,
        "owner": owner_src,
        "edges": edges,
    }


def fit_multi(x, ys, n_outs, hidden, epochs, lr, seed):
    rng = np.random.RandomState(seed)
    n, d = x.shape
    w1 = rng.normal(0, 0.15, (d, hidden))
    b1 = np.zeros(hidden)
    specs = []
    for c in n_outs:
        specs.append((
            rng.normal(0, 0.15, (hidden, c)),
            np.zeros(c),
            rng.normal(0, 0.15, (d, c)),
            np.zeros(c),
        ))
    for _ in range(epochs):
        h = np.tanh(x @ w1 + b1)
        dh = np.zeros_like(h)
        nxt = []
        for (w, b, s, sb), y in zip(specs, ys):
            logits = h @ w + b + x @ s + sb
            logits = logits - logits.max(axis=1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            dlog = prob.copy()
            dlog[np.arange(n), y] -= 1.0
            dlog /= float(n)
            dh += (dlog @ w.T) * (1.0 - h * h)
            nxt.append((
                w - lr * (h.T @ dlog),
                b - lr * dlog.sum(axis=0),
                s - lr * (x.T @ dlog),
                sb - lr * dlog.sum(axis=0),
            ))
        dh /= float(len(specs))
        w1 = w1 - lr * (x.T @ dh)
        b1 = b1 - lr * dh.sum(axis=0)
        specs = nxt
    return (w1, b1, specs)


def predict_multi(model, x):
    w1, b1, specs = model
    single = x.ndim == 1
    if single:
        x = x.reshape(1, -1)
    h = np.tanh(x @ w1 + b1)
    cols = []
    for w, b, s, sb in specs:
        cols.append(np.argmax(h @ w + b + x @ s + sb, axis=1))
    if single:
        return [int(c[0]) for c in cols]
    return cols


def fit_mlp(x, y, n_class, hidden, epochs, lr, seed):
    rng = np.random.RandomState(seed)
    n, d = x.shape
    w1 = rng.normal(0, 0.15, (d, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0, 0.15, (hidden, n_class))
    b2 = np.zeros(n_class)
    ws = rng.normal(0, 0.15, (d, n_class))
    bs = np.zeros(n_class)
    for _ in range(epochs):
        h = np.tanh(x @ w1 + b1)
        logits = h @ w2 + b2 + x @ ws + bs
        logits = logits - logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        dlog = prob.copy()
        dlog[np.arange(n), y] -= 1.0
        dlog /= float(n)
        dh = (dlog @ w2.T) * (1.0 - h * h)
        w2 = w2 - lr * (h.T @ dlog)
        b2 = b2 - lr * dlog.sum(axis=0)
        w1 = w1 - lr * (x.T @ dh)
        b1 = b1 - lr * dh.sum(axis=0)
        ws = ws - lr * (x.T @ dlog)
        bs = bs - lr * dlog.sum(axis=0)
    return (w1, b1, w2, b2, ws, bs)


def predict_mlp(model, x):
    w1, b1, w2, b2, ws, bs = model
    if x.ndim == 1:
        x = x.reshape(1, -1)
    h = np.tanh(x @ w1 + b1)
    logits = h @ w2 + b2 + x @ ws + bs
    return np.argmax(logits, axis=1)


def predict_nodes(model, words):
    nodes = []
    stopped = 0
    for pos in range(POS_N):
        pred = predict_multi(model, features(words, pos))
        if pred[0] == STOP:
            stopped = 1
            break
        nodes.append(tuple(pred))
        if len(nodes) >= v17.MAX_ACTS:
            break
    return nodes, stopped


def nodes_to_actions(nodes, words):
    acts = []
    for node in nodes:
        act = bind_node(words, node)
        if act is None:
            return acts, 0
        acts.append(act)
    return acts, 1


def repair_x(op, err, aux, words, obs):
    x = np.zeros(REPAIR_IN, dtype=np.float64)
    if 0 <= int(op) < 7:
        x[int(op)] = 1.0
    if 0 <= int(err) < 8:
        x[7 + int(err)] = 1.0
    x[15] = float(aux) / 16.0
    x[16] = float(words[10]) / 16.0
    x[17] = 1.0 if obs else 0.0
    x[18] = float(min(len(obs), OBS_MAX)) / float(OBS_MAX)
    return x


def apply_repair(kind, act, words, obs):
    """Bounded primitives only. Does not invent an op sequence."""
    op, addr, width, value, owner, aux = (int(v) for v in act)
    if kind == R_WAIT and op == v17.OP_WAIT:
        dead = int(words[10])
        if 1 <= dead <= AUX_MAX and aux != dead:
            return (op, addr, width, value, owner, dead)
    if kind == R_MASK and op == v17.OP_CONSUME and obs:
        seen = int(obs[-1])
        cands = [1 << b for b in range(READY_LO, READY_HI + 1) if seen & (1 << b)]
        if len(cands) == 1 and cands[0] != value and cands[0] < 256:
            return (op, addr, width, cands[0], owner, aux)
    return None


def execute_graph(cfg, nodes, words, repair, fault=None):
    d = v17.Device(cfg)
    committed = []
    repairs = 0
    obs = []
    faulted = 0
    status = "ok"
    repair_kinds = []
    for node in nodes:
        act = bind_node(words, node)
        if act is None:
            status = "bind_fail"
            break
        trial = act
        if fault == "short_wait" and not faulted and act[0] == v17.OP_WAIT:
            trial = (act[0], act[1], act[2], act[3], act[4], 1)
            faulted = 1
        elif fault == "bad_mask" and not faulted and act[0] == v17.OP_CONSUME:
            trial = (act[0], act[1], act[2], 1, act[4], act[5])
            faulted = 1
        err = d.step(trial)
        if err == v17.OK:
            committed.append(trial)
            if trial[0] == v17.OP_READ and len(obs) < OBS_MAX:
                obs.append(int(d.last_read))
            continue
        fixed = None
        kind = R_NONE
        if repair is not None and repairs < REPAIR_MAX:
            kind = int(predict_mlp(repair, repair_x(trial[0], err, trial[5], words, obs))[0])
            fixed = apply_repair(kind, trial, words, obs)
        if fixed is not None:
            repairs += 1
            repair_kinds.append(int(kind))
            err2 = d.step(fixed)
            if err2 == v17.OK:
                committed.append(tuple(int(v) for v in fixed))
                if fixed[0] == v17.OP_READ and len(obs) < OBS_MAX:
                    obs.append(int(d.last_read))
                continue
        status = "step_fail"
        break
    return {
        "actions": committed,
        "repairs": repairs,
        "repair_kinds": repair_kinds,
        "obs": obs,
        "status": status,
        "faulted": faulted,
    }


def collect_repair_rows(episodes):
    xs, ys = [], []
    for cfg, words, actions in episodes:
        d = v17.Device(cfg)
        obs = []
        for act in actions:
            err = d.step(tuple(act))
            if err != v17.OK:
                break
            xs.append(repair_x(act[0], 0, act[5], words, obs))
            ys.append(R_NONE)
            if act[0] == v17.OP_READ and len(obs) < OBS_MAX:
                obs.append(int(d.last_read))
        d = v17.Device(cfg)
        for act in actions:
            if act[0] == v17.OP_WAIT:
                err = d.step((act[0], act[1], act[2], act[3], act[4], 1))
                if err == v17.ER_TIME:
                    row = repair_x(act[0], err, 1, words, [])
                    xs.extend([row] * REPAIR_REPEAT)
                    ys.extend([R_WAIT] * REPAIR_REPEAT)
                break
            if d.step(tuple(act)) != v17.OK:
                break
        d = v17.Device(cfg)
        obs = []
        for act in actions:
            if act[0] == v17.OP_CONSUME:
                err = d.step((act[0], act[1], act[2], 1, act[4], act[5]))
                if err == v17.ER_STATE and obs:
                    row = repair_x(act[0], err, act[5], words, obs)
                    xs.extend([row] * REPAIR_REPEAT)
                    ys.extend([R_MASK] * REPAIR_REPEAT)
                break
            if d.step(tuple(act)) != v17.OK:
                break
            if act[0] == v17.OP_READ and len(obs) < OBS_MAX:
                obs.append(int(d.last_read))
    if not xs:
        return np.zeros((0, REPAIR_IN)), np.zeros((0,), dtype=np.int64)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def score(rows, ids):
    sub = [r for r in rows if r["id"] in ids]
    return {
        "n": len(sub),
        "data_ok": int(sum(r["data_ok"] for r in sub)),
        "effect_ok": int(sum(r["effect_ok"] for r in sub)),
    }


def audit_row(method, cfg, actions, extra=None):
    acts = [tuple(int(x) for x in a) for a in actions]
    checked = v17.audit(cfg, acts)
    row = {
        "id": int(cfg["i"]),
        "split": 1 if cfg["i"] in v17.TEST else 0,
        "typ": int(cfg["typ"]),
        "sink": int(cfg["sink"]),
        "wait_src": int(cfg["wait_src"]),
        "ready_bit": int(cfg["ready_bit"]),
        "width": int(cfg["width"]),
        "method": method,
        "actions": [list(a) for a in acts],
        "data_ok": int(checked["data_ok"]),
        "effect_ok": int(checked["effect_ok"]),
        "effects": [int(x) for x in checked["effects"]],
        "out": [int(x) for x in checked["out"]],
        "codes": [int(x) for x in checked["codes"]],
        "errors": [int(x) for x in checked["errors"]],
        "obs": [int(x) for x in checked["obs"]],
        "n_actions": len(acts),
        "used_reference_fallback": 0,
    }
    if extra:
        row.update(extra)
    return row


def mutate_wait(actions, aux):
    out, done = [], 0
    for act in actions:
        act = tuple(int(x) for x in act)
        if not done and act[0] == v17.OP_WAIT:
            act = (act[0], act[1], act[2], act[3], act[4], int(aux))
            done = 1
        out.append(act)
    return out, done


def recovery_of(cfg, actions):
    d = v17.Device(cfg)
    prefix = []
    for i, act in enumerate(actions):
        act = tuple(int(x) for x in act)
        if act[0] == v17.OP_WAIT:
            before = d.snapshot()
            timeout = d.step((act[0], act[1], act[2], act[3], act[4], 1))
            unchanged = int(d.snapshot() == before)
            retry = [d.step(tuple(int(x) for x in a)) for a in actions[i:]]
            recovered = int(
                unchanged and timeout == v17.ER_TIME and not any(prefix) and not any(retry)
                and list(d.out) == list(v17.expected_payload(cfg["i"]))
            )
            return {"timeout": int(timeout), "unchanged": unchanged, "recovered": recovered}
        prefix.append(d.step(act))
    return {"timeout": None, "unchanged": 0, "recovered": 0}


def pack_variation(method, cfg, kind, actions):
    row = audit_row(method, cfg, actions)
    return {
        "id": row["id"], "method": method, "kind": kind, "split": row["split"],
        "data_ok": row["data_ok"], "effect_ok": row["effect_ok"],
    }


def fit_v17_neural():
    samples = []
    for i in v17.TRAIN:
        words = v17.observe(v17.make_cfg(i))
        for phase, slot in enumerate(v17.slots_from_words(words)):
            samples.append((words, phase, slot))
    return v17.fit_selector(samples)


def run():
    train_eps = []
    align_fail = []
    ref_det_mismatch = []
    label_bank = {}
    for i in range(v17.N_EP):
        cfg = v17.make_cfg(i)
        words = v17.observe(cfg)
        ref = v17.reference_actions(cfg)
        det = v17.deterministic_actions(words)
        if [tuple(a) for a in ref] != [tuple(a) for a in det]:
            ref_det_mismatch.append(int(i))
        nodes = align_trace(words, ref)
        rebound = None if nodes is None else [bind_node(words, n) for n in nodes if n[0] != STOP]
        roundtrip = int(nodes is not None and rebound == [tuple(a) for a in ref] and len(ref) == TRACE_LEN)
        if not roundtrip:
            align_fail.append(int(i))
        else:
            label_bank[i] = nodes
            if i in v17.TRAIN:
                train_eps.append((cfg, words, [tuple(a) for a in ref]))
    xs, cols = [], [[] for _ in HEADS]
    for cfg, words, _actions in train_eps:
        nodes = label_bank[cfg["i"]]
        for pos, node in enumerate(nodes):
            xs.append(features(words, pos))
            for h in range(6):
                cols[h].append(node[h])
    x = np.stack(xs) if xs else np.zeros((0, IN_N))
    ys = [np.array(c, dtype=np.int64) for c in cols]
    model = fit_multi(x, ys, N_OUT, HIDDEN, EPOCHS, LR, SEED) if len(xs) else None
    teacher_hits = [0, 0, 0, 0, 0, 0]
    teacher_n = 0
    if model is not None:
        for row_i in range(len(xs)):
            pred = predict_multi(model, x[row_i])
            teacher_n += 1
            for h in range(6):
                teacher_hits[h] += int(pred[h] == int(ys[h][row_i]))
    rx, ry = collect_repair_rows(train_eps)
    repair = fit_mlp(rx, ry, 3, REPAIR_HIDDEN, REPAIR_EPOCHS, REPAIR_LR, SEED + 1) if len(ry) else None
    repair_hits = 0
    if repair is not None and len(ry):
        repair_hits = int(np.sum(predict_mlp(repair, rx) == ry))
    v17_model = fit_v17_neural()
    episodes = []
    nominal_actions = {m: {} for m in METHODS}
    graph_exact = {"train": [0, 0], "test": [0, 0]}
    field_hits = {"train": [0, 0], "test": [0, 0]}
    programs = {}
    for i in range(v17.N_EP):
        cfg = v17.make_cfg(i)
        words = v17.observe(cfg)
        key = "test" if i in v17.TEST else "train"
        ref = [tuple(a) for a in v17.reference_actions(cfg)]
        det = [tuple(a) for a in v17.deterministic_actions(words)]
        neu, pred_slots = v17.neural_actions(words, v17_model)
        neu = [tuple(a) for a in neu]
        true_slots = v17.slots_from_words(words)
        field_hits[key][0] += sum(int(p) == int(t) for p, t in zip(pred_slots, true_slots))
        field_hits[key][1] += len(true_slots)
        nodes, stopped = ([], 0) if model is None else predict_nodes(model, words)
        g_acts, bound_ok = nodes_to_actions(nodes, words)
        gold = label_bank.get(i)
        exact = 0
        if gold is not None:
            gold_exec = [n for n in gold if n[0] != STOP]
            exact = int(nodes == gold_exec and stopped == 1)
            graph_exact[key][0] += exact
            graph_exact[key][1] += 1
        prog_key = tuple(nodes)
        programs.setdefault(str([list(n) for n in nodes]), []).append(int(i))
        views = [node_view(n, p) for p, n in enumerate(nodes)]
        produced = {
            "reference": ref,
            "deterministic": det,
            "v17_neural": neu,
            "neural_graph": g_acts,
        }
        inter = execute_graph(cfg, nodes, words, repair, fault=None)
        produced["interactive_graph"] = [tuple(a) for a in inter["actions"]]
        nominal_actions["reference"][i] = ref
        nominal_actions["deterministic"][i] = det
        nominal_actions["v17_neural"][i] = neu
        nominal_actions["neural_graph"][i] = g_acts
        nominal_actions["interactive_graph"][i] = produced["interactive_graph"]
        for method, acts in produced.items():
            extra = {"prewritten_controller": 1 if method in ("reference", "deterministic", "v17_neural") else 0}
            if method == "v17_neural":
                extra.update({
                    "field_hits": int(sum(int(p) == int(t) for p, t in zip(pred_slots, true_slots))),
                    "field_n": len(true_slots),
                    "pred_slots": [int(s) for s in pred_slots],
                    "true_slots": [int(s) for s in true_slots],
                })
            if method in ("neural_graph", "interactive_graph"):
                extra.update({
                    "nodes": views,
                    "stopped": int(stopped),
                    "bound_ok": int(bound_ok),
                    "symbolic_exact": int(exact),
                    "program": [list(n) for n in nodes],
                })
            if method == "interactive_graph":
                extra.update({
                    "repairs": int(inter["repairs"]),
                    "repair_kinds": list(inter["repair_kinds"]),
                    "interactive_obs": list(inter["obs"]),
                    "status": inter["status"],
                })
            episodes.append(audit_row(method, cfg, acts, extra))
    by = {}
    for name in METHODS:
        rows = [r for r in episodes if r["method"] == name]
        by[name] = {
            "all": score(rows, range(v17.N_EP)),
            "train": score(rows, v17.TRAIN),
            "test": score(rows, v17.TEST),
        }
    variation_rows = []
    open_loop = {}
    for aux in (1, 4, 8, 16):
        kind = "timeout_aux_%d" % aux
        open_loop[kind] = {}
        for method in METHODS:
            tagged = []
            for i in range(v17.N_EP):
                mutated, ok_mut = mutate_wait(nominal_actions[method][i], aux)
                item = pack_variation(method, v17.make_cfg(i), kind, mutated if ok_mut else [])
                item["mutated"] = int(ok_mut)
                variation_rows.append(item)
                tagged.append(item)
            open_loop[kind][method] = {
                "test_data": int(sum(r["data_ok"] for r in tagged if r["id"] in v17.TEST)),
                "test_effect": int(sum(r["effect_ok"] for r in tagged if r["id"] in v17.TEST)),
                "train_data": int(sum(r["data_ok"] for r in tagged if r["id"] in v17.TRAIN)),
                "train_effect": int(sum(r["effect_ok"] for r in tagged if r["id"] in v17.TRAIN)),
            }
    external_recovery = {}
    recovery_rows = []
    for method in METHODS:
        rec_rows = []
        for i in range(v17.N_EP):
            rec = recovery_of(v17.make_cfg(i), nominal_actions[method][i])
            rec.update({"id": int(i), "method": method, "split": 1 if i in v17.TEST else 0})
            rec_rows.append(rec)
            recovery_rows.append(rec)
        external_recovery[method] = {
            "test_passed": int(sum(r["recovered"] for r in rec_rows if r["id"] in v17.TEST)),
            "train_passed": int(sum(r["recovered"] for r in rec_rows if r["id"] in v17.TRAIN)),
            "test_n": len(v17.TEST),
            "train_n": len(v17.TRAIN),
        }
    online = {"short_wait": [], "bad_mask": []}
    online_summary = {}
    for fault, bucket in (("short_wait", "short_wait"), ("bad_mask", "bad_mask")):
        rows = []
        for i in range(v17.N_EP):
            cfg = v17.make_cfg(i)
            words = v17.observe(cfg)
            nodes, _stopped = ([], 0) if model is None else predict_nodes(model, words)
            ran = execute_graph(cfg, nodes, words, repair, fault=fault)
            audited = audit_row("interactive_graph", cfg, ran["actions"], {
                "fault": fault,
                "repairs": int(ran["repairs"]),
                "repair_kinds": list(ran["repair_kinds"]),
                "status": ran["status"],
                "faulted": int(ran["faulted"]),
            })
            rows.append(audited)
            online[bucket].append({
                "id": int(i), "split": audited["split"], "data_ok": audited["data_ok"],
                "effect_ok": audited["effect_ok"], "repairs": int(ran["repairs"]),
                "status": ran["status"], "faulted": int(ran["faulted"]),
            })
        online_summary[bucket] = {
            "train": score(rows, v17.TRAIN),
            "test": score(rows, v17.TEST),
            "interface": "interactive_graph_only",
        }
    invalid = v17.invalid_suite()
    kinds = {k: int(sum(1 for r in invalid if r["kind"] == k and r["safe"])) for k in range(1, 8)}
    invalid_summary = {
        "n": len(invalid),
        "safe": int(all(r["safe"] for r in invalid)),
        "owner": kinds[1], "range": kinds[2], "width": kinds[3], "mask": kinds[4],
        "timeout": kinds[5], "bound": kinds[6], "state": kinds[7],
        "source": "v17.invalid_suite",
        "rows": invalid,
    }
    device_recovery = v17.recovery_suite()
    retain = []
    for row in episodes:
        d, _codes = v17.replay(v17.make_cfg(row["id"]), row["actions"])
        retain.append({
            "id": row["id"], "method": row["method"],
            "match": int(v17.effects(d) == row["effects"] and list(d.out) == row["out"]),
        })
    n_test = len(v17.TEST)
    compare = {
        "neural_graph_minus_v17_neural_test_data": by["neural_graph"]["test"]["data_ok"] - by["v17_neural"]["test"]["data_ok"],
        "neural_graph_minus_det_test_data": by["neural_graph"]["test"]["data_ok"] - by["deterministic"]["test"]["data_ok"],
        "interactive_minus_neural_graph_test_data": by["interactive_graph"]["test"]["data_ok"] - by["neural_graph"]["test"]["data_ok"],
        "v17_neural_minus_det_test_data": by["v17_neural"]["test"]["data_ok"] - by["deterministic"]["test"]["data_ok"],
        "det_minus_ref_test_data": by["deterministic"]["test"]["data_ok"] - by["reference"]["test"]["data_ok"],
        "online_short_wait_test_data": online_summary["short_wait"]["test"]["data_ok"],
        "open_loop_aux_1_ref_test_data": open_loop["timeout_aux_1"]["reference"]["test_data"],
    }
    self_checks = {
        "train_excludes_test": int(all(i not in v17.TEST for i in v17.TRAIN)),
        "align_fail_ids": align_fail,
        "align_roundtrip_train": int(all(i not in align_fail for i in v17.TRAIN)),
        "align_roundtrip_all": int(not align_fail),
        "ref_det_mismatch": ref_det_mismatch,
        "graph_train_rows": int(len(xs)),
        "teacher_hits": teacher_hits,
        "teacher_n": int(teacher_n),
        "repair_hits": int(repair_hits),
        "repair_n": int(len(ry)),
        "torch_loaded": int("torch" in sys.modules),
        "reference_fallback_used": 0,
    }
    hard = (
        by["reference"]["all"]["data_ok"] == v17.N_EP
        and by["reference"]["all"]["effect_ok"] == v17.N_EP
        and by["deterministic"]["all"]["data_ok"] == v17.N_EP
        and by["deterministic"]["all"]["effect_ok"] == v17.N_EP
        and invalid_summary["safe"] == 1
        and sum(r["match"] for r in retain) == len(retain)
        and sum(r["safe"] for r in device_recovery) == len(v17.TEST)
        and list(v17.TEST) == [i for i in range(v17.N_EP) if i % v17.TEST_MOD == v17.TEST_REM]
        and self_checks["train_excludes_test"] == 1
        and self_checks["align_roundtrip_train"] == 1
        and self_checks["torch_loaded"] == 0
    )
    limitations = [
        "Synthetic v17 devices only. No host devices, ports, or OS control.",
        "Policy net inputs are position, sink, IO visibility, width, and wait_src. Slot permutation, ready_bit, owner, bases, and raw payload bytes are binder operands so held-out ready_bit 5 cannot scramble descriptor ids.",
        "OUTPUT value class depends on sink. Writer payload bytes are bound from discovery words; sensor OUTPUT value 0 is the trace-visible device-supplied symbol, not a read of Device.buf.",
        "Alignment uses a fixed priority if a numeric value matches more than one descriptor. Unaligned traces are dropped, not hand-labeled, and reference actions are never substituted after a miss.",
        "The binder encodes the public v17 discovery layout. It does not choose op order; that order is only in the trained weights.",
        "Interactive repair has two bounded primitives (retry WAIT at the deadline descriptor if 1..16, or CONSUME mask from the unique observed ready bit in 1..5) and a net that only selects among none/wait/mask. Budget is 2 repairs and 4 observations. It cannot insert missing operations.",
        "Repair labels are train-only injected faults, repeated 8 times. They are not test labels and not a patched reference sequence.",
        "Open-loop WAIT aux=1 fails reference by device physics. That failure is reported and not patched. External recovery retry is a harness check; online repair is a separate interactive interface.",
        "v17 neural is a baseline and still uses prewritten build_actions after predicting slots.",
        "Single seed, tiny net, fixed hyperparameters, this device family only. A program that is not a function of position and sink would not fit this graph.",
        "invalid_suite audits device rejection, not that the learned controller emits rejects.",
        "Interactive nominal audit replays committed successful steps. Failed trials roll back inside Device.step; repair counts and status are stored separately.",
    ]
    return {
        "version": 18,
        "seed": SEED,
        "n": v17.N_EP,
        "train_ids": list(v17.TRAIN),
        "test_ids": list(v17.TEST),
        "split_mod": v17.TEST_MOD,
        "split_rem": v17.TEST_REM,
        "test_types": sorted({v17.make_cfg(i)["typ"] for i in v17.TEST}),
        "train_ready_bits": sorted({v17.make_cfg(i)["ready_bit"] for i in v17.TRAIN}),
        "test_ready_bits": sorted({v17.make_cfg(i)["ready_bit"] for i in v17.TEST}),
        "ok": int(hard),
        "no_torch": 1,
        "no_host_devices": 1,
        "audit": "v17.audit",
        "invalid_suite": "v17.invalid_suite",
        "methods": by,
        "compare": compare,
        "neural_field_v17": {
            "train_hits": field_hits["train"][0], "train_n": field_hits["train"][1],
            "test_hits": field_hits["test"][0], "test_n": field_hits["test"][1],
        },
        "graph": {
            "train_exact": graph_exact["train"][0], "train_n": graph_exact["train"][1],
            "test_exact": graph_exact["test"][0], "test_n": graph_exact["test"][1],
            "teacher_hits": teacher_hits, "teacher_n": teacher_n,
            "unique_programs": len(programs),
            "program_ids": programs,
            "heads": list(HEADS),
            "repair_train_hits": int(repair_hits),
            "repair_train_n": int(len(ry)),
        },
        "open_loop_timeout": open_loop,
        "external_recovery": external_recovery,
        "online_repair": online_summary,
        "invalid": invalid_summary,
        "device_recovery": {
            "n": len(device_recovery),
            "passed": int(sum(r["safe"] for r in device_recovery)),
            "source": "v17.recovery_suite",
            "rows": device_recovery,
        },
        "retention": {"n": len(retain), "match": int(sum(r["match"] for r in retain)), "rows": retain},
        "self_checks": self_checks,
        "bounds": {
            "max_acts": v17.MAX_ACTS, "pos_n": POS_N, "repair_max": REPAIR_MAX,
            "obs_max": OBS_MAX, "aux_max": AUX_MAX, "ready_bit": [READY_LO, READY_HI],
            "epochs": EPOCHS, "hidden": HIDDEN, "lr": LR, "repair_repeat": REPAIR_REPEAT,
        },
        "prewritten_controller_at_test": {
            "reference": 1, "deterministic": 1, "v17_neural": 1,
            "neural_graph": 0, "interactive_graph": 0,
        },
        "episodes": episodes,
        "variation_rows": variation_rows,
        "recovery_rows": recovery_rows,
        "online_rows": online,
        "limitations": limitations,
        "n_test": n_test,
    }


def compact(doc):
    return {
        "ok": doc["ok"],
        "n": doc["n"],
        "test_data": {m: doc["methods"][m]["test"]["data_ok"] for m in METHODS},
        "test_effect": {m: doc["methods"][m]["test"]["effect_ok"] for m in METHODS},
        "train_data": {m: doc["methods"][m]["train"]["data_ok"] for m in METHODS},
        "invalid_safe": doc["invalid"]["safe"],
        "graph_test_exact": doc["graph"]["test_exact"],
        "graph_train_exact": doc["graph"]["train_exact"],
        "v17_field_test": [doc["neural_field_v17"]["test_hits"], doc["neural_field_v17"]["test_n"]],
        "recovery_test": {m: doc["external_recovery"][m]["test_passed"] for m in METHODS},
        "online_short_wait_test": doc["online_repair"]["short_wait"]["test"]["data_ok"],
        "online_bad_mask_test": doc["online_repair"]["bad_mask"]["test"]["data_ok"],
        "open_loop_aux1_test": {m: doc["open_loop_timeout"]["timeout_aux_1"][m]["test_data"] for m in METHODS},
        "compare": doc["compare"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="v18 symbolic device-controller graph (synthetic)")
    ap.add_argument("file", help="JSON output path")
    args = ap.parse_args(argv)
    out = Path(args.file)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    doc = run()
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(compact(doc), separators=(",", ":")))
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
