"""Frozen pretrained v6 encoder and fitted numerical or lexical readouts."""
import json
import re
import time
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file
from experiments.native_modality_v4.controller_codec import request_features
from experiments.native_modality_v6.schedule_abi import A, Op
from experiments.native_modality_v6.scheduler import words

CATALOG = tuple((100 + k, k, k) for k in range(1, 8))
PAD, PTR, REV, EVENT = -999, -998, -997, -900
TOKENS = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|[^\s\w]", re.UNICODE)


def norm(x):
    return x / max(float(np.linalg.norm(x)), 1.e-6)


def observed_numbers(prompt):
    """Generic lexical number/unit transport. Surrounding words are inputs to learned pointer scores."""
    tokens = TOKENS.findall(prompt.casefold())
    bank = []
    for i, t in enumerate(tokens):
        if not t[0].isdecimal():
            continue
        unit = tokens[i + 1] if i + 1 < len(tokens) else ""
        multiplier = 1000 if unit in ("s", "sec", "secs", "second", "seconds") else 1
        val = Decimal(t) * multiplier
        if val != int(val) or not -65535 <= val <= 65535:
            continue
        before = tokens[max(0, i - 6):i]
        after = tokens[i + 1:i + 6]
        # Lexical features are directional. A quantity before "processor time"
        # has a different local context from one after "for at least".
        lvec = request_features(" ".join(before))
        rvec = request_features(" ".join(after))
        bank.append((int(val), np.r_[lvec, rvec, 1.0].astype(np.float32)))
    return bank


def read_base(path):
    weights = load_file(str(Path(path) / "adapter.safetensors"))
    return {k: weights[k] for k in ("sent.weight", "sent.bias", "term.weight", "term.bias",
                                     "window.weight", "window.bias")}


def language(prompt, rev, base):
    sent, local, _ = words(prompt)
    count = int((local != 0).any(1).sum())
    local = local[:max(count, 1)] @ base["term.weight"].T + base["term.bias"]
    context = np.pad(local, [(1, 1), (0, 0)])
    window = sum(context[i:i + len(local)] @ base["window.weight"][:, :, i].T for i in range(3))
    contextual = local + window + base["window.bias"]
    sentence = sent @ base["sent.weight"].T + base["sent.bias"]
    return np.r_[sent, .35 * norm(sentence), .2 * norm(contextual.max(0)), .6 * rev,
                 .6 * (1 - rev)].astype(np.float32)


def hidden(x, projection):
    x = np.atleast_2d(x)
    r = np.maximum(0., x @ projection)
    r = r / np.maximum(1.e-6, np.linalg.norm(r, axis=1, keepdims=True))
    return np.c_[x, .4 * r, np.ones(len(x), np.float32)]


def cell_targets(packets, mode):
    if mode == "assembly":
        tape = []
        for act, *args in packets:
            tape.append(A(act).name)
            if act == A.ADD:
                tape.append(Op(args.pop(0)).name)
            tape.extend(str(n) for n in args)
            tape.append("\n")
        return tape
    cells = []
    for idx, packet in enumerate(packets):
        p = list(packet)
        if mode == "typed":
            if idx == 0:
                p[1] = REV
            if idx in (8, 11) or (idx == 5 and p[2] != 0):
                p[2] = PTR
            if p[0] == A.BIND:
                p[1] = EVENT + p[1] - 100
        cells.extend([*p, *([PAD] * (5 - len(p)))])
    return cells


def fit_heads(features, labels):
    columns = list(zip(*labels, strict=True))
    cats = [sorted(set(c)) for c in columns]
    targets = []
    for values, col in zip(cats, columns):
        if len(values) > 1:
            targets.append(np.asarray(col)[:, None] == np.array(values)[None, :])
    targets = np.concatenate(targets, axis=1).astype(np.float32)
    gram = features @ features.T
    gram.flat[::len(gram) + 1] += .035
    weights = features.T @ np.linalg.solve(gram, targets)
    return weights, cats


def fit_pointers(cases, seed):
    feats, targets = [], []
    for c in cases:
        bank = observed_numbers(c["prompt"])
        labels = [c["law"][k] for k in ("threshold", "batch", "deadline")]
        # In this corpus the three simultaneously expressed values are distinct.
        for value, row in bank:
            feats.append(row)
            targets.append([float(value == wanted) for wanted in labels])
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((len(feats[0]), 272), dtype=np.float32) / 2
    raw = np.array(feats)
    # A shared lexical projection controls readout rank equally across roles.
    x = np.c_[np.maximum(0.,raw @ projection), np.ones(len(raw), np.float32)]
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += .08
    return projection, np.linalg.solve(gram, x.T @ np.asarray(targets, np.float32))


class Emitter:
    def __init__(self, path):
        folder = Path(path)
        self.w = load_file(str(folder / "adapter.safetensors"))
        meta = json.loads((folder / "codec.json").read_text())
        self.classes = meta["classes"]
        self.mode = meta["mode"]

    def __call__(self, prompt, revision=0, catalog=CATALOG):
        start = time.perf_counter_ns()
        x = hidden(language(prompt, revision, self.w), self.w["projection"])
        scores = (x @ self.w["readout"])[0]
        offset = 0
        pred = []
        for cats in self.classes:
            if len(cats) == 1:
                pred.append(cats[0])
            else:
                pred.append(cats[int(scores[offset:offset+len(cats)].argmax())])
                offset += len(cats)
        packets, err = [], None
        try:
            if self.mode == "assembly":
                tape = " ".join(pred[:pred.index("<stop>")] if "<stop>" in pred else pred)
                for line in tape.strip().split("\n"):
                    tokens = line.split()
                    op = A[tokens.pop(0)]
                    args = [int(Op[tokens.pop(0)])] if op == A.ADD else []
                    packets.append([int(op), *args, *map(int,tokens)])
            else:
                bank = observed_numbers(prompt) if PTR in pred else []
                if bank:
                    features = np.array([b[1] for b in bank])
                    projected = np.maximum(0.,features @ self.w["ptr_projection"])
                    ptr = (np.c_[projected, np.ones(len(bank),np.float32)] @ self.w["ptr_weights"]).argmax(0)
                table = {kind: handle for handle, kind, _ in catalog}
                # The output codec carries the pointer readout associated with each
                # output cell, trained using the operand at that particular position.
                for i in range(0,len(pred),5):
                    if pred[i] == PAD:
                        break
                    row = []
                    for col, value in enumerate(pred[i:i+5]):
                        if value == PAD:
                            break
                        if value == PTR:
                            if not bank:
                                raise ValueError("unresolved literal pointer")
                            value = bank[ptr[self.w["ptr_cells"].tolist().index(i + col)]][0]
                        elif value == REV:
                            value = revision
                        elif EVENT < value <= EVENT + 7:
                            value = table[value - EVENT]
                        row.append(int(value))
                    packets.append(row)
        except (ValueError, KeyError, IndexError) as exc:
            err = str(exc)
        return packets, dict(mode=self.mode, numeric=self.mode != "assembly", error=err,
                             generation_ms=(time.perf_counter_ns()-start)/1e6, forward_passes=1)


load_emitter = Emitter
