"""Deterministic CPU fit. No datasets, packages or model service required."""
import argparse
import hashlib
from pathlib import Path
import random
import re
from atoms import ATOMS, NEUTRAL

ROOT = Path(__file__).resolve().parent
HIDDEN, Q = 8, 256
SCALE = (1, 3, 5)
DEFAULTS = (0, 0, 0, 0, 0, 1)


def key(s):
    h = 14695981039346656037
    for b in s.encode("ascii"):
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h


def spans(s):
    words = re.findall(r"[a-z0-9]+|[+*-]", s[:1024].lower())
    return [(" ".join(words[i:i+n]), k) for n, k in enumerate(SCALE, 1)
            for i in range(len(words) - n + 1)]


def fit_axis(axis, classes):
    randomizer = random.Random(2441 + axis)
    k = len(classes)
    examples = [(spans(phrase), [1. if i == j else -.5 for j in range(k)])
                for i, phrases in enumerate(classes) for phrase in phrases.split("|")]
    vocab = sorted({s for xs, _ in examples for s, _ in xs})
    neutral = set(NEUTRAL.split("|"))
    # Suppress shared ambiguous spans unless individually labeled.
    # Longer order-sensitive spans retain the full token sequence.
    explicit = {s for phrases in classes for s in phrases.split("|")}
    seen = [{s for s, _ in spans(phrases)} for phrases in classes]
    for s in vocab:
        if sum(s in members for members in seen) > 1 and s not in explicit:
            neutral.add(s)
    vocab = [s for s in vocab if s not in neutral]
    enc = {s: [randomizer.uniform(-.06, .18) for _ in range(HIDDEN)] for s in vocab}
    out = [[randomizer.uniform(-.75, .75) for _ in range(HIDDEN)] for _ in range(k)]
    for epoch in range(70):
        randomizer.shuffle(examples)
        for xs, target in examples:
            feats = [(enc[s], weight) for s, weight in xs if s in enc]
            if not feats:
                continue
            h = [max(0., sum(v[j]*w for v, w in feats)) for j in range(HIDDEN)]
            err = [t-sum(a*b for a, b in zip(h, row)) for t, row in zip(target, out)]
            rate = .24/(1 + epoch*.04)
            eta = rate/(1 + sum(w*w for _, w in feats))
            step = [eta*sum(e*row[j] for e, row in zip(err, out)) if value > 0 else 0
                    for j, value in enumerate(h)]
            for v, w in feats:
                for j, d in enumerate(step):
                    v[j] += w*d
            eta = rate/(1 + sum(t*t for t in h))
            for row, e in zip(out, err):
                for j, value in enumerate(h):
                    row[j] += eta*e*value
    def quant(row):
        return [round(Q*v) for v in row]
    return ({s: quant(v) for s, v in enc.items()}, [quant(r) for r in out])


def fit():
    axes = [fit_axis(i, group) for i, group in enumerate(ATOMS)]
    vocab = sorted({s for emb, _ in axes for s in emb}, key=key)
    assert len(set(map(key, vocab))) == len(vocab)
    return axes


def predict(axes, text):
    features = spans(text)
    logits = []
    for (emb, out), default in zip(axes, DEFAULTS):
        h = [max(0, sum(emb[s][j]*w for s, w in features if s in emb))
             for j in range(HIDDEN)]
        logits.append([sum(x*y for x, y in zip(h, row))//Q + (24 if i == default else 0)
                       for i, row in enumerate(out)])
    return logits


def encode(axes):
    def vec(row):
        assert max(map(abs, row)) <= 1024
        return "{" + ",".join(map(str, row)) + "}"
    records = sorted((key(s), i, vec(v)) for i, (emb, _) in enumerate(axes)
                     for s, v in emb.items())
    rows = ["/* Regenerate with train.py --export. Q8 tensors. */",
            "static const struct p15_feature p15_embed[] = {"]
    rows.extend(f" {{0x{h:016x}ULL,{i},{v}}}," for h, i, v in records)
    rows += ["};", "static const short p15_out[6][3][8] = {"]
    rows.extend(" {" + ",".join(map(vec, weights)) + "}," for _, weights in axes)
    rows.append("};")
    return ("\n".join(rows)+"\n").encode()


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--export", action="store_true")
    args = arg.parse_args()
    model = fit()
    raw = encode(model)
    checkpoint = ROOT/"weights.h"
    if args.export:
        checkpoint.write_bytes(raw)
    assert raw == checkpoint.read_bytes()
    print("model sha256", hashlib.sha256(raw).hexdigest())
    for i, group in enumerate(ATOMS):
        correct, total = 0, 0
        for c, phrases in enumerate(group):
            for phrase in phrases.split("|"):
                logits = predict(model, phrase)[i]
                correct += logits.index(max(logits)) == c
                total += 1
        print("axis", i, "resubstitution", correct, "of", total)

