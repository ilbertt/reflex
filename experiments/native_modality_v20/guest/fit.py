"""Small CPU-only resident ranker fit. No final evaluation input is required."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

import numpy as np

ARITIES = (3, 4, 5, 5, 3, 3, 4, 2)
SEED = 2001
WIDTH = 96
BINS = 1024
STEPS = 400


def features(text):
    bag = np.zeros(BINS)
    for word in re.findall(rb'[a-z0-9]+', text.encode().lower()):
        h = 2166136261
        for c in word:
            h = ((h ^ c) * 16777619) & 0xffffffff
        bag[(h ^ (h >> 16)) % BINS] += 1
    return bag


def fit(source, out):
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads(source.read_text())
    assert records and all(r.get('split', 'train') == 'train' for r in records)
    raw = np.stack([features(r['request']) for r in records])
    scale = ((raw > 0).sum(axis=0) + 1.) ** -.5 * (raw.sum(axis=0) > 0)
    x = raw * scale
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    # Omit unused embedding rows during fitting. Zero their exported weights.
    seen = scale > 0
    x = x[:, seen]
    y = np.array([r['v'] for r in records])
    assert y.shape == (len(x), 8) and ((0 <= y) & (y < ARITIES)).all()
    rng = np.random.default_rng(SEED)
    params = [rng.normal(0, .1, (x.shape[1], WIDTH)), np.zeros(WIDTH),
              rng.normal(0, .1, (sum(ARITIES), WIDTH)), np.zeros(sum(ARITIES))]
    w, b, u, c = params
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    history = []
    for t in range(1, STEPS + 1):
        z = np.maximum(0, x @ w + b)
        logits = z @ u.T + c
        loss, start = 0., 0
        correct = np.ones(len(x), bool)
        for k, n in enumerate(ARITIES):
            q = logits[:, start:start+n]
            start += n
            correct &= q.argmax(axis=1) == y[:, k]
            q[:] = np.exp(q - q.max(axis=1, keepdims=True))
            q /= q.sum(axis=1, keepdims=True)
            index = np.arange(len(x)), y[:, k]
            loss -= np.log(q[index]).mean()
            q[index] -= 1
        if t == 1 or t % 50 == 0:
            history.append([t, float(loss), int(correct.sum())])
        d = logits / len(x)
        dz = (d @ u) * (z > 0)
        grads = x.T @ dz, dz.sum(axis=0), d.T @ z, d.sum(axis=0)
        for p, g, a, h in zip(params, grads, m, v):
            a[:] = .9*a + .1*g
            h[:] = .999*h + .001*g*g
            p -= .015 * (a / (1-.9**t)) / (np.sqrt(h / (1-.999**t)) + 1e-8)
    weights = np.zeros((BINS, WIDTH))
    weights[seen] = w
    blob = struct.pack('<4sIII', b'R20S', 1, WIDTH, sum(ARITIES)) + b''.join(
        p.astype('<f4').tobytes() for p in (scale, weights, b, u, c))
    (out/'guest.bin').write_bytes(blob)
    receipt = dict(seed=SEED, steps=STEPS, history_before_update=history, train=len(x),
                   training_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
    (out/'fit.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
    print(receipt)


if __name__ == '__main__':
    fit(*map(Path, sys.argv[1:]))
