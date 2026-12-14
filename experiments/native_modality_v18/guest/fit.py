"""Fit the parallel numerical graph student on RunPod, without a text decoder."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

BINS, WIDTH, LIMIT, SEED = 1024, 96, 48, 1801


def features(text):
    bag = [0.] * BINS
    for word in re.findall(rb'[a-z0-9]+', text.encode().lower()):
        h = 2166136261
        for c in word:
            h = ((h ^ c) * 16777619) & 0xffffffff
        bag[(h ^ (h >> 16)) % BINS] += 1
    return bag


def fit(path, out):
    out.mkdir(parents=True, exist_ok=True)
    records = [r for r in json.loads(path.read_text()) if r['split'] == 'train']
    # The resident subset has a single function, nonnegative immediates and 15 values.
    pairs = [r for r in records if len(r['actions']) <= LIMIT and
             all(op != 12 and 0 <= min(a,b,c) and max(a,b,c) < 32 and d == e == 0
                 for op,a,b,c,d,e in r['actions'])]
    assert pairs and all(r['actions'] for r in pairs)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.tensor([features(r['request']) for r in pairs], device='cuda')
    scale = ((x > 0).sum(0) + 1).float().rsqrt() * (x.sum(0) > 0)
    x = F.normalize(x * scale)
    targets = [(i, j, row[:4]) for i,r in enumerate(pairs)
               for j,row in enumerate(r['actions'] + [[0]*6])]
    idx, pos, y = [torch.tensor(z, device='cuda') for z in zip(*targets)]
    words = nn.Parameter(torch.zeros(BINS, WIDTH, device='cuda'))
    positions = nn.Parameter(torch.randn(LIMIT+1, WIDTH, device='cuda') * .35)
    layer = nn.Linear(WIDTH, WIDTH).cuda()
    readout = nn.Linear(WIDTH, 26 + 3*32).cuda()
    params = [words, positions, layer.weight, layer.bias, readout.weight, readout.bias]
    opt = torch.optim.AdamW(params, lr=.018)
    history = []
    start = time.perf_counter()
    for step in range(1, 1201):
        if step == 801:
            opt.param_groups[0]['lr'] = .005
        opt.zero_grad(set_to_none=True)
        encoded = F.dropout(x, p=.06 if step <= 250 else 0.) @ words
        h = layer(F.relu(positions[pos] + encoded[idx]))
        heads = readout(F.relu(h)).split((26,32,32,32), dim=1)
        loss = sum(F.cross_entropy(logit, col) for logit, col in zip(heads, y.T))
        if step == 1 or not step % 100:
            match = torch.stack([head.argmax(1) for head in heads], 1).eq(y).all(1)
            history.append([step, float(loss.detach()), int(match.sum()), len(y)])
            if step >= 500 and match.all() and loss.detach() < .001:
                break
        if step != 1200:
            loss.backward()
            opt.step()
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    dest = out / 'guest.bin'
    with dest.open('wb') as f:
        f.write(struct.pack('<4sIII',b'R18S',1,WIDTH,LIMIT))
        for tensor in [scale, *params]:
            assert torch.isfinite(tensor).all()
            f.write(tensor.detach().cpu().numpy().astype('<f4').tobytes())
    stats = dict(seed=SEED, seconds=duration, history=history, train=len(records),
                 included=[r['id'] for r in pairs], parameters=sum(p.numel() for p in params),
                 sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    (out/'fit.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(history[-1],stats['sha256'])


if __name__ == '__main__':
    fit(*map(Path,sys.argv[1:]))
