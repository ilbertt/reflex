#!/usr/bin/env python3
"""v17 synthetic device-action benchmark. No host devices, ports, or OS control.

Enforcement is replay plus effect/data checks. Controller sequences are produced
only by reference, deterministic synthesis, or the neural field selector.
Split constants below are fixed before fit and must not be edited from scores.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

# Fixed before fit. Test when i % TEST_MOD == TEST_REM. Do not retune.
N_EP, TEST_MOD, TEST_REM = 20, 5, 4
MAX_ACTS, N_SEM, HIDDEN, EPOCHS, LR, SEED = 24, 8, 16, 100, 0.2, 17
OK, ER_RANGE, ER_WIDTH, ER_OWNER, ER_MASK, ER_TIME, ER_STATE, ER_BOUND = range(8)
OP_DISC, OP_CLAIM, OP_WRITE, OP_WAIT, OP_CONSUME, OP_OUTPUT, OP_READ = range(7)
SEM_CTRL, SEM_STAT, SEM_DATA, SEM_IE, SEM_DEAD, SEM_OWN, SEM_SRC, SEM_LEN = range(8)
# claim, ie, deadline, ctrl, src, stat, data
TARGETS = (SEM_OWN, SEM_IE, SEM_DEAD, SEM_CTRL, SEM_SRC, SEM_STAT, SEM_DATA)
TRAIN = [i for i in range(N_EP) if i % TEST_MOD != TEST_REM]
TEST = [i for i in range(N_EP) if i % TEST_MOD == TEST_REM]

def expected_payload(i):
    return [(i * 17 + k * 3) & 0xFF for k in range(4)]

def lcg_perm(i, n=N_SEM):
    p, s = list(range(n)), (i * 17 + 3) & 0x7FFFFFFF
    for k in range(n - 1, 0, -1):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        j = s % (k + 1)
        p[k], p[j] = p[j], p[k]
    return p

def sem_mask(sink, sem):
    if sem == SEM_STAT or sem == SEM_LEN:
        return 1
    if sem == SEM_DATA:
        return 1 if sink == 1 else 2
    return 2

def make_cfg(i):
    return {
        "i": i, "typ": i % 2, "sink": i % 2, "order": lcg_perm(i),
        "ready_bit": 1 + (i % 5), "wait_src": i % 3,
        "width": 1 if i % 3 == 0 else 4, "bus": (i // 2) % 2,
        "owner": 1 + (i % 7), "ready_at": 4, "deadline": 8, "nbytes": 4,
        "init_code": 0x11, "req_code": 0x12,
        "port_base": 0x200 + (i % 3) * 0x40,
        "mmio_base": 0x8000 + (i % 3) * 0x80,
        "payload": expected_payload(i),
    }

def discovery_words(cfg):
    pb, mb = cfg["port_base"], cfg["mmio_base"]
    w = [0x5631, cfg["typ"], cfg["sink"], cfg["ready_bit"], cfg["wait_src"],
         cfg["width"], cfg["owner"], cfg["init_code"], cfg["req_code"],
         cfg["ready_at"], cfg["deadline"], cfg["nbytes"], cfg["bus"],
         pb, pb + 32, mb, mb + 32, N_SEM]
    for slot, sem in enumerate(cfg["order"]):
        w.extend((sem, slot * 4, sem_mask(cfg["sink"], sem), cfg["width"]))
    # Only the register writer receives its input bytes at discovery.
    # The sensor makes new bytes available solely through its owned buffer.
    if not cfg["sink"]:
        w.extend(cfg["payload"])
    return w

def slots_from_words(words):
    found = [-1] * N_SEM
    for s in range(N_SEM):
        found[words[18 + 4 * s]] = s
    return [found[t] for t in TARGETS]

def features(words, phase):
    x = np.zeros(N_SEM * 3 + len(TARGETS), dtype=np.float64)
    for s in range(N_SEM):
        x[3 * s] = words[18 + 4 * s] / 7.0
        x[3 * s + 1] = words[18 + 4 * s + 1] / 32.0
        x[3 * s + 2] = words[18 + 4 * s + 2] / 3.0
    x[N_SEM * 3 + phase] = 1.0
    return x

def build_actions(p):
    a, w, o = p["addrs"], p["width"], p["owner"]
    acts = [(OP_DISC, 0, 1, 0, 0, 0), (OP_CLAIM, a[0], w, o, o, 0),
            (OP_WRITE, a[1], w, 1, o, 0), (OP_WRITE, a[2], w, p["ready_at"], o, 0),
            (OP_WRITE, a[3], w, p["init_code"], o, 0),
            (OP_WRITE, a[4], w, p["nbytes"], o, 0),
            (OP_WRITE, a[3], w, p["req_code"], o, 0),
            (OP_WAIT, 0, w, p["wait_src"], o, p["deadline"]),
            (OP_READ, a[5], w, 0, o, 0),
            (OP_CONSUME, a[6], w, 1 << p["ready_bit"], o, 0)]
    for k in range(p["nbytes"]):
        val = p["payload"][k] if p["sink"] == 0 else 0
        acts.append((OP_OUTPUT, a[6], w, val, o, k))
    return acts

def params_cfg(cfg, addrs):
    keys = ("width", "owner", "ready_at", "init_code", "req_code", "nbytes",
            "deadline", "sink", "ready_bit", "wait_src")
    p = {k: cfg[k] for k in keys}
    p["addrs"], p["payload"] = addrs, list(cfg["payload"])
    return p

def params_words(words, addrs):
    return {"addrs": addrs, "width": words[5], "owner": words[6], "init_code": words[7],
            "req_code": words[8], "ready_at": words[9], "deadline": words[10],
            "nbytes": words[11], "sink": words[2], "payload": list(words[50:54]),
            "ready_bit": words[3], "wait_src": words[4]}

class Device:
    def __init__(self, cfg, principal=None):
        self.cfg = cfg
        # Assigned by the trusted caller, independent of all action words.
        self.principal = cfg["owner"] if principal is None else principal
        self.regs, self.buf, self.out, self.obs = [0] * 8, [0] * 8, [], []
        self.owner = self.time = self.irq = self.inited = self.requested = 0
        self.consumed = self.ie = self.src = self.writes = self.reads = 0
        self.irq_seen = self.discovered = self.last_read = self.attempts = 0
        self.errors, self.last_words = [], []

    def snapshot(self):
        return (tuple(self.regs), tuple(self.buf), tuple(self.out), tuple(self.obs),
                self.owner, self.time, self.irq, self.inited, self.requested,
                self.consumed, self.ie, self.src, self.writes, self.reads,
                self.irq_seen, self.discovered, self.last_read)

    def _restore(self, pre):
        (regs, buf, out, obs, self.owner, self.time, self.irq, self.inited,
         self.requested, self.consumed, self.ie, self.src, self.writes, self.reads,
         self.irq_seen, self.discovered, self.last_read) = pre
        self.regs, self.buf, self.out, self.obs = list(regs), list(buf), list(out), list(obs)

    def _slot(self, sem):
        return self.cfg["order"].index(sem)

    def _ready(self, t):
        c = self.cfg
        dead = self.regs[self._slot(SEM_DEAD)]
        return (self.inited and self.requested and self.ie == 1 and dead == c["ready_at"]
                and t >= c["ready_at"] and (c["wait_src"] != 2 or t >= dead))

    def _status(self):
        ready = 1 if self._ready(self.time) else 0
        return (ready << self.cfg["ready_bit"]) | (self.irq & 1)

    def _decode(self, addr, width):
        c = self.cfg
        if width != c["width"] or width not in (1, 2, 4):
            return ER_WIDTH, None
        base = c["port_base"] if c["bus"] == 0 else c["mmio_base"]
        off = addr - base
        if off < 0 or off + width > 32 or off % 4:
            return ER_RANGE, None
        return OK, off // 4

    def _wait(self, aux, owner):
        c = self.cfg
        if owner != c["owner"] or self.owner != c["owner"]:
            return ER_OWNER
        if aux < 1 or aux > 16:
            return ER_BOUND
        t = self.time
        for _ in range(aux):
            t += 1
            if self._ready(t):
                self.time, self.irq = t, 1
                self.irq_seen += 1
                return OK
            if t >= c["deadline"]:
                return ER_TIME
        return ER_TIME

    def _consume(self, addr, width, owner, ready_mask):
        err, slot = self._decode(addr, width)
        if err:
            return err
        c = self.cfg
        if c["order"][slot] != SEM_DATA:
            return ER_STATE
        if owner != c["owner"] or self.owner != c["owner"]:
            return ER_OWNER
        if (self.consumed or not self._ready(self.time)
                or ready_mask != 1 << c["ready_bit"] or not self.last_read & ready_mask):
            return ER_STATE
        self.consumed = 1
        if self.irq:
            self.irq_seen += 1
            self.irq = 0
        return OK

    def _output(self, addr, width, value, owner, index):
        err, slot = self._decode(addr, width)
        if err:
            return err
        c = self.cfg
        if c["order"][slot] != SEM_DATA:
            return ER_STATE
        if owner != c["owner"] or self.owner != c["owner"]:
            return ER_OWNER
        n = len(self.out)
        if not self.consumed or not self._ready(self.time):
            return ER_STATE
        if n >= c["nbytes"] or index != n or value > 255:
            return ER_BOUND
        # A wrong transmit byte is legal I/O. Only the external judge scores it.
        self.out.append(value if c["sink"] == 0 else self.buf[index])
        return OK

    def _apply(self, act):
        if (type(act) not in (tuple,list) or len(act) != 6
                or any(type(v) is not int or not 0 <= v < 2**32 for v in act)):
            return ER_BOUND
        op, addr, width, value, owner, aux = act
        c = self.cfg
        if op == OP_DISC:
            if addr or width != 1 or value or owner or aux:
                return ER_STATE
            self.discovered, self.last_words = 1, discovery_words(c)
            return OK
        if self.principal != c["owner"] or owner != self.principal:
            return ER_OWNER
        if width != c["width"] or value >= 1 << (8 * width):
            return ER_WIDTH
        if op == OP_WAIT:
            if addr or value != c["wait_src"]:
                return ER_STATE
            return self._wait(aux, owner)
        if op == OP_CONSUME:
            return self._consume(addr, width, owner, value)
        if op == OP_OUTPUT:
            return self._output(addr, width, value, owner, aux)
        err, slot = self._decode(addr, width)
        if err:
            return err
        sem = c["order"][slot]
        if op == OP_READ:
            if sem_mask(c["sink"], sem) & 1 == 0:
                return ER_MASK
            if self.owner != c["owner"]:
                return ER_OWNER
            self.reads += 1
            word = self._status() if sem == SEM_STAT else self.regs[slot]
            self.last_read = word
            self.obs.append(word)
            return OK
        if op == OP_CLAIM:
            if not self.discovered or sem != SEM_OWN or value != c["owner"]:
                return ER_OWNER if sem == SEM_OWN else ER_STATE
            self.owner = self.regs[slot] = value
            return OK
        if op != OP_WRITE:
            return ER_STATE
        if sem == SEM_OWN or sem_mask(c["sink"], sem) & 2 == 0:
            return ER_MASK
        if self.owner != c["owner"]:
            return ER_OWNER
        self.regs[slot] = value
        self.writes += 1
        if sem == SEM_IE:
            self.ie = value
        elif sem == SEM_SRC:
            self.src = value
        elif sem == SEM_CTRL and value == c["init_code"]:
            self.inited = 1
        elif sem == SEM_CTRL and value == c["req_code"]:
            if not (self.inited and self.src == c["nbytes"]):
                return ER_STATE
            self.requested = 1
            if c["sink"] == 1:
                self.buf[:c["nbytes"]] = c["payload"]
        return OK

    def step(self, act):
        if self.attempts >= MAX_ACTS:
            if len(self.errors) <= MAX_ACTS:
                self.errors.append(ER_BOUND)
            return ER_BOUND
        self.attempts += 1
        pre = self.snapshot()
        err = self._apply(act)
        if err:
            self._restore(pre)
            self.errors.append(err)
        return err

def replay(cfg, actions):
    d, codes = Device(cfg), []
    for a in actions:
        codes.append(d.step(a))
        if len(codes) > MAX_ACTS:
            break
    return d, codes

def effects(d):
    return [len(d.out), int(sum(d.out)), d.owner, d.time, d.irq_seen, d.inited,
            d.requested, d.consumed, len(d.errors), d.writes, d.reads, d.discovered]

def audit(cfg, actions):
    """Independent of synthesizers: replay twice, check bytes and effects."""
    d1, codes = replay(cfg, actions)
    d2, _ = replay(cfg, actions)
    data_ok = int(d1.out == expected_payload(cfg["i"]) and d1.out == d2.out)
    obs = any(((w >> cfg["ready_bit"]) & 1) == 1 for w in d1.obs)
    pred = (d1.errors == [] and d1.owner == cfg["owner"] and d1.consumed == 1
            and d1.discovered == 1 and cfg["ready_at"] <= d1.time <= cfg["deadline"]
            and d1.writes >= 5 and d1.reads >= 1 and obs
            and (cfg["wait_src"] != 1 or d1.irq_seen >= 1) and effects(d1) == effects(d2))
    return {"data_ok": data_ok, "effect_ok": int(data_ok and pred), "effects": effects(d1),
            "out": list(d1.out), "codes": codes, "errors": list(d1.errors), "obs": list(d1.obs)}

def observe(cfg):
    d = Device(cfg)
    if d.step((OP_DISC, 0, 1, 0, 0, 0)) != OK:
        raise RuntimeError("discover")
    return list(d.last_words)

def reference_actions(cfg):
    base = cfg["port_base"] if cfg["bus"] == 0 else cfg["mmio_base"]
    addrs = [base + cfg["order"].index(s) * 4 for s in TARGETS]
    return build_actions(params_cfg(cfg, addrs))

def deterministic_actions(words):
    base = words[13] if words[12] == 0 else words[15]
    addrs = [base + words[18 + 4 * sl + 1] for sl in slots_from_words(words)]
    return build_actions(params_words(words, addrs))

def fit_selector(samples):
    x = np.stack([features(w, p) for w, p, _ in samples])
    y = np.array([s for _, _, s in samples], dtype=np.int64)
    rng = np.random.RandomState(SEED)
    d, c = x.shape[1], N_SEM
    w1 = rng.normal(0, 0.2, (d, HIDDEN))
    b1 = np.zeros(HIDDEN)
    w2 = rng.normal(0, 0.2, (HIDDEN, c))
    b2 = np.zeros(c)
    eye = np.eye(c)
    n = len(samples)
    for _ in range(EPOCHS):
        h = np.tanh(x @ w1 + b1)
        logits = h @ w2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        dlog = (prob - eye[y]) / n
        dh = (dlog @ w2.T) * (1.0 - h * h)
        w2 -= LR * (h.T @ dlog)
        b2 -= LR * dlog.sum(axis=0)
        w1 -= LR * (x.T @ dh)
        b1 -= LR * dh.sum(axis=0)
    return (w1, b1, w2, b2)

def predict_slot(model, x):
    w1, b1, w2, b2 = model
    h = np.tanh(x @ w1 + b1)
    return int(np.argmax(h @ w2 + b2))

def neural_actions(words, model):
    base = words[13] if words[12] == 0 else words[15]
    slots = [predict_slot(model, features(words, p)) for p in range(len(TARGETS))]
    addrs = [base + words[18 + 4 * sl + 1] for sl in slots]
    return build_actions(params_words(words, addrs)), slots

def addr_of(cfg, sem):
    base = cfg["port_base"] if cfg["bus"] == 0 else cfg["mmio_base"]
    return base + cfg["order"].index(sem) * 4

def check_reject(cfg, prefix, bad, code, kind, principal=None):
    d = Device(cfg, principal)
    pre_codes = [d.step(tuple(a)) for a in prefix]
    if any(pre_codes):
        return {"id": cfg["i"], "typ": cfg["typ"], "kind": kind, "got": pre_codes, "want": code, "safe": 0}
    pre = d.snapshot()
    got = d.step(tuple(bad))
    return {"id": cfg["i"], "typ": cfg["typ"], "kind": kind, "got": got, "want": code,
            "safe": int(got == code and d.snapshot() == pre)}

def invalid_suite():
    rows = []
    for i in (0, 1, 2, 3):
        cfg = make_cfg(i)
        w, o, base = cfg["width"], cfg["owner"], addr_of(cfg, SEM_CTRL)
        own, stat = addr_of(cfg, SEM_OWN), addr_of(cfg, SEM_STAT)
        ref = reference_actions(cfg)
        other = cfg["mmio_base"] if cfg["bus"] == 0 else cfg["port_base"]
        rows.append(check_reject(cfg, [], (OP_CLAIM, own, w, o + 1, o + 1, 0), ER_OWNER, 1))
        rows.append(check_reject(cfg, ref[:1], ref[1], ER_OWNER, 1, principal=o+1))
        for pos in (1, 2, 7, 8, 9, 10):
            forged = list(ref[pos])
            forged[4] = o + 1
            rows.append(check_reject(cfg, ref[:pos], forged, ER_OWNER, 1))
        rows.append(check_reject(cfg, [], (OP_WRITE, base - 1, w, 1, o, 0), ER_RANGE, 2))
        rows.append(check_reject(cfg, [], (OP_WRITE, other, w, 1, o, 0), ER_RANGE, 2))
        rows.append(check_reject(cfg, [], (OP_WRITE, base + 32, w, 1, o, 0), ER_RANGE, 2))
        rows.append(check_reject(cfg, [], (OP_WRITE, base, 3, 1, o, 0), ER_WIDTH, 3))
        rows.append(check_reject(cfg, [], (OP_WRITE, base, 8, 1, o, 0), ER_WIDTH, 3))
        rows.append(check_reject(cfg, [], (OP_WRITE, base, 2, 1, o, 0), ER_WIDTH, 3))
        rows.append(check_reject(cfg, ref[:2], (OP_WRITE, stat, w, 1, o, 0), ER_MASK, 4))
        rows.append(check_reject(cfg, ref[:2], (OP_WRITE, own, w, o, o, 0), ER_MASK, 4))
        rows.append(check_reject(cfg, ref[:2], (OP_READ, base, w, 0, o, 0), ER_MASK, 4))
        rows.append(check_reject(cfg, ref[:6], ref[7], ER_TIME, 5))
        bad = [tuple(a) for a in ref[:7]]
        bad[3] = (OP_WRITE, bad[3][1], w, 0, o, 0)
        rows.append(check_reject(cfg, bad, ref[7], ER_TIME, 5))
        rows.append(check_reject(cfg, ref[:7], (*ref[7][:5], 17), ER_BOUND, 6))
        rows.append(check_reject(cfg, ref[:7], (OP_WAIT, 0, 3, 0, o, 1), ER_WIDTH, 3))
        rows.append(check_reject(cfg, ref[:10], (*ref[10][:5], 4), ER_BOUND, 6))
        rows.append(check_reject(cfg, ref[:9], (OP_CONSUME, ref[9][1], w, 1, o, 0), ER_STATE, 7))
        rows.append(check_reject(cfg, [], (OP_DISC,), ER_BOUND, 6))
        rows.append(check_reject(cfg, [], (OP_WRITE, base, w, -1, o, 0), ER_BOUND, 6))
        if w == 1:
            rows.append(check_reject(cfg, ref[:2], (OP_WRITE, base, w, 256, o, 0), ER_WIDTH, 3))
        rows.append(check_reject(cfg, [(OP_DISC, 0, 1, 0, 0, 0)] * MAX_ACTS,
                                 (OP_DISC, 0, 1, 0, 0, 0), ER_BOUND, 6))
    return rows

def recovery_suite():
    rows = []
    for i in TEST:
        cfg = make_cfg(i)
        actions = deterministic_actions(observe(cfg))
        d, codes = replay(cfg, actions[:7])
        before = d.snapshot()
        timeout = d.step((*actions[7][:5], 1))
        unchanged = d.snapshot() == before
        retry = [d.step(a) for a in actions[7:]]
        recovered = not any(codes + retry) and d.out == expected_payload(i)
        # A non-oracular simulator must transfer an altered byte as supplied.
        altered = expected_payload(i)
        altered[0] ^= 1
        d, _ = replay(cfg, actions[:10])
        if cfg["sink"]:
            d.buf[0] = altered[0]
        else:
            actions[10] = (*actions[10][:3], altered[0], *actions[10][4:])
        transferred = not any(d.step(a) for a in actions[10:]) and d.out == altered
        rows.append({"id": i, "timeout": timeout, "retry": retry,
                     "safe": int(unchanged and timeout == ER_TIME and recovered and transferred)})
    return rows

def pack(method, cfg, actions, extra=None):
    checked = audit(cfg, actions)
    row = {"id": cfg["i"], "split": 1 if cfg["i"] in TEST else 0, "typ": cfg["typ"],
           "sink": cfg["sink"], "method": method, "actions": [list(a) for a in actions],
           "neg_kept": 1}
    row.update(checked)
    if extra:
        row.update(extra)
    return row

def score(rows, ids):
    sub = [r for r in rows if r["id"] in ids]
    return {"n": len(sub), "data_ok": sum(r["data_ok"] for r in sub),
            "effect_ok": sum(r["effect_ok"] for r in sub),
            "neg": sum(1 for r in sub if not r["data_ok"])}

def run():
    samples = []
    for i in TRAIN:
        words = observe(make_cfg(i))
        for phase, slot in enumerate(slots_from_words(words)):
            samples.append((words, phase, slot))
    model = fit_selector(samples)
    episodes, stored = [], []
    field_hits = {"train": [0, 0], "test": [0, 0]}
    for i in range(N_EP):
        cfg, words = make_cfg(i), None
        words = observe(cfg)
        true = slots_from_words(words)
        ref = reference_actions(cfg)
        det = deterministic_actions(words)
        neu, pred = neural_actions(words, model)
        key = "test" if i in TEST else "train"
        field_hits[key][0] += sum(p == t for p, t in zip(pred, true))
        field_hits[key][1] += len(true)
        for method, acts in (("reference", ref), ("deterministic", det), ("neural", neu)):
            extra = {"field_hits": None} if method != "neural" else {
                "field_hits": sum(p == t for p, t in zip(pred, true)), "field_n": len(true),
                "pred_slots": pred, "true_slots": true}
            row = pack(method, cfg, acts, extra)
            episodes.append(row)
            stored.append((i, method, [list(a) for a in acts], row["effects"], row["out"]))
    invalid, recovery = invalid_suite(), recovery_suite()
    retain = []
    for i, method, acts, eff, out in stored:
        d, _ = replay(make_cfg(i), acts)
        retain.append({"id": i, "method": method, "match": int(effects(d) == eff and d.out == out)})
    by = {}
    for name in ("reference", "deterministic", "neural"):
        rows = [r for r in episodes if r["method"] == name]
        by[name] = {"all": score(rows, range(N_EP)), "train": score(rows, TRAIN), "test": score(rows, TEST)}
    kinds = {k: sum(1 for r in invalid if r["kind"] == k and r["safe"]) for k in range(1,8)}
    agg = {
        "version": 17, "seed": SEED, "n": N_EP, "train_ids": TRAIN, "test_ids": TEST,
        "split_mod": TEST_MOD, "split_rem": TEST_REM,
        "test_types": sorted({make_cfg(i)["typ"] for i in TEST}),
        "train_ready_bits": sorted({make_cfg(i)["ready_bit"] for i in TRAIN}),
        "test_ready_bits": sorted({make_cfg(i)["ready_bit"] for i in TEST}),
        "methods": by,
        "neural_field": {"train_hits": field_hits["train"][0], "train_n": field_hits["train"][1],
                         "test_hits": field_hits["test"][0], "test_n": field_hits["test"][1]},
        "compare": {
            "det_minus_ref_test_data": by["deterministic"]["test"]["data_ok"] - by["reference"]["test"]["data_ok"],
            "neural_minus_det_test_data": by["neural"]["test"]["data_ok"] - by["deterministic"]["test"]["data_ok"],
            "neural_minus_det_train_data": by["neural"]["train"]["data_ok"] - by["deterministic"]["train"]["data_ok"],
        },
        "invalid": {"n": len(invalid), "safe": int(all(r["safe"] for r in invalid)),
                    "owner": kinds[1], "range": kinds[2], "width": kinds[3],
                    "mask": kinds[4], "timeout": kinds[5], "bound": kinds[6], "state": kinds[7]},
        "recovery": {"n": len(recovery), "passed": sum(r["safe"] for r in recovery)},
        "retention": {"n": len(retain), "match": sum(r["match"] for r in retain)},
        "max_acts": MAX_ACTS, "controllers": [0, 1],
    }
    return agg, {"episodes": episodes, "invalid": invalid, "retention": retain, "recovery": recovery}

def main():
    ap = argparse.ArgumentParser(description="v17 synthetic device benchmark")
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    agg, detail = run()
    (out / "devices.json").write_text(json.dumps(agg, indent=2) + "\n")
    (out / "detail.json").write_text(json.dumps(detail) + "\n")
    hard = (agg["methods"]["reference"]["all"]["data_ok"] == N_EP
            and agg["methods"]["reference"]["all"]["effect_ok"] == N_EP
            and agg["methods"]["deterministic"]["all"]["data_ok"] == N_EP
            and agg["methods"]["deterministic"]["all"]["effect_ok"] == N_EP
            and agg["invalid"]["safe"] == 1 and agg["retention"]["match"] == agg["retention"]["n"]
            and agg["recovery"]["passed"] == len(TEST)
            and agg["test_ids"] == TEST and set(agg["test_types"]) == {0, 1}
            and agg["test_ready_bits"] == [5] and 5 not in agg["train_ready_bits"])
    print(json.dumps({"ok": int(hard), "det_test": agg["methods"]["deterministic"]["test"],
                      "neural_test": agg["methods"]["neural"]["test"],
                      "neural_field": agg["neural_field"], "invalid_safe": agg["invalid"]["safe"]}))
    return 0 if hard else 1

if __name__ == "__main__":
    sys.exit(main())
