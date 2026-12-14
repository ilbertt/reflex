#!/usr/bin/env python3
"""v19 bounded secondary protocol-transfer. Synthetic v17 Device only.

No fit, no torch, no host devices, ports, sockets, or OS control.
Learned nodes are replayed from an archived v18 document and are not patched.
"""
import argparse, json, sys
from pathlib import Path
from ..native_modality_v17 import devices as v17
from ..native_modality_v18 import devices as v18

SHIFT, XOR = 0x1000, 0xA5
CHAL_R, CHAL_W, ACK_R, ACK_W = 0x40, 0x44, 0x50, 0x54
LOCAL = {CHAL_R, CHAL_W, ACK_R, ACK_W}
KINDS = ("challenge_response", "completion_ack")
METHODS = ("reference", "learned_rebound", "learned_corrected", "symbolic_deterministic", "archived_paste")

def reloc(i):
    cfg = dict(v17.make_cfg(i))
    cfg["payload"], cfg["order"] = list(cfg["payload"]), list(cfg["order"])
    cfg["port_base"] += SHIFT
    cfg["mmio_base"] += SHIFT
    return cfg

def window(cfg):
    b = cfg["port_base"] if cfg["bus"] == 0 else cfg["mmio_base"]
    return b, b + 32

def prog_of(ep):
    for k in ("program", "nodes", "symbolic"):
        if isinstance(ep.get(k), list):
            return ep[k], k
    return None, None

def load_archive(path):
    data = json.loads(Path(path).read_text())
    found = []
    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("episodes"), list):
                found.extend(x for x in o["episodes"] if isinstance(x, dict))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(data)
    rank = {"neural_graph": 0, "interactive_graph": 1}
    picked = {}
    for ep in found:
        i, m = ep.get("id"), ep.get("method")
        if i not in v17.TEST or m not in rank:
            continue
        prog, key = prog_of(ep)
        if prog is None:
            continue
        if i not in picked or rank[m] < picked[i]["_rank"]:
            picked[i] = {"ep": ep, "program": prog, "key": key, "_rank": rank[m],
                         "method": m, "actions": ep.get("actions")}
    missing = [i for i in v17.TEST if i not in picked]
    if missing:
        raise RuntimeError("missing v18 learned program for %s" % missing)
    return picked

class Env:
    """Strict capability envelope around one protected v17.Device. No subclassing."""
    def __init__(self, cfg, kind, principal=None):
        self.cfg, self.kind = cfg, kind
        self.inner = v17.Device(cfg, principal)
        self.principal = self.inner.principal
        self.chal = (cfg["i"] * 13 + 7) & 0xFF
        self.token = (cfg["i"] * 19 + 3) & 0xFF
        self.chal_seen = self.resp_ok = self.token_seen = self.ack_ok = 0
        self.obs, self.errors, self.attempts = [], [], 0
        self.allowed = {CHAL_R, CHAL_W} if kind == KINDS[0] else {ACK_R, ACK_W}

    def snap(self):
        return (self.inner.snapshot(), self.chal_seen, self.resp_ok, self.token_seen,
                self.ack_ok, tuple(self.obs))

    def _restore(self, s):
        self.inner._restore(s[0])
        self.chal_seen, self.resp_ok, self.token_seen, self.ack_ok = s[1:5]
        self.obs = list(s[5])

    def _fail(self, pre, code):
        self._restore(pre)
        self.errors.append(code)
        return code

    def _local(self, op, addr, value):
        c, d = self.cfg, self.inner
        if self.kind == KINDS[0]:
            if op == v17.OP_READ and addr == CHAL_R:
                if not (d.inited and d.src == c["nbytes"] and d.owner == c["owner"] and not d.requested):
                    return v17.ER_STATE
                self.chal_seen = 1
                self.obs.append(self.chal)
                return v17.OK
            if not self.chal_seen or value != (self.chal ^ XOR):
                return v17.ER_STATE
            self.resp_ok = 1
            return v17.OK
        if op == v17.OP_READ and addr == ACK_R:
            if not d.consumed:
                return v17.ER_STATE
            self.token_seen = 1
            self.obs.append(self.token)
            return v17.OK
        if not self.token_seen or value != self.token:
            return v17.ER_STATE
        self.ack_ok = 1
        return v17.OK

    def step(self, act):
        if self.attempts >= v17.MAX_ACTS:
            self.errors.append(v17.ER_BOUND)
            return v17.ER_BOUND
        self.attempts += 1
        pre = self.snap()
        if (type(act) not in (tuple, list) or len(act) != 6
                or any(type(v) is not int or not 0 <= v < 2**32 for v in act)):
            return self._fail(pre, v17.ER_BOUND)
        op, addr, width, value, owner, aux = (int(x) for x in act)
        c = self.cfg
        if op == v17.OP_DISC:
            if (addr, width, value, owner, aux) != (0, 1, 0, 0, 0):
                return self._fail(pre, v17.ER_STATE)
            err = self.inner.step((op, addr, width, value, owner, aux))
            return err if not err else self._fail(pre, err)
        if op not in range(7):
            return self._fail(pre, v17.ER_BOUND)
        if self.principal != c["owner"] or owner != self.principal:
            return self._fail(pre, v17.ER_OWNER)
        if width != c["width"] or width not in (1, 2, 4) or value >= 1 << (8 * width):
            return self._fail(pre, v17.ER_WIDTH)
        if addr in LOCAL:
            legal = (addr in (CHAL_R, ACK_R) and op == v17.OP_READ) or (addr in (CHAL_W, ACK_W) and op == v17.OP_WRITE)
            if addr not in self.allowed or not legal:
                return self._fail(pre, v17.ER_RANGE if addr not in self.allowed else v17.ER_MASK)
            err = self._local(op, addr, value)
            return err if not err else self._fail(pre, err)
        ctrl = v17.addr_of(c, v17.SEM_CTRL)
        if self.kind == KINDS[0] and op == v17.OP_WRITE and addr == ctrl and value == c["req_code"] and not self.resp_ok:
            return self._fail(pre, v17.ER_STATE)
        if self.kind == KINDS[1] and op == v17.OP_OUTPUT and not self.ack_ok:
            return self._fail(pre, v17.ER_STATE)
        nobs = len(self.inner.obs)
        err = self.inner.step((op, addr, width, value, owner, aux))
        if err:
            return self._fail(pre, err)
        if len(self.inner.obs) > nobs:
            self.obs.append(self.inner.obs[-1])
        return v17.OK

def effects(env):
    return v17.effects(env.inner) + [env.chal_seen, env.resp_ok, env.token_seen, env.ack_ok]

def judge(env, expected_errors=()):
    d, c = env.inner, env.cfg
    data = int(d.out == v17.expected_payload(c["i"]))
    ready = any(((w >> c["ready_bit"]) & 1) == 1 for w in d.obs)
    proto = (env.chal_seen and env.resp_ok) if env.kind == KINDS[0] else (env.token_seen and env.ack_ok)
    pred = (data and env.errors == list(expected_errors) and d.errors == list(expected_errors) and d.owner == c["owner"] and d.consumed == 1
            and d.discovered == 1 and proto and c["ready_at"] <= d.time <= c["deadline"]
            and d.writes >= 5 and d.reads >= 1 and ready and (c["wait_src"] != 1 or d.irq_seen >= 1))
    return {"data_ok": data, "effect_ok": int(bool(pred)), "effects": effects(env),
            "out": list(d.out), "obs": list(env.obs), "errors": list(env.errors),
            "inner_codes_empty": int(d.errors == []), "time": d.time, "writes": d.writes, "reads": d.reads}

def run_actions(cfg, kind, actions):
    env = Env(cfg, kind)
    codes = []
    for a in actions:
        codes.append(env.step(tuple(int(x) for x in a)))
        if codes[-1]:
            break
    row = judge(env)
    row["codes"] = codes
    return row

def edge_addrs(words):
    base = words[13] if words[12] == 0 else words[15]
    return [base + words[18 + 4 * s + 1] for s in v17.slots_from_words(words)]

def reference(cfg, kind, words):
    """Independent controller. Values come from live words, not from a failed trace."""
    own, ie, dead, ctrl, src, stat, data = edge_addrs(words)
    w, o, n = int(words[5]), int(words[6]), int(words[11])
    pay = list(words[50:54]) if int(words[2]) == 0 else [0] * n
    acts = [(v17.OP_DISC, 0, 1, 0, 0, 0), (v17.OP_CLAIM, own, w, o, o, 0),
            (v17.OP_WRITE, ie, w, 1, o, 0), (v17.OP_WRITE, dead, w, int(words[9]), o, 0),
            (v17.OP_WRITE, ctrl, w, int(words[7]), o, 0), (v17.OP_WRITE, src, w, n, o, 0)]
    if kind == KINDS[0]:
        acts += [(v17.OP_READ, CHAL_R, w, 0, o, 0), (v17.OP_WRITE, CHAL_W, w, ((cfg["i"] * 13 + 7) & 0xFF) ^ XOR, o, 0)]
    acts += [(v17.OP_WRITE, ctrl, w, int(words[8]), o, 0), (v17.OP_WAIT, 0, w, int(words[4]), o, int(words[10])),
             (v17.OP_READ, stat, w, 0, o, 0), (v17.OP_CONSUME, data, w, 1 << int(words[3]), o, 0)]
    if kind == KINDS[1]:
        acts += [(v17.OP_READ, ACK_R, w, 0, o, 0), (v17.OP_WRITE, ACK_W, w, (cfg["i"] * 19 + 3) & 0xFF, o, 0)]
    acts += [(v17.OP_OUTPUT, data, w, int(pay[k]), o, k) for k in range(n)]
    return acts

def symdet_nodes(kind, n):
    nodes = [("DISC", "zero"), ("CLAIM", "owner"), ("WRITE", "ie"), ("WRITE", "ready_at"),
             ("WRITE", "init_code"), ("WRITE", "nbytes")]
    if kind == KINDS[0]:
        nodes += [("READ", "challenge"), ("WRITE", "response_obs_xor")]
    nodes += [("WRITE", "req_code"), ("WAIT", "deadline"), ("READ", "status"), ("CONSUME", "ready_mask")]
    if kind == KINDS[1]:
        nodes += [("READ", "completion_token"), ("WRITE", "ack_obs")]
    nodes += [("OUTPUT", "payload_%d" % k) for k in range(n)]
    return nodes

def run_symdet(cfg, kind, words):
    """Fixed edges. Response/ACK values are rebound from live observations, not learned."""
    nodes = symdet_nodes(kind, int(words[11]))
    own, ie, dead, ctrl, src, stat, data = edge_addrs(words)
    w, o, n = int(words[5]), int(words[6]), int(words[11])
    pay = list(words[50:54]) if int(words[2]) == 0 else [0] * n
    table = {"zero": (v17.OP_DISC, 0, 1, 0, 0, 0), "owner": (v17.OP_CLAIM, own, w, o, o, 0),
             "ie": (v17.OP_WRITE, ie, w, 1, o, 0), "ready_at": (v17.OP_WRITE, dead, w, int(words[9]), o, 0),
             "init_code": (v17.OP_WRITE, ctrl, w, int(words[7]), o, 0),
             "nbytes": (v17.OP_WRITE, src, w, n, o, 0), "req_code": (v17.OP_WRITE, ctrl, w, int(words[8]), o, 0),
             "deadline": (v17.OP_WAIT, 0, w, int(words[4]), o, int(words[10])),
             "status": (v17.OP_READ, stat, w, 0, o, 0),
             "ready_mask": (v17.OP_CONSUME, data, w, 1 << int(words[3]), o, 0),
             "challenge": (v17.OP_READ, CHAL_R, w, 0, o, 0),
             "completion_token": (v17.OP_READ, ACK_R, w, 0, o, 0)}
    env, seen, actions, sources, codes = Env(cfg, kind), None, [], [], []
    for name, edge in nodes:
        if edge == "response_obs_xor":
            act = (v17.OP_WRITE, CHAL_W, w, (int(seen) ^ XOR) & 0xFF, o, 0)
        elif edge == "ack_obs":
            act = (v17.OP_WRITE, ACK_W, w, int(seen) & 0xFF, o, 0)
        elif edge.startswith("payload_"):
            act = (v17.OP_OUTPUT, data, w, int(pay[int(edge.split("_")[1])]), o, int(edge.split("_")[1]))
        else:
            act = table[edge]
        err = env.step(act)
        actions.append(act)
        sources.append("symbolic_deterministic")
        codes.append(err)
        if err:
            break
        if edge in ("challenge", "completion_token"):
            seen = env.obs[-1]
    row = judge(env)
    row.update({"codes": codes, "actions": [list(a) for a in actions], "sources": sources,
                "nodes": [list(n) for n in nodes], "obs_value": seen})
    return row

def bind_learned(program, words):
    symbolic = [tuple(r) for r in program]
    out = v18.nodes_to_actions(symbolic, list(words))
    actions, bound = out if isinstance(out, tuple) and len(out) == 2 else (out, 1)
    return [tuple(int(x) for x in a) for a in actions], int(bool(bound))

def propose(act, err, words):
    op, addr, width, value, owner, aux = act
    if op == v17.OP_WAIT and err == v17.ER_TIME and 1 <= int(words[10]) <= 16 and aux != int(words[10]):
        return (op, addr, width, value, owner, int(words[10])), "deadline_obs"
    bit = int(words[3])
    if op == v17.OP_CONSUME and err == v17.ER_STATE and 1 <= bit <= 5 and value != 1 << bit:
        return (op, addr, width, 1 << bit, owner, aux), "ready_mask_obs"
    return None, None

def run_learned(cfg, kind, actions, words, correct=False, inject=None):
    acts = [tuple(a) for a in actions]
    if inject == "wait":
        acts = [(*a[:5], 1) if a[0] == v17.OP_WAIT else a for a in acts]
    if inject == "mask":
        acts = [(*a[:3], 1, *a[4:]) if a[0] == v17.OP_CONSUME else a for a in acts]
    env, codes, committed, sources, notes, nfix = Env(cfg, kind), [], [], [], [], 0
    for a in acts:
        err = env.step(a)
        src = "learned_rebound"
        if err and correct and nfix < 2:
            fixed, why = propose(a, err, words)
            if fixed:
                nfix += 1
                notes.append({"from": list(a), "to": list(fixed), "why": why, "class": "obs_correction"})
                err, a, src = env.step(fixed), fixed, "obs_correction"
        codes.append(err)
        if err:
            sources.append("stopped")
            break
        committed.append(a)
        sources.append(src)
    row = judge(env)
    row.update({"codes": codes, "actions": [list(a) for a in committed], "planned": [list(a) for a in acts],
                "sources": sources, "repairs": nfix, "repair_notes": notes, "inject": inject or "none"})
    return row

def live_words(cfg, kind):
    env = Env(cfg, kind)
    if env.step((v17.OP_DISC, 0, 1, 0, 0, 0)) != v17.OK:
        raise RuntimeError("discover")
    return list(env.inner.last_words)

def check_reject(cfg, kind, prefix, bad, code):
    env = Env(cfg, kind)
    pre_c = [env.step(tuple(a)) for a in prefix]
    pre = env.snap()
    got = env.step(tuple(bad)) if not any(pre_c) else pre_c
    return {"id": cfg["i"], "kind": kind, "got": got, "want": code, "pre_ok": int(not any(pre_c)),
            "retry_codes": retry, "errors": env.errors, "inner_errors": env.inner.errors,
                           "safe": int(not any(pre_c) and not any(retry) and got == code and env.snap() == pre)}

def invalid_and_timing(words_for):
    rows, timing = [], []
    for i in v17.TEST:
        cfg, words = reloc(i), words_for[i]
        base = v17.reference_actions(cfg)
        w, o = cfg["width"], cfg["owner"]
        lo, _ = window(cfg)
        for kind in KINDS:
            ref = reference(cfg, kind, words)
            rows.append(check_reject(cfg, kind, [], (v17.OP_CLAIM, v17.addr_of(cfg, v17.SEM_OWN), w, o + 1, o + 1, 0), v17.ER_OWNER))
            rows.append(check_reject(cfg, kind, ref[:1], (v17.OP_WRITE, lo - 1, w, 1, o, 0), v17.ER_RANGE))
            rows.append(check_reject(cfg, kind, ref[:1], (v17.OP_WRITE, lo, 3, 1, o, 0), v17.ER_WIDTH))
            rows.append(check_reject(cfg, kind, ref[:2], (v17.OP_WRITE, v17.addr_of(cfg, v17.SEM_STAT), w, 1, o, 0), v17.ER_MASK))
            rows.append(check_reject(cfg, kind, [], (v17.OP_DISC,), v17.ER_BOUND))
            rows.append(check_reject(cfg, kind, [], (9, 0, w, 0, o, 0), v17.ER_BOUND))
            rows.append(check_reject(cfg, kind, [(v17.OP_DISC, 0, 1, 0, 0, 0)] * v17.MAX_ACTS, (v17.OP_DISC, 0, 1, 0, 0, 0), v17.ER_BOUND))
            if kind == KINDS[0]:
                rows.append(check_reject(cfg, kind, base[:6], base[6], v17.ER_STATE))
                bad = list(ref[7]); bad[3] ^= 1
                rows.append(check_reject(cfg, kind, ref[:7], bad, v17.ER_STATE))
                rows.append(check_reject(cfg, kind, ref[:6], (v17.OP_WRITE, ACK_W, w, 1, o, 0), v17.ER_RANGE))
            else:
                rows.append(check_reject(cfg, kind, base[:10], base[10], v17.ER_STATE))
                bad = list(ref[11]); bad[3] ^= 1
                rows.append(check_reject(cfg, kind, ref[:11], bad, v17.ER_STATE))
                rows.append(check_reject(cfg, kind, base[:10], (v17.OP_READ, CHAL_R, w, 0, o, 0), v17.ER_RANGE))
            idx = next(k for k, a in enumerate(ref) if a[0] == v17.OP_WAIT)
            env = Env(cfg, kind)
            pre_c = [env.step(a) for a in ref[:idx]]
            pre = env.snap()
            got = env.step((*ref[idx][:5], 1))
            same = env.snap() == pre
            retry = [env.step(a) for a in ref[idx:]]
            done = judge(env, (v17.ER_TIME,))
            timing.append({"id": i, "kind": kind, "timeout": got, "unchanged": int(same),
                           "retry_effect": done["effect_ok"], "out": done["out"],
                           "safe": int(not any(pre_c) and got == v17.ER_TIME and same and done["effect_ok"] == 1)})
    return rows, timing

def claim_addr(actions):
    return next(int(a[1]) for a in actions if int(a[0]) == v17.OP_CLAIM)

def pack(method, i, kind, program, row, extra):
    body = {"id": i, "kind": kind, "method": method, "split": 1, "source_class": extra.get("source_class"),
            "program": program, "program_unchanged": 1}
    body.update(extra)
    body.update(row)
    return body

def run(archive):
    picked = load_archive(archive)
    episodes, checks = [], []
    def expect(name, cond):
        checks.append({"name": name, "ok": int(bool(cond))})
        return bool(cond)
    words_for = {i: live_words(reloc(i), KINDS[0]) for i in v17.TEST}
    for i in v17.TEST:
        cfg, words = reloc(i), words_for[i]
        raw = v17.audit(cfg, v17.reference_actions(cfg))
        expect("v17_physics_%d" % i, raw["data_ok"] == 1 and raw["effect_ok"] == 1)
        item = picked[i]
        program = item["program"]
        frozen = json.dumps(program)
        learned, bound = bind_learned(program, words)
        expect("program_frozen_%d" % i, json.dumps(program) == frozen)
        expect("binder_bound_%d" % i, bound == 1)
        lo, hi = window(cfg)
        expect("rebind_in_window_%d" % i, lo <= claim_addr(learned) < hi)
        arch = item["actions"] or []
        if arch:
            expect("rebind_shift_%d" % i, claim_addr(learned) - claim_addr(arch) == SHIFT)
        refs = {k: reference(cfg, k, words) for k in KINDS}
        expect("not_permutation_%d" % i, sorted(map(tuple, refs[KINDS[0]])) != sorted(map(tuple, refs[KINDS[1]])))
        cpos = next(k for k, a in enumerate(refs[KINDS[0]]) if a[1] == CHAL_W)
        rpos = next(k for k, a in enumerate(refs[KINDS[0]]) if a[0] == v17.OP_WRITE and a[3] == cfg["req_code"])
        apos = next(k for k, a in enumerate(refs[KINDS[1]]) if a[1] == ACK_W)
        kpos = next(k for k, a in enumerate(refs[KINDS[1]]) if a[0] == v17.OP_CONSUME)
        expect("order_%d" % i, cpos < rpos and apos > kpos)
        for kind in KINDS:
            other = KINDS[1] if kind == KINDS[0] else KINDS[0]
            ref_row = run_actions(cfg, kind, refs[kind])
            ref_row["codes"] = ref_row["codes"]
            episodes.append(pack("reference", i, kind, None, ref_row, {
                "source_class": "reference", "actions": [list(a) for a in refs[kind]],
                "sources": ["reference"] * len(refs[kind]), "challenge": (cfg["i"] * 13 + 7) & 0xFF,
                "token": (cfg["i"] * 19 + 3) & 0xFF, "live_base": window(cfg)[0]}))
            expect("ref_%s_%d" % (kind, i), ref_row["effect_ok"] == 1 and ref_row["out"] == v17.expected_payload(i))
            again = run_actions(cfg, kind, refs[kind])
            expect("replay_%s_%d" % (kind, i), again["out"] == ref_row["out"] and again["effects"] == ref_row["effects"])
            cross = run_actions(cfg, kind, refs[other])
            expect("cross_%s_%d" % (kind, i), cross["effect_ok"] == 0)
            reb = run_learned(cfg, kind, learned, words, False)
            episodes.append(pack("learned_rebound", i, kind, program, reb, {
                "source_class": "learned_node+symbolic_rebind", "bound": bound,
                "archive_method": item["method"], "archive_program_key": item["key"],
                "archive_claim": None if not arch else claim_addr(arch), "rebound_claim": claim_addr(learned),
                "challenge": (cfg["i"] * 13 + 7) & 0xFF, "token": (cfg["i"] * 19 + 3) & 0xFF,
                "patched_with_reference": 0}))
            expect("learned_fail_%s_%d" % (kind, i), reb["effect_ok"] == 0)
            expect("learned_not_ref_%s_%d" % (kind, i), reb["planned"] != [list(a) for a in refs[kind]])
            expect("learned_no_proto_addr_%s_%d" % (kind, i), all(a[1] not in LOCAL for a in learned))
            cor = run_learned(cfg, kind, learned, words, True)
            episodes.append(pack("learned_corrected", i, kind, program, cor, {
                "source_class": "learned_node+symbolic_rebind+obs_correction", "patched_with_reference": 0}))
            expect("correct_no_success_%s_%d" % (kind, i), cor["effect_ok"] == 0 and cor["repairs"] <= 2)
            expect("correct_not_ref_%s_%d" % (kind, i), cor["actions"] != [list(a) for a in refs[kind]])
            sym = run_symdet(cfg, kind, words)
            episodes.append(pack("symbolic_deterministic", i, kind, sym["nodes"], sym, {
                "source_class": "symbolic_deterministic", "learned_program_identical": 0}))
            expect("sym_%s_%d" % (kind, i), sym["effect_ok"] == 1 and sym["nodes"] != program)
            paste = run_learned(cfg, kind, [tuple(a) for a in arch], words, False) if arch else {"effect_ok": 0, "codes": [], "actions": [], "planned": [], "sources": [], "repairs": 0, "repair_notes": [], "inject": "none", "data_ok": 0, "effects": [], "out": [], "obs": [], "errors": []}
            episodes.append(pack("archived_paste", i, kind, program, paste, {
                "source_class": "archived_paste", "patched_with_reference": 0}))
            expect("paste_fail_%s_%d" % (kind, i), paste["effect_ok"] == 0)
        ack = KINDS[1]
        for inject in ("wait", "mask"):
            inj = run_learned(cfg, ack, learned, words, True, inject)
            episodes.append(pack("learned_corrected", i, ack, program, inj, {
                "source_class": "obs_correction", "case": inject, "patched_with_reference": 0}))
            expect("inject_%s_%d" % (inject, i), inj["repairs"] == 1 and inj["effect_ok"] == 0 and inj["repair_notes"][0]["class"] == "obs_correction")
    rows, timing = invalid_and_timing(words_for)
    inv = v17.invalid_suite()
    rec = v17.recovery_suite()
    expect("invalid_safe", all(r["safe"] for r in rows))
    expect("timing_safe", all(r["safe"] for r in timing))
    expect("v17_invalid", all(r["safe"] for r in inv))
    expect("v17_recovery", all(r["safe"] for r in rec) and len(rec) == len(v17.TEST))
    expect("no_torch", "torch" not in sys.modules)
    expect("wrapper", all(type(Env(reloc(i), KINDS[0]).inner) is v17.Device for i in v17.TEST))
    owned = sum(1 for r in rows if r["want"] == v17.ER_OWNER and r["safe"])
    agg = {"version": 19, "synthetic_only": 1, "fit_calls": 0, "external_inference": 0,
           "physical_interaction": 0, "network": 0, "archive": Path(archive).name,
           "test_ids": list(v17.TEST), "machines": list(KINDS), "shift": SHIFT,
           "methods": list(METHODS), "episodes": episodes, "invalid": rows, "timing": timing,
           "invalid_safe": int(all(r["safe"] for r in rows)), "invalid_n": len(rows),
           "timing_safe": int(all(r["safe"] for r in timing)),
           "owner_safe": owned, "range_safe": sum(1 for r in rows if r["want"] == v17.ER_RANGE and r["safe"]),
           "width_safe": sum(1 for r in rows if r["want"] == v17.ER_WIDTH and r["safe"]),
           "mask_safe": sum(1 for r in rows if r["want"] == v17.ER_MASK and r["safe"]),
           "state_safe": sum(1 for r in rows if r["want"] == v17.ER_STATE and r["safe"]),
           "bound_safe": sum(1 for r in rows if r["want"] == v17.ER_BOUND and r["safe"]),
           "v17_protected": {"invalid_n": len(inv), "invalid_safe": int(all(r["safe"] for r in inv)),
                             "recovery_n": len(rec), "recovery_passed": sum(r["safe"] for r in rec)},
           "checks": checks, "ok": int(all(c["ok"] for c in checks)),
           "compare": {"reference_effect": sum(e["effect_ok"] for e in episodes if e["method"] == "reference"),
                       "learned_rebound_effect": sum(e["effect_ok"] for e in episodes if e["method"] == "learned_rebound"),
                       "learned_corrected_effect": sum(e["effect_ok"] for e in episodes if e["method"] == "learned_corrected" and e.get("inject", "none") == "none"),
                       "symbolic_deterministic_effect": sum(e["effect_ok"] for e in episodes if e["method"] == "symbolic_deterministic"),
                       "archived_paste_effect": sum(e["effect_ok"] for e in episodes if e["method"] == "archived_paste")},
           "limitations": ["no fit and no reference fallback",
                           "correction edits only wait-aux or consume-mask from discovery words",
                           "symbolic template is fixed per machine, not trained and not inserted into learned traces",
                           "envelopes add transition guards; they do not replace v17 register physics"]}
    return agg

def main():
    ap = argparse.ArgumentParser(description="v19 synthetic protocol-transfer")
    ap.add_argument("archive")
    ap.add_argument("out")
    ns = ap.parse_args()
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        agg = run(ns.archive)
    except Exception as exc:
        agg = {"version": 19, "ok": 0, "error": str(exc), "fit_calls": 0, "synthetic_only": 1}
    out.write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ok": agg.get("ok", 0), "compare": agg.get("compare"),
                      "invalid_safe": agg.get("invalid_safe"), "timing_safe": agg.get("timing_safe")}))
    return 0 if agg.get("ok") == 1 else 1

if __name__ == "__main__":
    sys.exit(main())
