"""Independent offline evaluation of typed, eager i32 SSA and UART observations."""
from functools import lru_cache

from experiments.native_modality_v11.study.guest import select
from .guest import BUDGETS, MEMORY, one, unpack
from .panel import LO, HI, FOLDS, GUEST, answer, hidden


def freeze(rows):
    return tuple(tuple(r) for r in rows)


def calls(rows):
    return {a for op,a,_,_ in rows if op == 12}


def live_calls(rows):
    """Output ancestry, excluding dead calls that can still trigger checked overflow."""
    used = {len(rows)-1}
    deps = set()
    for i in reversed(range(len(rows))):
        if i not in used:
            continue
        op,a,b,c = rows[i]
        if op == 12:
            deps.add(a)
            used.update([b,c])
        elif op >= 6:
            used.update([a,b])
            if op == 11:
                used.add(c)
    return sorted(deps)


def typed(rows, env):
    assert 0 < len(rows) <= 16
    boolean = []
    for i, (op,a,b,c) in enumerate(rows):
        if 1 <= op <= 5:
            assert (op == 5 or a == 0) and LO <= a <= HI and not b and not c
        elif op == 12:
            assert a in env and not calls(env[a][0])
            assert 0 <= b < i and 0 <= c < i and not boolean[b] and not boolean[c]
        else:
            assert 6 <= op <= 11 and 0 <= a < i and 0 <= b < i
            if op == 11:
                assert boolean[a] and 0 <= c < i and boolean[b] == boolean[c]
            else:
                assert not boolean[a] and not boolean[b] and not c
        boolean.append(op in (9,10) or (op == 11 and boolean[b]))
    assert not boolean[-1]


def value(rows, env, x, y, acc, last):
    v = []
    for op,a,b,c in rows:
        if op <= 4: n = (x,y,acc,last)[op-1]
        elif op == 5: n = a
        elif op == 6: n = v[a] + v[b]
        elif op == 7: n = v[a] - v[b]
        elif op == 8: n = v[a] * v[b]
        elif op == 9: n = int(v[a] < v[b])
        elif op == 10: n = int(v[a] == v[b])
        elif op == 11: n = v[b] if v[a] else v[c]
        else:
            callee, retained = env[a]
            n = value(callee, {}, v[b], v[c], 0, retained)
        if n is None or n < LO or n > HI:
            return None
        v.append(n)
    return v[-1]


def observe(fn, q):
    x,y,a,last,kind,nxt = q
    assert kind in (0,1,2)
    result = fn(x,y,a,last)
    if result is not None and kind:
        result = fn(nxt,y,result if kind == 1 else a,result if kind == 2 else last)
    return [6,0] if result is None else [0,result]


@lru_cache(maxsize=None)
def oracle(key):
    points, series = hidden(key)
    expected = [observe(lambda *args: answer(key,*args), q) for q in points]
    return points, expected, series


@lru_cache(maxsize=16384)
def score(key, rows, dependencies):
    env = dict(dependencies)
    typed(rows,env)
    points, expected, series = oracle(key)
    def run(*args):
        return value(rows,env,*args)
    first, errors, checks = None, 0, 0
    for q,want in zip(points,expected,strict=True):
        got = observe(run,q)
        checks += 1
        if want != got:
            errors += 1
            if first is None:
                first = dict(probe=q, got=got, expected=want)
    for seq in series:
        acc = gold_acc = 0
        last = gold_last = -5
        for i,(x,y) in enumerate(seq):
            want = answer(key,x,y,gold_acc,gold_last)
            got = run(x,y,acc,last)
            checks += 1
            if want != got:
                errors += 1
                if first is None:
                    first = dict(sequence=seq, index=i, got=got, expected=want)
            if key in FOLDS:
                if got is None or want is None:
                    break
                acc,gold_acc = got,want
            else:
                if got is not None: last = got
                if want is not None: gold_last = want
    linked = key not in ("area","floor") or 0 in live_calls(rows)
    return dict(correct=not errors and linked, behavioral=not errors, dependency_ok=linked,
                checks=checks, errors=errors, first=first)


def assess(key, rows, env):
    return score(key, rows, tuple((s,env[s]) for s in sorted(calls(rows))))


def parse(lines):
    candidates = []
    wave = None
    for i,line in enumerate(lines):
        if line.startswith("GENERATE "):
            wave = int(line.split()[1])
        if line.startswith("CANDIDATE "):
            idx,source,rank,n = map(int,line.split()[1:])
            rows = freeze(select(lines[i+1:i+1+n],"ROW"))
            assert idx == len(candidates) and len(rows) == n and wave in (0,1)
            candidates.append((rows,wave,source,rank))
    assert len(candidates) <= 48 and sum(c[1] == 0 for c in candidates) <= 16
    return candidates


def memory_work(lines):
    """Keep ranking, offered routes and actual admissions separate."""
    counts = [0]*4
    batches = select(lines, "MEMORY_POLICY")
    options = iter(select(lines, "MEMORY_OPTION"))
    assert len(batches) == len(select(lines, "MEMORY_TICKS"))
    for phase,wave,n,labels in batches:
        assert phase in range(4) and wave in (0,1) and 0 <= n <= 128 and 0 <= labels <= 3
        rows = [next(options) for _ in range(n)]
        assert sorted(row[2] for row in rows) == list(range(n))
        assert all(r[:2] == [phase,wave] and r[3:5] == [n,i] for i,r in enumerate(rows))
        assert all(a[5] >= b[5] for a,b in zip(rows,rows[1:]))
        counts[phase] += n
    assert next(options,None) is None
    generated = {w[0]:w for w in select(lines,"GENERATE")}
    offered = replaced = 0
    for _,wave,original,kept,added in select(lines,"COMPOSITION"):
        assert 0 <= kept <= original and kept+added == generated[wave][1]
        assert 0 <= added <= generated[wave][2]//2
        offered += added
        replaced += original-kept
    admitted = sum(c[1] in (12,13) for c in select(lines,"CANDIDATE"))
    assert admitted <= offered
    return dict(memory_scores=sum(counts), memory_batches=len(batches),
                memory_object_scores=counts[0], memory_state_scores=counts[1],
                memory_parameter_scores=counts[2], memory_pair_scores=counts[3],
                memory_offered=offered, displaced_by_memory=replaced, memory_admitted=admitted)


def workload(tx, budget, calibration):
    lines = tx["lines"]
    executions,limit,ms,expired = one(lines,"BUDGET_WORK")
    cap,time_cap = BUDGETS[budget]
    assert 0 <= executions <= limit == (cap or 10000) and ms == time_cap
    _,callbacks,issued,admitted = one(lines,"FINAL_WORK")
    assert issued == len(tx["questions"]) <= 3
    assert admitted == len(select(lines,"CANDIDATE"))
    scores,decisions,guided,_ = one(lines,"ACTION_COUNTS")
    waves = select(lines,"GENERATE")
    memory = memory_work(lines)
    assert memory["memory_scores"] <= scores and memory["memory_batches"] <= guided
    assert sum(w[1] for w in waves) == admitted + len(select(lines,"SKIP"))
    assert sum(w[1] for w in waves) <= 48
    def time_ms(tag):
        return sum(r[0] for r in select(lines,tag)) / calibration
    active = one(lines,"ACTIVE_TICKS")[0] / calibration
    expected_overrun = max(0,one(lines,"ACTIVE_TICKS")[0]-ms*calibration) if ms else 0
    assert one(lines,"OVERSHOOT_TICKS")[0] == expected_overrun
    uart = tx["uart_ms"]
    assert sum(w[4] for w in waves) == 0
    return dict(**memory, memory_ms=time_ms("MEMORY_TICKS"), search_scores=scores-memory["memory_scores"],
                execution_slack=limit-executions, wall_slack_ms=max(0,ms-active),
                executions=executions, callbacks=callbacks, questions=issued, candidates=admitted,
                policy_scores=scores, decisions=decisions, guided=guided, expired=int(bool(expired)),
                compact_forwards=sum(w[3] for w in waves), foundation_forwards=sum(w[4] for w in waves),
                active_ms=active, uart_ms=uart, verification_ms=time_ms("VERIFY_TICKS"),
                policy_ms=time_ms("POLICY_TICKS"), head_ms=time_ms("HEAD_TICKS"),
                generation_ms=time_ms("GEN_TICKS"), overshoot_ms=time_ms("OVERSHOOT_TICKS"),
                clock_flags=int(abs(active-uart) > max(2000,0.2*uart)))


def validate_slot(entry, env, states, key):
    s = entry["slot"]
    assert entry["entry"][-1] and s in env
    rows = freeze(entry["rows"])
    assert rows == env[s][0] and len(rows) == states[s][3]
    assert calls(rows) == {p[1] for p in entry["pins"]}
    for _,dep,revision,_,current,last in entry["pins"]:
        assert revision == current == states[dep][1] and last == states[dep][2]
    def run(*args):
        return value(rows, env, *args)
    for idx,*q,status,n in entry["labels"]:
        assert observe(run,q) == [status,n] == observe(lambda *args: answer(key,*args),q)
    assert len(entry["labels"]) == entry["entry"][3] > 0
    passed = True
    for p,out in zip(GUEST,entry["probes"],strict=True):
        q = (*p,0,0)
        assert out == observe(run,q)
        passed &= out == observe(lambda *args: answer(key,*args),q)
    result = assess(key, rows, env)
    return dict(goal=key, correct=result["correct"] and passed, guest_passed=passed,
                guest_probes=len(entry["probes"]), first=result["first"])


def verify(record):
    spec = record["spec"]
    stages, restart = unpack(record)
    assert record["boots"][0]["cycles_per_ms"] > 0
    memory = spec["study"] == "memory"
    fresh = memory and MEMORY[spec["arm"]][-1] == 0
    env, contracts, results = {}, {}, {}
    previous = None
    for tx in stages:
        stage, key, slot = tx["stage"],tx["goal"],tx["slot"]
        if fresh:
            env.clear()
            contracts.clear()
        if previous is not None and not fresh:
            assert tx["before"] == previous
        previous = tx["after"]
        assert set(env) == {s[0] for s in tx["before"] if s[3]}
        prior = [s for s,(rows,_) in env.items() if assess(key,rows,env)["correct"]]
        pool = parse(tx["lines"])
        assert all(slot not in calls(r) for r,_,_,_ in pool)
        marks = [assess(key,r,env) for r,_,_,_ in pool]
        hits = [i for i,m in enumerate(marks) if m["correct"]]
        for q,a in tx["questions"]:
            assert a == observe(lambda *args: answer(key,*args),q)
        traced = 0
        for idx,*q,status,n,rc in select(tx["lines"],"TRIAL"):
            if not rc:
                assert observe(lambda *args: value(pool[idx][0],env,*args),q) == [status,n]
                traced += 1
        chose = None
        source = None
        if tx["admitted"]:
            s,rev,chose,nlabels = one(tx["lines"],"INSTALL")
            assert s == slot and rev == tx["after"][s][1] and nlabels > 0
            rows,_,source,_ = pool[chose]
            assert all(observe(lambda *args: value(rows,env,*args),q) == a for q,a in tx["questions"])
            env[slot] = (rows,tx["after"][slot][2])
            contracts[slot] = key
        if tx["reused"]:
            assert stage == "repeat" and contracts[slot] == key and not pool
        # Read the committed rows and verify native results under *actual* post-edit bindings.
        retests = {}
        for entry in tx["tested"]:
            s = entry["slot"]
            if s in contracts:
                retests[s] = validate_slot(entry,env,tx["after"],contracts[s])
            else:
                assert not entry["entry"][-1] and not entry["rows"]
        committed = tx["admitted"] or tx["reused"]
        good = committed and retests[slot]["correct"]
        if chose is not None:
            assert not good or marks[chose]["correct"]
        deps = live_calls(env[slot][0]) if committed else []
        results[stage] = dict(goal=key, correct=good, installed=tx["admitted"], reused=tx["reused"],
            wrong=committed and not good, abstained=not committed,
            chosen=chose, source=source, output_calls=deps, both_leaves=0 in deps and 1 in deps,
            exposed=bool(hits), initial=any(pool[i][1] == 0 for i in hits),
            behavioral_exposure=any(m["behavioral"] for m in marks), first_hit=hits[0] if hits else None,
            exposure_sources=sorted({pool[i][2] for i in hits}), prior_matches=prior,
            checked=sum(m["checks"] for m in marks), traced=traced,
            storage=dict(slots=tx["store"][1], rows=tx["store"][2], code_bytes=tx["store"][3]),
            retests=retests, rechecks=select(tx["lines"],"OP_RECHECK"),
            rejected=bool(select(tx["lines"],"EDIT_REJECTED")),
            cost=workload(tx, spec["budget"], record["boots"][0]["cycles_per_ms"]))
    summary = dict(**spec, stages=results, boot_ms=record["boots"][0]["boot_ns"]/1e6)
    if memory:
        last = stages[-1]
        assert restart["tested"] == last["tested"]
        assert restart["state"] == last["after"] and restart["store"] == last["store"]
        assert len(record["boots"]) == 2 and record["boots"][0]["pid"] != record["boots"][1]["pid"]
        summary["restart"] = dict(boot_ms=record["boots"][1]["boot_ns"]/1e6, bytes=restart["size"],
            sha256=restart["digest"], objects=len(contracts), probes=sum(len(t["probes"]) for t in restart["tested"]))
        for phase in ("final","transfer"):
            results[phase]["end_to_end"] = (results[phase]["correct"] and results["inner"]["correct"]
                and results["outer"]["correct"] and (phase == "final" or results["edit"]["correct"]))
    else:
        ready = all(results["setup"+str(i)]["correct"] for i in range(3))
        target = results["target"]
        target["end_to_end"] = ready and target["correct"]
        target["setup_ok"] = ready
        if target["goal"] in ("area","floor") and not results["setup0"]["correct"]:
            target["wrong"] = target["installed"]
            target["correct"] = False
    return summary
