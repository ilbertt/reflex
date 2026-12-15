"""Public probing and offline judging with separate calls to the R16 machine."""
from collections import Counter
import time
from reflex.graph import lower
from reflex.regions import build, ARITIES
from ..native_modality_v19.record import coverage


def truth(case):
    xs,s,y,st = case
    if y is None:
        assert st == s
        return 6,0,s,xs
    return 0,y,st,xs


def neighbors(v):
    for i,n in enumerate(ARITIES):
        for value in range(n):
            if value != v[i]:
                yield (*v[:i],value,*v[i+1:])


def exact(vm, code, cases):
    for case in cases:
        got = vm(code,*case[:2])
        if got[:4] != truth(case):
            return False
    return True


def observe(vm, tape, cases, v):
    start = time.perf_counter()
    try:
        g = build(v)
        code = lower(g)
    except ValueError as exc:
        return dict(valid=False,passcount=0,total=len(cases),signature=[],fault=str(exc),calls=0)
    scope = coverage(g,code)
    compiled = time.perf_counter()
    passed = steps = changes = 0
    signature, faults, mismatches = [], [], []
    edges, sample = Counter(), None
    for j,case in enumerate(cases):
        xs,s = case[:2]
        rc,y,st,after,used = vm(code,xs,s)
        steps += used
        signature.extend([rc,y,st])
        if rc:
            faults.append([j,rc])
        changes += sum(x!=z for x,z in zip(xs,after))
        if (rc,y,st,after)==truth(case):
            passed += 1
        else:
            mismatches.append(j)
        # Aggregate taken edges from exact pre-instruction state. Keep one
        # complete intermediate observation at the last branch of probe zero.
        for k in range(used):
            t = tape[k]
            op,a,_,_ = code[t[0]]
            if op==15:
                block = scope[t[0]][1]
                bit = int(t[3+2*a]!=0)
                edges[block,bit] += 1
                if j==0:
                    sample = list(t[:35])
    return dict(valid=True,passcount=passed,total=len(cases),signature=signature,
                mismatches=mismatches,faults=faults,writes=changes,steps=steps,calls=len(cases),
                branches=[[b,d,n] for (b,d),n in sorted(edges.items())],intermediate=sample,
                blocks=sum(a[0]==23 for a in g),rows=len(g),lowered=len(code),
                compile_seconds=compiled-start,run_trace_seconds=time.perf_counter()-compiled)


def choose(attempts):
    return next((i for i,a in enumerate(attempts) if a['obs']['valid'] and
                 a['obs']['passcount']==a['obs']['total']),None)


def verify_repairs(items, predictions, machine):
    """Development only. Reject any local repair, even a public-only rescue."""
    for r in items:
        v = tuple(predictions[r['id']])
        actual = lower(build(v))
        if exact(machine,actual,r['public']):
            continue
        if any(exact(machine,lower(build(w)),r['public']) for w in neighbors(v)):
            continue
        target = r['v']
        if not exact(machine,lower(build(target)),r['public']+r['hidden']):
            raise ValueError('bad development target')
        yield dict(id=r['id'],start=v,target=target,failed=build(v),repaired=build(target),
                   observed=[machine(actual,*c[:2]) for c in r['public']],
                   commands=[[i,y] for i,(x,y) in enumerate(zip(v,target)) if x!=y],
                   checks=len(r['public'])+len(r['hidden']))
