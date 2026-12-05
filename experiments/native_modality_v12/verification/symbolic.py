"""Offline consensus witnesses and bounded checked-int32 equivalence, separate from the guest."""
import re
import subprocess
from functools import lru_cache

from experiments.native_modality_v10.learn.oracle import typed,value
from experiments.native_modality_v11.study.equivalence import Circuit

VARIABLES=("x","y","acc","last")

def key(rows):
    return tuple(tuple(r) for r in rows) if rows else ()

def freeze(pool):
    return tuple(dict.fromkeys(key(p) for p in pool))

def agree(a,b):
    v,ok=a;w,yes=b
    return f"(and (= {ok} {yes}) (=> {ok} (= {v} {w})))"

@lru_cache(maxsize=2048)
def solve(pool,alternative,callee=(),alternative_callee=None,zero_acc=False):
    alt_dep=callee if alternative_callee is None else alternative_callee
    if not pool or any(not p or not typed(p,callee) for p in pool) or not alternative or not typed(alternative,alt_dep):
        raise ValueError("two nonempty typed behaviors required")
    circuit=Circuit()
    seed=circuit.function(pool[0],VARIABLES,callee)
    common=[agree(seed,circuit.function(other,VARIABLES,callee)) for other in pool[1:]]
    diff=agree(seed,circuit.function(alternative,VARIABLES,alt_dep))
    checks=[*common,f"(not {diff})"]
    if zero_acc:checks.append("(= acc #x00000000)")
    query=["(set-logic QF_BV)","(set-option :rlimit 300000)","(set-option :timeout 3000)",
           *(f"(declare-const {v} (_ BitVec 32))" for v in VARIABLES),*circuit.body,
           *(f"(assert {expr})" for expr in checks),"(check-sat)","(get-value (x y acc last))"]
    proc=subprocess.run(["z3","-in"],input="\n".join(query)+"\n",text=True,capture_output=True,timeout=10)
    status=proc.stdout.splitlines()[0] if proc.stdout else "error"
    if status in ("unknown","unsat"):return dict(status=status)
    if status!="sat":raise ValueError((proc.stdout[:400],proc.stderr[:200]))
    nums=dict(re.findall(r"\((x|y|acc|last) #x([0-9a-f]{8})\)",proc.stdout))
    def signed(n):return (n+2**31)%2**32-2**31
    x=[signed(int(nums[k],16)) for k in VARIABLES]
    observed=[value(p,*x,callee) for p in (*pool,alternative)]
    assert len(set(observed[:-1]))==1 and observed[0]!=observed[-1]
    return dict(status=status,point=x,common=observed[0],alternative=observed[-1])

def tree(rows):
    nodes=[]
    for op,a,b,c in rows:
        if op<=4:n=(op,)
        elif op==5:n=(op,a)
        elif op==12:n=(op,a,nodes[b],nodes[c])
        elif op==11:n=(op,nodes[a],nodes[b],nodes[c])
        else:n=(op,nodes[a],nodes[b])
        nodes.append(n)
    return nodes[-1]

def emit(node):
    rows=[];indices={}
    def append(n):
        if n not in indices:
            op=n[0]
            args=[append(x) if isinstance(x,tuple) else x for x in n[1:]]
            indices[n]=len(rows)
            rows.append([op,*args,*([0]*(3-len(args)))])
        return indices[n]
    append(node)
    return rows

def rewrites(n):
    op=n[0]
    if op==11:
        cond,yes,no=n[1:]
        if cond[0]==9:yield "include_equality",(11,(9,cond[2],cond[1]),no,yes)
        yield "swap_branches",(11,cond,no,yes)
        yield "drop_condition_true",yes
        yield "drop_condition_false",no
    if op in (6,7):
        a,b=n[1:]
        # Move a checked intermediate while retaining the expression over mathematical integers.
        if a[0] in (6,7):
            inner=6 if op==a[0] else 7
            yield "regroup_left",(a[0],a[1],(inner,a[2],b))
        if b[0] in (6,7):
            outer=6 if op==b[0] else 7
            yield "regroup_right",(outer,(op,a,b[1]),b[2])
    if op in (7,9):yield "swap_inputs",(op,n[2],n[1])
    if op in (9,10):yield "compare_kind",(19-op,n[1],n[2])
    if op<=4:
        for alt in (1,2,3,4):
            if op!=alt:yield "read_binding",(alt,)
    if op==5:
        for x in (0,-1,1):
            if n[1]!=x:yield "literal_boundary",(5,x)
    for i,child in enumerate(n[1:],1):
        if isinstance(child,tuple):
            for name,alt in rewrites(child):yield name,(*n[:i],alt,*n[i+1:])

def alternatives(seed,callee):
    seen={key(seed)}
    for operation,t in rewrites(tree(seed)):
        rows=emit(t);k=key(rows)
        if k not in seen and typed(rows,callee):
            seen.add(k);yield operation,k
