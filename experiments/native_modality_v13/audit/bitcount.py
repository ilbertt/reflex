"""Offline population-count specification without adding a POPCNT opcode to the guest."""
import re
import subprocess
from functools import lru_cache
from experiments.native_modality_v10.learn.oracle import typed,value
from experiments.native_modality_v11.study.equivalence import Circuit
from experiments.native_modality_v12.verification.symbolic import VARIABLES

@lru_cache(maxsize=256)
def compare(rows):
    if not rows or not typed(rows):raise ValueError("untyped program")
    circuit=Circuit()
    val,ok=circuit.function(rows,VARIABLES,None)
    total="#x00000000"
    for i in range(32):
        bit=f"((_ zero_extend 31) ((_ extract {i} {i}) x))"
        total=circuit.node("(_ BitVec 32)",f"(bvadd {total} {bit})")
    query=["(set-logic QF_BV)","(set-option :rlimit 300000)","(set-option :timeout 3000)",
           *(f"(declare-const {v} (_ BitVec 32))" for v in VARIABLES),*circuit.body,
           f"(assert (or (not {ok}) (distinct {val} {total})))","(check-sat)","(get-value (x y acc last))"]
    proc=subprocess.run(["z3","-in"],input="\n".join(query)+"\n",text=True,capture_output=True,timeout=10)
    status=proc.stdout.splitlines()[0] if proc.stdout else "error"
    if status in ("unknown","unsat"):return dict(status=status)
    if status!="sat":raise ValueError(proc.stdout[:500])
    raw=dict(re.findall(r"\((x|y|acc|last) #x([0-9a-f]{8})\)",proc.stdout))
    p=[(int(raw[v],16)+2**31)%2**32-2**31 for v in VARIABLES]
    actual=value(rows,*p);expected=(p[0]&0xffffffff).bit_count()
    assert actual!=expected
    return dict(status=status,point=p,common=actual,alternative=expected)
