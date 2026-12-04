"""Offline SMT query for exact equality of one invocation, including checked-int32 failure."""
import re
import subprocess
from experiments.native_modality_v10.learn.oracle import typed,value


def word(i):
    return f"#x{i & 0xffffffff:08x}"


class Circuit:
    def __init__(self):
        self.body=[]
        self.index=0

    def node(self,typ,rhs):
        ref=f"n{self.index}"
        self.index+=1
        self.body.append(f"(define-fun {ref} () {typ} {rhs})")
        return ref

    def function(self,rows,argument,callee=None):
        vals=[];success=[]
        for op,a,b,c in rows:
            if op<5:
                v=argument[op-1]
            elif op==5:
                v=word(a)
            elif op in (6,7,8):
                kind=("bvadd","bvsub","bvmul")[op-6]
                lhs=f"((_ sign_extend 32) {vals[a]})";rhs=f"((_ sign_extend 32) {vals[b]})"
                wide=self.node("(_ BitVec 64)",f"({kind} {lhs} {rhs})")
                v=self.node("(_ BitVec 32)",f"((_ extract 31 0) {wide})")
                success.append(f"(= ((_ sign_extend 32) {v}) {wide})")
            elif op in (9,10):
                v=self.node("Bool",f"({'bvslt' if op==9 else '='} {vals[a]} {vals[b]})")
            elif op==11:
                # Result type follows selected operands; it may itself be boolean.
                dtype="Bool" if self.boolean(rows,b) else "(_ BitVec 32)"
                v=self.node(dtype,f"(ite {vals[a]} {vals[b]} {vals[c]})")
            elif op==12:
                v,sub=self.function(callee,(vals[b],vals[c],word(0),word(0)))
                success.append(sub)
            else:raise ValueError(op)
            vals.append(v)
        ok=self.node("Bool","(and "+" ".join(success)+")") if success else "true"
        return vals[-1],ok

    def boolean(self,rows,i):
        op,_,b,_=rows[i]
        return op in (9,10) or op==11 and self.boolean(rows,b)


def compare_z3(a,b,callee=None,ms=250):
    if not a or not b or not typed(a,callee) or not typed(b,callee):raise ValueError("two executable candidates required")
    c=Circuit()
    vars=("x","y","acc","last")
    av,ak=c.function(a,vars,callee)
    bv,bk=c.function(b,vars,callee)
    lines=["(set-logic QF_BV)",f"(set-option :timeout {int(ms)})",*[f"(declare-fun {v} () (_ BitVec 32))" for v in vars],
           *c.body,f"(assert (or (distinct {ak} {bk}) (and {ak} {bk} (distinct {av} {bv}))))","(check-sat)","(get-value (x y acc last))"]
    result=subprocess.run(["z3","-in"],input="\n".join(lines)+"\n",text=True,capture_output=True,timeout=5)
    status=result.stdout.splitlines()[0] if result.stdout else "error"
    if status=="unsat":return dict(status="equivalent")
    if status=="unknown":return dict(status="unknown")
    if status!="sat":raise RuntimeError(result.stdout+result.stderr)
    raw=dict(re.findall(r"\((x|y|acc|last) #x([0-9a-fA-F]+)\)",result.stdout))
    def signed(v):
        n=int(raw[v],16)
        return n if n<2**31 else n-2**32
    point=[signed(v) for v in vars]
    answers=[value(p,*point,callee) for p in (a,b)]
    assert answers[0]!=answers[1],(point,a,b,result.stdout)
    return dict(status="different",witness=point,outputs=answers)
