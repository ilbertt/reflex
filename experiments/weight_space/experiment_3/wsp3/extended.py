"""Extended tasks: explicit LW/SW and branch-based compound write recovery."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reflex.riscv import add, addi, beq, blt, jal, lw, reg_const, sub, sw
from wsp2.fields import Fields
from wsp2.machine import NR, RawSandbox

FIELD_OPS = ("addi", "add", "sub", "ecall", "lw", "sw", "beq", "blt", "jal")
OLD_OPS = ("read", "write", "close")
NEW_OPS = ("copy", "bwrite")
ALL_OPS = OLD_OPS + NEW_OPS
N_OBS = 70
MAX_STEPS = 96


@dataclass
class Scenario3:
    scenario_id: str
    split: str
    ops: tuple[str, ...]
    fd: int
    pointer: int
    destination: int
    length: int
    outcomes: tuple[str, ...]
    pc_start: int
    seed: int

    @classmethod
    def from_dict(cls,d):
        d=dict(d);d["ops"]=tuple(d["ops"]);d["outcomes"]=tuple(d["outcomes"]);return cls(**d)
    def to_dict(self): return {**self.__dict__,"ops":list(self.ops),"outcomes":list(self.outcomes)}


def F(op,rd=0,rs1=0,rs2=0,imm=0): return Fields(op,rd,rs1,rs2,imm)
def encode9(f):
    if f.op=="addi":return addi(f.rd,f.rs1,f.imm)
    if f.op=="add":return add(f.rd,f.rs1,f.rs2)
    if f.op=="sub":return sub(f.rd,f.rs1,f.rs2)
    if f.op=="ecall":return 0x73
    if f.op=="lw":return lw(f.rd,f.rs1,f.imm)
    if f.op=="sw":return sw(f.rs2,f.rs1,f.imm)
    if f.op=="beq":return beq(f.rs1,f.rs2,f.imm)
    if f.op=="blt":return blt(f.rs1,f.rs2,f.imm)
    if f.op=="jal":return jal(f.rd,f.imm)
    raise ValueError(f)


def copy_fd():return F("addi",10,20)
def copy_buf():return F("addi",11,21)
def copy_len():return F("addi",12,22)
def set_nr(op):return F("addi",17,0,imm=NR[op])
def noop():return F("addi",0,0)
def ecall_f():return F("ecall")
def advance():return F("add",21,21,10)
def reduce_len():return F("sub",22,22,10)


def reference(s):
    out=[];cursor=0;terminal=False
    for index,op in enumerate(s.ops):
        if op=="copy":
            out += [F("lw",24,21,0),F("sw",0,25,24,0)]
        elif op=="bwrite":
            # Loop layout: setup 0..3, ecall 4, BLT -20 at 5 retries from 0,
            # BEQ +16 at 6 finishes at 10, partial path 7..9 returns via JAL -36.
            while True:
                out += [copy_fd(),copy_buf(),copy_len(),set_nr("write"),ecall_f()]
                outcome=s.outcomes[cursor];cursor+=1
                out += [F("blt",0,10,0,-20)]
                if outcome=="eintr":continue
                out += [F("beq",0,10,22,16)]
                if outcome=="success":break
                assert outcome=="partial",s
                out += [advance(),reduce_len(),F("jal",0,imm=-36)]
        else:
            out += [copy_fd()]
            if op in ("read","write"):out += [copy_buf(),copy_len()]
            out += [set_nr(op),ecall_f()]
            while True:
                outcome=s.outcomes[cursor];cursor+=1
                if outcome=="eintr" and op in ("read","write"):
                    out += [copy_fd(),set_nr(op),ecall_f()];continue
                if outcome=="partial" and op=="write":
                    out += [advance(),reduce_len(),copy_fd(),copy_buf(),copy_len(),ecall_f()];continue
                break
            if outcome in ("error","eintr") or s.fd==99:terminal=True
        if terminal:break
        if index+1<len(s.ops):out += [noop()]
    out += [F("addi",17,0,imm=93),F("addi",10,0,imm=1 if terminal else 0),ecall_f()]
    return out


class ExtendedSandbox(RawSandbox):
    def __init__(self,s):
        super().__init__(s)
        self.destination=s.destination
        self.cpu.uc.reg_write(reg_const(25),s.destination)
        self.cpu.uc.mem_write(s.destination,bytes(np.random.default_rng(s.seed+91).integers(0,256,size=64,dtype=np.uint8).tolist()))
        self.last_branch_taken=False;self.copy_checks=[]
    def execute(self,word):
        pc=self.cpu.pc;self.last_branch_taken=False
        loaded=None
        if word==encode9(F("lw",24,21,0)):loaded=self.cpu.mem_word(self.cpu.reg(21))
        result=super().execute(word)
        if (word&0x7F)==0x63:self.last_branch_taken=self.cpu.pc!=pc+4
        if loaded is not None:self.copy_checks.append(("lw",loaded))
        if word==encode9(F("sw",0,25,24,0)):
            ok=bool(self.copy_checks and self.copy_checks[-1][0]=="lw" and self.cpu.mem_word(self.cpu.reg(25))==self.copy_checks[-1][1])
            self.copy_checks.append(("sw",ok))
        return result
    def expected_exit(self):
        if not self.s.outcomes:return 0
        return super().expected_exit()
    def verify_final(self):
        if not self.halted or self.exit_code!=self.expected_exit():return False
        if self.expected_exit()==1:return bool(self.returns and self.returns[-1]<0)
        expected_writes=0;remaining=self.s.length;idx=0
        for op in self.s.ops:
            if op=="copy":continue
            if op in ("write","bwrite"):expected_writes+=remaining
            while True:
                outcome=self.s.outcomes[idx];idx+=1
                if outcome=="eintr" and op in ("read","write","bwrite"):continue
                if outcome=="partial" and op in ("write","bwrite"):
                    remaining-=max(1,remaining//2);continue
                break
            if outcome=="error" or (outcome=="eintr" and op=="close"):break
        if sum(r for r in self.write_returns if r>0)!=expected_writes:return False
        if len(self.writes.get(self.s.fd,b""))!=expected_writes:return False
        if "close" in self.s.ops and self.s.fd not in self.closed:return False
        expected_copies=self.s.ops.count("copy")
        stores=[ok for kind,ok in self.copy_checks if kind=="sw"]
        return len(stores)==expected_copies and all(stores)


def observe(env):
    x=np.zeros(N_OBS,dtype=np.float32)
    x[:32]=[env.cpu.reg(r)/(512 if 20<=r<=23 else 2**32) for r in range(32)]
    x[32]=env.cpu.pc/2**32
    for base,addr in ((33,env.cpu.reg(21)),(41,env.cpu.pc)):
        try:
            x[base:base+8]=np.frombuffer(env.cpu.mem_read(addr,8),dtype=np.uint8)/255.0
            x[49 if base==33 else 50]=1.0
        except Exception:pass
    x[51]=float(env.previous_result);x[52]=float(env.last_ecall);x[53]=float(env.last_fault)
    x[64]=float(env.last_branch_taken)
    for pos,op in enumerate(env.s.ops):
        old_base=(54,57,65)[pos]
        if op in OLD_OPS:x[old_base+OLD_OPS.index(op)]=1.0
        else:x[(60,62,68)[pos]+NEW_OPS.index(op)]=1.0
    return x


def _script(op,rng,compound):
    if op=="copy":return ()
    if op=="bwrite":
        choices=(("eintr","partial","success"),("partial","eintr","success"),
                 ("partial","success"),("eintr","success"),("success",))
        return choices[int(rng.integers(len(choices)))]
    if op=="read":choices=(("success",),("partial",),("eintr","success"),("error",))
    elif op=="write":
        choices=(("success",),("partial","success"),("eintr","success"),("error",))
        if compound:choices+=(("eintr","partial","success"),("partial","eintr","success"))
    else:choices=(("success",),("error",),("eintr",))
    return choices[int(rng.integers(len(choices)))]


def make_scenarios(split,n=None):
    n=n or {"train":512,"val":128,"test":192,"ood":192}[split]
    rng=np.random.default_rng({"train":5151,"val":6262,"test":7373,"ood":8484}[split])
    pairs=(("copy","read"),("write","copy"),("bwrite","read"),("write","bwrite"),("copy","copy"))
    heldout=(("bwrite","copy"),("copy","bwrite"))
    triples=(("copy","write","read"),("write","copy","bwrite"),("bwrite","read","copy"))
    out=[]
    for i in range(n):
        if split=="ood" and i<n//2:ops=triples[i%len(triples)]
        elif split=="ood":ops=heldout[i%len(heldout)]
        else:ops=pairs[i%len(pairs)]
        fd=int((2,4,7)[i%3] if split=="ood" else (0,1,3)[i%3])
        length=int((3,5,31,63,257)[int(rng.integers(5))] if split=="ood" else (2,4,8,16)[int(rng.integers(4))])
        outcomes=[]
        for op in ops:
            script=_script(op,rng,compound=True);outcomes.extend(script)
            if script and script[-1] in ("error","eintr"):break
        out.append(Scenario3(f"{split}-{i:04d}",split,tuple(ops),fd,
            int((0x9003,0xA000,0xA101)[i%3] if split=="ood" else (0x8000,0x8040,0x8100)[i%3]),
            int((0xB000,0xB100,0xB200)[i%3]),length,tuple(outcomes),
            int((0x1800,0x2800,0x4800)[i%3] if split=="ood" else (0x2000,0x3000,0x4000)[i%3]),
            300000+i+{"train":0,"val":10000,"test":20000,"ood":30000}[split]))
    return out


def trace(s):
    env=ExtendedSandbox(s);xs=[];ys=[]
    for f in reference(s):
        xs.append(observe(env));ys.append([FIELD_OPS.index(f.op),f.rd,f.rs1,f.rs2,f.imm]);env.execute(encode9(f))
        if env.halted:break
    if not env.verify_final():raise AssertionError((s.scenario_id,env.events,env.copy_checks))
    return np.stack(xs),np.asarray(ys,dtype=np.int64),env


def generate(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);manifest={"format":3,"splits":{}};all_s={}
    for split,n in (("train",512),("val",128),("test",192),("ood",192)):
        scenarios=make_scenarios(split);traces=[trace(s) for s in scenarios]
        x=np.concatenate([t[0] for t in traces]);y=np.concatenate([t[1] for t in traces])
        owners=np.concatenate([np.full(len(t[1]),i,dtype=np.int32) for i,t in enumerate(traces)])
        np.savez_compressed(root/f"{split}.npz",x=x,y=y,scenario_index=owners)
        all_s[split]=[s.to_dict() for s in scenarios]
        manifest["splits"][split]={"scenarios":len(scenarios),"steps":len(y),"sha256":hashlib.sha256((root/f"{split}.npz").read_bytes()).hexdigest()}
        print(split,len(scenarios),len(y),flush=True)
    (root/"scenarios.json").write_text(json.dumps(all_s,indent=2)+"\n");(root/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


def load_split(root,split):
    with np.load(Path(root)/f"{split}.npz") as d:return {k:d[k] for k in d.files}


def load_scenarios(root,split):
    return [Scenario3.from_dict(s) for s in json.loads((Path(root)/"scenarios.json").read_text())[split]]
