"""Reaudit fixed v5 outputs on the original final panel with one intervention at a time."""
import argparse
from itertools import permutations
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.event_abi import A,Op
from experiments.native_modality_v5.model_codec import EDGE
from .study import read,save,score
from .data import Row

def grouped(packets):
    """Match complete drafts by destination save slot, independent of textual representations."""
    blocks={};draft=None;register=[]
    for p in packets:
        if not p:continue
        p=list(p)
        if p[0]==A.TX_BEGIN:blocks={}; draft=None; register=[]
        elif p[0]==A.TX_ABORT:blocks={}; draft=None; register=[]
        elif p[0]==A.BEGIN:draft=[p]
        elif p[0]==A.ADD and draft is not None:draft.append(p)
        elif p[0]==A.SAVE and draft is not None and len(p)>=2:
            draft.append(p);blocks[p[1]]=draft;draft=None
        elif p[0]==A.REGISTER and len(p)==4:register.append(p)
    return blocks,register

def align(regs, gold, field):
    """Align the unordered registrations by the operands an oracle cannot change.

    A producer may legally emit subscriptions in either order. Prefer already correct
    values after the fixed fields, then original gold order to make ties reproducible.
    """
    if len(regs)!=len(gold) or len(gold)>3:
        return gold
    def agreement(order):
        fixed=sum(p[k]==q[k] for p,q in zip(regs,order) for k in (1,2,3) if k!=field and k<len(p))
        unchanged=sum(field<len(p) and p[field]==q[field] for p,q in zip(regs,order))
        return fixed,unchanged
    return max(permutations(gold),key=agreement)

def changed_nodes(mode,candidate,reference,gate):
    patched={}
    for slot,body in candidate.items():
        ref=reference.get(slot,[])
        staged=[list(p) for p in body]
        if mode=="order":
            left=[p for p in staged if p[0]==A.ADD];seq=[]
            for q in ref:
                idx=next((i for i,p in enumerate(left) if len(q)>1 and p[:2]==q[:2]),None)
                if idx is not None:seq.append(left.pop(idx))
            order=iter(seq+left)
            staged=[next(order) if p[0]==A.ADD else p for p in staged]
        else:
            for j,(p,q) in enumerate(zip(staged,ref)):
                if p[:2]!=q[:2] or len(p)<2 or p[0]!=A.ADD:continue
                if mode=="threshold" and q[1]==Op.CONST and q[2]==gate:staged[j]=list(q)
                if mode=="condition" and q[1] in (Op.EQ,Op.LE,Op.LT,Op.AND,Op.NOT,Op.CALL_IF,Op.EACH_JOB,Op.START_IF):staged[j]=list(q)
                if mode=="argument":
                    for k in EDGE.get(q[1],()):
                        if k+2<min(len(p),len(q)):p[k+2]=q[k+2]
        patched[slot]=staged
    return patched

def measure(v5):
    out={}
    for seed in (42,91,137):
        for name in ("direct","typed","assembly","factored_inline"):
            old=v5/("graph" if name=="factored_inline" else "models")/f"{name}-{seed}"
            raw=read(old/"records.json.gz")
            if name=="factored_inline":
                rows={x["case"]:x for x in raw["rows"]};bank={}
            else:
                rows={x["id"]:x for x in raw["panels"]["test/primary"]}
                bank=raw["bank"] if name=="typed" else {}
            panel=[]
            for c in suite.cases("test"):
                source=rows[c.key];gen=source["generation"];w=suite.setup(c,bank)
                ref,correct=grouped(suite.teacher(c,"memory" if name=="typed" else "inline",world=w))
                actual=[list(w.step(p)) for p in gen["packets"]]
                if actual!=gen["receipts"]:raise ValueError((old,c.key,"v5 numerical replay changed"))
                before=score(Row(c),w)
                original_nominal=source["success"] if name=="factored_inline" else source["execution"]["success"]
                assert original_nominal==suite.verify(c,w)["success"]
                emitted,pred=grouped(gen["packets"])
                scores={}
                for intervention in ("canonical","event","handler","revision","threshold","condition","argument","order","all_registrations","all_bodies","reference"):
                    env=suite.setup(c,bank)
                    blocks=changed_nodes(intervention,emitted,ref,c.spec.gate)
                    regs=[list(p) for p in pred]
                    if intervention in ("all_bodies","reference"):blocks=ref
                    if intervention in ("all_registrations","reference"):regs=correct
                    if intervention in ("event","handler","revision"):
                        field={"event":1,"handler":2,"revision":3}[intervention]
                        for p,q in zip(regs,align(regs,correct,field)):p[field]=q[field]
                    stream=[[A.TX_BEGIN],*[p for body in blocks.values() for p in body],*regs,[A.TX_COMMIT]]
                    for p in stream:env.step(p)
                    scores[intervention]=score(Row(c),env)["success"]
                panel.append(dict(case=c.key,cohort=c.cohort,expected=correct,actual=pred,original_nominal=bool(original_nominal),
                    original=before["success"],exact_event=sorted(p[1] for p in pred)==sorted(p[1] for p in correct),
                    exact_association=sorted(pred)==sorted(correct),assisted=scores))
            out[f"{name}-{seed}"]=panel
    return out

def summary(out):
    result={}
    for name,panel in out.items():
        result[name]={}
        for c in ("all","cross_capability","duplicate","wording","preference","familiar"):
            xs=[r for r in panel if c=="all" or r["cohort"]==c]
            result[name][c]=dict(n=len(xs),**{key:sum(r[key] for r in xs) for key in ("original_nominal","original","exact_event","exact_association")},
                interventions={k:sum(r["assisted"][k] for r in xs) for k in xs[0]["assisted"]})
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--v5",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true");a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=measure(a.v5);d=summary(rows)
    for name,obj in (("records.json.gz",rows),("summary.json",d)):
        if a.check:assert read(a.out/name)==obj
        else:save(a.out/name,obj)
    print("Verified",sum(len(rows[k]) for k in rows),"original v5 generations and their controlled interventions")
