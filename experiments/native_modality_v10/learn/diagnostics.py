"""Separate missing operands, ill-typed programs, and positional semantic errors."""
import argparse
from pathlib import Path
from .corpus import IMM,objects
from .model import integers
from .oracle import evaluate
from .study import load,write


def run(root):
    cases=load(root/"held.json")
    coverage=[]
    for r in cases:
        needed=[n[1] for n in r["rows"] if n[0]==IMM and n[1]!=0]
        bank=integers(objects(r["prompt"]))
        missing=[x for x in needed if x not in bank and -x not in bank]
        coverage.append(dict(id=r["id"],values=needed,available=bank,missing=missing))
    result=dict(n=len(cases),literal_requests=sum(bool(r['values']) for r in coverage),
                covered_literal_requests=sum(bool(r['values']) and not r['missing'] for r in coverage),coverage=coverage,arms={})
    for arm,seed in load(root/"selection.json").items():
        pred=load(root/f"{arm}-{seed}/held.json.gz")
        corrections=[]
        for r,q in zip(cases,pred,strict=True):
            program=q['rows'];gold=r['rows']
            row=dict(id=r['id'],grammar_failed=program is None,
                     validator_failed=program is not None and not q['valid'],
                     refused=program==[],wrong_install=q['valid'] and bool(program) and not q['exact'])
            if program is not None and len(program)==len(gold):
                for label in ('operators','leaves','edges','all'):
                    new=[]
                    for a,b in zip(program,gold):
                        if label=='operators':n=[b[0],*a[1:]]
                        elif label=='leaves':n=b if b[0]<=IMM and a[0]<=IMM else a
                        elif label=='edges':n=[a[0],*b[1:]] if a[0]>IMM and b[0]>IMM else a
                        else:n=b
                        new.append(n)
                    row[label]=evaluate(new,r)['exact']
            corrections.append(row)
        keys=('grammar_failed','validator_failed','refused','wrong_install','operators','leaves','edges','all')
        result['arms'][arm]=dict(records=corrections,summary={name:dict(applicable=sum(name in r for r in corrections),
                                            count=sum(bool(r.get(name)) for r in corrections)) for name in keys})
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args();r=run(a.root);path=a.root/"diagnostics.json"
    if a.check:assert load(path)==r
    else:write(path,r)
    print("Literal coverage",r["covered_literal_requests"],"/",r["literal_requests"])
    print({k:x["summary"] for k,x in r["arms"].items()})
