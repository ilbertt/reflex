"""Numerical notebook cohort. Only current requested observations cross the UART."""
import argparse
import gzip
import json
from pathlib import Path
import random
from .transport import Terminal
from experiments.native_modality_v11.study.guest import transaction,select
from experiments.native_modality_v10.learn.oracle import value

LO,HI=-(1<<31),(1<<31)-1
def checked(n):
    if not LO<=n<=HI:raise OverflowError
    return n

def scalar(name,x,y,a=0,l=0):
    if name=="sum":return checked(x+y)
    if name=="square":return checked(x*x)
    if name=="sub":return checked(x-y)
    if name=="product":return checked(x*y)
    if name=="acc":return checked(a+x)
    if name=="last":return checked(l+x)
    if name=="identity":return x
    if name=="positive":return int(x>0)
    if name=="A":return checked(checked(x*x)+y)
    if name=="B":return checked(checked(x+y)**2)
    if name=="C":return checked(checked(x*y)-y)
    if name=="D":return checked(checked(x-y)*y)
    if name=="E":return checked(checked(x*y)**2)
    if name=="F":return checked(checked(x-y)**2)
    raise ValueError(name)
def answer(name,q):
    x,y,a,l,kind,nxt=q
    try:
        n=scalar(name,x,y,a,l)
        if kind:n=scalar(name,nxt,y,n if kind==1 else a,n if kind==2 else l)
        return [0,n]
    except OverflowError:return [6,0]

PROMPTS={"sum":"Add the two input numbers.","square":"Square the first input.",
         "product":"Multiply the two inputs.","sub":"Subtract the second input from the first."}
CASES=[
    ("A","square","sum","Add the second reading to the square returned for the first reading."),
    ("B","sum","square","Square the total that the earlier computation returned for this pair."),
    ("C","product","sub","From the product of the pair, deduct the right-hand reading."),
    ("D","sub","product","Multiply the left-minus-right difference by the right reading."),
    ("E","product","square","Square the product of the two supplied readings."),
    ("F","sub","square","Square the difference after taking the right reading from the left."),
]
def points():
    rng=random.Random(920354)
    return [(x,y) for x,y in [(0,0),(1,1),(-1,1),(3,-5),(-2,-2),(LO,-1),(HI,1),(LO,LO),(HI,-1),(46341,46341)]]+[(rng.randint(-80,80),rng.randint(-80,80)) for _ in range(32)]

def invoke(t,method,xy):
    tally=0
    for x,y in xy:
        expected=answer(method,[x,y,0,0,0,0])
        r=select(t.request(f"/run {x} {y}"),"RESULT")[0]
        tally+=r[0]==expected[0] and (r[0]!=0 or r[3]==expected[1])
    return tally

def study(image,folder,mode):
    folder.mkdir(exist_ok=True,parents=True)
    with Terminal(image,timeout=300) as term:
        for ident,a,b,prompt in CASES:
            start=len(term.transcript)
            def req(text):return term.request(text)
            req("/reset");req("/discover 0")
            stages=[];record={"case":ident,"mode":mode,"stages":stages,"eligible":False,"correct":False}
            for slot,op in enumerate((a,b)):
                req(f"/use {slot}")
                stage=transaction(term,PROMPTS[op],lambda q:answer(op,q));stages.append(stage)
                if not stage["selected"] or invoke(term,op,points()[:6])<6:break
            else:
                record["eligible"]=True
                if mode<=1:req("/reset")
                req("/use 2");req("/discover 5");req(f"/memo {mode}")
                target=transaction(term,prompt,lambda q:answer(ident,q));stages.append(target)
                if target["selected"]:
                    record["correct_calls"]=invoke(term,ident,points())
                    record["correct"]=record["correct_calls"]==len(points())
                    record["contains_call"]=any(row[0]==12 for row in target["selected"]["rows"])
                    if mode==0:
                        req("/reset");req("/use 2");req("/discover 5");req("/memo 0")
                    rows=req(prompt);record["reuse"]=bool(select(rows,"REUSE") or select(rows,"CACHE"))
                    if not record["reuse"]:req("/cancel")
            record["transcript"]=term.transcript[start:]
            with gzip.open(folder/f"{ident}.{mode}.json.gz","wt") as f:json.dump(record,f,separators=(",",":"))
            print(ident,mode,record["eligible"],record["correct"],record.get("contains_call"),flush=True)

def support(root):
    primary=json.load(gzip.open(root/"learn/corpus.json.gz","rt"));link=json.load(gzip.open(root/"learn/link/corpus.json.gz","rt"))
    data={}
    for split in ("train","dev"):
        pool=primary[split]+link[split];tested=set();found={i:[] for i,*_ in CASES}
        for c in pool:
            rows=c.get("rows") or [];prior=c.get("prior_slot0")
            if not rows:continue
            key=json.dumps([rows,prior])
            if key in tested:continue
            tested.add(key)
            if any(row[0]==12 for row in rows) and not prior:continue
            vals=[value(rows,x,y,0,0,prior) for x,y in points()]
            for i,*_ in CASES:
                expected=[answer(i,[x,y,0,0,0,0]) for x,y in points()]
                if vals==[None if status else n for status,n in expected]:found[i].append(c["group"])
        data[split]={"rows":len(pool),"distinct_graph_and_callee":len(tested),"matching_function_on_42_inputs":found}
    return data

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path);p.add_argument("--folder",required=True,type=Path)
    p.add_argument("--mode",type=int,choices=range(4));p.add_argument("--audit",type=Path)
    a=p.parse_args()
    if a.audit:
        a.folder.mkdir(parents=True,exist_ok=True)
        (a.folder/"support.json").write_text(json.dumps(support(a.audit),indent=2)+"\n")
    else:study(a.image,a.folder,a.mode)
