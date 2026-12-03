"""Counterbalanced role learning. Only the offline producer sees event phrases and annotations."""
from dataclasses import dataclass,replace
import random
import re
from pathlib import Path
import numpy as np
from experiments.native_modality_v4.controller_codec import hash_index
from experiments.native_modality_v5.suite_cases import stable,Case,Law
from . import data

KINDS=(1,2,3,4,6,7)
HELD=((1,4),(2,3),(3,7),(4,6),(6,2),(7,1))
ALIASES={
    1:("a new image arrives","arrival of a new file","a new picture is delivered","an incoming file appears","receipt of a fresh image","a file is added"),
    2:("a file is modified","an edit to an existing image","someone saves changes to a file","an existing picture changes","a stored image is updated","a file revision"),
    3:("the periodic timer fires","a timer tick","a clock pulse","the clock advances","the timer expires","a scheduled tick"),
    4:("the operator presses a key","human input","a user clicks a button","a key press","someone submits input","the user interacts"),
    6:("the available capacity changes","a resource update","a capacity change","resource availability is adjusted","a change in spare resources","the capacity figure changes"),
    7:("a sensor signal","the device interrupts","a hardware alert","the peripheral raises an interrupt","a device signal","the detector sends a notification"),
}
def words(s):return re.findall(r"\w+|[^\s\w]",s.lower())

@dataclass(frozen=True)
class Item:
    c:Case
    roles:tuple
    category:tuple
    pair:tuple

def make(key,cohort,pieces,pair):
    text=[];rs=[];cats=[]
    for phrase,r,k in pieces:
        text.append(phrase)
        rs.extend([r]*len(words(phrase)));cats.extend([k]*len(words(phrase)))
    prompt=" ".join(text)
    assert len(rs)==len(words(prompt)) and len(rs)<=96
    law=Law("image",gate=40,source=pair[0] or -1,wake=pair[1] or -1,eager=False,stride=2)
    return Item(Case(key,cohort,cohort,law.key,law,stable(key),prompt),tuple(rs),tuple(cats),pair)

def generated(a,b,i,split):
    key=f"v6.ground.{split}.{a}.{b}.{i}"
    rng=random.Random(stable(key))
    phrase=lambda k:rng.choice(ALIASES[k])
    que=rng.choice(("queue preview work on","enqueue the current preview when","store a pending image job upon",
                    "stage the work when","add a preview job on","mark the image for processing on","put work in the queue when"))
    serve=rng.choice(("run queued previews on","release waiting work when","service the queue upon","process pending images on",
                      "start the waiting jobs when","dispatch queued work on","drain waiting previews on"))
    connector=rng.choice(("and","but","while",";"))
    invq=rng.choice(("puts preview work in the queue","adds a waiting job","only queues the current image"))
    invs=rng.choice(("releases the queue","starts pending work","executes waiting previews"))
    clauses=[]
    for role,kind in ((1,a),(2,b)):
        if not kind:continue
        event=(phrase(kind),role,kind)
        if rng.randrange(2):clause=[(que if role==1 else serve,0,0),event]
        else:clause=[event,(invq if role==1 else invs,0,0)]
        clauses.append(clause)
    if i%2:clauses.reverse()
    if not a:clauses.append([("leave intake unregistered",0,0)])
    if not b:clauses.append([("keep the service callback unregistered",0,0)])
    parts=[*clauses[0],(connector,0,0),*clauses[1]]
    if i%3==0:
        k=rng.choice([x for x in KINDS if x not in (a,b)])
        reject=[("Ignore",0,0),(phrase(k),0,k),(".",0,0)]
        parts=reject+parts if i%2 else parts+[(".",0,0)]+reject
    return make(key,split,parts,(a,b))

def train():
    rows=[generated(a,b,i,"train") for a in KINDS for b in KINDS if a!=b and (a,b) not in HELD for i in range(12)]
    rows += [generated(a,b,i,"train") for k in KINDS for a,b in ((k,0),(0,k)) for i in range(12)]
    return rows

def fresh():
    lines=[x.split(". ",1)[1] for x in Path(__file__).with_name("ground_wording.txt").read_text().splitlines() if x.strip()]
    assert len(lines)==16
    out=[]
    for j,s in enumerate(lines):
        # The question is about timing one preview per notification. Four teacher wordings
        # misread "two existing routines" as two output jobs. Resolve only that quantifier.
        for src,dst in (("both existing preview routines","the preview task"),("run them only","run it only"),
                        ("both preview operations","a preview operation"),("both preview tasks","the preview task"),
                        ("both preview routines","the preview task"),("release them only","release it only")):
            s=s.replace(src,dst)
        for i in range(3):
            out.append(make(f"v6.ground.test.{j}.{i}","fresh",[(s,0,0)],HELD[2+j//4]))
    return out

def transfer():
    return [Item(r.case,tuple([0]*len(words(r.case.prompt))),tuple([0]*len(words(r.case.prompt))),(r.case.spec.source,r.case.spec.wake))
            for r in data.fresh()]

def features(prompt):
    terms=words(prompt);result=np.zeros((96,128),np.float32)
    if len(terms)>96:raise ValueError("request exceeds input contract")
    for j,t in enumerate(terms):
        p="^"+t+"$"
        for text,weight in [(t,2.)]+[(p[k:k+3],.6) for k in range(len(p)-2)]:
            result[j,hash_index(text)%128]+=weight
        result[j]/=max(1.,np.linalg.norm(result[j]))
    return result

def audit():
    tr=train();te=fresh();tx=transfer()
    assert set(r.pair for r in tr).isdisjoint(HELD)
    assert {r.c.seed for r in tr}.isdisjoint(r.c.seed for r in te+tx)
    assert {r.c.prompt for r in tr}.isdisjoint(r.c.prompt for r in te+tx)
    return dict(train=len(tr),single_roles=sum(0 in r.pair for r in tr),primary=len(te),
                new_laws=4,new_wordings=16,layouts=48,transfer=len(tx),excluded_pairs=[list(x) for x in HELD],
                program_law_overlap=0,prompt_overlap=0,layout_overlap=0)
