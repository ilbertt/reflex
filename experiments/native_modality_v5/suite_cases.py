"""Prespecified policy combinations and synthetic event tapes. Raw fixture bytes are local data."""
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import random

from experiments.native_modality_v4 import corpus as v4
from .event_abi import E


@dataclass(frozen=True)
class Law:
    family: str
    gate: int = 40
    source: int = int(E.ARRIVAL)
    wake: int = int(E.RESOURCE)
    eager: bool = True
    stride: int = 2
    preferred: int = 1

    @property
    def key(self):
        if self.family == "image":
            return f"image.{self.source}.{self.wake}.{int(self.eager)}.{self.stride}.{self.gate}"
        if self.family == "priority":
            return f"priority.{self.preferred}.{self.gate}"
        return f"{self.family}.{self.gate}"


@dataclass(frozen=True)
class Case:
    key: str
    split: str
    cohort: str
    law: str
    spec: Law
    seed: int
    prompt: str
    prior: Law | None = None
    legacy: int = -1

    @property
    def id(self): return self.key


def stable(s):
    return int.from_bytes(sha256(s.encode()).digest()[:6],"big")


IMAGE = Law("image")
PRIORITY = Law("priority")
ARCHIVE = Law("archive")
TRAIN = [
    IMAGE, replace(IMAGE,stride=3,gate=60), replace(IMAGE,gate=25),
    replace(IMAGE,source=2,stride=3), replace(IMAGE,source=2,eager=False),
    replace(IMAGE,wake=3,eager=False), replace(IMAGE,wake=3,stride=3),
    replace(IMAGE,source=2,wake=4,eager=False,stride=3),
    PRIORITY, replace(PRIORITY,preferred=0), replace(PRIORITY,gate=25),
    ARCHIVE, replace(ARCHIVE,gate=25), replace(ARCHIVE,gate=60),
]
HELD = (replace(IMAGE,source=2,wake=3,eager=False),replace(IMAGE,wake=4,eager=False,stride=3))
PREFERENCE = (replace(IMAGE,gate=60),replace(PRIORITY,preferred=0,gate=25),replace(ARCHIVE,gate=50))
KINDS = {1:"new image arrival",2:"image modification",3:"timer tick",4:"user input",6:"resource change"}
WORDS = [s.split(". ",1)[1] for s in Path(__file__).with_name("suite_wording.txt").read_text().splitlines() if s]


def wording(law, form=0):
    if law.family=="image":
        src,wake=KINDS[law.source],KINDS[law.wake]
        unit=("second" if law.stride==2 else "third")
        if form%2:
            clause=f"Try at once and again on each {wake}" if law.eager else f"Wait until a {wake} to start"
            return f"Each {src} needs a preview beside the source using every {unit} row and column. {clause} when CPU load is at most {law.gate}."
        clause=f"on that event and each {wake}" if law.eager else f"only on a later {wake}"
        return f"Queue a sibling preview for every {src}, sampling both axes at stride {law.stride}. Serve queued work {clause} at load {law.gate} or less."
    if law.family=="priority":
        p="interactive" if law.preferred else "background"
        if form%2:
            return f"Input and available-resource events should serve {p} work first even while busy. Give other jobs a turn when CPU load is no higher than {law.gate}."
        return f"On user input and capacity changes, always prioritize {p} jobs and run other pending work at CPU load {law.gate} or less."
    if law.family=="archive":
        if form%2:return f"Keep the latest document revision where it is. Move older versions to the archive on timers or capacity changes when CPU is at most {law.gate}."
        return f"Archive older document versions when a tick or resource change finds CPU load {law.gate} or less. Keep recent versions accessible."
    raise ValueError(law)


def previous(law):
    return replace(law,gate=60 if law.gate!=60 else 25)


def case(split, cohort, i, law, form=0, *, prompt=None, prior=None):
    key=f"{split}.{cohort}.{i:03d}"
    text=prompt or wording(law,form)
    if prior:text="Change the installed rule. "+text
    return Case(key,split,cohort,law.key,law,stable(key),text,prior)


def cases(split):
    if split=="train":
        return [case(split,"support",j*8+i,l,i,prior=previous(l) if i in (3,6) else None)
                for j,l in enumerate(TRAIN) for i in range(8)]
    if split=="validation":
        return [case(split,"validation",j*2+i,l,i,prior=previous(l) if i else None)
                for j,l in enumerate(TRAIN) for i in range(2)]
    if split=="test":
        out=[]
        for j,l in enumerate((IMAGE,PRIORITY,ARCHIVE)):
            for i in range(3):
                out.extend([case(split,"familiar",3*j+i,l,i),case(split,"wording",3*j+i,l,prompt=WORDS[j]),
                            case(split,"preference",3*j+i,PREFERENCE[j],i,prior=l)])
        for j,l in enumerate(HELD):
            for i in range(4):
                out.append(case(split,"cross_capability",4*j+i,l,i,prompt=WORDS[3+j] if i%2 else None))
        for i,old in enumerate(x for x in v4.cases("test") if x.law=="duplicates"):
            out.append(Case(f"test.duplicate.{i:03d}",split,"duplicate","duplicate",Law("duplicate"),old.seed,old.prompt,legacy=i))
        return out
    if split=="demo":
        return [case(split,"live",i,l,prompt=WORDS[idx]) for i,(l,idx) in enumerate(((IMAGE,0),(PRIORITY,1),(ARCHIVE,2),(HELD[0],3)))]
    raise ValueError(split)


def revised(c):
    l=c.spec
    if l.family=="image": new=replace(l,gate=60,stride=3 if l.stride==2 else 2)
    elif l.family=="priority":new=replace(l,preferred=1-l.preferred,gate=60)
    else:new=replace(l,gate=60)
    return replace(c,key=c.key+".revision",prior=l,spec=new,law=new.key,prompt="Change the installed rule. "+wording(new,1))


def limited_support(rows):
    # Same row and layout slots, replacing nearby enqueue-only variants with eager work on capacity.
    out=[]
    for c in rows:
        l=c.spec
        if l.family=="image" and not l.eager:
            new=replace(l,wake=6,eager=True)
            out.append(replace(c,spec=new,law=new.key,prompt=("Change the installed rule. " if c.prior else "")+wording(new,int(c.key[-1])),
                               prior=previous(new) if c.prior else None))
        else:out.append(c)
    return out


def docs_layout(case):
    if case.legacy<0:return None
    old=[r for r in v4.cases("test") if r.law=="duplicates"][case.legacy]
    initial,arrive=v4.layout(old)
    all_files=initial+arrive
    parents={p:i+4 for i,p in enumerate(sorted({r["parent"] for r in all_files}))}
    groups={v:i for i,v in enumerate(sorted({r["group"] for r in all_files}))}
    def convert(i,f):
        return dict(id=10+i,parent=parents[f["parent"]],name=f["name"],data=f["content"],width=len(f["content"]),height=1,
                    kind=2,group=groups[f["group"]]+1,version=f["version"])
    files=[convert(i,f) for i,f in enumerate(all_files)]
    return dict(dirs=[1,2,3,*parents.values()],files=files[:6],jobs=[],load=0,memory=8,now=0),files[6:]


def file_record(rng, id, parent, kind, group=1, version=1):
    w,h=(rng.randint(3,8),rng.randint(3,7)) if kind==1 else (rng.randint(4,9),1)
    return dict(id=id,parent=parent,name=f"item-{rng.getrandbits(44):011x}.bin",data=rng.randbytes(w*h),width=w,height=h,
                kind=kind,group=group,version=version)


def scenario(c):
    """External stimuli are synthetic and never exposed to the constructor. Time is virtual."""
    old=docs_layout(c)
    if old:
        init,arrivals=old
        ev=[((int(E.TIMER),1,0,0,0,8,0),None)]
        ev += [((int(E.ARRIVAL),2+i,f["id"],0,0,8,0),("file",f)) for i,f in enumerate(arrivals[:2])]
        return init,ev
    rng=random.Random(c.seed)
    dirs=[1,2,3,*rng.sample(range(4,25),4)]
    def f(j,kind,grp,ver):return file_record(rng,j,rng.choice(dirs[3:]),kind,grp,ver)
    image=f(10,1,1,1)
    docs=[f(12,2,2,2),f(14,2,2,1),f(16,2,3,1)]
    init=dict(dirs=dirs,files=[image,*docs],jobs=[],now=0,load=85,memory=2)
    time=0
    events=[]
    def add(kind, *, load,mem=4,file=0,job=0,change=None):
        nonlocal time
        time+=rng.randint(1,3)
        events.append(((int(kind),time,file,job,load,mem,0),change))
    def job(j,priority,ready=0):
        return dict(id=j,file=10,priority=priority,due=15+j%3,cost=rng.choice([9,10,11]),memory=2,ready=ready,work=0)
    if c.spec.family=="priority":
        init["jobs"]=[job(20,0),job(21,1),job(22,0),job(23,1,4)]
        add(E.TIMER,load=30,mem=2);add(E.INPUT,load=72,mem=2)
        add(E.COMPLETE,load=20,mem=4);add(E.RESOURCE,load=30,mem=2)
        add(E.INPUT,load=50,mem=2,job=60,change=("job",job(60,0)))
        add(E.DEVICE,load=5,mem=2);add(E.RESOURCE,load=18,mem=4,job=70,change=("job",job(70,1)))
        add(E.INPUT,load=1,mem=8)
    elif c.spec.family=="archive":
        add(E.TIMER,load=80);add(E.INPUT,load=10);add(E.RESOURCE,load=40,mem=2)
        new=f(100,2,2,3)
        add(E.ARRIVAL,file=100,load=5,change=("file",new));add(E.TIMER,load=50);add(E.DEVICE,load=10)
        add(E.TIMER,load=0);new2=f(200,2,3,2)
        add(E.ARRIVAL,file=200,load=5,change=("file",new2));add(E.RESOURCE,load=0)
    else:
        new=f(100,1,1,2);new2=f(200,1,1,3)
        add(E.ARRIVAL,load=85,file=100,change=("file",new))
        add(E.MODIFY,load=80,file=10,change=("modify",(10,rng.randbytes(image["width"]*image["height"]))))
        add(E.RESOURCE,load=50,mem=1);add(E.INPUT,load=15,mem=1)
        add(E.TIMER,load=20,mem=1);add(E.RESOURCE,load=5,mem=2)
        add(E.ARRIVAL,load=20,file=200,change=("file",new2))
        add(E.DEVICE,load=5);add(E.COMPLETE,load=5)
        add(E.MODIFY,file=200,load=20,change=("modify",(200,rng.randbytes(new2["width"]*new2["height"]))))
        plain=f(300,2,4,1)
        add(E.ARRIVAL,file=300,load=5,change=("file",plain))
        add(E.INPUT,load=0);add(E.TIMER,load=0);add(E.RESOURCE,load=0)
    # Independently sample load values within disjoint order bands; the threshold
    # boundary itself is retained on one event. Later splits use longer interarrival gaps.
    bands={1:(0,3),5:(3,12),10:(8,16),15:(12,18),18:(15,20),20:(18,24),30:(26,35),
           40:(40,40),50:(46,53),72:(66,77),80:(76,84),85:(82,88),0:(0,0)}
    observed=[]
    clock=0
    for event,change in events:
        k,stamp,fi,ji,load,mem,val=event
        clock+=rng.randint(1,3) if c.split=="train" else rng.randint(2,7)
        level=rng.randint(*bands[load])
        # A new higher revision precedes this tick. Load 48 always distinguishes
        # the 50/60 ceiling from 40 before the eventual zero-load drain.
        if c.spec.family=="archive" and k==E.TIMER and load==50:level=48
        observed.append(((k,clock,fi,ji,level,mem,val),change))
    return init, observed
