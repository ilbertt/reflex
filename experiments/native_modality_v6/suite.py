"""Frozen offline scheduling corpus, event fixtures, teachers and independent semantic checker."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random

from .schedule_abi import PolicyDevice,A,Op,Field,E

INTERACTIVE,IMAGE,INDEX,TRANSFORM=1,2,3,4
NAMES={1:"interactive",2:"image",3:"indexing",4:"transformation"}
EVENT_NAMES={1:"arrivals",2:"timer ticks",3:"completions",4:"failures",5:"user inputs",6:"resource changes",7:"cancellations"}
S1=(1,3,6);S2=(1,2,4);S3=(2,3,5);S4=(1,2,3);S5=(2,4,6);S6=(2,6,7)
LITERAL="Process incoming images in the background, but prioritize interactive work when the machine is busy."
KIMI=tuple(line.split(". ",1)[1] for line in Path(__file__).with_name("suite_wording.txt").read_text().splitlines() if line.strip())


@dataclass(frozen=True)
class Law:
    preferred:int
    measure:int
    threshold:int
    events:tuple
    retry:bool=False


A_PREF=Law(INTERACTIVE,Field.ACTIVE,0,S1)
B_PREF=Law(IMAGE,Field.ACTIVE,0,S1)
RECOVERY=Law(INTERACTIVE,Field.CPU_MS,4,S2,True)
IMAGE_RSS=Law(IMAGE,Field.RSS_MIB,8,S3)
HELD=(Law(IMAGE,Field.CPU_MS,12,S2,True),Law(INTERACTIVE,Field.RSS_MIB,16,S3))
TRAIN=(A_PREF,B_PREF,RECOVERY,IMAGE_RSS,
       Law(INDEX,Field.ACTIVE,0,S4),Law(IMAGE,Field.ACTIVE,1,S2,True),Law(INTERACTIVE,Field.ACTIVE,1,S3),
       Law(INDEX,Field.CPU_MS,12,S2,True),Law(IMAGE,Field.CPU_MS,4,S4),Law(IMAGE,Field.CPU_MS,16,S5,True),
       Law(INTERACTIVE,Field.CPU_MS,8,S1),Law(INTERACTIVE,Field.RSS_MIB,16,S4),Law(IMAGE,Field.RSS_MIB,16,S1),
       Law(INDEX,Field.RSS_MIB,4,S3),Law(INDEX,Field.RSS_MIB,8,S6,True),Law(INTERACTIVE,Field.ACTIVE,0,S6,True))


@dataclass(frozen=True)
class Case:
    id:str
    prompt:str
    cohort:str
    seed:int
    law:Law
    revision:int=0


def seed(x):return int.from_bytes(sha256(x.encode()).digest()[:5],"little")


def wording(law,form=0):
    names=", ".join(EVENT_NAMES[int(k)] for k in law.events)
    preferred=NAMES[law.preferred];n=law.threshold
    metric={Field.ACTIVE:"active workers",Field.CPU_MS:"milliseconds of CPU used by active workers",Field.RSS_MIB:"MiB of resident memory used by active workers"}[law.measure]
    retry="retry once" if law.retry else "never retry"
    if form%3==0:
        return f"On {names}, prefer {preferred} jobs. Let other jobs start only at {n} {metric} or less; {retry} on failure."
    if form%3==1:
        return f"Favor {preferred} work whenever {names} occur. For the other tasks cap {metric} at {n}; {retry} failed jobs."
    return f"Watch {names}. Run {preferred} jobs first, and admit the rest when {metric} stays at or below {n}. On failure, {retry}."


def make(split,cohort,i,law,form=0,prompt=None,revision=0):
    key=f"{split}.{cohort}.{i:03d}";phrase=prompt or wording(law,form)
    if revision:phrase="Change the installed rule. "+phrase
    return Case(key,phrase,cohort,seed(key),law,revision)


def cases(split):
    if split in ("train","validation"):
        count=9 if split=="train" else 3
        return [make(split,"support",i*count+j,l,j,revision=int(j%3==2)) for i,l in enumerate(TRAIN) for j in range(count)]
    if split=="live":
        return [make(split,k,i,l,prompt=p,revision=v) for i,(k,l,p,v) in enumerate((
            ("background",A_PREF,LITERAL,0),("revision",B_PREF,KIMI[1],1),
            ("unseen",HELD[0],KIMI[4],0),("recovery",RECOVERY,KIMI[2],0)))]
    if split!="test":raise ValueError(split)
    rows=[]
    for i,law in enumerate((A_PREF,B_PREF,RECOVERY,IMAGE_RSS)):
        for j in range(2):
            rows.append(make(split,"familiar",2*i+j,law,j))
            rows.append(make(split,"independent",2*i+j,law,prompt=KIMI[i]))
    for i,l in enumerate(HELD):
        for j in range(4):rows.append(make(split,"unseen_combination",4*i+j,l,j,prompt=KIMI[4+i] if j%2 else None))
    for j in range(4):
        rows.append(make(split,"threshold",j,Law(1,Field.CPU_MS,6,S2,True),j))
        rows.append(make(split,"event_pair",j,Law(2,Field.ACTIVE,0,(1,5,6)),j))
        rows.append(make(split,"new_class",j,Law(4,Field.ACTIVE,0,S1),j))
        rows.append(make(split,"preference",j,(A_PREF,B_PREF)[j%2],j,revision=1))
    rows.append(make(split,"literal",0,A_PREF,prompt=LITERAL))
    return rows


def catalog(case):
    handles=list(range(11,18));rng=random.Random(case.seed^0x56A);rng.shuffle(handles)
    rows=[(h,i+1,(1,0,2,2,0,3,2)[i]) for i,h in enumerate(handles)];rng.shuffle(rows)
    return tuple(rows)


def teacher(case,catalog=None,revision=None):
    rows=globals()["catalog"](case) if catalog is None else catalog
    lookup={kind:h for h,kind,_ in rows};law=case.law
    rev=case.revision if revision is None else revision
    return [(1,rev),(2,Op.FIELD,Field.CLASS),(2,Op.CONST,law.preferred),(2,Op.EQ,1,2),
            (2,Op.FIELD,law.measure),(2,Op.CONST,law.threshold),(2,Op.LE,4,5),(2,Op.OR,3,6),
            (2,Op.CONST,1),(2,Op.CONST,0),(2,Op.SELECT,3,8,9),(2,Op.FIELD,Field.RETRIES),
            (2,Op.CONST,1 if law.retry else 0),(2,Op.LT,11,12),(3,7,10,13),
            *((4,lookup[e]) for e in law.events),(5,)]


def setup(case,events=None):
    w=PolicyDevice(catalog(case) if events is None else events)
    if case.revision:
        other=B_PREF if case.law.preferred==1 else A_PREF
        prior=Case("fixture","", "",case.seed,other)
        for p in teacher(prior,w.catalog()):assert w.step(p)[0]==0
    return w


def reference(law,fields):
    kind,priority,pending,active,rss,cpu,age,attempt,event=fields
    if event not in law.events:return False,0,False
    preferred=kind==law.preferred
    measured={Field.ACTIVE:active,Field.RSS_MIB:rss,Field.CPU_MS:cpu}[law.measure]
    return preferred or measured<=law.threshold,int(preferred),law.retry and attempt<1


def check(case,packets,catalog=None,revision=None):
    if revision is not None and revision!=case.revision:
        from dataclasses import replace
        case=replace(case,revision=revision)
    w=setup(case,catalog)
    before=w.dump()
    receipts=[list(w.step(p)) for p in packets]
    published=w.program.revision==case.revision+1
    events=set(w.program.events)==set(case.law.events)
    # Check relative rank and every action on independently generated boundary observations.
    rng=random.Random(case.seed)
    eligible=ranking=recovery=True;checks=0
    n=case.law.threshold
    for event in range(1,8):
        for active,rss,cpu in ((0,0,0),(1,3,7),(2,21,4),(1,8,9),(2,6,13),
                               (n,n,n),(n+1,n+1,n+1),(1,n+1,max(0,n-1)),(2,max(0,n-1),n+1)):
            for attempt in (0,1):
                observed=[];intended=[]
                for cls in range(1,5):
                    fields=(cls,rng.randrange(3),rng.randrange(1,8),active,rss,cpu,rng.randrange(150),attempt,event)
                    got=w.decide(fields);wanted=reference(case.law,fields)
                    eligible&=got[0]==wanted[0];recovery&=got[2]==wanted[2]
                    observed.append(got[1]);intended.append(wanted[1]);checks+=1
                ranking &= all((x>y)==(u>v) for x,u in zip(observed,intended) for y,v in zip(observed,intended))
    return dict(success=bool(published and events and eligible and ranking and recovery),published=published,
                event_exact=events,eligibility_exact=bool(eligible),rank_exact=bool(ranking),retry_exact=bool(recovery),
                events=list(w.program.events),expected_events=list(case.law.events),checks=checks,
                refusals=sum(x[0]!=0 for x in receipts),receipts=receipts,
                preserved_if_unpublished=published or w.dump()==before)
