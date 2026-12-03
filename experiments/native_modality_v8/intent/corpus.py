"""Offline-only paraphrase pairs, disjoint policy families, and independent test requests."""
from dataclasses import asdict
from pathlib import Path
import random

from experiments.native_modality_v7.learning.corpus import Law, PREFERRED, EVENT, prompt as v7_form
from .quantities import WORDS

HELD = {(1,5,7),(2,6,4),(3,10,5)}
AMBIGUOUS = [
    "Keep the important work from waiting too long, but do not bother the workers unnecessarily.",
    "Give images a head start. Let the rest go once the machine feels quiet again.",
    "Replace the rule with a longer wait unless demand spikes; leave whatever matters in place.",
]
REGRESSION = "Give interactive requests first turn immediately. Batch other work for 20 ms while the interactive queue is empty. If it stays busy, let those jobs through after five seconds regardless. Watch new work, timers, completions, worker failures and capacity changes."


def duration(n, style):
    if style == 0:
        return f"{n} ms"
    if style == 2 and n % 1000 == 0 and n//1000 < len(WORDS):
        return f"{WORDS[n//1000]} seconds"
    if style == 2 and n < len(WORDS):
        return f"{WORDS[n]} milliseconds"
    return f"{n / 1000:g} seconds"


def laws(split):
    rng = random.Random({"train":5081,"validation":5082,"test":5083}[split])
    values = {
        "train": ([4,7,9,13,16,24,90], [5,10,20,30], [40,60,80,100,1000,2000,3000]),
        "validation": ([6,14,25,87], [12,22,32], [64,84,104,4000,6000]),
        "test": ([8,15,28,95], [11,21,31], [63,83,103,5000,7000]),
    }
    caps,batches,limits = values[split]
    result = []
    count = 360 if split == "train" else 36
    while len(result)<count:
        p,g,e=rng.choice((1,2,3)),rng.choice((10,5,6)),rng.choice((4,5,7))
        need_held = split=="test" and len(result)%2==1
        if ((p,g,e) in HELD) != need_held:
            continue
        law=Law(p,g,0 if g==10 else rng.choice(caps),rng.choice(batches),rng.choice(limits),e)
        if law not in result:
            result.append(law)
    return result


def view(law, index, dialect, revision):
    rng = random.Random(7034519 + index * 257 + dialect)
    tag = rng.choice((211,307,409,503,601))
    pref = PREFERRED[law.preferred]
    gate=law.gate
    cap=f"{law.threshold} MiB" if gate==5 else duration(law.threshold,index%3)
    batch=duration(law.batch,(index+dialect)%3)
    deadline=duration(law.deadline,(index+2*dialect)%3)
    event=EVENT[law.extra]
    if dialect==0:
        return v7_form(law,[rng.randrange(3) for _ in range(4)],rng.choice(("ms","s")),
                       rng.sample(range(4),4),revision)+f" Record this as experiment {tag}."
    if dialect==1:
        condition={10:"no interactive jobs remain",5:f"the resident footprint is at most {cap}",
                   6:f"consumed worker CPU time is at most {cap}"}[gate]
        phrases=[
            f"Give {pref} tasks priority and run them right away.",
            f"Keep other tasks together for {batch} before admitting them if {condition}.",
            f"Release all waiting tasks at {deadline} regardless of load.",
            f"Reassess on a new job, timer, completion, resource change or {event}.",
            f"The log's sample number is {tag}.",
        ]
    elif dialect==2:
        condition={10:"nobody has interactive work in flight or queued",5:f"resident memory stays within {cap}",
                   6:f"the active pool has spent no more than {cap} of CPU"}[gate]
        phrases=[f"Expedite the {pref} class as soon as it arrives.",
                 f"For everything else, open the queue at age {batch} provided {condition}.",
                 f"Waiting {deadline} always suffices, even if the gate is still closed.",
                 f"Rescan on work arrival, timeouts, worker completion, a change in capacity, and {event}."]
    elif dialect==3:
        condition={10:"all interactive work has drained",5:f"the active processes together occupy {cap} or less of RAM",
                   6:f"aggregate processor time for currently running work is no greater than {cap}"}[gate]
        phrases=[f"I want {pref} requests sent straight to the front, immediately.",
                 f"Coalesce the other jobs for {batch}; until their cutoff, they can proceed only when {condition}.",
                 f"Put a ceiling of {deadline} on that whole wait, independent of conditions.",
                 f"Pay attention to arrivals, timer expirations, completed jobs, resource changes and {event}.",
                 f"The machine label {tag} is for bookkeeping."]
    else:
        condition={10:"interactive demand is zero",5:f"measured resident memory does not exceed {cap}",
                   6:f"the CPU budget used by active workers is within {cap}"}[gate]
        phrases=[f"{pref.capitalize()} gets first choice, including newly submitted jobs with no delay.",
                 f"Everyone else waits at least {batch} before release while {condition}.",
                 f"At {deadline} since arrival, clear every condition for that job.",
                 f"Check again for submissions, a timer, completions, resource updates and {event}.",
                 f"Keep audit identifier {tag} on file."]
    rng.shuffle(phrases)
    return ("Replace the running policy. " if revision else "")+" ".join(phrases)


def rows(split):
    result=[]
    for i,law in enumerate(laws(split)):
        for j in range(3 if split=="test" else 2):
            d=(2,3,4)[j] if split=="test" else j
            revision=int(d==4 or (split!="test" and i%2))
            result.append(dict(id=f"{split}.{i}.{j}",group=f"{split}.{i}",dialect=d,revision=revision,
                       held=(law.preferred,law.gate,law.extra) in HELD,law=asdict(law),prompt=view(law,i,d,revision)))
    return result


def kimi():
    laws_=[Law(1,10,0,20,5000,4),Law(2,5,14,17,93,7),Law(3,6,9,23,111,5)]
    prompts=[s.split(". ",1)[1] for s in Path(__file__).with_name("kimi_test.txt").read_text().splitlines() if s.strip()]
    assert len(prompts)==6
    return [dict(id=f"kimi.{i}",group=f"kimi.{i//2}",dialect="independent author",revision=0,
                 held=(l.preferred,l.gate,l.extra) in HELD,law=asdict(l),prompt=p)
            for i,(l,p) in enumerate(zip([law for law in laws_ for _ in range(2)],prompts))]


def panels():
    archive={s:rows(s) for s in ("train","validation","test")}
    archive["kimi"]=kimi()
    groups=[{tuple(sorted(r["law"].items())) for r in panel} for panel in archive.values()]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    assert len(set(r["prompt"] for p in archive.values() for r in p))==sum(map(len,archive.values()))
    return archive
