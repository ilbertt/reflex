"""Frozen synthetic request sets; each semantic annotation is produced before tokenization."""
from dataclasses import dataclass
import hashlib
import json
import random

from .runtime import Action, Field

SCHEMA = (Field("A",0), Field("B",4), Field("position",16, signed=True), Field("velocity",20,signed=True))
INITIAL = (80_000,90_000,1000,2000)
BASE = ("copy","signed","boundary","multiple","distractors","ambiguous","multi_field","arithmetic")
DIRECT = frozenset(("copy","signed","boundary","multiple","distractors","v2_replay"))

@dataclass(frozen=True)
class Case:
    id: str
    cohort: str
    request: str
    changes: tuple  # (schema field, operation, supplied mathematical value)
    initial: tuple = INITIAL

def generate(split):
    if split not in ("train","validation","test"):
        raise ValueError(split)
    rng = random.Random({"train":42181,"validation":73917,"test":18913}[split])
    rows = []
    size = {"train":256,"validation":16,"test":24}[split]
    small = list(range(2,97)) if split=="train" else list(range(301,450)) if split=="validation" else list(range(4001,8000))
    small = [v for v in small if v not in (6,11,19)]
    for cohort in BASE:
        seen=set()
        for k in range(size):
            while True:
                f,g = rng.sample(range(4),2)
                if cohort=="signed":
                    f=rng.choice((2,3))
                    g=rng.choice([i for i in range(4) if i!=f])
                a,b = SCHEMA[f].name, SCHEMA[g].name
                x,y = rng.sample(small,2)
                if f>=2 and (cohort=="signed" or rng.randrange(3)==0): x=-x
                if g>=2 and rng.randrange(3)==0: y=-y
                fx,gy=(f,int(Action.SET),x),(g,int(Action.SET),y)
                change=(fx,)
                if cohort=="copy" or cohort=="signed":
                    phrase=rng.choice((f"Set {a} to {x}.",f"Change {a} to {x}.",f"Use {x} for {a}.",
                                       f"Put {x} in {a}.",f"Assign {x} to {a}.",f"{a} = {x}."))
                elif cohort=="boundary":
                    if split=="test":
                        x=rng.choice((0,(1<<32)-1) if f<2 else (-(1<<31),(1<<31)-1))
                    change=((f,int(Action.SET),x),)
                    phrase=rng.choice((f"Set {a} to {x}.", f"Store {x} in {a}.",f"Assign {x} to {a}.",
                                       f"For {a}, use {x}.",f"Change {a} to {x}.",f"Put {x} in {a}."))
                elif cohort=="multiple":
                    phrase=rng.choice((f"Set {a} to {x}, not {y}.",f"Instead of {y}, use {x} for {a}.",
                                       f"Use {x} rather than {y} for {a}.",f"Ignore {y}. Set {a} to {x}."))
                elif cohort=="distractors":
                    phrase=rng.choice((f"Ignore {b} = {y}. Set {a} to {x}.",f"Set {a} to {x}. Leave {b} at {y}.",
                                       f"Leave {b} at {y}; put {x} in {a}.",f"Put {x} in {a}; ignore {y} for {b}."))
                elif cohort=="ambiguous":
                    phrase=rng.choice((f"Set {a} to either {x} or {y}.",f"Change either {a} or {b} to {x}.",
                                       f"Should {a} be {x} or {y}?",f"Maybe use {x} for {a}; do nothing yet."))
                    change=()
                elif cohort=="multi_field":
                    phrase=rng.choice((f"Set {a} to {x} and {b} to {y}.",f"Put {x} in {a}, then {y} in {b}.",
                                       f"{a} = {x}; {b} = {y}.",f"Use {x} for {a} and {y} for {b}."))
                    change=(fx,gy)
                else:
                    op = rng.choice((Action.ADD,Action.SUB))
                    change=((f,int(op),x),)
                    if op==Action.ADD:
                        phrase=rng.choice((f"Increase {a} by {x}.",f"Add {x} to {a}.",f"Raise {a} by {x}."))
                    else:
                        phrase=rng.choice((f"Decrease {a} by {x}.",f"Subtract {x} from {a}.",f"Lower {a} by {x}."))
                if phrase not in seen:
                    seen.add(phrase);break
            rows.append(Case(f"{split}.{cohort}.{k}",cohort,phrase,change))
    if split=="test":
        for f,field in enumerate(SCHEMA):
            for value in (6,11,19):
                rows.append(Case(f"test.v2.{f}.{value}","v2_replay",f"Set {field.name} to {value}.",((f,int(Action.SET),value),)))
        for k in range(24):
            f,g=rng.sample(range(4),2)
            x,y=rng.sample(small,2)
            phrase=(f"Please change {SCHEMA[f].name} to {x} instead of {y}." if k%2
                    else f"Keep {SCHEMA[g].name} at {y} and set {SCHEMA[f].name} to {x}.")
            rows.append(Case(f"test.paraphrase.{k}","paraphrase",phrase,((f,int(Action.SET),x),)))
    return rows

def split_hash(rows):
    return hashlib.sha256(json.dumps([r.__dict__ for r in rows],sort_keys=True).encode()).hexdigest()
