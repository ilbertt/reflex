"""Frozen synthetic scenarios, offline programs, and implementation-independent path checks."""
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import random

from .. import storage as vm
from ..corpus import Case, layout, STRINGS, checked, block

EFFECTS = ("move_project","move_date","move_type","name_project","name_type")
TRAIN_PAIRS = ((0,3),(0,4),(1,4),(2,4))
HELD = ((2,3),(1,3))
LANG = (
    ("move files into project folders at the root", "file every document by project", "use a root folder named for its project"),
    ("move files into date folders at the root", "file every document by calendar date", "use a root folder named for its date"),
    ("move files into type folders at the root", "file every document by file type", "use a root folder named for its type"),
    ("rename by joining the project and original filename with a hyphen", "prefix each original name with its project and a dash", "name every file project-hyphen-original"),
    ("rename by joining the type and original filename with a hyphen", "prefix each original name with its type and a dash", "name every file type-hyphen-original"),
)
independent = Path(__file__).with_name("wording.txt").read_text().strip().splitlines()
assert len(independent) == 3
KIMI = dict(zip((2,1,3),(s.rstrip(".") for s in independent)))


@dataclass(frozen=True)
class Trial:
    id: str
    prompt: str
    effects: tuple
    seed: int
    deep: bool
    cohort: str


def seed_for(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:6],"big")


def training():
    rows = []
    for shape in [(k,) for k in range(5)] + list(TRAIN_PAIRS):
        for i in range(18):
            label = "-".join(map(str,shape))
            key = f"effects.train.{label}.{i}"
            prompt = "; then ".join(LANG[k][(i//(3**j))%3] for j,k in enumerate(shape))
            rows.append(Trial(key,prompt,shape,seed_for(key),False,"train"))
    return rows


def evaluation():
    rows = []
    for a,b in HELD:
        for i in range(5):
            layout_id = f"effects.test.{a}-{b}.{i}"
            for source in ("recombined", "independent"):
                prompt = "; then ".join((LANG[k][i%3] if source == "recombined" else KIMI[k]) for k in (a,b))
                rows.append(Trial(layout_id+"."+source,prompt,(a,b),seed_for(layout_id),True,source))
    return rows


def helper_trials():
    return [Trial(f"effects.export.{k}",LANG[k][0],(k,),seed_for(f"effects.helper_accept.{k}"),True,"helper") for k in range(5)]


def files(t):
    return layout(Case(t.id,t.prompt,"",t.cohort,t.seed,t.deep))


def slots(t):
    ids = list(range(1,6))
    random.Random(t.seed ^ 95741).shuffle(ids)
    return ids


def inline_body(k):
    field = (vm.PROJECT,vm.DATE,vm.EXT,vm.PROJECT,vm.EXT)[k]
    if k < 3:
        return [(vm.ARG,), (vm.ROOT,), (vm.ARG,), (vm.META,field), (vm.CHILD_DIR,), (vm.MOVE,)]
    return [(vm.ARG,), (vm.ARG,), (vm.META,field), (vm.CONST_STR,1), (vm.CONCAT,),
            (vm.ARG,), (vm.META,vm.ORIGINAL), (vm.CONCAT,), (vm.RENAME,)]


def reference_bank():
    return {i:block(16,vm.VOID,inline_body(i)) for i in range(5)}


def device(t, library):
    initial, _ = files(t)
    session = vm.Storage(initial, strings=STRINGS)
    for k, stream in library.items():
        slot = slots(t)[int(k)]
        # Imports carry the model's actual bytes. Relocation changes only the
        # destination SAVE operand. No body or candidate CALL is rewritten.
        checked(session,[(vm.SAVE,slot,p[2]) if p[0]==vm.SAVE else tuple(p) for p in stream])
    return session


def teacher(t,memory):
    chunks = []
    for i,k in enumerate(t.effects):
        body = [(vm.ARG,), (vm.CALL,slots(t)[k])] if memory else inline_body(k)
        start = ([(vm.OBJECTS,)] if memory else []) + [(vm.BEGIN,vm.FILE,vm.VOID)] if i==0 else []
        end = [(vm.SAVE,16,0),(vm.ACTIVATE,16,1)] if i+1==len(t.effects) else []
        chunks.append(start+[(vm.APPEND,*op) for op in body]+end)
    return chunks


def audit(t,session,n_arrivals):
    initial, events = files(t)
    source = initial + events[:n_arrivals]
    state = session.snapshot()
    found = {f["original"]:f for f in state if f["kind"]=="file"}
    dirs = {"/"}
    locations = names = preserved = 0
    for f in source:
        parent = PurePosixPath(f["parent"])
        original = name = f["name"]
        dirs.update(map(str,(parent,*parent.parents)))
        for k in t.effects:
            if k < 3:
                parent = PurePosixPath("/") / f[("project","date","type")[k]]
                dirs.add(str(parent))
            else:
                name = f[("project","type")[k-3]] + "-" + original
        row = found.get(original, {})
        observed_path = PurePosixPath(row.get("path","/"))
        locations += str(observed_path.parent) == str(parent)
        names += row.get("name") == name
        preserved += ("content" in row and hashlib.sha256(row["content"]).digest()==hashlib.sha256(f["content"]).digest()
                      and all(row[m]==f[m] for m in ("project","date","type","group","version")))
    correct_dirs = {r["path"] for r in state if r["kind"]=="dir"}==dirs
    n = len(source)
    numbers_match = len(found)==n==sum(r["kind"]=="file" for r in state)
    return dict(correct=bool(numbers_match and locations==names==preserved==n and correct_dirs),
                count=n, locations=locations, names=names, preserved=preserved, directories=correct_dirs)


def verify(t,s):
    scores = [audit(t,s,0)]
    clone = vm.Storage.load(s.dump())
    before = clone.events
    replies = []
    for i,rec in enumerate(files(t)[1][:2],1):
        replies.append(list(clone.arrive(rec)))
        scores.append(audit(t,clone,i))
    events = clone.events-before
    return dict(success=all(r["correct"] for r in scores) and events==2 and all(r[0]==0 for r in replies),
                states=scores,replies=replies,events=events)
