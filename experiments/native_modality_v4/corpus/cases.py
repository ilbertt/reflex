"""Frozen synthetic scenarios. Only the prompt and numeric device observations are model inputs."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random

LAWS = ("project", "date", "type", "rename", "versions")
STRINGS = ("-", "current", "archive", "originals", "duplicates")
REQUESTS = {
    "project": ("Keep every file in a top-level folder named after its project.", "File documents under their project at the root.", "Group incoming and existing files by project.", "Move each file into its project's root folder."),
    "date": ("Group incoming and existing files by calendar date.", "Keep every file in a top-level folder named after its date.", "File documents under their date at the root.", "Move each file into its dated root folder."),
    "type": ("File documents under their type at the root.", "Group incoming and existing files by file type.", "Keep every file in a top-level folder named after its type.", "Move each file into its file-type root folder."),
    "rename": ("Prefix the original filename with the project and a hyphen, keeping files in place.", "Rename each file to project-originalname in its existing folder.", "Put the project name and a dash before every original filename. Keep the directory.", "Use project, a hyphen, and original filename for each document's name. Leave it in place."),
    "versions": ("Within each document group put the latest version in /current and older ones in /archive.", "Keep newest revisions in current and file older versions under archive at the root.", "Use root folders current for each group's greatest revision and archive for the rest.", "Keep one newest version per group in /current. Move all superseded versions into /archive."),
    "nested_project_date": ("Give every project its own root folder. Within it, file its documents by calendar date.", "Nest a dated folder inside each project folder for current documents and all new additions."),
    "group_rename": ("Move the files into root folders by type, and prepend the project and a hyphen to their original filenames.", "For both today's files and tomorrow's deliveries, label each with project-originalname and file it under its type."),
    "duplicates": ("Keep the earliest file with each sequence of bytes in /originals. Put later identical copies in /duplicates and preserve every file.", "Keep all copies, filing the first arrival for each content in originals and the remaining matches in duplicates at the root."),
}
_FRESH = tuple(line.split(". ", 1)[1] for line in Path(__file__).with_name("independent_wording.txt").read_text().splitlines() if line)
WORDING = dict(zip(("project", "type", "date", "rename", "versions", "duplicates"),
                  (_FRESH[i:i+2] for i in range(0, 12, 2))))


@dataclass(frozen=True)
class Case:
    key: str
    prompt: str
    law: str
    cohort: str
    seed: int
    deep: bool = False
    previous: str = ""

    @property
    def id(self):
        return self.key

    @property
    def family(self):
        return self.law


def cases(split):
    if split not in ("train", "validation", "val", "test"):
        raise ValueError(f"unknown split {split}")
    if split == "val":
        split = "validation"
    rows = []
    def add(law, cohort, idx, *, wording=None, deep=False, previous=""):
        key = f"{split}.{cohort}.{law}.{idx:02d}"
        seed = int.from_bytes(sha256(key.encode()).digest()[:6], "big")
        prompt = wording or REQUESTS[law][idx % len(REQUESTS[law])]
        if previous:
            prompt = "Change the installed rule. " + prompt
        rows.append(Case(key, prompt, law, cohort, seed, deep, previous))
    if split != "test":
        for law in LAWS:
            for i in range(24 if split == "train" else 4):
                previous = ("type" if law == "project" else "project") if i % 4 == 3 else ""
                add(law, "support", i, previous=previous)
    else:
        for law in LAWS:
            add(law, "familiar", 0)
            add(law, "unseen_layout", 1, deep=True)
            for i, wording in enumerate(WORDING[law]):
                add(law, "independent_wording", i, wording=wording)
        for law in ("nested_project_date", "group_rename"):
            for i in range(4):
                add(law, "composition", i, deep=bool(i % 2))
        for i in range(8):
            add("duplicates", "unfamiliar", i, deep=bool(i % 2), wording=(REQUESTS["duplicates"] + WORDING["duplicates"])[i % 4])
        for law, previous in (("project", "type"), ("type", "project")):
            for i in range(2):
                add(law, "modification", i, previous=previous, deep=bool(i))
    return rows


def layout(case):
    """Six starting files and four ordered arrivals. Immutable names distinguish identical payloads."""
    rng = random.Random(case.seed)
    tag = f"{case.seed:012x}"
    if case.deep:
        parents = [f"/mount-{tag}/shelf-{i % 2}/tray-{i}/inbox" for i in range(4)]
    else:
        parents = [f"/inbox-{tag}-{i}" for i in range(3)]
    groups = [f"series-{tag}-{c}" for c in "abcd"]
    projects = rng.sample(["Atlas", "Reed", "Ion", "Wren", "Hearth", "Oak", "Moss", "Amber"], 3)
    dates = [f"20{rng.randrange(25, 39)}-{rng.randrange(1,13):02}-{rng.randrange(1,29):02}" for _ in range(3)]
    kinds = rng.sample(["memo", "drawing", "table", "note", "photo", "draft"], 3)
    # Ordering a first copy before a later identical copy, and a newer revision after the initial snapshot,
    # makes both comparisons observable. Vary the winning versions independently of insertion order.
    entries = [(0,2,0), (1,1,1), (0,1,2), (2,1,0), (1,2,4), (3,1,5), (0,3,1), (2,2,7), (1,3,2), (3,2,9)]
    payloads = [rng.randbytes(9 + j) for j in range(len(entries))]
    files = []
    for i, (g, rev, data) in enumerate(entries):
        kind = rng.choice(kinds)
        name = f"{rng.choice(['folio','wire','card','page'])}-{tag}-{i}.{rng.choice(['dat','txt','bin'])}"
        files.append(dict(name=name, content=payloads[data], parent=rng.choice(parents),
                          project=projects[g % 3], date=rng.choice(dates), type=kind, group=groups[g], version=rev))
    # Future arrivals use preexisting directories even when one input branch was unoccupied.
    for i in range(6,10):
        files[i]["parent"] = files[(i-6) % 6]["parent"]
    return files[:6], files[6:]


def library_handles(case):
    slots = [1,2,3,4]
    random.Random(case.seed ^ 43907).shuffle(slots)
    return dict(zip((1,2,3,4), slots))


def demo_pair():
    first = Case("demo.project", "Group incoming and existing files by project.", "project", "demo", 9843818567, True)
    second = Case("demo.change", "Change the installed rule. File documents under their type at the root.", "type", "demo", first.seed, True, "project")
    return first, second
