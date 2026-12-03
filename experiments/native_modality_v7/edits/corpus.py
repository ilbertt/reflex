"""Offline edit requests, unrelated old-state pairs and oracle addresses."""
from dataclasses import replace
import random

from experiments.native_modality_v7.learning.corpus import Law, teacher

ROLES = ("preferred", "batch", "deadline")
IDS = (2, 8, 11)
NAMES = ("", "interactive", "image", "indexing")
SUPPORTED = (
    ("make {v} the preferred class", "give {v} work the highest priority", "favor the {v} queue"),
    ("set the batching age to {v}", "batch the waiting work for {v}", "use {v} as the batch interval"),
    ("set the maximum delay to {v}", "use a deadline of {v}", "cap the waiting time at {v}"),
)
INDEPENDENT = (
    ("put {v} requests at the front of the line", "let the {v} class go first", "give {v} jobs precedence"),
    ("coalesce the queue for {v}", "gather queued work over {v}", "group low priority arrivals for {v}"),
    ("release anything still queued after {v}", "nobody should be kept waiting past {v}",
     "lift all deferrals once {v} have elapsed"),
)


def records(train):
    rows = []
    rng = random.Random(907 if train else 908)
    for mask in range(1,8):
        for i in range(36 if train else 6):
            held = not train and i >= 3
            form = INDEPENDENT if held else SUPPORTED
            values = (rng.randint(1,3), rng.choice((10,20,30) if train else (13,19,29)),
                      rng.choice((40,60,80,100) if train else (47,73,97)))
            roles = [r for r in range(3) if mask & 1<<r]
            rng.shuffle(roles)
            phrases = []
            for role in roles:
                v = values[role]
                if not role:
                    label = NAMES[v]
                elif (i + role) % 4 == 0:
                    label = f"{v/1000:g} seconds"
                else:
                    label = f"{v} ms"
                phrases.append(rng.choice(form[role]).format(v=label))
            prompt = (("Please ", "Now ", "For this revision, ")[i%3] +
                      (" and " if i%2 else "; then ").join(phrases) +
                      (".", ". Keep everything else as it is.", ". Leave the other settings alone.")[i%3])
            rows.append(dict(id=f"{mask}-{i}", mask=mask, values=values, prompt=prompt,
                             wording="independent" if held else "supported"))
    return rows


def priors(row):
    mask, index = map(int,row["id"].split("-"))
    return (Law(1+(index%3), 5, 6+index, 12, 72, 4),
            Law(1+((index+1)%3), 6, 9+mask, 24, 84, 7))


def wanted(row, law):
    return replace(law, **{r:row["values"][i] for i,r in enumerate(ROLES) if row["mask"] & 1<<i})


def install_packets(law, shuffle_seed=None):
    """Synthesize an initial fixture and remap every SSA edge after legal node reordering."""
    packets = teacher(law,0)
    if shuffle_seed is None:
        return packets, IDS
    nodes = [p[1:] for p in packets if p[0]==2]
    rng = random.Random(shuffle_seed)
    order = []
    mapping = {}
    while len(order)<len(nodes):
        options = [i for i,n in enumerate(nodes,1) if i not in mapping
                   and (n[0]<=2 or all(arg in mapping for arg in n[1:]))]
        chosen = rng.choice(options)
        mapping[chosen] = len(order)+1
        order.append(chosen)
    new = [[1,0]]
    for old in order:
        op,*args = nodes[old-1]
        new.append([2,op,*(args if op<=2 else (mapping[a] for a in args))])
    for p in packets[len(nodes)+1:]:
        new.append([3,*(mapping[a] for a in p[1:])] if p[0]==3 else p)
    return new,tuple(mapping[r] for r in IDS)
