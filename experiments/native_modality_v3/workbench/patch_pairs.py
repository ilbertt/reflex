"""Frozen offline workbench edit pairs drawn exclusively from the primary training partition."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workbench import paths
from native_path import wire

PAIR_SEED=42
UPDATES=200
HELD=(
    ("wb.calculator.product.0","wb.calculator.sum.0"),
    ("wb.calculator.product.2","wb.calculator.sum.2"),
    ("wb.calculator.difference.0","wb.calculator.union.0"),
    ("wb.calculator.difference.2","wb.calculator.union.2"),
    ("wb.drawing.toggle.0","wb.drawing.paint.0"),
    ("wb.drawing.toggle.1","wb.drawing.paint.1"),
    ("wb.files.rename.1","wb.files.rename.3"),
    ("wb.files.rename.3","wb.files.rename.1"),
)
FORMULA={"sum":"A plus B","product":"A times B","difference":"A minus B","union":"the bitwise OR of A and B"}
BRUSH={"paint":"replace the pointed pixel with ink A","toggle":"toggle the ink A bits in the pointed pixel",
       "highlight":"add the ink A bits to the pointed pixel using OR"}


def layout(r):
    s=r["oracle"]
    if s["category"]=="calculator":return "calculator",s["dst"],s["x"]
    if s["category"]=="drawing":return "drawing",s["mask"]
    if s["category"]=="files":return "files",s["base"],s["n"]
    raise ValueError("unrecognized category")


def protected(a,b):
    s,t=a["oracle"],b["oracle"]
    methods=frozenset((s["law"],t["law"]))
    if s["category"]=="calculator":
        return methods in ({"product","sum"},{"difference","union"})
    if s["category"]=="drawing":return methods=={"toggle","paint"}
    return s["category"]=="files" and s["n"]==4


def instruction(b):
    s=b["oracle"]
    if s["category"]=="calculator":
        return f"Change the running calculator formula to {FORMULA[s['law']]}. Keep its result word and display position."
    if s["category"]=="drawing":
        return f"Change the brush to {BRUSH[s['law']]}. Keep the existing button, pointer and canvas."
    key={1:"Left",2:"Right"}[s["mask"]]
    return f"Use {key} as the rename key for this file manager. Keep its directory, current contents and other controls."


def build(corpus):
    rows={}
    with Path(corpus).open() as source:
        for record in map(json.loads,source):
            if record["split"]=="train" and record["id"].startswith("wb."):
                if record["id"] in rows:raise ValueError("duplicate training ID")
                rows[record["id"]]=record
    if len(rows)!=45:raise ValueError("primary workbench training split differs from the frozen design")
    blocks={k:wire.split_blocks(wire.from_symbols(row["native"])) for k,row in rows.items()}
    train=[]
    tests={}
    for i,src in sorted(rows.items()):
        for j,dst in sorted(rows.items()):
            if i==j or layout(src)!=layout(dst):continue
            if blocks[i].keys()!=blocks[j].keys():continue
            changed=[h for h in blocks[i] if blocks[i][h]!=blocks[j][h]]
            if len(changed)!=1:continue
            handle,=changed
            old=blocks[i][handle]
            pair=dict(source=i,target=j,handle=handle,prompt=instruction(dst),
                      observed=list(struct.unpack("<"+"H"*(len(old)//2),old)))
            if protected(src,dst):
                if (i,j) in HELD:tests[(i,j)]=pair
            else:
                train.append(pair)
    if set(tests)!=set(HELD):raise ValueError("frozen test pairs are incompatible")
    ordered=[tests[key] for key in HELD]
    payload=json.dumps({"train":train,"test":ordered},separators=(",",":"),sort_keys=True).encode()
    report=dict(pair_sha256=hashlib.sha256(payload).hexdigest(),
                training_pairs=len(train),test_pairs=len(ordered),
                training_by_category=dict(Counter(rows[p["target"]]["oracle"]["category"] for p in train)),
                test_ids=[{k:p[k] for k in ("source","target","handle","prompt")} for p in ordered],
                training_ids=[[p["source"],p["target"],p["handle"]] for p in train])
    return rows,train,ordered,report
