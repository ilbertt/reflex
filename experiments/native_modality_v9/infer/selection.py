"""Recompute the preregistered backbone selection from the raw order-reversed choices."""
import argparse
import json
from pathlib import Path


def select(root):
    scores={}
    for label in ("tiny","smol","qwen"):
        document=json.loads((root/f"screen-{label}.json").read_bytes())
        rows=document["rows"]
        assert len(rows)==16 and all(r["correct"]==(r["correct_choice"]==r["predicted"]) for r in rows)
        for i in range(0,len(rows),2):
            assert rows[i]["name"]==rows[i+1]["name"] and [rows[i]["correct_choice"],rows[i+1]["correct_choice"]]==[0,1]
        scores[label]=dict(individual=sum(r["correct"] for r in rows),
                           both=sum(rows[i]["correct"] and rows[i+1]["correct"] for i in range(0,16,2)))
        assert scores[label]==document["stats"]
    s,q=scores["smol"],scores["qwen"]
    if max(s["both"],q["both"])<2 or (s["both"]>=2 and q["both"]-s["both"]<=2):
        picked="smol"
    else:
        picked=max(("smol","qwen"),key=lambda k:(scores[k]["both"],scores[k]["individual"],k=="smol"))
    return dict(selected=picked,qualified=scores[picked]["both"]>=2,scores=scores,
                selected_domains=[r["name"] for r,s in zip(*[iter(json.loads((root/f"screen-{picked}.json").read_text())["rows"])]*2)
                                  if r["correct"] and s["correct"]])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=select(a.root)
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(result)
