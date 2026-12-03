"""Comparable-capability, equivalence-group, compound and precision decompositions."""
import argparse
from pathlib import Path
from .dataset import load_json,write_json
from .corpus import PREFERRED,BATCH,DEADLINE,SET
from .study import check_write


def report(out, replay):
    cases=load_json(out/"test-source.json.gz")
    common={r["id"] for r in cases if r["active"]==31 and len(r["target"])==1 and
            r["target"][0][0]==SET and r["target"][0][1] in (PREFERRED,BATCH,DEADLINE) and
            len(r["target"][0])==3 and r.get("intent")!="observed-choice"}
    panels=dict(all={r["id"] for r in cases},common=common,
                blank_compound={r["id"] for r in cases if r["composition"]},
                ambiguous={r["id"] for r in cases if r["ambiguous"]},
                bound_event={r["id"] for r in cases if any(a[0]==3 for a in r["target"])})
    groups={r["id"]:r["group"] for r in cases}
    authors={r["id"]:r["author"] for r in cases}
    fits={}
    def tabulate(label,vals):
        result={}
        for panel,ids in panels.items():
            by_group={}
            for i in ids:by_group.setdefault(groups[i],[]).append(vals[i])
            result[panel]=dict(n=len(ids),exact=sum(vals[i] for i in ids),matched_groups=sum(all(g) for g in by_group.values()),
                               groups=len(by_group),external_exact=sum(vals[i] for i in ids if authors[i]=="kimi"),
                               external_n=sum(authors[i]=="kimi" for i in ids))
        fits[label]=result
    for path in sorted(out.glob("*/held.json.gz")):
        stuff=load_json(path)
        for stage in ("one_shot","interactive"):
            tabulate(path.parent.name+"/"+stage,{r["id"]:r[stage]["exact"] for r in stuff})
    for key in ("raw","legal"):
        rows=load_json(out/f"native-{key}.json.gz")
        for stage in ("one_shot","interactive"):
            tabulate(f"exact-kernel/{key}/{stage}",{r["id"]:r[stage]["exact"] for r in rows})
    for name,rows in load_json(out/"v8-baseline.json.gz").items():
        tabulate("v8/"+name,{r["id"]:r["exact"] for r in rows})
    rows=load_json(out/"text-baseline.json.gz")
    tabulate("text-Qwen",{r["id"]:r["verdict"]["exact"] for r in rows})
    floating=load_json(out/"float-held.json.gz")
    native=load_json(out/"native-raw.json.gz")
    pairs=list(zip(floating,native,strict=True))
    assert all(x["id"]==y["id"] for x,y in pairs)
    precision=dict(same_stream=sum(x["first"]==y["first"] for x,y in pairs))
    for mode in ("one_shot","interactive"):
        precision[mode]=dict(float=sum(x[mode]["exact"] for x,y in pairs),native=sum(y[mode]["exact"] for x,y in pairs),
             lost=sum(x[mode]["exact"] and not y[mode]["exact"] for x,y in pairs),
             gained=sum(y[mode]["exact"] and not x[mode]["exact"] for x,y in pairs))
    data=dict(common_ids=sorted(common),fits=fits,precision=precision)
    check_write(out/"comparisons.json",data,replay)
    for k in ("v8/compact","v8/tiny","text-Qwen","exact-kernel/raw/one_shot",
              "exact-kernel/raw/interactive","exact-kernel/legal/one_shot","exact-kernel/legal/interactive"):
        print(k,{p:(v["exact"],v["n"]) for p,v in fits[k].items()})
    print("precision",precision)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--replay",action="store_true")
    a=p.parse_args();report(a.out,a.replay)
