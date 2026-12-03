"""Fresh natural-language requests copied from the v5 brief, using frozen scoring conventions."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path

from . import suite
from .stress import counts, shifted
from .suite_oracle import verify
from .event_abi import A


LITERAL = [
    "Whenever a new image arrives, generate a thumbnail. If the machine is busy, postpone the operation. Save the thumbnail alongside the original.",
    "Prioritize interactive work over background processing. Run background jobs when sufficient resources become available.",
    "Keep recent document versions accessible, archive older versions, and perform expensive maintenance only when the machine is idle.",
]
MEMORY={"flat","typed","progressive"}


def literal_cases():
    return [replace(c,prompt=p) for c,p in zip(suite.cases("demo")[:3],LITERAL,strict=True)]


def read(path):
    with gzip.open(path,"rt") as f:return json.load(f)


def save(path,data):
    if path.exists():raise FileExistsError(path)
    with path.open("xb") as file,gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as compressed:
        compressed.write(json.dumps(data,separators=(",",":"),allow_nan=False).encode())


def run(model_dir,out,device):
    from .model_net import Policy
    from .model_run import guard, learned_bank, generate
    import torch
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    for folder in sorted(model_dir.iterdir()):
        if not (folder/"adapter.safetensors").exists():continue
        output=out/(folder.name+".json.gz")
        m,cfg=Policy.load(folder/"adapter.safetensors",device);arm=cfg["arm"]
        with guard(arm):
            bank=learned_bank(m,arm)[0] if arm in MEMORY else {}
            rows=[]
            for c in literal_cases():
                env=suite.setup(c,bank if arm in MEMORY else None)
                g=generate(m,c.prompt,env,arm)
                rows.append(dict(case=c.key,prompt=c.prompt,generation=g,primary=verify(c,env),stress=verify(c,env,fixture=shifted(c))))
        save(output,dict(config=cfg,bank=bank,rows=rows))
        print(folder.name,len(rows),flush=True)


def check(model_dir,output):
    from .device import World
    result={}
    for path in sorted(output.glob("*.json.gz")):
        name=path.name.removesuffix(".json.gz")
        record=read(path); cfg=record["config"];arm=cfg["arm"]
        original=read(model_dir/name/"records.json.gz")
        if arm in MEMORY and original["bank"]!=record["bank"]:
            raise ValueError(f"{name}: fresh helper export differs")
        for c,row in zip(literal_cases(),record["rows"],strict=True):
            assert (c.key,c.prompt)==(row["case"],row["prompt"])
            env=suite.setup(c,record["bank"] if arm in MEMORY else None)
            gen=row["generation"]
            assert all(type(v) is int for p in gen["packets"] for v in p)
            assert all(list(env.step(p))==rc for p,rc in zip(gen["packets"],gen["receipts"],strict=True))
            if arm!="assembly":assert not gen["parsed_lines"] and "tokens" not in gen
            assert verify(c,env)==row["primary"]
            assert verify(c,env,fixture=shifted(c))==row["stress"]
        result[name]={k:counts([r[k] for r in record["rows"]]) for k in ("primary","stress")}
        result[name]["passed"]=[r["case"] for r in record["rows"] if r["primary"]["success"]]
    if not result:raise ValueError("no literal request records")
    expected={f.name for f in model_dir.iterdir() if (f/"adapter.safetensors").is_file()}
    if expected!=set(result):raise ValueError("incomplete literal-request adapter coverage")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cuda")
    p.add_argument("--replay",action="store_true");p.add_argument("--metrics",type=Path)
    a=p.parse_args()
    if not a.replay:run(a.models,a.out,a.device)
    d=check(a.models,a.out)
    if a.metrics:a.metrics.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    print("verified fresh literal requests and shifted-event replays for",len(d),"fitted controllers")
