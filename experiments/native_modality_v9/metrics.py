"""Recompute the compact report from the restored evidence and CPU/guest observations."""
import argparse
import gzip
import json
from pathlib import Path


def read(path):
    blob=path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix==".gz" else blob)


def run(d):
    fits=read(d/"learn/summary.json")
    primary={}
    for name in (f"{arm}-{s}" for arm in ("closed","pointer","lora") for s in (42,91,137)):
        rows=read(d/f"learn/{name}/held.json.gz")
        primary[name]={mode:sum(r[mode]["exact"] for r in rows) for mode in ("one_shot","interactive")}
        assert all(primary[name][m]==fits["fits"][name][m]["exact"] for m in primary[name])
    guest={}
    for name in ("guest","grammar"):
        raw=read(d/name/"guest-held.json.gz");stats=read(d/name/"guest-summary.json")
        for idx,key in ((0,"one_shot"),(-1,"interactive")):
            assert sum(r["passes"][idx]["score"]["exact"] for r in raw)==stats[key]["exact"]
        guest[name]=stats
    demo=read(d/"live/standalone.json")
    pred=read(d/"predicates/summary.json")
    protection=read(d/"guest/protection.json")
    cmp=read(d/"learn/comparisons.json")
    return dict(pretrained={name:read(d/f"screen/screen-{name}.json")["stats"] for name in ("tiny","smol","qwen")},
                primary=primary,selected=fits["selected"],q8_deployed=read(d/"learn/native-summary.json"),
                functional_guest=guest,baseline_comparisons=cmp,quant_screen=read(d/"infer/quant-screen.json")["stats"],
                numerical_fidelity=read(d/"infer/numerical-summary.json"),guest_fidelity=read(d/"infer/guest-lm-summary.json"),
                tokenizer=read(d/"infer/tokenization.json"),timing=read(d/"guest/timing.json")["summary"],
                memory=demo["memory"],live=dict(retained_pending=demo["pending_released_under_edit"],pending_age_ms=demo["observed_pending_age_after_inference_ms"],
                boot_ms=demo["boot_ms"],autonomous_callbacks=sum(r["callback"] is not None for r in demo["cases"])),
                predicate=pred,predicate_interventions=read(d/"predicates/interventions.json")["summary"],
                cpl3=dict(block=protection["block"],transactions=protection["transactions"],protection=protection["protection"]),
                firmware={k:v for k,v in read(d/"firmware/firmware.json").items() if k not in ("argv","transcript")},
                model_bytes=read(d/"infer/layout.json")["size_bytes"],infrastructure=read(Path(__file__).parent/"results/infrastructure.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    m=run(a.data)
    if a.check:assert m==read(a.out);print("Verified archived v9 engineering and behavioral metrics.")
    else:a.out.write_text(json.dumps(m,indent=2,sort_keys=True,allow_nan=False)+"\n")
