"""Combine independently measured guest checks without embedding their full UART transcripts."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(folder):
    def load(name):return json.loads((folder/(name+".json")).read_text())
    layouts=load("layouts");fixture=load("fixture");protection=load("protection");latency=load("latency")
    path=load("numerical-path");review=load("sealed-review")
    hashes={}
    for name in ["reflex-v11-uefi.img","reflex-v11-uefi.img.zst"]:
        f=folder/name
        with f.open("rb") as stream:sha=hashlib.file_digest(stream,"sha256").hexdigest()
        hashes[name]={"sha256":sha,"bytes":f.stat().st_size}
    def compact(d):return {k:v for k,v in d.items() if k not in ("transcript","raw_ticks_and_host_us")}
    demos={}
    for source in ["sealed-direct","sealed-firmware","sealed-review"]:
        d=load(source)
        demos[source]={"passed":d["completed"],"boot_ms":d["boot_ns"]/1e6,
                       "through_last_receipt_s":d["transcript"][-1]["ns"]/1e9,"steps":d["steps"],
                       "hash":d["image_sha256"],"script":d["script_sha256"],"reuse":d["reuse"]}
    def token(line):return [e["line"] for e in protection["transcript"] if e["line"].startswith(line+" ")][0]
    return {"builds":{k:{kk:vv for kk,vv in v.items() if kk!="sections"} for k,v in layouts.items()},
            "media":hashes,"fixed_input_demonstrations":demos,"protection":token("WORKSPACE_PROTECTION"),
            "workspace_assertions":token("WORKSPACE_CHECK"),"pages":token("PAGES"),"session_reservations":token("V11_STORAGE"),
            "fixture_checks":len(fixture["checks"]),"fixture_checks_passed":all(fixture["checks"].values()),
            "latency":compact(latency),"ram":[{k:v for k,v in a.items() if k!="last_uart_lines"} for a in load("ram")],
            "personalization":{arm:compact(load("personalization-"+arm)) for arm in ["difference","product"]},
            "numerical_path":path,"physical_hardware_tested":False}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(summarize(a.folder),indent=2,sort_keys=True)+"\n")
