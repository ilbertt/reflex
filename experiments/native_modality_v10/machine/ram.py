"""Measure direct vs UEFI READY and page inspection across a fixed RAM grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from .firmware_verify import verify as firmware_verify
from .transport import Terminal


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def run(image,medium,firmware):
    before=os.environ.get("REFLEX_V10_RAM")
    rows=[]
    try:
        for route,sizes in (("direct",(512,768,1024,2048)),("uefi",(512,768,1024,1280,1536,1792,2048))):
            for mib in sizes:
                os.environ["REFLEX_V10_RAM"]=f"{mib}M"
                record=dict(route=route,mib=mib,timeout_s=25)
                try:
                    if route=="direct":
                        with Terminal(image,timeout=25) as t:
                            lines=t.request("/inspect")
                            record.update(boot_ms=t.boot_ns/1e6,inspection=lines,ready=lines[-1].startswith("DONE 0 "))
                    else:
                        f=firmware_verify(medium,firmware,None,0,0,boot_timeout=25)
                        record.update(boot_ms=f["boot_ms"],inspection=f["transcript"][-1]["text"],ready=True)
                except (TimeoutError,EOFError) as err:
                    record.update(ready=False,error=str(err))
                rows.append(record)
                print(route,mib,record["ready"],record.get("boot_ms"),flush=True)
    finally:
        if before is None:os.environ.pop("REFLEX_V10_RAM",None)
        else:os.environ["REFLEX_V10_RAM"]=before
    return dict(image_sha256=sha(image),medium_sha256=sha(medium),qemu_emulation=True,runs=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("image","medium","firmware-dir","out"):p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args()
    evidence=run(a.image,a.medium,a.firmware_dir)
    a.out.write_text(json.dumps(evidence,sort_keys=True,indent=2)+"\n")
