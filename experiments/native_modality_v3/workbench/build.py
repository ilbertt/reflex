"""Generate verified application training examples; no reference is used by live creation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
try:
    from . import paths
    from .bench import verify
    from .designs import designs
except ImportError:
    import paths
    from bench import verify
    from designs import designs
from native_path import link, wire
from convert import convert
from reference import assemble


def build():
    rows=[]
    for row in designs():
        native=wire.symbols(convert(row["assembly"]))
        code,upstream=link(native),assemble(row["assembly"])
        for blob in (code,upstream):
            check=verify(row,blob)
            if not check["functional_pass"]:raise ValueError((row["id"],check))
        if verify(row,bytes.fromhex("31c0cd80"))["functional_pass"]:
            raise ValueError("blank program passed "+row["id"])
        rows.append(dict(row,native=native,code_hex=code.hex(),upstream_code_hex=upstream.hex(),
                         source_sha256=hashlib.sha256(row["assembly"].encode()).hexdigest(),
                         code_sha256=hashlib.sha256(code).hexdigest()))
    if len({r["code_sha256"] for r in rows})!=len(rows):raise ValueError("duplicate program")
    for group in {r["template_group"] for r in rows}:
        if len({r["split"] for r in rows if r["template_group"]==group})!=1:raise ValueError(group)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows=build()
    data="".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
    args.out.write_bytes(data)
    print(json.dumps(dict(programs=len(rows),splits=Counter(r["split"] for r in rows),
                          sha256=hashlib.sha256(data).hexdigest())))
