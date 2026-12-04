"""Measure ELF sections and independently verify that both load layouts carry identical model bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def inspect(path):
    with path.open("rb") as f:
        header=f.read(52)
        if header[:6]!=b"\x7fELF\x01\x01":
            raise ValueError("expected little-endian Multiboot transport ELF32")
        entry=struct.unpack_from("<I",header,24)[0]
        offset=struct.unpack_from("<I",header,32)[0]
        size,count,names_index=struct.unpack_from("<HHH",header,46)
        if size!=40 or not 0<names_index<count<128:
            raise ValueError("unexpected section table")
        f.seek(offset)
        table=[struct.unpack("<10I",f.read(40)) for _ in range(count)]
        f.seek(table[names_index][4])
        names=f.read(table[names_index][5])
        sections={}
        weight_hash=None
        for e in table:
            name=names[e[0]:].split(b"\0",1)[0].decode("ascii")
            if e[2]&2:
                sections[name]=dict(address=e[3],bytes=e[5],file_bytes=0 if e[1]==8 else e[5])
            if name==".weights":
                h=hashlib.sha256();f.seek(e[4]);left=e[5]
                while left:
                    block=f.read(min(1048576,left))
                    if not block:raise EOFError(name)
                    left-=len(block);h.update(block)
                weight_hash=h.hexdigest()
        f.seek(0)
        file_hash=hashlib.file_digest(f,"sha256").hexdigest()
    assert weight_hash and sections[".text"]["address"] <= entry < sections[".text"]["address"]+sections[".text"]["bytes"]
    low=min(s["address"] for s in sections.values())
    high=max(s["address"]+s["bytes"] for s in sections.values())
    span=((high+4095)//4096)*4096-low
    return dict(elf_bytes=path.stat().st_size,elf_sha256=file_hash,entry=entry,
                load_base=low,linked_span_bytes=high-low,mapped_page_span_bytes=span,weights_sha256=weight_hash,
                fixed_text_bytes=sections[".text"]["bytes"],weight_bytes=sections[".weights"]["bytes"],
                model_scratch_bytes=sections[".scratch"]["bytes"],sections=sections)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--firmware-image",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    report=dict(direct=inspect(a.image))
    if a.firmware_image:
        report["firmware"]=inspect(a.firmware_image)
        assert report["direct"]["weights_sha256"]==report["firmware"]["weights_sha256"]
    a.out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    for mode,d in report.items():print(mode,d["elf_bytes"],d["weight_bytes"],d["weights_sha256"],d["linked_span_bytes"])
