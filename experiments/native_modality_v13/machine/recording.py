"""Encode original UART inputs and receipts as an asciicast v2 recording."""
import argparse
import json
from pathlib import Path

def cast(data,out):
    raw=json.loads(data.read_text())
    assert raw["completed"]
    with out.open("w") as f:
        print(json.dumps(dict(version=2,width=132,height=40,title="Reflex 13 | persistent record workspace",env={"TERM":"xterm-256color"})),file=f)
        for e in raw["transcript"]:
            line=("> " if e["direction"]=="human" else "")+e["line"]+"\r\n"
            print(json.dumps([e["ns"]/1e9,"o",line],separators=(",",":")),file=f)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();cast(a.source,a.out)
