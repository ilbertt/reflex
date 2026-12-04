"""Render a verified UART transcript as an asciicast v2 recording with original event timings."""
import argparse
import json
from pathlib import Path


def write(source,dest):
    evidence=json.loads(source.read_text())
    assert evidence["completed"] and evidence["reuse"]
    header={"version":2,"width":110,"height":34,"title":"Reflex v11 standalone UART",
            "env":{"SHELL":"Reflex UART","TERM":"xterm-256color"}}
    with dest.open("w") as out:
        print(json.dumps(header),file=out)
        for event in evidence["transcript"]:
            line=event["line"]
            if event["direction"]=="human":
                line="> "+line
            print(json.dumps([round(event["ns"]/1e9,6),"o",line+"\r\n"]),file=out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transcript",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    args=p.parse_args();write(args.transcript,args.out)
