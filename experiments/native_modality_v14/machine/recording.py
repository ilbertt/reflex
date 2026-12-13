"""Render the brief human terminal from the actual two-boot UART logs."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from .console import display

def render(source, dest):
    data=json.loads(source.read_text())
    assert data["completed"] and len(data["boots"])==2
    with dest.open("w") as stream:
        header=dict(version=2,width=118,height=38,title="Reflex v14 — "+source.stem,
                    env=dict(TERM="xterm-256color"))
        print(json.dumps(header),file=stream)
        offset=0
        for boot in data["boots"]:
            for event in boot["trace"]:
                line=event["line"]
                time=offset+event["ns"]/1e9
                if event["direction"]=="human":
                    if line.startswith("/block "):continue
                    formatted="reflex> "+line+"\r\n"
                else:
                    if line.startswith("BLOCK "):continue
                    out=io.StringIO()
                    with redirect_stdout(out):display([line])
                    formatted=out.getvalue().replace("\n","\r\n")
                if formatted:print(json.dumps([round(time,6),"o",formatted]),file=stream)
            offset=time+0.5

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    render(a.source,a.out)
