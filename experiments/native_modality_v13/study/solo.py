"""Measure concurrent QEMU process count during a serial wall-budget run."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

def count():
    names=subprocess.check_output(["ps","-axo","comm="],text=True).splitlines()
    return sum(Path(s.strip()).name.startswith("qemu-system-x86") for s in names)

def monitor(args,output):
    if args and args[0]=="--":args=args[1:]
    if not args:raise ValueError("No experiment command")
    before=count()
    if before:raise RuntimeError(f"Existing QEMU processes: {before}")
    start=time.monotonic();counts=[]
    cmd=(["caffeinate","-i"] if shutil.which("caffeinate") else [])+args
    proc=subprocess.Popen(cmd)
    try:
        while proc.poll() is None:
            counts.append([round(time.monotonic()-start,1),count()])
            time.sleep(2)
    finally:
        if proc.poll() is None:proc.terminate()
        code=proc.wait()
        summary=dict(before=before,after=count(),max_qemu=max((n for _,n in counts),default=0),
                     samples=len(counts),over_one=[t for t,n in counts if n>1],
                     elapsed_s=time.monotonic()-start,exit=code)
        output.write_text(json.dumps(summary,indent=2)+"\n")
        print(summary)
    if code:raise RuntimeError(f"Wall run exited {code}")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("command",nargs=argparse.REMAINDER);a=p.parse_args();monitor(a.command,a.out)
