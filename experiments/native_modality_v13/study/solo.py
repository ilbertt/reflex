"""Measure concurrent QEMU process count during a serial wall-budget run."""
import argparse
import json
import os
import signal
from pathlib import Path
import shutil
import subprocess
import time

def count():
    names=subprocess.check_output(["ps","-axo","comm="],text=True).splitlines()
    return sum(Path(s.strip()).name.startswith("qemu-system-x86") for s in names)

def monitor(args,output,clock_check=False):
    if args and args[0]=="--":args=args[1:]
    if not args:raise ValueError("No experiment command")
    before=count()
    if before:raise RuntimeError(f"Existing QEMU processes: {before}")
    start=time.monotonic();counts=[];samples=[];reason=None
    cmd=(["caffeinate","-i"] if shutil.which("caffeinate") else [])+args
    proc=subprocess.Popen(cmd,start_new_session=True)
    try:
        while proc.poll() is None:
            now,real=time.monotonic(),time.time()
            n=count();counts.append([round(now-start,1),n])
            if clock_check:
                samples.append([real,now,n])
                if len(samples)>1:
                    r0,m0,_=samples[-2]
                    if n>1 or now-m0>120 or abs((real-r0)-(now-m0))>5:
                        reason="overlap or clock discontinuity"
                        os.killpg(proc.pid,signal.SIGTERM)
                        break
            time.sleep(2)
    finally:
        if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
        code=proc.wait()
        summary=dict(before=before,after=count(),max_qemu=max((n for _,n in counts),default=0),
                     samples=len(counts),over_one=[t for t,n in counts if n>1],
                     elapsed_s=time.monotonic()-start,exit=code)
        if clock_check:summary.update(clock_samples=samples,invalid_reason=reason)
        output.write_text(json.dumps(summary,indent=2)+"\n")
        print({k:v for k,v in summary.items() if k!="clock_samples"})
    if code:raise RuntimeError(f"Wall run exited {code}")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--clock-check",action="store_true");p.add_argument("command",nargs=argparse.REMAINDER);a=p.parse_args();monitor(a.command,a.out,a.clock_check)
