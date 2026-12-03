"""Diagnose per-OS accounting from a single owned, paused worker; no process identifiers in receipt."""
import argparse
import json
import os
from pathlib import Path
import time

from . import worker as w
from .worker_verify import independent_ps, receipt


def counters(pid):
    d=dict(current_probe=w._live(pid),ps=independent_ps(pid))
    base=Path(f"/proc/{pid}")
    data=(base/"stat").read_text().rsplit(")",1)[1].split()
    d["stat_rss_bytes"]=int(data[21])*os.sysconf("SC_PAGE_SIZE")
    d["statm_rss_bytes"]=int((base/"statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
    for line in (base/"status").read_text().splitlines():
        key,_,value=line.partition(":")
        if key in ("VmRSS","VmHWM","RssAnon","RssFile","RssShmem"):
            d[key+"_bytes"]=int(value.split()[0])*1024
        if key in ("Uid","CapEff","NoNewPrivs","Seccomp"):
            d[key]=value.strip()
    try:
        for line in (base/"smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"):
                d["smaps_rollup_rss_bytes"]=int(line.split()[1])*1024
    except (OSError,ValueError) as err:
        d["smaps_rollup_error"]=type(err).__name__
    try:d["schedstat_cpu_ns"]=int((base/"schedstat").read_text().split()[0])
    except OSError as err:d["schedstat_error"]=type(err).__name__
    return d


def probe():
    with w.WorkerSupervisor() as supervisor:
        h=supervisor.start(((w.FNV64,224),),bytes(1<<20),w.Limits(cpu_ms=3000,wall_ms=10000,memory_bytes=512<<20))
        while True:
            running=supervisor.poll(h)
            if running.state!=w.RUNNING:raise AssertionError(running)
            if running.cpu_ns>=25_000_000:break
            time.sleep(.002)
        stopped=supervisor.pause(h)
        data=counters(supervisor._lookup(h).child.pid)
        data["at_pause"]=receipt(stopped)
        supervisor.resume(h)
        data["terminal"]=receipt(supervisor.wait(h))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--torch-parent",action="store_true");a=p.parse_args()
    if a.torch_parent:
        import torch
        torch.zeros(1)
    d=probe()
    s=json.dumps(d,indent=2,sort_keys=True)+"\n"
    if a.out:a.out.write_text(s)
    print(s)
