"""One real-worker functional and telemetry proof; no learned model is used in this baseline."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from . import worker as w

OFFSET = 14695981039346656037
PRIME = 1099511628211


def receipt(s):
    d=asdict(s)
    data=d.pop("output")
    d.update(output_len=len(data),output_sha256=hashlib.sha256(data).hexdigest())
    return d


def seconds(text):
    days, sep, body=text.rpartition("-")
    value=0.
    for field in body.split(":"):
        value=60*value+float(field)
    return 86400*(int(days) if sep else 0)+value


def independent_ps(pid):
    # The verifier alone sees the owned PID. No PID or ps interface is exposed to policy code.
    s=subprocess.check_output(["ps","-o","rss=","-o","time=","-o","state=","-p",str(pid)],
                              text=True,env={**os.environ,"LC_ALL":"C"}).split()
    if len(s)!=3:
        raise ValueError(f"unrecognized ps columns: {s}")
    return dict(rss_bytes=int(s[0])*1024,cpu_ns=round(seconds(s[1])*10**9),state=s[2])


def availability():
    out=dict(visible_logical_cpus=os.cpu_count(),os=platform.system(),machine=platform.machine())
    if sys.platform=="linux":
        out["affinity_cpu_count"]=len(os.sched_getaffinity(0))
        root=Path("/sys/fs/cgroup")
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                sub=line[3:].strip("/")
                candidates=[root/sub/"cpu.max",root/"cpu.max"] if ".." not in sub.split("/") else [root/"cpu.max"]
                for p in candidates:
                    if p.is_file():
                        quota,period=p.read_text().split()
                        out["visible_cgroup_quota_us"]=None if quota=="max" else int(quota)
                        out["visible_cgroup_period_us"]=int(period)
                        break
    return out


def prove():
    host=availability()
    with w.WorkerSupervisor(max_workers=1) as sup:
        thumb=sup.wait(sup.start(((w.SAMPLE,3,2,2),),b"abcdef"),timeout=6)
        assert thumb.state==w.SUCCEEDED and thumb.output==b"ac" and thumb.child_uid>0 and thumb.filter_enabled,thumb
        transformed=sup.wait(sup.start(((w.XOR,7),(w.AFFINE,3,2)),b"reflex"))
        assert transformed.output==bytes(((b^7)*3+2)&255 for b in b"reflex")
        payload=bytes(1<<20);rounds=224
        handle=sup.start(((w.FNV64,rounds),),payload,w.Limits(cpu_ms=3000,wall_ms=12000))
        while True:
            sample=sup.poll(handle)
            if sample.state!=w.RUNNING:raise AssertionError(("long worker ended early",sample))
            if sample.cpu_ns>=25_000_000:break
            time.sleep(.002)
        paused=sup.pause(handle)
        assert paused.state==w.PAUSED,paused
        probe=independent_ps(sup._lookup(handle).child.pid)
        time.sleep(.025)
        later=sup.poll(handle)
        # macOS ps prints CPU centiseconds, Linux ps prints whole seconds.
        rounding_ns=1_000_000_000 if sys.platform=="linux" else 10_000_000
        assert "T" in probe["state"] and abs(probe["cpu_ns"]-paused.cpu_ns)<=rounding_ns+5_000_000,(probe,paused)
        assert abs(probe["rss_bytes"]-paused.rss_bytes)<=max(256*1024,probe["rss_bytes"]//5),(probe,paused)
        assert later.cpu_ns-paused.cpu_ns<2_000_000,(later,paused)
        assert later.wall_ns-paused.wall_ns>=20_000_000
        sup.resume(handle)
        result=sup.wait(handle,timeout=12)
        expected=(OFFSET*pow(PRIME,len(payload)*rounds,1<<64))%(1<<64)
        assert result.state==w.SUCCEEDED and result.output==expected.to_bytes(8,"little"),result
        assert result.cpu_ns>sample.cpu_ns and result.peak_rss_bytes>0
        # The child self-report precedes its final write/exit. Kernel-accounted teardown and
        # IO can add time. Compare against wait4 with an explicit OS-accounting tolerance.
        discrepancy=abs(result.cpu_ns-result.child_cpu_ns)
        assert discrepancy<=max(15_000_000,result.cpu_ns//5),(result,discrepancy)
        assert abs(result.wait4_peak_rss_bytes-result.child_peak_rss_bytes)<=max(2<<20,result.peak_rss_bytes//4),result
        assert result.peak_rss_bytes>=paused.rss_bytes and result.child_image_peak_rss_bytes>=paused.rss_bytes
        if sys.platform=="linux":
            assert paused.rss_bytes==probe["rss_bytes"],(probe,paused)
        terminal={}
        def finished(name,program,limits,expected_state,expected_reason):
            final=sup.wait(sup.start(program,payload,limits),timeout=10)
            assert (final.state,final.reason,final.output)==(expected_state,expected_reason,b""),(name,final)
            terminal[name]=receipt(final)
        finished("bad_shape",((w.SAMPLE,3,3,1),),w.Limits(),w.FAILED,w.INVALID)
        finished("result_cap",((w.XOR,0),),w.Limits(output_bytes=10),w.LIMITED,w.OUTPUT)
        finished("instruction_fuel",((w.FNV64,300),),w.Limits(),w.LIMITED,w.FUEL)
        finished("cpu",((w.FNV64,224),),w.Limits(cpu_ms=8),w.LIMITED,w.CPU)
        h=sup.start(((w.FNV64,224),),payload,w.Limits(wall_ms=160))
        sup.pause(h);stopped=sup.wait(h,timeout=3)
        assert stopped.state==w.LIMITED and stopped.reason==w.WALL and not stopped.output,stopped
        terminal["paused_wall"]=receipt(stopped)
        h=sup.start(((w.FNV64,224),),payload);sup.pause(h);cancelled=sup.cancel(h)
        assert sup.cancel(h)==cancelled and cancelled.state==w.CANCELLED and not cancelled.output
        terminal["cancel"]=receipt(cancelled)
        # At minimum, the entire guest input is resident during this workload. OS accounting
        # may charge delayed RSS pages on Linux; do not silently relabel unsupported limits.
        h=sup.start(((w.FNV64,224),),payload,w.Limits(memory_bytes=1<<20))
        mem=sup.wait(h)
        assert mem.state==w.LIMITED and mem.reason==w.MEMORY and not mem.output,mem
        terminal["one_mib_memory_cap"]=receipt(mem)
        after=sup.wait(sup.start(((w.XOR,0),),b"stable"))
        assert after.output==b"stable" and after.state==w.SUCCEEDED
    return dict(host=host,compiler="fixed C interpreter, native host executable",max_workers=1,
                thumb=receipt(thumb),transform=receipt(transformed),hash=receipt(result),
                independently_expected_hash_hex=expected.to_bytes(8,"little").hex(),
                external_ps=probe,at_pause=receipt(paused),after_pause=receipt(later),
                final_cpu_discrepancy_ns=discrepancy,
                final_peak_discrepancy_bytes=abs(result.wait4_peak_rss_bytes-result.child_peak_rss_bytes),
                limits_and_failure=terminal,recovery=receipt(after))


def verify_receipt(d):
    """Check all published status, byte and telemetry relationships without reusing timings."""
    def checksum(data):
        return hashlib.sha256(data).hexdigest()
    def positive(row,data):
        assert (row["state"],row["reason"],row["output_len"],row["output_sha256"]) == (
            w.SUCCEEDED,w.OK,len(data),checksum(data))
        assert row["filter_enabled"] and row["child_uid"]>0
        assert row["wall_ns"]>0 and row["cpu_ns"]>0 and row["peak_rss_bytes"]>0
    positive(d["thumb"],b"ac")
    positive(d["transform"],bytes(((b^7)*3+2)&255 for b in b"reflex"))
    expected=(OFFSET*pow(PRIME,224*(1<<20),1<<64))%(1<<64)
    assert d["independently_expected_hash_hex"]==expected.to_bytes(8,"little").hex()
    result=d["hash"]
    positive(result,expected.to_bytes(8,"little"))
    positive(d["recovery"],b"stable")
    assert result["wait4_peak_rss_bytes"]>0 and result["child_image_peak_rss_bytes"]>0
    assert abs(result["cpu_ns"]-result["child_cpu_ns"])==d["final_cpu_discrepancy_ns"]
    assert abs(result["wait4_peak_rss_bytes"]-result["child_peak_rss_bytes"])==d["final_peak_discrepancy_bytes"]
    assert d["final_cpu_discrepancy_ns"]<=max(15_000_000,result["cpu_ns"]//5)
    assert d["final_peak_discrepancy_bytes"]<=max(2<<20,result["peak_rss_bytes"]//4)
    stopped,later,ps=d["at_pause"],d["after_pause"],d["external_ps"]
    assert stopped["state"]==later["state"]==w.PAUSED and "T" in ps["state"]
    assert later["wall_ns"]-stopped["wall_ns"]>=20_000_000
    assert 0<=later["cpu_ns"]-stopped["cpu_ns"]<2_000_000
    assert result["peak_rss_bytes"]>=stopped["rss_bytes"]>0
    linux=d["host"]["os"]=="Linux"
    assert d["host"]["os"] in ("Darwin","Linux")
    assert abs(ps["cpu_ns"]-stopped["cpu_ns"])<=(1_000_000_000 if linux else 10_000_000)+5_000_000
    assert abs(ps["rss_bytes"]-stopped["rss_bytes"])<=(0 if linux else max(256*1024,ps["rss_bytes"]//5))
    for name,state,reason in (("bad_shape",w.FAILED,w.INVALID),("instruction_fuel",w.LIMITED,w.FUEL),
            ("result_cap",w.LIMITED,w.OUTPUT),("cpu",w.LIMITED,w.CPU),("paused_wall",w.LIMITED,w.WALL),
            ("one_mib_memory_cap",w.LIMITED,w.MEMORY),("cancel",w.CANCELLED,w.USER_CANCEL)):
        row=d["limits_and_failure"][name]
        assert (row["state"],row["reason"],row["output_len"],row["output_sha256"])==(state,reason,0,checksum(b""))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--check",type=Path)
    a=p.parse_args()
    d=json.loads(a.check.read_text()) if a.check else prove()
    verify_receipt(d)
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
    print("Real worker proof",d["host"],"CPU ns",d["hash"]["cpu_ns"],"peak bytes",d["hash"]["peak_rss_bytes"],
          "memory probe state",d["limits_and_failure"]["one_mib_memory_cap"]["state"])
