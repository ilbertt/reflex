"""Interrupt real QEMU disk transactions and check the next fresh guest process.

Only the corruption tests edit a previously created disk from the host.
No host snapshot is supplied, even for the baseline state.
"""
import argparse
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import shutil
import signal
import time

from experiments.native_modality_v14.machine.transport import Terminal
from experiments.native_modality_v14.study.guest import ok, one, select
from experiments.native_modality_v15.study.run import acquire, verify_leaves
from .disk import SIZE, attach, create

FIRST = "Total the first column minus the second for all rows."
NEXT = "Total unit price times quantity for marked expenses only. Live bar chart."
ROWS = [[[40, 1, 1], [9, 4, 0]], [[39, 2, 1], [9, 4, 0], [10, 2, 1]]]
TOTALS = [44, 98]


def kill(t):
    t.process.kill()
    assert t.process.wait(timeout=10) == -signal.SIGKILL


def propose(t, version):
    lines = ok(t, "/plan " + (FIRST, NEXT)[version])
    for _ in range(3):
        a,b,key,acc = one(lines,"ASK15")
        increment = a-b if version == 0 else (a*b if key else 0)
        lines = ok(t, f"/reply {acc+increment}")
    # Require the correct acquired handles, including the dependency change.
    assert one(lines,"VIEW15")[1:] == [1,version+1,0], lines


def check(t, version):
    lines = ok(t,"/disk")
    present,gen,rc,size,blocked = one(lines,"DISK16")
    assert (present,rc,blocked) == (1,0,0), lines
    assert 0 < size <= 65536
    assert select(ok(t, "/export 0"), "ENTRY")==ROWS[version]
    assert one(ok(t, "/refresh"), "RESULT15")[1:3]==[0,TOTALS[version]]
    verify_leaves(t)
    ok(t, f"/use {version+1}")
    assert one(t.request("/revoke"),"DONE")[0] == 2
    assert one(ok(t, "/stats"),"STATS15")[0] == 0
    return gen


def mutate(t, stop=None):
    ok(t,"/row 0 10 2 1")
    if stop=="append": return
    ok(t,"/edit 0 39 2 1")
    if stop=="edit": return
    propose(t,1)
    if stop=="draft": return
    assert one(ok(t,"/keep"),"RESULT15")[1:3]==[0,TOTALS[1]]


def run(image,out):
    out.mkdir(parents=True,exist_ok=False)
    pristine,committed,test = (out/n for n in ("before.raw","after.raw","test.raw"))
    results = dict(bytes=SIZE,boots=[],cuts=[],staging=[],commits_ms=[],read_ms=[])
    @contextmanager
    def boot(path,name):
        with attach(Terminal(image,timeout=45),path) as t:
            try:
                lines = ok(t,"/disk")
                fields = one(lines,"DISK16")
                assert fields[0], lines
                results["boots"].append(dict(name=name,disk=fields,boot_ms=t.boot_ns/1e6,
                    recovery_ms=one(lines,"RECOVERY16")[0]/t.cycles_per_ms))
                yield t
            finally:
                with gzip.open(out/(name+".json.gz"),"wt") as f:
                    json.dump(t.transcript,f)

    def commit(t):
        lines=ok(t,"/persist")
        results["commits_ms"].append(one(lines,"WRITE16")[0]/t.cycles_per_ms)
        return one(lines,"DISK16")[1]

    def read(t,cmd):
        lines=ok(t,cmd)
        results["read_ms"].append(one(lines,"READ16")[0]/t.cycles_per_ms)

    with boot(create(pristine),"create") as t:
        assert one(ok(t,"/disk"),"DISK16")[1]==0
        acquire(t)  # v14 guest generation. Discard its exported transport copy.
        ok(t,"/table 0 1 1 1")
        for a,b,key in ROWS[0]:
            ok(t,f"/row 0 {a} {b} {key}")
        propose(t,0)
        assert one(ok(t,"/keep"),"RESULT15")[1:3]==[0,TOTALS[0]]
        assert commit(t)==1
        kill(t)

    # Kill before any commit request. None of these edits may be visible.
    for stage in ("append","edit","draft","install"):
        shutil.copyfile(pristine,test)
        with boot(test,stage) as t:
            assert check(t,0)==1
            mutate(t,stage)
            kill(t)
        with boot(test,stage+"-cold") as t:
            assert check(t,0)==1
            results["staging"].append(stage)

    # The first three cuts precede publication, the fourth is ambiguous until
    # a flush succeeds. A full valid published record is the only allowed new state.
    for phase in range(1,6):
        shutil.copyfile(pristine,test)
        with boot(test,f"cut-{phase}") as t:
            mutate(t)
            raw=f"/cut {phase}"
            t.transcript.append(dict(direction="human",ns=time.monotonic_ns()-t.start,line=raw))
            t.process.stdin.write((raw+"\n").encode())
            t.process.stdin.flush()
            assert t._line()==f"CUT16 {phase}"
            kill(t)
        with boot(test,f"cut-{phase}-cold") as t:
            generation=one(ok(t,"/disk"),"DISK16")[1]
            assert generation in ({1} if phase<=3 else {2} if phase==5 else {1,2})
            assert check(t,generation-1)==generation
            results["cuts"].append(dict(phase=phase,generation=generation))

    shutil.copyfile(pristine,committed)
    with boot(committed,"commit") as t:
        mutate(t)
        assert commit(t)==2
        kill(t)
    shutil.copyfile(committed,test)
    with boot(test,"rollback") as t:
        assert check(t,1)==2
        read(t,"/previous")
        check(t,0)
        kill(t)
    with boot(test,"rollback-cold") as t:
        assert check(t,1)==2
        read(t,"/previous")
        check(t,0)
        read(t,"/recover")
        check(t,1)
        read(t,"/previous")
        assert commit(t)==3
        kill(t)
    with boot(test,"rollback-committed") as t:
        assert check(t,0)==3
    results["rollback"]=["unpublished discarded","previous staged","latest reloaded","previous committed"]

    # Damage actual payload bytes without recomputing integrity metadata.
    media=committed.read_bytes()
    assert len(media)==SIZE and media.count(NEXT.encode())==1
    test.write_bytes(media.replace(NEXT.encode(),b"!"*len(NEXT)))
    with boot(test,"corrupt-newest") as t:
        check(t,0)
    media=test.read_bytes()
    assert FIRST.encode() in media
    test.write_bytes(media.replace(FIRST.encode(),b"!"*len(FIRST)))
    with boot(test,"corrupt-both") as t:
        assert one(ok(t,"/disk"),"DISK16")[2]!=0
        assert one(t.request("/export 0"),"DONE")[0]==4
        assert one(t.request("/recover"),"DONE")[0]!=0
    results["corruption"]=["latest rejected, prior recovered","both invalid, no state loaded"]
    results["forced_terminations"]=13
    (out/"crash.json").write_text(json.dumps(results,indent=2)+"\n")
    print("Verified",len(results["boots"]),"disk boots and",results["forced_terminations"],"forced terminations")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("image",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
