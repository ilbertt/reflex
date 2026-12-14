"""Adversarial v16 job transactions, timer delivery, IPC and recovery."""
import argparse
import json
import os
from pathlib import Path
import struct
import time
import zlib

from experiments.native_modality_v14.machine.transport import Terminal, restore, save
from experiments.native_modality_v14.study.guest import ok, one, select
from .schedule import GOALS, SHEET, difference, forwards, install, numbers, pair, stats


def exercise(t):
    checks = []
    rejected = {}

    def check(label, condition):
        if not condition:
            raise AssertionError((label,t.transcript[-5:]))
        checks.append(label)

    def deny(cmd,code):
        lines=t.request(cmd)
        assert one(lines,"DONE")[0]==code and not select(lines,"ACTIVE16"), (cmd,lines[-5:])

    start=install(t)["initial"]
    baseline=save(t)
    check("both applications installed",pair(start,"result")==[36100,3])
    square=GOALS["tasks"][0]
    change="/task 1 0 "+square["request"]
    admit=f"/admit {square['probe']}"
    ok(t,change)
    check("draft excluded from snapshot",save(t)==baseline)
    deny("/admit 999999",7)
    deny(admit,1)
    check("wrong example consumed only the draft",save(t)==baseline)

    ok(t,change)
    ok(t,"/edit "+numbers(SHEET["edit"]))
    changed=stats(t)
    check("table edit queued both applications",pair(changed,"pending")==[1,1])
    ok(t,"/batch 2")
    fresh=stats(t)
    check("original programs handled edit",pair(fresh,"result")==[g["after_edit"] for g in GOALS["tasks"]])
    check("no pending work masks stale data",pair(fresh,"pending")==[0,0])
    edited=save(t)
    deny(admit,2)
    check("old revision cannot publish",save(t)==edited)
    ok(t,"/queue 1 2")
    ok(t,change)
    deny(admit,2)
    check("queued work blocks replacement",pair(stats(t),"pending")==[0,2])
    ok(t,"/canceljob 1")
    ok(t,"/alarm 1 4")
    ok(t,change)
    deny(admit,2)
    armed=save(t)
    check("alarm blocks replacement",armed!=edited)
    ok(t,"/canceljob 1")
    check("cancellation clears timer",save(t)==edited)
    check("timer checkpoint restored",one(restore(t,armed),"DONE")[0]==0 and save(t)==armed)
    before=stats(t)
    ok(t,"/resume")
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        if difference(stats(t),before,"completed")==[0,1]:
            break
        time.sleep(.01)
    ok(t,"/pause")
    delivered=stats(t)
    check("one isolated timer delivery",difference(delivered,before,"completed")==[0,1]
          and delivered["jobs"][0]==before["jobs"][0] and pair(delivered,"pending")==[0,0])
    check("timer delivery required no inference",forwards(delivered)==forwards(before)==(0,0))

    # Replace the count with a square reduction over the same received column.
    # This is a new human request and admission, never an injected program.
    values=[row[:] for row in SHEET["rows"]]
    values[SHEET["edit"][0]]=SHEET["edit"][1:]
    expected=sum(a*a for a,_,_ in values if a%2==0)
    ok(t,change)
    live=one(ok(t,admit),"ACTIVE16")
    new=stats(t)
    check("replacement active and isolated",live[:2]==[1,expected] and
          new["jobs"][0]==delivered["jobs"][0] and pair(new,"result")==[0,expected])
    check("unrelated data unchanged",select(ok(t,"/export 0"),"ENTRY")==values)
    deny("/send 1 1",1)
    deny("/send 1 2",1)
    ok(t,"/send 1 0")
    ipc=stats(t)
    check("send delivers the scalar to the receiver",pair(ipc,"state")==[expected,0]
          and pair(ipc,"pending")==[1,0] and ipc["jobs"][1]==new["jobs"][1])
    deny("/send 1 0",2)
    check("busy receiver rejects second send",stats(t)==ipc)
    image=save(t)
    ok(t,"/canceljob 0")
    check("pending message recoverable",one(restore(t,image),"DONE")[0]==0
          and stats(t)["jobs"]==ipc["jobs"])
    ok(t,"/batch 1")
    processed=stats(t)
    check("receiver ran exactly once",difference(processed,ipc,"completed")==[1,0]
          and processed["jobs"][1]==ipc["jobs"][1] and pair(processed,"state")==[expected,0])
    check("restored queue ran without inference",forwards(processed)==(0,0))

    # Format 3 ends in jobs[8192]. pool header = 3 words. Each worker has
    # 15 metadata words, one row count and 96 four-word rows, all little endian.
    original=save(t)
    legacy_bytes=(3+2*400)*4
    if os.environ.get("REFLEX_CONTEXT_LAYOUT")=="graph19":
        # Two G19 records appended after the old slots. This test installs
        # only legacy workers, so their complete graph records must be zero.
        extension=2*(3+96*6+8)*4
        assert processed["bytes"]==legacy_bytes+extension,processed["bytes"]
        start=len(original)-4-8192*4+legacy_bytes
        assert original[start:start+extension]==bytes(extension)
    else:
        assert processed["bytes"]==legacy_bytes
    first=len(original)-4-8192*4+3*4
    for name,job,word,bad in [
        ("column out of range",0,1,3),("queue above cap",1,2,100001),
        ("revision pin",1,8,2147483647),("stored example",0,9,888888),
        ("invalid decision",1,10,99),("timer above cap",0,14,60001),
        ("oversize VM image",1,15,97),("unrecognized VM opcode",0,16,777),
        ("invalid LEN reference register",1,18,16)]:
        payload=bytearray(original[:-4])
        offset=first+4*(400*job+word)
        assert struct.unpack_from("<i",payload,offset)[0]!=bad
        struct.pack_into("<i",payload,offset,bad)
        tampered=bytes(payload)+struct.pack("<I",zlib.crc32(payload))
        status=one(restore(t,tampered),"DONE")[0]
        check("rejected "+name,status in (1,2) and save(t)==original)
        rejected[name]=status
    check("live jobs survive all rejected snapshots",stats(t)==processed)
    return dict(passed=len(checks),checks=checks,rejections=rejected,
                replacement_result=expected,snapshot_bytes=len(original))


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with Terminal(args.image,timeout=60) as t:
        report=exercise(t)
    (args.out/"context.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("verified",report["passed"],"job context checks")


if __name__=="__main__":
    main()
