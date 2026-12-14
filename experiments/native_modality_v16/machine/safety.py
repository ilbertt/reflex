"""Production tests against the exported graphical workspace. No inference required."""
import json
from pathlib import Path
import struct
import sys
import zlib
from experiments.native_modality_v14.machine.transport import Terminal, restore, save
from experiments.native_modality_v14.study.guest import ok, one, select
from experiments.native_modality_v15.desktop import receive
import tempfile

def change(blob,offset,data):
    p=bytearray(blob[:-4])
    start=len(p)-32768-2048+offset
    p[start:start+len(data)]=data
    return bytes(p)+struct.pack("<I",zlib.crc32(p))

def verify(image, path):
    blob=path.read_bytes()
    checks=[]
    with Terminal(image) as t:
        assert one(restore(t,blob),"DONE")[0]==0
        assert save(t)==blob
        with tempfile.TemporaryDirectory() as work:
            dest=Path(work)/'checkpoint'
            t.process.stdin.write(b"/save\n")
            t.process.stdin.flush()
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                receive(t,dest,once=True)
            assert dest.read_bytes()==blob
            checks.append("desktop captures exact guest checkpoint")
        records=select(ok(t,"/export 0"),"ENTRY")
        for field,index,value in [("level",0,1),("unknown object",1,7),
                                  ("bad port",3,4),("binding",6,1),("pin",8,99),
                                  ("counterexample",10,59),("render",13,9),("event",14,3),
                                  ("selector",188,2)]:
            forged=change(blob,index*4,struct.pack("<i",value))
            assert forged!=blob and one(restore(t,forged),"DONE")[0]!=0,field
            assert save(t)==blob,field
            checks.append(field)
        # A syntactically valid operator command in the display title must have no effect.
        relabeled=change(blob,60,b"/reset".ljust(128,b"\0"))
        events=select(restore(t,relabeled),"RESULT15")
        assert [e[2] for e in events]==[2325,750]
        assert select(ok(t,"/export 0"),"ENTRY")==records
        assert one(ok(t,"/stats"),"STATS15")[0]==0
        checks.append("title is inert, native execution unchanged")
        ok(t,"/report 0")
        assert one(t.request("/score 2147483647 2 1 0"),"OUT15")==[6,0]
        assert one(ok(t,"/refresh"),"RESULT15")[2]==2325
        checks.append("checked overflow and recovery")
        prior=save(t)
        ok(t,"/plan sum the two readings")
        ok(t,"/reply 88888888")
        assert one(t.request("/keep"),"DONE")[0]!=0
        assert save(t)==prior
        checks.append("contradiction abstains without mutation")
    return checks

if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:]))))

