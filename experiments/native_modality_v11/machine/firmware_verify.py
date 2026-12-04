"""Boot the read-only neural UEFI medium and verify a clarification, edit and exact reuse."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import shutil
import time
from .transport import Terminal
from .verify import records

class FirmwareTerminal(Terminal):
    def __init__(self,image,firmware,nvram):
        super().__init__(image,timeout=300)
        self.command=[os.environ.get("QEMU","qemu-system-x86_64"),"-machine","q35","-accel","tcg",
                      "-cpu","max","-m",os.environ.get("REFLEX_V11_RAM","2048M"),"-smp","1",
                      "-nodefaults","-nic","none","-display","none","-monitor","none","-no-reboot",
                      "-serial","stdio","-drive",f"if=pflash,format=raw,unit=0,readonly=on,file={firmware}/edk2-x86_64-code.fd",
                      "-drive",f"if=pflash,format=raw,unit=1,file={nvram}","-device","VGA","-device","qemu-xhci",
                      "-drive",f"if=none,id=stick,format=raw,readonly=on,file={image}",
                      "-device","usb-storage,drive=stick,bootindex=1,removable=on"]
        self.booting=True
    def _line(self,timeout=None):
        if not self.booting:
            return super()._line(timeout)
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            line=super()._line(max(0,deadline-time.monotonic()))
            if "REFLEX11 READY " in line:
                self.booting=False
                return line[line.index("REFLEX11 READY "):]
        raise TimeoutError("UEFI did not reach guest terminal")

def demonstration(guest):
    """Fixed human intentions. Only one typed answer to each question is transmitted."""
    outcomes=[]
    def stage(text,fn):
        rows=guest.request(text)
        assert any(r[1]>0 for r in records(rows,"GENERATE")),rows
        trials=[]
        while questions:=records(rows,"QUESTION"):
            assert len(trials)<3
            _,x,y,acc,last,kind,nxt=questions[0]
            v=fn(x,y,acc,last)
            if kind and -(1<<31)<=v<(1<<31):
                v=fn(nxt,y,v if kind==1 else acc,v if kind==2 else last)
            answer=str(v) if -(1<<31)<=v<(1<<31) else "overflow"
            trials.append({"question":questions[0],"answer":answer})
            rows=guest.request("/answer "+answer)
        ready=bool(records(rows,"READY"))
        installed=guest.request("/confirm") if ready else []
        outcomes.append(dict(request=text,clarifications=trials,ready=ready,installed=bool(records(installed,"INSTALL"))))
        return ready
    inspection=guest.request("/inspect")
    assert len(records(inspection,"STATE"))==4 and all(r[1:]==[0,0,0,0] for r in records(inspection,"STATE"))
    first="Add x and y."
    second="Subtract y from x."
    assert stage(first,lambda x,y,a,l:x+y),outcomes
    assert (r:=records(guest.request("/run 6 9"),"RESULT")[0])[0]==0 and r[3]==15,r
    before=records(guest.request("/inspect"),"STATE")
    assert stage("/replace "+second,lambda x,y,a,l:x-y),outcomes
    after=records(guest.request("/inspect"),"STATE")
    assert after[0][1]==before[0][1]+1 and after[0][2]==before[0][2] and before[1:]==after[1:]
    ran=guest.request("/run 19 5")
    assert records(ran,"RESULT")[0][3]==14
    reuse=guest.request(second)
    assert records(reuse,"REUSE") and not records(reuse,"GENERATE")
    assert records(reuse,"DONE")[0][4]==records(ran,"DONE")[0][4]
    return {"stages":outcomes,"reuse":records(reuse,"REUSE"),"boot_ns":guest.boot_ns,
            "state_before_edit":before,"state_after_edit":after,"cycles_per_ms":guest.cycles_per_ms,
            "transcript":guest.transcript}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",required=True,type=Path)
    parser.add_argument("--firmware-dir",type=Path,help="Use OVMF and USB boot for a raw GPT image")
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        if a.firmware_dir:
            nvram=Path(work)/"temporary-vars.fd"
            shutil.copyfile(a.firmware_dir/"edk2-i386-vars.fd",nvram)
            guest=FirmwareTerminal(a.image.resolve(),a.firmware_dir.resolve(),nvram)
        else:
            guest=Terminal(a.image)
        with guest:
            try:record=demonstration(guest)
            except Exception:
                a.out.write_text(json.dumps({"completed":False,"transcript":guest.transcript},indent=2)+"\n")
                raise
        with a.image.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
        record.update({"completed":True,"physical_hardware":False,"firmware":bool(a.firmware_dir),
                       "image_sha256":sha,"image_bytes":a.image.stat().st_size,"command":guest.command})
        a.out.write_text(json.dumps(record,indent=2)+"\n")
        print("Completed standalone interaction; boot ms",record["boot_ns"]/1e6,flush=True)

if __name__=="__main__":
    main()
